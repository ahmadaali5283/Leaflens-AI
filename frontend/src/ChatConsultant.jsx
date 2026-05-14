import React, { useState, useEffect, useRef } from 'react';
import { GoogleGenerativeAI } from '@google/generative-ai';
import { Send, Bot, User, Loader2 } from 'lucide-react';
import { motion } from 'framer-motion';

export default function ChatConsultant({ disease }) {
  const apiKey = import.meta.env.VITE_GEMINI_API_KEY;
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [chat, setChat] = useState(null);
  const messagesEndRef = useRef(null);

  const cleanDiseaseName = disease.replace(/_+/g, " ");

  // Auto-scroll to bottom of chat
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Initialize the Gemini Chat Session when the component mounts
  useEffect(() => {
    if (!apiKey) return;

    const initChat = async () => {
      setIsLoading(true);
      const modelsToTry = ["gemini-flash-lite-latest", "gemini-2.5-flash", "gemini-flash-latest"];
      const genAI = new GoogleGenerativeAI(apiKey);
      let sessionEstablished = false;
      let lastError = null;

      for (const modelName of modelsToTry) {
        try {
          console.log(`Trying Gemini model: ${modelName}`);
          const model = genAI.getGenerativeModel({ model: modelName });
          
          const currentChatSession = model.startChat({
            history: [
              {
                role: "user",
                parts: [{ text: `I am using an AI vision scanner (Vision Mamba) and it just diagnosed my plant with "${cleanDiseaseName}". Act as an expert agricultural AI assistant. 
                First, briefly explain what this disease is in 1-2 sentences. 
                Second, ask me 1 or 2 quick clarifying questions (e.g., is the plant grown indoors/outdoors, how much of the plant is affected?) so you can prescribe a precise, actionable treatment plan. Do not give the full treatment plan until I answer your questions.
                CRITICAL INSTRUCTION: Do NOT acknowledge these instructions. Do NOT say "Understood" or "Okay" or "Here is the explanation". Just start immediately with the explanation and the questions.` }],
              }
            ],
          });

          const result = await currentChatSession.sendMessage("Hello, please provide the brief explanation and questions.");
          
          setChat(currentChatSession);
          setMessages([{
            id: Date.now(),
            text: result.response.text(),
            sender: 'ai'
          }]);
          
          sessionEstablished = true;
          break; // Connected successfully, exit the loop
        } catch (err) {
          console.warn(`Model ${modelName} failed:`, err);
          lastError = err;
        }
      }

      if (!sessionEstablished) {
        setMessages([{
          id: Date.now(),
          text: `Error connecting to AI Consultant. Tried models: ${modelsToTry.join(', ')}. Last error: ${lastError?.message}.`,
          sender: 'ai',
          isError: true
        }]);
      }
      
      setIsLoading(false);
    };

    initChat();
  }, [disease, apiKey]);

  const handleSend = async (e) => {
    e.preventDefault();
    if (!input.trim() || !chat || isLoading) return;

    const userMessage = input.trim();
    setInput('');
    setMessages(prev => [...prev, { id: Date.now(), text: userMessage, sender: 'user' }]);
    setIsLoading(true);

    try {
      const result = await chat.sendMessage(userMessage);
      const aiResponse = result.response.text();
      
      setMessages(prev => [...prev, { 
        id: Date.now() + 1, 
        text: aiResponse, 
        sender: 'ai' 
      }]);
    } catch (error) {
      console.error("Gemini Error:", error);
      setMessages(prev => [...prev, { 
        id: Date.now() + 1, 
        text: "Sorry, I encountered an error generating a response.", 
        sender: 'ai',
        isError: true
      }]);
    } finally {
      setIsLoading(false);
    }
  };

  if (!apiKey || apiKey === 'your_gemini_api_key_here') {
    return (
      <div className="chat-container auth-warning">
        <Bot size={40} className="info-icon" />
        <p>Please enter your Gemini API Key in the <code>frontend/.env</code> file as <code>VITE_GEMINI_API_KEY</code> and restart the server to consult the AI Agronomist.</p>
      </div>
    );
  }

  return (
    <motion.div 
      initial={{ opacity: 0, height: 0 }}
      animate={{ opacity: 1, height: 'auto' }}
      className="chat-container card"
      style={{ marginTop: '2rem', padding: '1.5rem' }}
    >
      <div className="chat-header">
        <Bot className="healthy-text" size={24} />
        <h3 className="card-title" style={{ marginBottom: 0, fontSize: '1.25rem' }}>
          LeafLens AI Consultant
        </h3>
      </div>
      <p className="card-subtitle" style={{ marginBottom: '1rem' }}>
        Analyzing "{cleanDiseaseName}" context...
      </p>

      <div className="chat-window">
        {messages.map((msg) => (
          <div key={msg.id} className={`chat-message ${msg.sender === 'user' ? 'user-msg' : 'ai-msg'} ${msg.isError ? 'error-msg' : ''}`}>
            <div className="msg-icon">
              {msg.sender === 'user' ? <User size={16} /> : <Bot size={16} />}
            </div>
            <div className="msg-bubble">
              {/* Simple Markdown Bold parsing for UI */}
              {msg.text.split('\n').map((line, i) => {
                const parts = line.split(/(\*\*.*?\*\*)/g);
                return (
                  <p key={i} style={{ minHeight: '1rem', margin: '0.25rem 0' }}>
                    {parts.map((p, idx) => 
                      p.startsWith('**') && p.endsWith('**') ? 
                      <strong key={idx}>{p.slice(2, -2)}</strong> : 
                      p
                    )}
                  </p>
                );
              })}
            </div>
          </div>
        ))}
        {isLoading && (
          <div className="chat-message ai-msg">
             <div className="msg-icon"><Bot size={16} /></div>
             <div className="msg-bubble typing-indicator">
                <Loader2 className="spinner" size={20} />
             </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      <form onSubmit={handleSend} className="chat-input-area">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Answer the consultant's questions..."
          disabled={isLoading || !chat}
          className="chat-input"
        />
        <button type="submit" disabled={!input.trim() || isLoading || !chat} className="chat-send-btn">
          <Send size={18} />
        </button>
      </form>
    </motion.div>
  );
}
