import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import { Leaf, UploadCloud, Activity, Zap, RefreshCcw, ShieldCheck, Bug, Sparkles } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import ChatConsultant from './ChatConsultant';

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const fileInputRef = useRef(null);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
      setPreview(URL.createObjectURL(selectedFile));
      setResult(null); // reset prior result
    }
  };

  const handleUpload = async () => {
    if (!file) return;
    setLoading(true);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await axios.post('http://127.0.0.1:8000/predict', formData);
      setResult(response.data);
    } catch (error) {
      console.error('Error predicting:', error);
      alert('Failed to predict. Is the Python API running locally on port 8000?');
    } finally {
      setLoading(false);
    }
  };

  const cleanDiseaseName = (name) => {
    return name.replace(/_+/g, " ");
  };

  const isHealthy = result?.prediction.toLowerCase().includes("healthy");

  return (
    <div className="app-wrapper">
      <div className="floating-background"></div>

      <nav className="navbar">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', background: 'var(--primary)', color: 'white', borderRadius: '8px', padding: '6px', boxShadow: '0 2px 10px rgba(16, 185, 129, 0.4)' }}>
          <Leaf size={24} strokeWidth={2.5} />
        </div>
        <h1 style={{ fontWeight: 800, letterSpacing: '-0.5px' }}>LeafLens<span style={{ color: 'var(--primary)' }}>.ai</span></h1>
      </nav>

      <main className="main-content" style={{ flexDirection: 'column' }}>
        <div className="dashboard-container">
          
          {/* LEFT: Upload Card */}
          <motion.div 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
            className="card"
          >
            <div className="card-header">
              <h2 className="card-title">Plant Diagnosis</h2>
              <p className="card-subtitle">Upload a plant leaf image (automatically scaled for the Micro-Vim model).</p>
            </div>

            {!preview ? (
              <div 
                className="upload-dropzone"
                onClick={() => fileInputRef.current?.click()}
              >
                <UploadCloud className="upload-icon" size={48} strokeWidth={1.5} />
                <div>
                  <p className="upload-text">Click or drag image to upload</p>
                  <p className="upload-subtext">SVG, PNG, JPG, or GIF allowed</p>
                </div>
              </div>
            ) : (
              <motion.div 
                initial={{ scale: 0.9, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
                className="preview-container"
              >
                <img src={preview} alt="Plant preview" className="preview-image" />
                <div className="preview-overlay">
                  <button 
                    className="change-image-btn"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <RefreshCcw size={16} /> Choose Another
                  </button>
                </div>
              </motion.div>
            )}

            <input 
              type="file" 
              ref={fileInputRef} 
              onChange={handleFileChange} 
              accept="image/*" 
              style={{ display: 'none' }} 
            />

            <button 
              className="btn-primary"
              onClick={handleUpload} 
              disabled={!file || loading}
            >
              {loading ? (
                <>
                  <RefreshCcw className="spinner" size={20} />
                  Analyzing Pattern...
                </>
              ) : (
                <>
                  <Zap size={20} />
                  Run AI Diagnosis
                </>
              )}
            </button>
          </motion.div>

          {/* RIGHT: Results Card */}
          <motion.div 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.1 }}
            className="card"
          >
            <div className="card-header">
              <h2 className="card-title">Analysis Result</h2>
              <p className="card-subtitle">Powered by State Space Models (Mamba)</p>
            </div>

            <AnimatePresence mode='wait'>
              {!result && !loading ? (
                <motion.div 
                  key="empty"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="results-empty"
                >
                  <Activity size={40} strokeWidth={1} />
                  <p>Awaiting plant image data...</p>
                </motion.div>
              ) : result ? (
                <motion.div 
                  key="result"
                  initial={{ opacity: 0, x: 20 }}
                  animate={{ opacity: 1, x: 0 }}
                  className="results-card"
                >
                  <div className="diagnosis-header">
                    {isHealthy ? (
                      <ShieldCheck size={64} className="healthy-text" strokeWidth={1.5} />
                    ) : (
                      <Bug size={64} className="sick-text" strokeWidth={1.5} />
                    )}
                    <h3 className={`disease-name ${isHealthy ? 'healthy-text' : 'sick-text'}`}>
                      {cleanDiseaseName(result.prediction)}
                    </h3>
                  </div>

                  <div className="confidence-container">
                    <div className="confidence-header">
                      <span>AI Confidence</span>
                      <span>{result.confidence}%</span>
                    </div>
                    <div className="confidence-track">
                      <motion.div 
                        initial={{ width: 0 }}
                        animate={{ width: `${result.confidence}%` }}
                        transition={{ duration: 1, ease: 'easeOut' }}
                        className="confidence-fill"
                        style={{ backgroundColor: isHealthy ? '#16a34a' : '#ef4444' }}
                      />
                    </div>
                  </div>

                  <div className="info-box">
                    <Sparkles className="info-icon" size={24} />
                    <div className="info-content">
                      <h4>Model Insights</h4>
                      <p>
                        The Micro-Vim network processed this image using bidirectional sequence modeling. 
                        It scanned the {result.filename || 'image'} patches and achieved {result.confidence}% certainty on the diagnosis.
                      </p>
                    </div>
                  </div>
                </motion.div>
              ) : null}
            </AnimatePresence>
          </motion.div>

        </div>

        {/* BOTTOM: AI Consultant Section */}
        <AnimatePresence>
          {result && !isHealthy && (
            <motion.div 
              style={{ width: '100%', maxWidth: '1000px' }}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.5, delay: 0.3 }}
            >
              <ChatConsultant disease={result.prediction} />
            </motion.div>
          )}
        </AnimatePresence>

      </main>
    </div>
  );
}

export default App;
