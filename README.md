# LeafLens.ai - AI Plant Diagnostics

LeafLens.ai is an intelligent plant disease diagnostic tool that combines a highly efficient **Vision Mamba (Vim)** PyTorch model trained specifically on a curated agricultural dataset with a modern **React** frontend and the **Google Gemini API** to provide specialized agronomic advice.

## Project Structure

```text
LeafLensAI/
├── api.py                      # FastAPI backend server
├── micro_vim.py                # CPU-optimized Vision Mamba architecture
├── train.py                    # PyTorch model training script
├── requirements.txt            # Python dependencies
├── micro_vim_plant_model.pth   # Pre-trained Vision Mamba model weights
├── data/                       # Local training data (ignored by git)
└── frontend/                   # React + Vite application
    ├── src/                    # Frontend source code
    ├── public/                 # Static frontend assets
    └── package.json            # Node.js dependencies
```

## Features
- **CPU-Optimized Vision Mamba:** A bidirectional recurrent State Space Model (SSM) architecture that achieves exceptionally high accuracy while remaining efficient enough to train locally on standard hardware.
- **FastAPI Backend:** A lightweight, lightning-fast inference API that securely serves the PyTorch model predictions.
- **React + Vite Frontend:** A beautiful, responsive, glass-morphism user interface designed for intuitive, seamless interactions.
- **Gemini AI Consultant:** Features a multi-model fallback LLM integration using the Google Generative AI SDK to consult users specifically on plant diseases and treatment solutions.

---

## Setup & Installation

### 1. Prerequisites
- Python 3.10+
- Node.js & npm (v18+)

### 2. Backend Setup
1. Open a terminal in the root directory (`LeafLensAI/`).
2. Create and activate a Python virtual environment:
   ```bash
   # Windows
   python -m venv .venv
   .\.venv\Scripts\activate
   
   # Linux/macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install the required Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the FastAPI backend:
   ```bash
   uvicorn api:app --reload
   ```
   *The backend will now be running on `http://localhost:8000`.*

### 3. Frontend Setup
1. Open a **new** terminal window and navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Install the Node dependencies:
   ```bash
   npm install
   ```
3. Configure the environment variables:
   - Create a `.env` file in the `frontend/` directory.
   - Add your Gemini API key:
     ```env
     VITE_GEMINI_API_KEY=your_api_key_here
     ```
4. Start the React development server:
   ```bash
   npm run dev
   ```
   *The frontend will now be running on `http://localhost:5173`.*

## Model Training (Optional)
If you wish to retrain the micro Vision Mamba model from scratch based on the 2024 academic architecture:
1. Ensure your dataset is properly formatted within the `data/` directory (following standard PyTorch ImageFolder hierarchy).
2. Run the training script:
   ```bash
   python train.py
   ```
3. The new weights will be safely output as `micro_vim_plant_model.pth`.
