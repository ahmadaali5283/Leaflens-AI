from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from io import BytesIO
import torch
from micro_vim import MicroVim
from PIL import Image
import torchvision.transforms as transforms
import uvicorn
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "micro_vim_plant_model.pth"

if os.path.exists(MODEL_PATH):
    print(f"Loading {MODEL_PATH}...")
    checkpoint = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
    
    classes = checkpoint['classes']
    arch = checkpoint['architecture']
    
    model = MicroVim(
        image_size=arch['image_size'],
        patch_size=arch['patch_size'],
        num_classes=arch['num_classes'],
        dim=arch['dim'],
        depth=arch['depth']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("Model Loaded Successfully!")
else:
    print("WARNING: Model not found. Run train.py first.")
    classes = []
    model = None

preprocess = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if not model:
        return {"error": "Model not trained yet."}
    
    image_bytes = await file.read()
    image = Image.open(BytesIO(image_bytes)).convert('RGB')
    tensor = preprocess(image)
    tensor = tensor.unsqueeze(0)
    
    with torch.no_grad():
        output = model(tensor)
        _, predicted_idx = torch.max(output, 1)
        confidence = torch.nn.functional.softmax(output, dim=1)[0][predicted_idx].item()
        predicted_class = classes[predicted_idx.item()]
        
    return {
        "prediction": predicted_class,
        "confidence": round(confidence * 100, 2),
        "filename": file.filename
    }

if __name__ == "__main__":
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
