import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
from torchvision import transforms
from torchvision.models import vit_b_16
import io
import base64
from io import BytesIO

app = FastAPI()

# -------- CORS --------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------- Device --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- Class Names (MUST MATCH TRAINING ORDER) --------
CLASS_NAMES = ['CopyMove', 'GAN', 'Inpainting', 'Real', 'Splicing']

# -------- LOAD MODEL (FINAL FIXED) --------
model = vit_b_16(weights=None)

# 🔥 EXACT SAME AS TRAINING (IMPORTANT)
model.heads.head = nn.Linear(model.heads.head.in_features, 5)

# load trained weights
model.load_state_dict(torch.load("best_model_muruga.pth", map_location=device))

model = model.to(device)
model.eval()

# -------- Transform --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------- PREDICTION LOGIC --------
def predict_logic(image):

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)
        pred = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][pred].item()

    return CLASS_NAMES[pred], confidence


# -------- Home --------
@app.get("/")
def home():
    return {"message": "Image Forgery Detection API is running"}

# -------- Predict (File Upload) --------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    label, confidence = predict_logic(image)

    return {
        "predicted_class": label,
        "confidence": round(confidence, 4)
    }

# -------- Base64 Endpoint --------
class ImageBase64(BaseModel):
    image: str

@app.post("/predict_base64")
async def predict_from_base64(data: ImageBase64):
    try:
        if "," in data.image:
            image_data = base64.b64decode(data.image.split(",")[1])
        else:
            image_data = base64.b64decode(data.image)

        image = Image.open(BytesIO(image_data)).convert("RGB")

        label, confidence = predict_logic(image)

        return {
            "predicted_class": label,
            "confidence": round(confidence, 4)
        }

    except Exception as e:
        return {"error": str(e)}