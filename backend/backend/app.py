import torch
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
from torchvision import transforms
import io
import base64
from io import BytesIO

from vit_model import VisionTransformer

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

# -------- Class Names --------
CLASS_NAMES = ['CopyMove', 'GAN', 'Inpainting', 'Real', 'Splicing']

# -------- Load Model --------
model = VisionTransformer(num_classes=5).to(device)
model.load_state_dict(torch.load("best_model (2).pth", map_location=device))
model.eval()

# -------- Transform --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------- CORE LOGIC (🔥 FINAL FIX) --------
def predict_logic(image):

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1)[0]

    # 🔥 FAKE classes indices
    fake_classes = [0, 1, 2, 4]

    # get fake probabilities
    fake_probs = probs[fake_classes]

    max_fake_prob = torch.max(fake_probs)
    fake_pred = fake_classes[torch.argmax(fake_probs).item()]

    # 🔥 DECISION
    # If strong fake → return fake
    if max_fake_prob.item() > 0.6:
        return CLASS_NAMES[fake_pred], max_fake_prob.item()

    # Otherwise → REAL
    return "Real", (1 - max_fake_prob.item())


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