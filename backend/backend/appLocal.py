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

import numpy as np
import cv2

app = FastAPI()

# -------- CORS --------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------- Device --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- Class Names --------
CLASS_NAMES = ['CopyMove', 'GAN', 'Inpainting', 'Real', 'Splicing']

# -------- LOAD MODEL --------
model = vit_b_16(weights=None)
model.heads.head = nn.Linear(model.heads.head.in_features, 5)
model.load_state_dict(torch.load("best_model_muruga.pth", map_location=device))
model = model.to(device)
model.eval()

# -------- Transform --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------- PREDICTION --------
def predict_logic(image):
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item()

    return CLASS_NAMES[pred], confidence


# -------- HEATMAP --------
def generate_heatmap(image):

    img = image.resize((224, 224))
    img_np = np.array(img)
    patch_size = 16
    num_patches = 14  # 224 / 16 = 14

    # Step 1: Get original score ONCE
    input_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_tensor)
        orig_score = torch.max(F.softmax(output, dim=1)).item()

    # Step 2: Build ALL 196 masked images at once into a single batch
    masked_tensors = []

    for i in range(num_patches):
        for j in range(num_patches):
            masked = img_np.copy()
            masked[
                i * patch_size:(i + 1) * patch_size,
                j * patch_size:(j + 1) * patch_size
            ] = 0
            masked_img = Image.fromarray(masked)
            masked_tensors.append(transform(masked_img))

    # Stack into one big batch: shape [196, 3, 224, 224]
    batch = torch.stack(masked_tensors).to(device)

    # Step 3: Run model on the whole batch in mini-batches
    all_scores = []
    mini_batch_size = 49

    with torch.no_grad():
        for start in range(0, len(batch), mini_batch_size):
            mini = batch[start:start + mini_batch_size]
            out = model(mini)
            scores = torch.max(F.softmax(out, dim=1), dim=1).values
            all_scores.extend(scores.cpu().tolist())

    # Step 4: Build heatmap from score differences
    heatmap = np.array(all_scores).reshape(num_patches, num_patches)
    heatmap = orig_score - heatmap  # higher = more important patch
    heatmap = np.maximum(heatmap, 0)

    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)

    heatmap = cv2.resize(heatmap, (224, 224))

    return heatmap


def overlay_heatmap(image, heatmap):

    img = np.array(image.resize((224, 224)))

    heatmap_uint8 = np.uint8(255 * heatmap)

    _, thresh = cv2.threshold(heatmap_uint8, 100, 255, cv2.THRESH_BINARY)

    kernel = np.ones((10, 10), np.uint8)
    thresh = cv2.dilate(thresh, kernel, iterations=2)

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    overlay = img.copy()

    for cnt in contours:
        if cv2.contourArea(cnt) > 200:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 0, 0), -1)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)

    final = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)

    return final


# -------- HOME --------
@app.get("/")
def home():
    return {"message": "Image Forgery Detection API is running"}


# -------- PREDICT --------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    label, confidence = predict_logic(image)

    return {
        "predicted_class": label,
        "confidence": round(confidence, 4)
    }


# -------- BASE64 PREDICT --------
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

        # Generate heatmap only for forged classes, skip for Real
        heatmap_base64 = None
        if label != "Real":
            heatmap = generate_heatmap(image)
            overlay = overlay_heatmap(image, heatmap)
            _, buffer = cv2.imencode('.jpg', overlay)
            heatmap_base64 = base64.b64encode(buffer).decode('utf-8')

        return {
            "predicted_class": label,
            "confidence": round(confidence, 4),
            "heatmap": heatmap_base64
        }

    except Exception as e:
        return {"error": str(e)}


# -------- HEATMAP ENDPOINT --------
@app.post("/heatmap")
async def get_heatmap(file: UploadFile = File(...)):

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Skip localization for Real images
    label, confidence = predict_logic(image)
    if label == "Real":
        return {
            "message": "Localization is not applicable for Real images."
        }

    heatmap = generate_heatmap(image)
    overlay = overlay_heatmap(image, heatmap)

    _, buffer = cv2.imencode('.jpg', overlay)
    img_str = base64.b64encode(buffer).decode('utf-8')

    return {
        "heatmap": img_str
    }