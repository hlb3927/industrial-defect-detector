from fastapi import FastAPI, UploadFile
from ultralytics import YOLO
import cv2
import numpy as np

app = FastAPI()

model = None


@app.on_event("startup")
def load_model():
    global model
    print("Loading YOLO model...")
    model = YOLO("runs/detect/v8s_final_50epochs/weights/best.pt")
    print("Model loaded!")


@app.get("/")
def root():
    return {"message": "Industrial defect detection API"}


@app.post("/detect")
async def detect(file: UploadFile):

    image_bytes = await file.read()

    nparr = np.frombuffer(image_bytes, np.uint8)

    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    results = model(img)

    boxes = results[0].boxes.xyxy.cpu().numpy().tolist()

    return {"boxes": boxes}