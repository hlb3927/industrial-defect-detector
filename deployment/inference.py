"""
批量图片检测
"""

from ultralytics import YOLO
import cv2
import os

model = YOLO("runs/detect/v8s_final_50epochs/weights/best.pt")

input_dir = "data/yolo/NEU-DET/images/val"
output_dir = "outputs"

os.makedirs(output_dir, exist_ok=True)

for img_name in os.listdir(input_dir):

    img_path = os.path.join(input_dir, img_name)

    results = model(img_path)

    annotated = results[0].plot()

    save_path = os.path.join(output_dir, img_name)

    cv2.imwrite(save_path, annotated)

    print("Saved:", save_path)