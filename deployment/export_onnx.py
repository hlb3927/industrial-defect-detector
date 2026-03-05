"""
导出 YOLOv8 模型为 ONNX
"""

from ultralytics import YOLO

# 加载训练好的模型
model = YOLO("runs/detect/v8s_final_50epochs/weights/best.pt")

# 导出 ONNX
model.export(
    format="onnx",
    opset=12,
    dynamic=True
)

print("ONNX export finished")