import torch
from ultralytics import YOLO

def main():
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # 验证 ultralytics 是否安装成功
    model = YOLO("yolov8n.pt")
    print("Ultralytics YOLO loaded OK:", type(model))

if __name__ == "__main__":
    main()