"""
在验证集上跑推理，并把预测结果保存：
- 保存可视化图片（带预测框）
- 保存 txt（每张图的预测框与置信度）
用于后续误检漏检分析
"""

from pathlib import Path
from ultralytics import YOLO

def main():
    # 你把这里改成你训练输出的 best.pt 路径
    # 例如：runs/detect/train4/weights/best.pt
    weights = Path(r"runs/detect/baseline20/weights/best.pt")
    assert weights.exists(), f"Missing weights: {weights}"

    data_yaml = Path("configs/neu_det.yaml")
    assert data_yaml.exists(), f"Missing data yaml: {data_yaml}"

    # 验证集图片目录（我们转换后的 yolo 数据）
    val_img_dir = Path("data/yolo/NEU-DET/images/val")
    assert val_img_dir.exists(), f"Missing val images: {val_img_dir}"

    # 输出目录
    out_dir = Path("reports/preds_val")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))

    # save=True: 保存可视化结果
    # save_txt=True: 保存预测框到 txt（包含 cls conf xywhn）
    # conf: 阈值先设低一点，避免漏掉预测（后面分析 FP/FN 再调）
    model.predict(
        source=str(val_img_dir),
        conf=0.05,
        iou=0.7,
        imgsz=640,
        device=0,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(out_dir),
        name="conf0252"
    )

    print("Saved to:", out_dir / "conf0252")

if __name__ == "__main__":
    main()