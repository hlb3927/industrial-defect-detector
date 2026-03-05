"""
按类别统计 FN/FP/BadLoc（基于你 error_analysis 可视化输出前的匹配结果重新计算）
更可靠的做法：直接读 GT labels + Pred labels，再按 IoU 匹配统计。
输出：
- reports/error_analysis/stats_by_class.csv
"""

from pathlib import Path
from collections import defaultdict
import csv
import cv2

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

def load_yolo(path: Path, has_conf: bool):
    items = []
    if not path.exists():
        return items
    txt = path.read_text(encoding="utf-8").strip().splitlines()
    for line in txt:
        if not line.strip():
            continue
        p = line.split()
        if has_conf:
            cls, x, y, w, h, conf = p
            items.append((int(cls), float(x), float(y), float(w), float(h), float(conf)))
        else:
            cls, x, y, w, h = p
            items.append((int(cls), float(x), float(y), float(w), float(h)))
    return items

def xywhn_to_xyxy(x, y, w, h, W, H):
    x1 = (x - w/2) * W
    y1 = (y - h/2) * H
    x2 = (x + w/2) * W
    y2 = (y + h/2) * H
    return (x1, y1, x2, y2)

def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    area_a = max(0, ax2-ax1)*max(0, ay2-ay1)
    area_b = max(0, bx2-bx1)*max(0, by2-by1)
    return inter / (area_a + area_b - inter + 1e-9)

def main():
    img_dir = Path("data/yolo/NEU-DET/images/val")
    gt_dir  = Path("data/yolo/NEU-DET/labels/val")

    # 这里务必改成你实际预测 labels 的目录
    pred_dir = Path(r"runs/detect/reports/preds_val/conf0252/labels")

    iou_match = 0.5
    iou_bad = 0.75

    # 统计容器
    stats = {c: defaultdict(int) for c in CLASSES}
    # 统计字段：gt, pred, tp, fp, fn, badloc
    for img_path in sorted(img_dir.glob("*.*")):
        stem = img_path.stem
        gt_path = gt_dir / f"{stem}.txt"
        pred_path = pred_dir / f"{stem}.txt"

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]

        gts = load_yolo(gt_path, has_conf=False)
        preds = load_yolo(pred_path, has_conf=True)

        gt_xy = [xywhn_to_xyxy(x,y,w,h,W,H) for (_,x,y,w,h) in gts]
        pr_xy = [xywhn_to_xyxy(x,y,w,h,W,H) for (_,x,y,w,h,_) in preds]

        gt_used = [False]*len(gts)
        pr_used = [False]*len(preds)

        # 逐 GT 匹配同类 pred（与你原始 FP/FN 定义一致）
        for gi, (gcls, gx,gy,gw,gh) in enumerate(gts):
            best_iou, best_pi = 0.0, -1
            for pi, (pcls, px,py,pw,ph,conf) in enumerate(preds):
                if pcls != gcls:
                    continue
                v = iou(gt_xy[gi], pr_xy[pi])
                if v > best_iou:
                    best_iou, best_pi = v, pi

            cname = CLASSES[gcls]
            stats[cname]["gt"] += 1

            if best_pi >= 0 and best_iou >= iou_match:
                gt_used[gi] = True
                pr_used[best_pi] = True
                stats[cname]["tp"] += 1
                # 定位差：匹配成功但 IoU 不够高
                if best_iou < iou_bad:
                    stats[cname]["badloc"] += 1
            else:
                stats[cname]["fn"] += 1

        # FP：未被使用的预测框
        for pi, (pcls, px,py,pw,ph,conf) in enumerate(preds):
            cname = CLASSES[pcls]
            stats[cname]["pred"] += 1
            if not pr_used[pi]:
                stats[cname]["fp"] += 1

    out = Path("reports/error_analysis/stats_by_class.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "gt", "pred", "tp", "fp", "fn", "badloc"])
        for c in CLASSES:
            w.writerow([c,
                        stats[c]["gt"], stats[c]["pred"], stats[c]["tp"],
                        stats[c]["fp"], stats[c]["fn"], stats[c]["badloc"]])

    print("Saved:", out)

if __name__ == "__main__":
    main()