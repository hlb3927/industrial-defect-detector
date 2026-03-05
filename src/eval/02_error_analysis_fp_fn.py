"""
误检漏检分析脚本（FP/FN/Bad Localization）
- FP: 预测框没有匹配到任何 GT（IoU < thresh）
- FN: GT 没有匹配到任何预测框
- BadLoc: 匹配到了但 IoU 低（定位偏差）

输入：
- GT: data/yolo/NEU-DET/labels/val/*.txt
- Pred: reports/preds_val/conf0252/labels/*.txt
- Images: data/yolo/NEU-DET/images/val/*.jpg

输出：
- reports/error_analysis/{fp,fn,bad_loc}/
- reports/error_analysis/summary.csv
"""

from pathlib import Path
import csv
import cv2

def load_yolo_labels(path: Path, has_conf: bool):
    """
    读取 YOLO txt
    GT 格式：cls x y w h
    Pred 格式：cls x y w h conf
    返回：list of dict
    """
    items = []
    if not path.exists():
        return items

    for line in path.read_text(encoding="utf-8").strip().splitlines():
        if not line.strip():
            continue
        parts = line.strip().split()
        if has_conf:
            cls, x, y, w, h, conf = parts
            items.append({"cls": int(cls), "x": float(x), "y": float(y),
                          "w": float(w), "h": float(h), "conf": float(conf)})
        else:
            cls, x, y, w, h = parts
            items.append({"cls": int(cls), "x": float(x), "y": float(y),
                          "w": float(w), "h": float(h)})
    return items

def xywhn_to_xyxy(item, W, H):
    """
    YOLO 归一化 xywh -> 像素 xyxy
    """
    xc, yc, bw, bh = item["x"], item["y"], item["w"], item["h"]
    x1 = (xc - bw / 2) * W
    y1 = (yc - bh / 2) * H
    x2 = (xc + bw / 2) * W
    y2 = (yc + bh / 2) * H
    return x1, y1, x2, y2

def iou_xyxy(a, b):
    """
    计算两个 bbox 的 IoU，bbox 格式为 (x1,y1,x2,y2)
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return inter / union

def draw_boxes(img, boxes, color, label_prefix):
    """
    在图片上画框
    """
    for i, (x1,y1,x2,y2,txt) in enumerate(boxes):
        cv2.rectangle(img, (int(x1),int(y1)), (int(x2),int(y2)), color, 2)
        cv2.putText(img, f"{label_prefix}{txt}", (int(x1), max(0,int(y1)-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def main():
    # 路径配置
    img_dir = Path("data/yolo/NEU-DET/images/val")
    gt_dir  = Path("data/yolo/NEU-DET/labels/val")

    # 你在 Step5.1 输出的预测目录（注意：Ultralytics 保存 labels 在 .../labels）
    pred_dir = Path(r"runs/detect/reports/preds_val/conf0252/labels")
    out_root = Path("reports/error_analysis")
    fp_dir = out_root / "fp"
    fn_dir = out_root / "fn"
    bad_dir = out_root / "bad_loc"
    for d in [fp_dir, fn_dir, bad_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # IoU 阈值：低于这个就认为没匹配上
    iou_match = 0.5
    # IoU 低定位阈值：匹配上但 IoU 小于这个，认为定位差
    iou_bad = 0.75

    summary_csv = out_root / "summary.csv"
    rows = []

    img_paths = sorted(list(img_dir.glob("*.*")))
    for img_path in img_paths:
        stem = img_path.stem
        gt_path = gt_dir / f"{stem}.txt"
        pred_path = pred_dir / f"{stem}.txt"

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]

        gts = load_yolo_labels(gt_path, has_conf=False)
        preds = load_yolo_labels(pred_path, has_conf=True)

        gt_boxes = [xywhn_to_xyxy(g, W, H) for g in gts]
        pred_boxes = [xywhn_to_xyxy(p, W, H) for p in preds]

        # 匹配：每个 GT 找一个最高 IoU 的 pred（同类才匹配）
        gt_matched = [False] * len(gts)
        pred_matched = [False] * len(preds)

        bad_loc_pairs = []  # (gt_idx, pred_idx, iou)

        for gi, g in enumerate(gts):
            best_iou = 0.0
            best_pi = -1
            for pi, p in enumerate(preds):
                if p["cls"] != g["cls"]:
                    continue
                iou = iou_xyxy(gt_boxes[gi], pred_boxes[pi])
                if iou > best_iou:
                    best_iou = iou
                    best_pi = pi
            if best_pi >= 0 and best_iou >= iou_match:
                gt_matched[gi] = True
                pred_matched[best_pi] = True
                if best_iou < iou_bad:
                    bad_loc_pairs.append((gi, best_pi, best_iou))

        # FP：预测没被匹配
        fp_idx = [i for i, m in enumerate(pred_matched) if not m]
        # FN：GT 没被匹配
        fn_idx = [i for i, m in enumerate(gt_matched) if not m]

        # 输出可视化：如果存在 FP/FN/BadLoc 就保存图
        if fp_idx or fn_idx or bad_loc_pairs:
            vis = img.copy()

            # 画 GT（绿色）
            gt_draw = []
            for i, g in enumerate(gts):
                x1,y1,x2,y2 = gt_boxes[i]
                gt_draw.append((x1,y1,x2,y2,f"{g['cls']}"))
            draw_boxes(vis, gt_draw, (0,255,0), "GT:")

            # 画 FP（红色）
            fp_draw = []
            for i in fp_idx:
                x1,y1,x2,y2 = pred_boxes[i]
                fp_draw.append((x1,y1,x2,y2,f"{preds[i]['cls']} {preds[i]['conf']:.2f}"))
            if fp_draw:
                draw_boxes(vis, fp_draw, (0,0,255), "FP:")

            # 画 FN（黄色框标 GT）
            fn_draw = []
            for i in fn_idx:
                x1,y1,x2,y2 = gt_boxes[i]
                fn_draw.append((x1,y1,x2,y2,f"{gts[i]['cls']}"))
            if fn_draw:
                draw_boxes(vis, fn_draw, (0,255,255), "FN:")

            # 画 BadLoc（蓝色框标 pred）
            bad_draw = []
            for gi, pi, iou in bad_loc_pairs:
                x1,y1,x2,y2 = pred_boxes[pi]
                bad_draw.append((x1,y1,x2,y2,f"{preds[pi]['cls']} iou={iou:.2f}"))
            if bad_draw:
                draw_boxes(vis, bad_draw, (255,0,0), "Bad:")

            # 分类保存：按优先级分别存一份（你后面看图更快）
            if fp_idx:
                cv2.imwrite(str(fp_dir / f"{stem}.jpg"), vis)
            if fn_idx:
                cv2.imwrite(str(fn_dir / f"{stem}.jpg"), vis)
            if bad_loc_pairs:
                cv2.imwrite(str(bad_dir / f"{stem}.jpg"), vis)

        rows.append([stem, len(gts), len(preds), len(fp_idx), len(fn_idx), len(bad_loc_pairs)])

    # 写汇总表
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "gt_cnt", "pred_cnt", "fp_cnt", "fn_cnt", "bad_loc_cnt"])
        w.writerows(rows)

    print("Saved error analysis to:", out_root)
    print("Summary:", summary_csv)

if __name__ == "__main__":
    main()