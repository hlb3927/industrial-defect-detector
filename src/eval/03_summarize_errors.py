"""
统计 FP/FN/BadLoc 文件夹里图片数量，并输出一个 summary.txt
（后续我们再扩展到按类别统计）
"""

from pathlib import Path

def main():
    root = Path(r"D:\industrial-defect-detector\reports/error_analysis")
    fp = list((root / "fp").glob("*.jpg"))
    fn = list((root / "fn").glob("*.jpg"))
    bad = list((root / "bad_loc").glob("*.jpg"))

    print("FP images :", len(fp))
    print("FN images :", len(fn))
    print("BadLoc images:", len(bad))

if __name__ == "__main__":
    main()