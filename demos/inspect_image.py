# -*- coding: utf-8 -*-
"""读取真实图片 -> 异常热力图 + 候选缺陷框 + 精密测量（演示算法）

用法：
    D:\anaconda3\python.exe inspect_image.py <图片路径>
或把图片直接拖到 "拖图片检测.bat" 上。

重要说明：
  - 读取的是你提供的真实图片，做的是真实的传统 CV 计算（背景残差/边缘能量/连通域），
    不是随机合成；
  - 但【不是】已训练的 YOLO / PatchCore 模型推理，因此不输出六类缺陷类别名，
    只标 "candidate_region（候选异常区域）"，避免冒充真实模型与真实指标（工单红线）。
"""
import sys
import os
import cv2
import numpy as np
from common import banner, step, kv, cv2_put_cn, show_window, pause_exit, imread_cn

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def anomaly_heatmap(gray):
    """用大尺度中值模糊估计背景，残差作为异常响应（真实计算，非模型）"""
    bg = cv2.medianBlur(gray, 21)
    diff = cv2.absdiff(gray, bg)
    # 平滑 + 归一化
    diff = cv2.GaussianBlur(diff, (0, 0), 3)
    norm = diff.astype(np.float32)
    norm = norm / (norm.max() + 1e-6)
    return diff, norm


def candidate_boxes(diff, min_area=40, thresh=None):
    """阈值 + 形态学 + 连通域，输出候选异常区域 bbox（自适应阈值）"""
    if thresh is None:
        # 自适应：均值 + 2 倍标准差，适配任意真实图片
        thresh = max(20, float(diff.mean() + 2 * diff.std()))
    _, bw = cv2.threshold(diff, thresh, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append({"bbox": [x, y, x + w, y + h], "area": area})
    boxes.sort(key=lambda b: b["area"], reverse=True)
    return boxes[:20]


def measure_object(gray, mm_per_px=None):
    """对图中最大连通前景做外接矩形测量；无标定时只给像素尺寸"""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    res = {"w_px": w, "h_px": h, "mm_per_px": mm_per_px}
    if mm_per_px:
        res["w_mm"] = round(w * mm_per_px, 3)
        res["h_mm"] = round(h * mm_per_px, 3)
    return res


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    banner("03-1 真实图片检测（传统 CV 演示，非训练模型）",
           "支持拖入图片：jpg/png/bmp/tif | 输出异常热力图 + 候选区域 + 尺寸测量")
    if not path or not os.path.isfile(path):
        print("  用法：把图片拖到本窗口，或运行：")
        print("      D:\\anaconda3\\python.exe inspect_image.py <图片路径>")
        pause_exit()
        return

    ext = os.path.splitext(path)[1].lower()
    if ext not in IMG_EXTS:
        print("  不支持的图片格式：%s" % ext)
        pause_exit()
        return

    img = imread_cn(path, cv2.IMREAD_COLOR)
    if img is None:
        print("  读取失败（可能是损坏文件或中文路径问题）：%s" % path)
        pause_exit()
        return

    h, w = img.shape[:2]
    kv("文件", os.path.basename(path))
    kv("尺寸 / 大小", "%d x %d px / %.1f KB" % (w, h, os.path.getsize(path) / 1024))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    diff, norm = anomaly_heatmap(gray)
    boxes = candidate_boxes(diff)

    # 1) 原图 + 候选缺陷框
    vis = img.copy()
    for i, b in enumerate(boxes, 1):
        x1, y1, x2, y2 = b["bbox"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        vis = cv2_put_cn(vis, "候选区域#%d" % i, (x1, max(y1 - 4, 2)), (0, 0, 255), 14)
    vis = cv2_put_cn(vis, "真实图片 | 候选异常区域（非 YOLO 六类分类）", (10, 8), (255, 255, 255), 16)
    show_window("读真实图片 · 候选区域", vis, 0, destroy=False) if os.environ.get("NO_GUI") != "1" else None

    # 2) 异常热力图
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.resize(heat, (min(w, 720), int(h * min(w, 720) / w)))
    heat = cv2_put_cn(heat, "异常热力图（背景残差，非 PatchCore）", (10, 8), (255, 255, 255), 15)
    show_window("读真实图片 · 异常热力图", heat, 0, destroy=False) if os.environ.get("NO_GUI") != "1" else None

    # 3) 尺寸测量（像素；无标定不换算 mm）
    m = measure_object(gray)
    kv("候选异常区域数", len(boxes))
    for b in boxes[:5]:
        kv("  bbox", "%s area=%.0f" % (b["bbox"], b["area"]))
    if m:
        kv("最大前景像素尺寸", "%d x %d px" % (m["w_px"], m["h_px"]))
        kv("物理尺寸", "未提供标定(mm/px)，不能换算 mm（工单红线：须真实标准件）")
    step("检测完成。传统 CV 演示，不代表已训练模型指标。", delay=0)
    if os.environ.get("NO_GUI") != "1":
        print("  窗口已打开，按任意键关闭...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        pause_exit("按 Enter 退出：")


if __name__ == "__main__":
    main()
