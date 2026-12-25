# -*- coding: utf-8 -*-
"""公共工具：黑窗口打印、合成演示数据、可视化窗口辅助。

重要声明：本目录所有 demo 使用程序合成数据（SYNTHETIC），
仅用于跑通流程与交互演示，不代表真实数据集、真实模型或真实指标。
"""
import os
import sys
import time
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None

# 中文字体候选（Windows）
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",   # 微软雅黑
    r"C:\Windows\Fonts\simhei.ttf", # 黑体
    r"C:\Windows\Fonts\simsun.ttc", # 宋体
]


def imread_cn(path, flag=1):
    """中文路径安全的 cv2 读图"""
    if cv2 is None:
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, flag)
    except Exception:
        return None


def imwrite_cn(path, img):
    """中文路径安全的 cv2 写图"""
    if cv2 is None:
        return False
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return bool(ok)


def get_font(size=20):
    if Image is None:
        return None
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def banner(title, subtitle=""):
    """黑窗口标题栏"""
    line = "=" * 64
    print("\n" + line)
    print("  [DEMO | SYNTHETIC DATA]  " + title)
    if subtitle:
        print("  " + subtitle)
    print(line)


def step(msg, delay=0.35):
    """逐步打印流程，模拟黑窗口运行感"""
    print("  >> " + msg, flush=True)
    if delay:
        time.sleep(delay)


def kv(key, value):
    print("     %-22s : %s" % (key, value), flush=True)


def cv2_put_cn(img, text, org, color=(255, 255, 255), size=20, thickness=1):
    """在 OpenCV 图像上绘制中文（借 PIL 转换）"""
    if Image is None:
        return img
    rgba = cv2.cvtColor(img, cv2.COLOR_BGR2RGBA) if cv2 is not None else img
    pil = Image.fromarray(rgba)
    d = ImageDraw.Draw(pil)
    font = get_font(size)
    # PIL 用 RGB，color 传入的是 BGR，转换一下
    rgb = (color[2], color[1], color[0]) if cv2 is not None else color
    d.text(org, text, fill=rgb + (255,), font=font)
    out = np.array(pil.convert("RGB"))
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR) if cv2 is not None else out


def show_window(title, img, wait=0, destroy=True):
    """显示一个窗口；无 GUI 环境（如自动化自检）自动跳过"""
    if cv2 is None or os.environ.get("NO_GUI") == "1":
        print("     [窗口跳过] %s（无 GUI 或 NO_GUI=1）" % title)
        return
    title = "[DEMO] " + title
    cv2.imshow(title, img)
    if wait > 0:
        cv2.waitKey(wait)
    if destroy:
        cv2.destroyAllWindows()


def make_pcb_synthetic(w=640, h=420, seed=0):
    """合成一张 PCB 板图像 + 六类缺陷中的随机若干缺陷框（SYNTHETIC）"""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (40, 110, 45), dtype=np.uint8)  # 绿板 BGR
    # 焊盘 / 走线
    for _ in range(60):
        x1, y1 = rng.integers(20, w - 60), rng.integers(20, h - 60)
        x2, y2 = x1 + rng.integers(20, 90), y1 + rng.integers(4, 12)
        cv2.rectangle(img, (x1, y1), (x2, y2), (70, 175, 70), -1)
    for _ in range(80):
        x, y = rng.integers(15, w - 15), rng.integers(15, h - 15)
        cv2.circle(img, (x, y), 4, (30, 30, 200), -1)
    # 六类缺陷（D01 DeepPCB 常见类别名仅作演示标签，需以真实标签为准）
    classes = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "copper"]
    boxes = []
    n = int(rng.integers(2, 5))
    for _ in range(n):
        cw, ch = int(rng.integers(18, 46)), int(rng.integers(18, 46))
        x, y = int(rng.integers(30, w - cw - 30)), int(rng.integers(30, h - ch - 30))
        cls = classes[int(rng.integers(0, len(classes)))]
        conf = float(round(rng.uniform(0.82, 0.99), 3))
        boxes.append({"class_name": cls, "confidence": conf, "bbox": [x, y, x + cw, y + ch]})
        cv2.rectangle(img, (x, y), (x + cw, y + ch), (0, 0, 255), 2)
        img = cv2_put_cn(img, "%s %.2f" % (cls, conf), (x, max(y - 4, 2)), (0, 0, 255), 14)
    return img, boxes


def make_heatmap(w=480, h=320, seed=0):
    """合成异常热力图（SYNTHETIC）"""
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w), dtype=np.float32)
    for _ in range(3):
        cx, cy = rng.integers(60, w - 60), rng.integers(50, h - 50)
        cv2.circle(base, (int(cx), int(cy)), int(rng.integers(30, 70)), 1.0, -1)
    base = cv2.GaussianBlur(base, (0, 0), 25)
    base = base / (base.max() + 1e-6)
    heat = cv2.applyColorMap((base * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return heat, float(round(base.max(), 3))


def make_pump_audio(seconds=3.0, sr=16000, abnormal=False, seed=0):
    """合成水泵运行声音（正弦基频 + 谐波 + 噪声；异常时叠加高频异响）"""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    f0 = 120.0
    sig = 0.5 * np.sin(2 * np.pi * f0 * t) + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)
    sig += 0.15 * np.sin(2 * np.pi * 3 * f0 * t)
    sig += 0.08 * rng.normal(0, 1, len(t))
    if abnormal:
        # 异常：周期性冲击 + 高频摩擦异响
        sig += 0.35 * np.sin(2 * np.pi * 1350 * t) * (np.sin(2 * np.pi * 4 * t) > 0.6)
        sig += 0.20 * rng.normal(0, 1, len(t))
    return sig.astype(np.float32), sr


def pause_exit(msg="按 Enter 退出，或输入 q 回车："):
    try:
        v = input("\n" + msg)
        return v.strip().lower() != "q"
    except EOFError:
        return False
