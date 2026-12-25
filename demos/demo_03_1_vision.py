# -*- coding: utf-8 -*-
"""工单03-1 视觉缺陷检测与精密测量 — 可运行 DEMO（SYNTHETIC）

黑窗口打印 5 项任务流程；可视化窗口展示：
  1) PCB 六类缺陷检测框  2) 未知异常热力图  3) 铸件 OK/NG + Grad-CAM 关注区
  4) 相机标定与精密尺寸测量  5) 模拟视频流逐帧检测
"""
import sys
import os
import time
import numpy as np
import cv2
from common import banner, step, kv, make_pcb_synthetic, make_heatmap, cv2_put_cn, show_window, pause_exit


def task1_pcb():
    step("任务1 · PCB 六类缺陷检测增强（YOLO + 小目标层，SYNTHETIC）")
    img, boxes = make_pcb_synthetic(seed=1)
    kv("数据集", "D01 DeepPCB（合成示例，非真实样本）")
    kv("model_version", "vision_v2.0-demo")
    kv("检出缺陷数", len(boxes))
    for b in boxes:
        kv("  defect", "%s conf=%.3f bbox=%s" % (b["class_name"], b["confidence"], b["bbox"]))
    show_window("03-1 任务1 PCB 缺陷检测（SYNTHETIC）", img, 3000)
    return boxes


def task2_anomaly():
    step("任务2 · 未知异常检测与像素级定位（PatchCore，SYNTHETIC）")
    heat, score = make_heatmap(seed=2)
    thresh = 0.60
    status = "NG" if score >= thresh else "OK"
    kv("数据集", "D02 MVTec AD（合成示例）")
    kv("anomaly_score", "%.3f" % score)
    kv("threshold", "%.2f" % thresh)
    kv("判定(status)", status)
    kv("指标口径", "Image/Pixel AUROC、AUPRO（此处不编造数值，接入真实数据后计算）")
    show_window("03-1 任务2 异常热力图（SYNTHETIC）", heat, 3000)


def task3_casting():
    step("任务3 · 水泵叶轮铸件外观 OK/NG 分类（ResNet18，SYNTHETIC）")
    img = np.full((360, 480, 3), (200, 200, 200), dtype=np.uint8)
    cv2.circle(img, (240, 180), 110, (130, 130, 130), -1)
    for i in range(8):
        a = i * np.pi / 4
        cv2.line(img, (240, 180), (240 + int(100 * np.cos(a)), 180 + int(100 * np.sin(a))), (90, 90, 90), 18)
    # 合成一个疑似缺陷关注区（Grad-CAM 仅解释性辅助，不是真实分割）
    cam = np.zeros((360, 480), dtype=np.uint8)
    cv2.circle(cam, (300, 140), 42, 220, -1)
    cam = cv2.GaussianBlur(cam, (0, 0), 18)
    cam_color = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
    blend = cv2.addWeighted(img, 0.6, cam_color, 0.4, 0)
    blend = cv2_put_cn(blend, "Grad-CAM 关注区（仅解释性，非缺陷分割）", (10, 10), (0, 0, 255), 16)
    blend = cv2_put_cn(blend, "铸件 OK/NG：NG(DEMO)", (10, 340), (0, 0, 255), 18)
    kv("数据集", "D03 Casting（合成示例，仅图像级标签）")
    kv("分类结果", "NG  conf=0.91（DEMO）")
    kv("注意", "无像素级标注时，Grad-CAM 不得当作真实缺陷分割")
    show_window("03-1 任务3 铸件分类 + Grad-CAM（SYNTHETIC）", blend, 3000)


def task4_measurement():
    step("任务4 · 相机标定与精密尺寸测量（OpenCV，SYNTHETIC）")
    # 模拟标定板 + 标准件（真值 10.00 mm，公差 9.90~10.10）
    img = np.full((360, 520, 3), (245, 245, 245), dtype=np.uint8)
    # 棋盘格标定板
    sq = 30
    for r in range(4):
        for c in range(6):
            if (r + c) % 2 == 0:
                cv2.rectangle(img, (20 + c * sq, 20 + r * sq), (20 + (c + 1) * sq, 20 + (r + 1) * sq), (30, 30, 30), -1)
    # 标准件（矩形，像素宽度 -> 用标定系数 0.08 mm/px 换算）
    x1, x2, y1, y2 = 260, 385, 150, 250
    cv2.rectangle(img, (x1, y1), (x2, y2), (200, 120, 40), -1)
    cv2.line(img, (x1, y2 + 20), (x2, y2 + 20), (0, 0, 255), 2)
    cv2.line(img, (x1, y2 + 14), (x1, y2 + 26), (0, 0, 255), 2)
    cv2.line(img, (x2, y2 + 14), (x2, y2 + 26), (0, 0, 255), 2)
    mm_per_px = 0.08
    measured = (x2 - x1) * mm_per_px  # 10.00 mm
    reference = 10.00
    tmin, tmax = 9.90, 10.10
    status = "OK" if tmin <= measured <= tmax else "NG"
    img = cv2_put_cn(img, "标定板 8x6 | 像素->mm: 0.08 mm/px", (20, 165), (0, 0, 180), 15)
    img = cv2_put_cn(img, "测量值 %.2f mm  标准值 %.2f mm  公差[%.2f,%.2f]  %s" % (measured, reference, tmin, tmax, status),
                     (20, 320), (0, 0, 0), 16)
    kv("数据集", "datasets/calibration（需标定板+标准件真值）")
    kv("measured_mm / reference_mm", "%.2f / %.2f" % (measured, reference))
    kv("tolerance", "[%.2f, %.2f] mm" % (tmin, tmax))
    kv("判定(status)", status)
    kv("红线", "必须有真实尺寸 Ground Truth；仅公开图不能证明精度")
    show_window("03-1 任务4 相机标定与精密测量（SYNTHETIC）", img, 3500)


def task5_video():
    step("任务5 · 统一视觉结果封装 + 模拟视频流检测（按 q 关闭窗口）")
    kv("输出契约", "schemas/visual_result.schema.json")
    if os.environ.get("NO_GUI") == "1":
        print("     [窗口跳过] 模拟视频流（NO_GUI=1）")
        return
    for i in range(60):
        img, boxes = make_pcb_synthetic(seed=100 + i // 6)
        img = cv2_put_cn(img, "模拟视频流 · 第 %d 帧 · 缺陷 %d 处 · SYNTHETIC" % (i + 1, len(boxes)), (10, 8), (255, 255, 255), 16)
        show_window("03-1 任务5 模拟视频流（按 q 退出）", img, wait=1, destroy=False)
        if cv2.waitKey(60) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


def main():
    banner("工单03-1 · 视觉缺陷检测与精密测量算法增强",
           "数据集 D01/D02/D03 + 标定标准件 | 全部为 SYNTHETIC 合成演示数据")
    if "--no-gui" in sys.argv:
        os.environ["NO_GUI"] = "1"
    task1_pcb()
    task2_anomaly()
    task3_casting()
    task4_measurement()
    task5_video()
    step("03-1 五项任务演示结束")
    if os.environ.get("NO_GUI") != "1":
        pause_exit()


if __name__ == "__main__":
    main()
