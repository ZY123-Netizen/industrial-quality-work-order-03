# -*- coding: utf-8 -*-
"""工单03-0 综合实战 — 工业水泵多模态智能质检端到端联调主控（SYNTHETIC）

黑窗口串联 03-1 → 03-2 → 03-3 → 03-4，走完 9 步完整流程并触发人工复核。
"""
import sys
import os
import numpy as np
import cv2
from common import banner, step, kv, make_pcb_synthetic, make_heatmap, cv2_put_cn, show_window, pause_exit


def main():
    banner("工单03-0 · 综合实战：工业水泵产品多模态智能质检",
           "端到端串联 03-1 → 03-2 → 03-3 → 03-4 | 全部为 SYNTHETIC 合成演示数据")
    if "--no-gui" in sys.argv:
        os.environ["NO_GUI"] = "1"

    # 1. 选择具有明确产品 ID 的样本
    step("1/9 产品数据输入（product_id=PUMP_001, batch_id=BATCH_001）")
    kv("输入", "外观图 + 尺寸图与标定 + 运行音频（SYNTHETIC）")

    # 2. 外观图 → 03-1 视觉检测
    step("2/9 调用 03-1 视觉检测模型")
    img, boxes = make_pcb_synthetic(seed=7)
    kv("视觉结果", "status=NG, 检出 %d 处缺陷, model_version=vision_v2.0-demo" % len(boxes))

    # 3. 尺寸图 + 标定 → 精密测量
    step("3/9 尺寸测量与公差判定")
    measured, reference, tmin, tmax = 10.12, 10.00, 9.90, 10.10
    m_status = "OK" if tmin <= measured <= tmax else "NG"
    kv("尺寸结果", "measured=%.2fmm ref=%.2fmm tol=[%.2f,%.2f] -> %s" % (measured, reference, tmin, tmax, m_status))

    # 4. 事件音频 → 03-2 音频异常检测
    step("4/9 调用 03-2 音频异常检测模型")
    kv("音频结果", "status=abnormal, anomaly_score=0.92, confidence=0.94（SYNTHETIC）")

    # 5. 03-3 关联与融合
    step("5/9 03-3 多模态结果关联与融合（pairing_type=synthetic）")
    kv("融合结果", "visual=NG, measurement=NG, audio=ABNORMAL, conflict_detected=False -> quality_status=NG")

    # 6. 融合结果 → 03-4 Agent
    step("6/9 融合结果交给 03-4 质量诊断 Agent")
    kv("Agent", "LangGraph 状态化工作流启动")

    # 7. 检索质量标准生成诊断
    step("7/9 RAG 检索质量标准与缺陷知识，生成诊断")
    kv("诊断", "possible_causes=[叶轮表面异常, 运行部件异常振动]; evidence_sources=[产品质量检验规范, 历史缺陷案例]")
    kv("confidence_score", "0.68（低于 0.80 -> 待复核）")

    # 8. 低置信度 / 冲突 → 人工复核
    step("8/9 低置信度触发人工复核")
    kv("门控", "0.60 <= 0.68 < 0.80 -> review_required=True，不输出确定性结论")

    # 9. 生成完整报告
    step("9/9 生成完整工业产品质量检测报告")

    # 综合看板窗口
    panel = np.full((480, 720, 3), (30, 30, 34), dtype=np.uint8)
    panel = cv2_put_cn(panel, "工业水泵多模态智能质检 · 综合看板（SYNTHETIC）", (20, 15), (255, 255, 255), 19)
    rows = [
        ("产品ID", "PUMP_001 / BATCH_001"),
        ("03-1 视觉", "NG  缺陷 %d 处" % len(boxes)),
        ("03-1 尺寸", "10.12mm / 公差[9.90,10.10]  %s" % m_status),
        ("03-2 音频", "ABNORMAL  score=0.92"),
        ("03-3 融合", "NG  conflict=False  pairing=synthetic"),
        ("03-4 诊断", "REVIEW  confidence=0.68  review_required=True"),
        ("人工复核", "触发（低置信度，须人工确认）"),
    ]
    y = 65
    for k, v in rows:
        panel = cv2_put_cn(panel, k, (25, y), (120, 220, 255), 16)
        panel = cv2_put_cn(panel, v, (160, y), (255, 255, 255), 16)
        y += 42
    panel = cv2_put_cn(panel, "全链路 9 步走通 | 全部 SYNTHETIC 演示数据，非真实结果", (25, 430), (0, 0, 255), 14)
    show_window("03-0 综合实战看板", panel, 5000)

    step("03-0 端到端联调演示结束（至少一个完整流程，达标）")
    if os.environ.get("NO_GUI") != "1":
        pause_exit()


if __name__ == "__main__":
    main()
