# -*- coding: utf-8 -*-
"""工单03-3 视觉与音频多模态融合质量判定 — 可运行 DEMO（SYNTHETIC）

黑窗口打印 5 项任务流程；可视化窗口展示多模态决策融合面板与模态冲突案例。
"""
import sys
import os
import numpy as np
import cv2
from common import banner, step, kv, cv2_put_cn, show_window, pause_exit


def fusion_panel(visual, measure, audio, pairing="synthetic"):
    """画一个融合决策面板（SYNTHETIC）"""
    img = np.full((420, 640, 3), (28, 28, 32), dtype=np.uint8)
    # 三个模态卡片
    cards = [
        ("视觉 03-1", visual, (60, 60, 190)),
        ("尺寸 03-1", measure, (60, 190, 60)),
        ("音频 03-2", audio, (190, 60, 60)),
    ]
    for i, (name, status, color) in enumerate(cards):
        x = 20 + i * 205
        cv2.rectangle(img, (x, 40), (x + 190, 170), color, 2)
        img = cv2_put_cn(img, name, (x + 15, 55), (255, 255, 255), 18)
        img = cv2_put_cn(img, status, (x + 15, 100), color, 26)
    # 规则融合
    statuses = [visual, measure, audio]
    conflict = len(set(statuses)) > 1
    if "NG" in statuses:
        quality = "NG"
    elif conflict:
        quality = "REVIEW"
    else:
        quality = "OK"
    reason = "视觉与音频结果冲突，触发人工复核" if conflict else "各模态一致"
    cv2.rectangle(img, (20, 200), (620, 320), (200, 200, 60), 2)
    img = cv2_put_cn(img, "融合决策（规则引擎 · Late Fusion）", (35, 215), (255, 255, 255), 18)
    img = cv2_put_cn(img, "综合判定: %s   conflict_detected=%s" % (quality, conflict), (35, 255), (0, 255, 255), 22)
    img = cv2_put_cn(img, reason, (35, 290), (200, 200, 200), 15)
    img = cv2_put_cn(img, "pairing_type=%s  |  SYNTHETIC 演示数据，非真实配对" % pairing, (20, 350), (150, 150, 150), 14)
    return img, quality, conflict


def task1_association():
    step("任务1 · 多模态数据关联与统一 Schema（SYNTHETIC）")
    kv("关联字段", "inspection_id / product_id / batch_id / timestamp / pairing_type")
    kv("pairing_type", "synthetic（D03 铸件图片与 D04 水泵音频非天然配对）")
    kv("红线", "随机拼接不同产品图片与音频不得宣称真实多模态融合")
    print("     " + '{ "inspection_id": "INSPECT_001", "product_id": "PUMP_001",')
    print("     " + '  "batch_id": "BATCH_001", "pairing_type": "synthetic", ... }  (格式示例)')


def task2_rule_fusion():
    step("任务2 · 基于规则的多模态决策融合")
    # 制造一个模态冲突案例：视觉 OK，音频 ABNORMAL
    img, quality, conflict = fusion_panel("OK", "OK", "ABNORMAL")
    kv("visual_status", "OK")
    kv("measurement_status", "OK")
    kv("audio_status", "ABNORMAL")
    kv("conflict_detected", conflict)
    kv("quality_status", quality)
    show_window("03-3 任务2 规则融合与模态冲突（SYNTHETIC）", img, 4000)
    return img, quality, conflict


def task3_feature_fusion():
    step("任务3 · 多模态特征融合模型（拼接 / 加权 / Cross-Attention）")
    kv("方案A", "特征拼接 Feature Concatenation（演示）")
    kv("方案B", "置信度加权 Late Fusion（演示）")
    kv("方案C", "Cross-Attention 特征交互（结构示意，未训练）")
    kv("对比口径", "需在真实配对测试集上分别评估单模态与多模态，建议提升 ≥ 3 个百分点")


def task4_conflict():
    step("任务4 · 模态冲突识别与质量决策")
    img, quality, conflict = fusion_panel("NG", "NG", "OK")
    kv("案例", "视觉 NG + 尺寸 NG + 音频 OK")
    kv("决策", "关键尺寸超差按确定性质量规则 -> NG；冲突样本留痕")
    show_window("03-3 任务4 冲突决策案例（SYNTHETIC）", img, 3000)


def task5_service():
    step("任务5 · 多模态融合服务化与可视化")
    kv("输出契约", "schemas/fusion_result.schema.json")
    kv("平台", "接入工单02 MVP，展示各模态结果、冲突筛选、人工复核回填")


def main():
    banner("工单03-3 · 视觉与音频多模态融合质量判定",
           "承接 03-1 / 03-2 | 全部为 SYNTHETIC 合成演示数据")
    if "--no-gui" in sys.argv:
        os.environ["NO_GUI"] = "1"
    task1_association()
    task2_rule_fusion()
    task3_feature_fusion()
    task4_conflict()
    task5_service()
    step("03-3 五项任务演示结束")
    if os.environ.get("NO_GUI") != "1":
        pause_exit()


if __name__ == "__main__":
    main()
