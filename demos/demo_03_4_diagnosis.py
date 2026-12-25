# -*- coding: utf-8 -*-
"""工单03-4 VLM + RAG + Agent 智能质量诊断与报告生成 — 可运行 DEMO（SYNTHETIC）

黑窗口打印 6 项任务流程；可视化窗口展示 Agent 工作流与结构化诊断报告面板。
"""
import sys
import os
import json
import numpy as np
import cv2
from common import banner, step, kv, cv2_put_cn, show_window, pause_exit


def agent_flow_window():
    """画 LangGraph 状态化工作流（SYNTHETIC）"""
    img = np.full((300, 900, 3), (28, 28, 32), dtype=np.uint8)
    nodes = ["接收检测任务", "RAG检索", "VLM理解", "Agent分析", "证据校验", "低置信拦截", "报告生成"]
    x0, y, w, h, gap = 20, 90, 112, 70, 12
    for i, name in enumerate(nodes):
        x = x0 + i * (w + gap)
        color = (60, 140, 220) if i % 2 == 0 else (60, 180, 120)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        img = cv2_put_cn(img, name, (x + 8, y + 25), (255, 255, 255), 15)
        if i > 0:
            cv2.arrowedLine(img, (x - gap, y + h // 2), (x - 2, y + h // 2), (255, 255, 255), 2)
    img = cv2_put_cn(img, "LangGraph 质量诊断 Agent 工作流（SYNTHETIC 演示）", (20, 30), (255, 255, 255), 20)
    img = cv2_put_cn(img, "证据不足 / 模态冲突 / 低置信度 -> 强制人工复核，不输出确定性结论", (20, 220), (0, 0, 255), 16)
    show_window("03-4 Agent 工作流", img, 3800)


def report_window(report, confidence=0.68):
    """画结构化诊断报告面板（SYNTHETIC）"""
    img = np.full((520, 720, 3), (245, 245, 245), dtype=np.uint8)
    black = (0, 0, 0)
    img = cv2_put_cn(img, "工业产品质量诊断报告（SYNTHETIC 演示）", (20, 15), (0, 0, 180), 20)
    lines = [
        "product_id: %s" % report["product_info"]["product_id"],
        "inspection_id: %s" % report["inspection_id"],
        "quality_level: %s" % report["quality_level"],
        "confidence_score: %.2f" % confidence,
        "review_required: %s" % report["review_required"],
        "inspection_summary: %s" % report["inspection_summary"],
        "",
        "possible_causes:",
    ] + ["  - " + c for c in report["possible_causes"]] + [
        "",
        "evidence_sources:",
    ] + ["  - " + e for e in report["evidence_sources"]] + [
        "",
        "handling_suggestion: " + report["handling_suggestion"],
    ]
    y = 55
    for ln in lines:
        img = cv2_put_cn(img, ln, (20, y), black, 15)
        y += 25
    img = cv2_put_cn(img, "注：以上为格式示例，原因与建议须由真实证据与知识库检索支持", (20, 495), (0, 0, 200), 13)
    show_window("03-4 结构化诊断报告（SYNTHETIC）", img, 4500)


def task1_rag():
    step("任务1 · 工业质量知识库建设与 RAG 检索（SYNTHETIC）")
    kv("技术栈", "MinerU/OCR · BGE Embedding · Milvus/Qdrant · BM25+Dense+RRF+Reranker")
    kv("证据返回", "文档名称 / 章节 / 页码 / 段落位置")
    kv("命中示例", "《产品质量检验规范》第3章 · 叶轮外观标准（SYNTHETIC 占位）")
    kv("红线", "不得将无真实来源的质量标准写入知识库")


def task2_vlm():
    step("任务2 · VLM 视觉质量理解（Qwen3-VL，SYNTHETIC）")
    kv("输入", "03-1 原始图像 + 检测框 + 异常热力图")
    kv("VLM 描述", "图像中可见疑似表面异常区域（SYNTHETIC 演示）")
    kv("一致性校验", "与 CV 检测结果比对")
    kv("红线", "VLM 辅助解释，不得取代已验证的视觉检测与精密测量；证据不足须输出无法确认")


def task3_agent():
    step("任务3 · 多模态质量诊断 Agent（LangGraph，SYNTHETIC）")
    agent_flow_window()
    kv("工作流", "接收 -> RAG -> VLM -> 分析 -> 证据校验 -> 低置信拦截 -> 报告")


def task4_schema():
    step("任务4 · 结构化质量诊断结果生成（JSON Schema）")
    report = {
        "inspection_id": "INSPECT_001",
        "product_info": {"product_id": "PUMP_001", "product_type": "industrial_pump"},
        "inspection_summary": "检测结果异常，建议人工复核",
        "quality_level": "REVIEW",
        "visual_findings": [],
        "measurement_findings": [],
        "audio_findings": [],
        "fusion_result": {},
        "possible_causes": ["叶轮表面异常", "运行部件存在异常振动"],
        "evidence_sources": ["产品质量检验规范", "历史缺陷案例"],
        "confidence_score": 0.68,
        "handling_suggestion": "复核检测结果及对应质量标准",
        "review_required": True,
    }
    kv("输出契约", "schemas/diagnosis_result.schema.json")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def task5_report(report):
    step("任务5 · 质量报告自动生成（PDF/HTML）")
    kv("必备内容", "产品信息 / 时间编号 / 外观 / 尺寸 / 音频 / 融合 / 质量等级 / 证据来源 / 复核意见 / 版本")
    report_window(report, confidence=report["confidence_score"])


def task6_gate():
    step("任务6 · 低置信度拦截和人工复核")
    for score, desc in [(0.88, ">=0.80 允许输出自动建议并保留证据引用"),
                        (0.70, "0.60~0.80 标记待复核"),
                        (0.45, "<0.60 强制人工复核，不输出确定性结论")]:
        kv("confidence=%.2f" % score, desc)
    kv("红线", "阈值须用验证集校准，不得把 LLM 自报置信度当统计概率")


def main():
    banner("工单03-4 · VLM + RAG + Agent 智能质量诊断与报告生成",
           "承接 03-1/03-2/03-3 | 全部为 SYNTHETIC 合成演示数据")
    if "--no-gui" in sys.argv:
        os.environ["NO_GUI"] = "1"
    task1_rag()
    task2_vlm()
    task3_agent()
    report = task4_schema()
    task5_report(report)
    task6_gate()
    step("03-4 六项任务演示结束")
    if os.environ.get("NO_GUI") != "1":
        pause_exit()


if __name__ == "__main__":
    main()
