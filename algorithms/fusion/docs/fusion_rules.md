# 03-3 多模态决策融合规则（初始规则草案）

> 来自工单03-3 任务2「建议规则示例」。**上述为初始规则设计，最终判定应根据具体产品质量规范、质量风险等级和人工复核机制确认。**
> 规则应配置化、带版本号（`rule_version`）；输出的综合判定分 OK / NG / 待复核（REVIEW）三类，并保留每个模态的原始结果和融合依据。

## 规则表（建议初始版本 v0.1）

| 视觉结果 | 尺寸结果 | 音频结果 | 综合判定 |
| --- | --- | --- | --- |
| OK | 合格 | 正常 | OK |
| NG | 合格 | 正常 | NG |
| OK | 超差 | 正常 | NG |
| OK | 合格 | 异常 | NG 或待复核 |
| NG | 合格 | 异常 | NG |
| 低置信度 | 未知 | 正常 | 待复核 |
| OK | 合格 | 低置信度 | 待复核 |

## 补充约束

1. 接收视觉检测结果、尺寸测量结果和音频异常结果三类输入。
2. 对不同模态的置信度进行统一管理（不能直接平均，需归一化/校准）。
3. 视觉与音频结果冲突时 → 标记 `conflict_detected=true`，给出 `review_reason`，转待复核。
4. 关键尺寸超差 → 按确定性质量规则约束，不因其他模态正常而判 OK。
5. 某模态缺失 → 不允许静默忽略，输出单模态或待复核状态。
6. `product_id` 不一致 → 拒绝融合或进入异常队列，不允许跨产品融合。
7. 输出必须保留来源ID（`visual_result_id`、`audio_result_id`、`model_version`、`rule_version`），不能只保存最终 OK/NG。

## 实现位置

- 规则配置：`algorithms/fusion/configs/`（后续放置 `fusion_rules.yaml` 并带版本号）
- 决策逻辑：`algorithms/fusion/src/decision/`
- 冲突识别与人工复核：`algorithms/fusion/src/decision/`、`algorithms/fusion/src/inference/`