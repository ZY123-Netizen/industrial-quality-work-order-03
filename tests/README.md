# tests（根级测试分层）

| 目录 | 用途 |
| --- | --- |
| `unit/` | 单元测试 |
| `integration/` | 集成测试（API、模块串联） |
| `golden/` | Golden Test 回归（视觉 V01—V12、音频 A01—A10、融合 M01—M10、诊断 G01—G12） |
| `security/` | Agent 安全测试（提示注入 G11 等） |

各子工单自己的测试契约与用例清单见：

- `algorithms/vision/docs/test_cases.md`
- `algorithms/audio/docs/test_cases.md`
- `algorithms/fusion/docs/test_cases.md`
- `algorithms/diagnosis/docs/test_cases.md`

当前状态：空目录占位，测试脚本待实现；指标必须由测试实测得出。