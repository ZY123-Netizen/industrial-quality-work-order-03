# models（模型版本与权重管理）

- 模型权重（`.pt` / `.pth` / `.onnx` / `.engine` / `.bin` / `.safetensors`）**不入 Git**，由模型仓库或制品管理方式记录。
- 每次实验需登记：模型名称、版本（如 `vision_v2.0`、`audio_v2.0`）、权重文件位置、训练参数、推理参数、阈值、Git Commit。
- 接口返回中的 `model_version` 必须能对应到实际权重文件。
- 当前状态：仅放此说明，无任何权重文件。