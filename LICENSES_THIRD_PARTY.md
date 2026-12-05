# 第三方组件与模型许可证登记表

本文件记录 Matte-GG 项目在开发、基线评测与数据准备过程中涉及的所有第三方模型、权重与代码组件及其许可证状态与使用边界。

| 组件 / 模型 | 来源 URL | 涉及权重 / 文件 | 许可证 | 状态 | 用途与使用限制 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| MODNet（模型 A） | https://github.com/ZHKKKe/MODNet | `modnet_photographic_portrait_matting.ckpt` | Apache-2.0 | 已确认 | 用途：权重初始化与基线评测。遵循 Apache-2.0 许可证及 `NOTICE` 保留原版权声明与修改记录要求。 |
| HivisionIDPhotos 的 `hivision_modnet.onnx`（模型 B） | https://github.com/Zeyi-Lin/HivisionIDPhotos | `hivision_modnet.onnx` | 无许可证 | 严格受限 | 无许可证，仅限本地推理评测；禁止初始化、蒸馏、生成伪标签；禁止进入本仓库或任何交付物。 |
| BiRefNet（老师模型） | https://github.com/ZhengPeng7/BiRefNet / https://huggingface.co/ZhengPeng7/BiRefNet-portrait | `ZhengPeng7/BiRefNet-portrait`（HF） | MIT | 已核实（2026-11-20 核查，见核查记录） | 仅用于为 D1 训练前景生成 alpha 伪标签；禁止用于生成任何测试集真值；未核实的变体（如 DIS5K-TR_TEs）不得使用。 |

## 合规红线说明

1. 任何无明确开源许可证或限制商用/修改的第三方权重，均不得用于模型初始化、蒸馏、伪标签生成，也不得进入本仓库或任何发布交付物。
2. 所有新引入的第三方依赖、预训练权重或外部工具，必须在使用前补充登记到本表并确认许可证条款。
