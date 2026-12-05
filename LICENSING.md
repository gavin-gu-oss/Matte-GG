# Matte-GG 许可总说明（双许可结构）

Matte-GG 采用**代码与模型权重分离的双许可结构**。在使用、分发或部署本仓库中的任何文件前，请务必区分对应内容的适用许可证。

> **重要提示**：根目录的 [`LICENSE`](LICENSE)（Apache License 2.0）**仅适用于代码，不适用于模型权重**。请勿将本项目的模型权重误认为 Apache-2.0 开源许可。

## 许可划分一览

| 资产类别 | 涵盖范围 | 适用许可证 | 商用规则 | 说明文件 |
| :--- | :--- | :--- | :--- | :--- |
| **项目代码** | 训练、评测、导出、工具脚本及仓库内自有源码（`train/`、`eval/`、`export/`、`tools/` 等） | **Apache License 2.0** | 按 Apache-2.0 条款允许商用，须遵守署名与 `NOTICE` 保留义务 | [`LICENSE`](LICENSE)、[`NOTICE`](NOTICE) |
| **模型权重** | `weights/` 目录下由本项目训练产出的全部模型权重（含 `fp32` / `fp16` ONNX 等格式） | **Matte-GG 模型权重单独许可**（社区/商用双许可） | **非商用免费；任何商业用途必须事先取得付费商用授权** | [`weights/LICENSE-WEIGHTS.md`](weights/LICENSE-WEIGHTS.md) |
| **第三方内容** | 上游依赖、预训练参考模型及外部组件（如 MODNet、仅本地评测用的基线模型等） | 各自原许可证 | 遵循各第三方原许可证及合规边界登记，不受本变更影响 | [`LICENSES_THIRD_PARTY.md`](LICENSES_THIRD_PARTY.md) |

## 分项说明

### 1. 代码（Apache License 2.0）

- 本仓库中的源代码按照根目录 [`LICENSE`](LICENSE) 中的 **Apache License 2.0** 发布。
- 衍生自 [MODNet](https://github.com/ZHKKKe/MODNet) 的版权声明与修改记录保留在 [`NOTICE`](NOTICE) 中，再分发时须一并保留。

### 2. 模型权重（单独许可，非 Apache-2.0）

- `weights/` 目录下由本项目训练产出的全部模型权重适用 [`weights/LICENSE-WEIGHTS.md`](weights/LICENSE-WEIGHTS.md)，**不适用 Apache-2.0**。
- **免费用途**：个人、学习、研究及其他非商用用途可免费使用。
- **商用用途**：任何商业用途（包括但不限于将权重用于产品或服务并产生商业利益）**必须事先取得付费商用授权**，未经授权不得商用。
- **商用授权联系**：`gavingu@muse.ai`

### 3. 第三方内容

- 第三方模型、预训练权重及外部组件的许可证状态与使用限制均登记于 [`LICENSES_THIRD_PARTY.md`](LICENSES_THIRD_PARTY.md)，保持原有条款与合规红线不变。
