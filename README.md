# Matte-GG

证件照人像抠图模型，基于官方 [MODNet](https://github.com/ZHKKKe/MODNet) 微调。输入输出与 MODNet 官方 ONNX 保持一致：输入为 `1×3×H×W`（像素归一化到 `[-1, 1]`），输出为 `1×1×H×W` alpha matte，可在小程序中直接替换原有 MODNet 模型。

## 目录结构

```text
matte-gg/
├── train/                   # 训练脚本（有监督微调、SOC 适配、难例挖掘）
├── eval/                    # 评测脚本与指标计算（PPM-100、ID-Test）
├── export/                  # 模型导出与量化脚本（ONNX fp32 / fp16）
├── tools/                   # 数据处理、色键提取、清单校验等辅助工具
├── weights/                 # 仅存放本项目自训练权重（见 .gitignore 说明）
│   └── LICENSE-WEIGHTS.md   # 模型权重单独许可条款（非商用免费、商用须付费授权）
├── LICENSE                  # Apache License 2.0 全文（仅适用于代码）
├── LICENSING.md             # 双许可总说明（代码与模型权重许可分离）
├── NOTICE                   # MODNet 版权声明与本项目修改记录
├── LICENSES_THIRD_PARTY.md  # 第三方模型与组件许可证登记表
├── MODEL_CARD.md            # 模型卡（用途、数据、测试集、局限性）
├── data_manifest.csv        # 数据集素材来源与许可证登记清单
└── experiments.md           # 实验日志（超参数、数据版本与评测记录）
```

## 指标对比

评测口径：模型 A、B 各自使用官方预处理，统一短边 512、尺寸取 32 的倍数，统一后处理。

| 模型 | PPM-100 MSE | PPM-100 SAD | ID-Test MSE | ID-Test SAD | ID-Test 边缘带 MSE | ID-Test 换底合成误差 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| A（MODNet）fp32 | TBD | TBD | TBD | TBD | TBD | TBD |
| A fp16 | TBD | TBD | TBD | TBD | TBD | TBD |
| B fp32 | TBD | TBD | TBD | TBD | TBD | TBD |
| B fp16 | TBD | TBD | TBD | TBD | TBD | TBD |
| Matte-GG fp32 | TBD | TBD | TBD | TBD | TBD | TBD |
| Matte-GG fp16 | TBD | TBD | TBD | TBD | TBD | TBD |

- 真机推理速度：**未实测**。
- 数据与测试集说明详见 [MODEL_CARD.md](MODEL_CARD.md)、[eval/README.md](eval/README.md) 与 [experiments.md](experiments.md)：**PPM-100**（真实照片测试集）为对外主指标；**ID-Test** 为 Gemini Flash 单套生成的 AI 合成人物测试集（约 400 张，60+ 位人物 × 5–7 张，单套计分）；有监督训练集前景 **D1** 为 GPT 生成合成人物（与 ID-Test 生成器不同、互不同源）；D1 与 ID-Test 均为合成数据，特此如实标注；无标签适配集 **U1** 维持真实照片（禁 GPT / Gemini Flash 生成图）。

## 复现评测

> 待阶段 0 基线评测脚本完成后补充完整命令与参数说明。

```bash
# 占位：PPM-100 评测命令
# python eval/eval_ppm100.py --model <path_to_onnx> --data-dir <path_to_ppm100>

# 占位：ID-Test 评测命令
# python eval/eval_idtest.py --model <path_to_onnx> --data-dir <path_to_idtest>
```

## 许可证

本项目采用**双许可模式**（代码与模型权重许可分离，总说明见 [LICENSING.md](LICENSING.md)）：

- **代码**：采用 [Apache License 2.0](LICENSE) 许可发布（衍生说明与原项目版权声明见 [NOTICE](NOTICE)）。**Apache-2.0 仅适用于代码，不适用于模型权重。**
- **模型权重**：本项目训练产出的模型权重为单独的社区/商用双许可——**非商用免费，任何商业用途须事先取得付费商用授权**（商用授权请联系 `gavingu@muse.ai`，详见 [weights/LICENSE-WEIGHTS.md](weights/LICENSE-WEIGHTS.md)）。
- **第三方内容**：第三方模型与组件许可证及使用边界见 [LICENSES_THIRD_PARTY.md](LICENSES_THIRD_PARTY.md)。

## 致谢

- [MODNet](https://github.com/ZHKKKe/MODNet)：本项目基于官方 MODNet 架构与官方 Apache-2.0 预训练权重进行微调，感谢原作者及贡献者。
- [HivisionIDPhotos](https://github.com/Zeyi-Lin/HivisionIDPhotos)：感谢该开源项目在证件照开源生态中的参考与启发（注：其 `hivision_modnet.onnx` 仅用于本地基线推理对比，不包含在本仓库或任何交付物中，详见 [LICENSES_THIRD_PARTY.md](LICENSES_THIRD_PARTY.md)）。
