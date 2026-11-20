# GGMatte 实验日志

本文件用于集中记录 GGMatte 项目的全部超参数、数据版本、评测结果与训练迭代过程。
全项目统一固定随机种子：`seed=42`。

---

## 环境

- Python: `3.12.3`
- numpy: `2.5.4`
- Pillow: `10.2.0`
- onnxruntime: `1.32.0`（CPUExecutionProvider）
- onnx: `1.23.2`（用于冒烟测试构造最小 ONNX 模型）
- PyTorch: 待训练阶段补充。

---

## 测试集说明（按任务书变更 01–03）

- **ID-Test（AI 合成人物测试集）**：
  - 由 GPT 与 Gemini Flash 各生成一套（每套 30+ 位不同人物、每位 5–7 张、两套人物不重合）。
  - 人物在纯绿底 `#00B140` 上生成，真值 alpha 由色键提取并人工复核发丝。
  - **禁止**使用任何老师模型生成测试真值；色键无法干净提取的样本直接剔除。
- **达标判定两道门**：
  - **门 1（PPM-100）**：真实照片测试集、独立真值；要求 MSE 与 SAD 均低于模型 A 与模型 B。
  - **门 2（ID-Test 合成集）**：核心指标为换底合成误差（同时记录 MSE / SAD / 边缘带 MSE）。
- **防泄漏红线**：
  - 训练集 D1 / U1 **禁止**使用 GPT / Gemini Flash 生成图，防止与 ID-Test 发生分布或人物泄漏。

---

## 计划

交付目标：**2026-11-30**。

1. **阶段 0：基线复现**
   - 搭建评测脚本与统一后处理流水线，完成模型 A（MODNet）与模型 B（`hivision_modnet.onnx`，仅本地评测）在 PPM-100 与 ID-Test 上的 fp32 / fp16 基线数据记录。
2. **阶段 1：有监督微调**
   - 基于 MODNet 官方权重初始化，采用 MODNet 官方三项损失（semantic / detail / matte）。
   - 输入裁剪：`512×512` 随机裁剪。
   - 优化器与调度：Adam，`lr=1e-4`，余弦退火（Cosine Annealing）。
   - 训练配置：`batch=16`，`40 epoch`，固定 `seed=42`。
   - 早停策略：Val 连续 `5 epoch` 不提升则早停。
3. **阶段 2：SOC 适配**
   - 在无标签数据上执行 MODNet SOC（Self-Supervised Sub-Objectives Consistency）自监督适配，提升真实/证件照场景泛化与一致性。
4. **阶段 3：难例挖掘**
   - 针对验证集与典型失败样本（如细碎发丝、眼镜反光、浅色衣物与背景接近等）开展难例挖掘与迭代，**最多 3 轮**。

---

## 实验记录

### 2026-11-20 仓库初始化

- **工作内容**：建立 GGMatte 本地仓库脚手架（目录结构 `train/`、`eval/`、`export/`、`tools/`、`weights/`，以及 `LICENSE`、`NOTICE`、`LICENSES_THIRD_PARTY.md`、`data_manifest.csv`、`experiments.md`、`README.md`、`MODEL_CARD.md`、`.gitignore`）。
- **随机种子**：全项目统一 `seed=42`。
- **评测协议要点**：
  - 预处理：模型 A 与模型 B 各自使用各自官方预处理流程；输入尺寸统一短边缩放到 `512`，且宽高取 `32` 的倍数。
  - 后处理：所有对比模型采用统一后处理逻辑。
  - 评测指标：`MSE`、`SAD`、`边缘带 MSE`、`换底合成误差`。
- **备注**：尚未放入任何模型权重与数据集文件，待进入阶段 0 基线复现后补充环境版本与基线指标。

### 2026-11-20 评测脚本

- **工作内容**：
  - 落盘统一基线评测脚本 `eval/evaluate.py`、协议说明文档 `eval/README.md` 与依赖清单 `eval/requirements.txt`。
  - 在 `PREPROCESS_CONFIGS` 中集中实现 `modnet`（官方 `ZHKKKe/MODNet`：`im / 127.5 - 1.0`，RGB）与 `hivision`（`Zeyi-Lin/HivisionIDPhotos`：`NNormalize`，`(im / 255.0 - 0.5) / 0.5`，RGB；并在 `eval/README.md` 注明与上游源码的查证出处及缩放/后处理统一差异）。
  - 统一输入尺寸规则（短边缩放至 `512`，宽高向下取整至 `32` 的倍数）、统一后处理（Pillow `mode="F"` 双线性缩放回原图尺寸并裁剪至 `[0, 1]`；尺寸不一致的真值 alpha 同步双线性缩放对齐）。
  - 实现 4 项评测指标：全图 `MSE`、单图千像素归一化 `SAD`（`sum(|pred-gt|)/1000` 全集均值）、边缘带 `MSE`（`0 < gt < 1` 经 Pillow `MaxFilter(21)` 膨胀 `10px`，无 scipy/opencv 依赖）、换底合成误差（纯白 `(255,255,255)` / 证件蓝 `(67,142,219)` / 证件红 `(255,0,0)` 边缘带内 RGB 三通道平均 L1，三色取均值）。
  - 支持 `--model` / `--model-type` / `--dataset` / `--image-dir` / `--alpha-dir` / `--output` / `--provider`，同步输出 stdout 汇总表格、逐图 CSV 与同名汇总 JSON，兼容 PPM-100 与 ID-Test。
- **依赖版本**：Python `3.12.3`，`numpy==2.5.4`，`Pillow==10.2.0`，`onnxruntime==1.32.0`，`onnx==1.23.2`（注：使用 `pip3 install --user --break-system-packages onnxruntime onnx` 安装）。
- **端到端冒烟测试结果**（临时文件位于 `/tmp/ggmatte_smoke_test`，未入库）：
  - 测试配置：2 张 Pillow 合成人像占位图（`sample_01.jpg` `300×400` + 同尺寸 `.png` 软边 alpha；`sample_02.png` `640×480` + `320×240` 异尺寸 `.png` 软边 alpha 以验证真值缩放对齐）+ `opset 13` 最小 ONNX 模型（取输入第 0 通道经 `0.5 * x + 0.5` 输出动态尺寸 alpha）。
  - `python3 eval/evaluate.py --help` 正常输出帮助信息。
  - `--model-type modnet` 与 `--model-type hivision` 均顺利跑通并产出逐图 CSV 与汇总 JSON，同时验证 `--image-dir`/`--alpha-dir` 覆盖与默认输出文件名均正常；所有指标均为有限合理值：
    - `MSE = 0.146019`，`SAD = 42.4631`，`Edge-Band MSE = 0.159130`，`Composite L1 = 29.7095`（White `39.2414` / Blue `15.4036` / Red `34.4834`），`GT Alpha Resized = 1`，单次运行耗时 ~0.9–1.1s。

### 2026-11-20 对标模型下载与校验

- **存放目录**：`/home/hatch/workspace/ggmatte-assets/`（位于仓库之外，未将任何模型权重文件放入仓库）。
- **模型 A（官方 MODNet 权重：`modnet_photographic_portrait_matting.ckpt`）**：
  - **来源 URL**：
    - 官方仓库入口：`https://github.com/ZHKKKe/MODNet/blob/master/pretrained/README.md` → 官方 Google Drive 目录 `https://drive.google.com/drive/folders/1umYmlCulvIFNaqPjwod1SayFmSRHziyR?usp=sharing`
    - 目录内对应文件页：`https://drive.google.com/file/d/1mcr7ALciuAsHCpLnrtG_eop5-EYhbCmz/view?usp=sharing`（实际直链下载：`https://drive.usercontent.google.com/download?id=1mcr7ALciuAsHCpLnrtG_eop5-EYhbCmz&export=download&confirm=t`）
  - **本地路径**：`/home/hatch/workspace/ggmatte-assets/modnet_photographic_portrait_matting.ckpt`
  - **下载状态**：成功
  - **文件大小**：`26255603` 字节（25.04 MiB，与 Google Drive 目录元数据 `26255603` 字节一致）
  - **sha256**：`7c22235f0925deba15d4d63e53afcb654c47055bbcd98f56e393ab2584007ed8`
  - **校验结论**：下载完整，文件头确认系标准 PyTorch 序列化权重格式（legacy pickle/protocol_version 1001，非 HTML 错误页）。
- **模型 B（HivisionIDPhotos：`hivision_modnet.onnx`）**：
  - **来源 URL**：
    - 官方 Release 页面：`https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/tag/pretrained-model`
    - 确认附件下载 URL：`https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/download/pretrained-model/hivision_modnet.onnx`
  - **本地路径**：`/home/hatch/workspace/ggmatte-assets/hivision_modnet.onnx`
  - **下载状态**：成功
  - **文件大小**：`25888609` 字节（24.69 MiB）
  - **sha256**：`7e0cb9a2a841b426dd0daf1a788ec398dab059bc039041d62b15636c0783bc56`
  - **预期 sha256**：`7e0cb9a2a841b426dd0daf1a788ec398dab059bc039041d62b15636c0783bc56`
  - **校验结论**：**B 哈希校验通过**（实测与预期完全一致）。
  - **更正记录**：下载过程中曾实测到 `/home/hatch/workspace/ggmatte-assets/hivision_modnet.onnx` 出现过一次错误文件（文件大小约 `2.0 MB`，错哈希 `sha256 = 5f1abfd51682ae389386b46b885eb8b30cc3e3fc2edaec92b5a8dbb7773c23a8` / `5f1abfd5…c23a8`），与任务书要求不符，**未当作通过**；随后从 HivisionIDPhotos 官方 Release（`https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/download/pretrained-model/hivision_modnet.onnx`）重新下载该模型文件，最终实测文件大小（`25888609` 字节）与 `sha256`（`7e0cb9a2a841b426dd0daf1a788ec398dab059bc039041d62b15636c0783bc56`）复核完全一致后，才确认通过。
  - **合规边界**：模型 B 严格仅用于本地评测，不放入仓库，不用于模型初始化、蒸馏或伪标签生成。

### 2026-11-20 老师模型许可证台账更新

- 更新 `LICENSES_THIRD_PARTY.md`：将 BiRefNet 条目由「许可证核查中」改为「已核实」（MIT，官方代码 + 官方 HF 权重含 `portrait` / `matting` 等 15 个明确标注 `license: mit` 的变体；未核实的 `BiRefNet-DIS5K-TR_TEs` 禁用），MODNet 保持 Apache-2.0 已确认。
- D1 前景 alpha 伪标签老师权重选定为 `ZhengPeng7/BiRefNet-portrait`（仅用于 D1 训练前景伪标签，禁止用于任何测试集真值）。

