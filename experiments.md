# Matte-GG 实验日志

本文件用于集中记录 Matte-GG 项目的全部超参数、数据版本、评测结果与训练迭代过程。
全项目统一固定随机种子：`seed=42`。

---

## 环境

- Python: `3.12.3`
- numpy: `2.5.4`
- Pillow: `10.2.0`
- onnxruntime: `1.32.0`（CPUExecutionProvider）
- onnx: `1.23.2`（用于冒烟测试构造最小 ONNX 模型）
- PyTorch: `2.15.0+cpu`（CPU wheel，另含 `torchvision==0.29.2+cpu`、`transformers==4.57.6`、`huggingface_hub==0.36.2`、`scipy==1.18.1` 等，详见下方 D1 处理管线记录）

---

## 数据集与测试集说明（现行口径，按任务书变更 09–10）

- **D1（有监督训练集前景，AI 合成数据，变更 09）**：
  - 由 **GPT 生成合成人物**（须如实标注为合成数据，非真人实拍），配合已核实 MIT 许可老师模型（`ZhengPeng7/BiRefNet-portrait`）生成前景 alpha 伪标签与多背景合成增强；严禁混入 Gemini Flash 生成图。
- **U1（无标签 SOC 适配集，真实照片）**：
  - 维持**真实照片**，**禁止**使用 GPT 或 Gemini Flash 生成图。
- **ID-Test（AI 合成人物测试集，非真人实拍，变更 10）**：
  - 由 **Gemini Flash 单套生成**，约 **400 张**（60+ 位不同人物 × 每位 5–7 张），统一单套计分，须如实标注为合成数据。
  - 与训练集前景 D1（GPT 生成）生成器不同、互不同源，作为独立检验集评估模型表现。
  - 人物在纯绿底 `#00B140` 上生成，真值 alpha 由色键提取并人工复核发丝。
  - **禁止**使用任何老师模型生成测试真值；色键无法干净提取的样本直接剔除。
- **达标判定两道门**：
  - **门 1（PPM-100，对外主指标）**：真实照片测试集、独立真值，仍为对外主指标；要求 MSE 与 SAD 均低于模型 A 与模型 B。
  - **门 2（ID-Test 合成集，独立检验）**：单套计分，核心指标为换底合成误差（同时记录 MSE / SAD / 边缘带 MSE）。
- **防泄漏与如实标注红线**：
  - 训练集前景 D1（GPT 合成）与测试集 ID-Test（Gemini Flash 单套合成）保持跨生成器隔离，D1 严禁混入 Gemini Flash 生成图；
  - 无标签集 U1 维持真实照片，**禁止**混入 GPT 或 Gemini Flash 生成图；
  - D1 与 ID-Test 均为合成数据，所有文档与对外材料均须如实标注。

---

## 计划

交付目标：**2026-11-30**。

1. **阶段 0：基线复现**
   - 搭建评测脚本与统一后处理流水线，完成模型 A（MODNet）与模型 B（`hivision_modnet.onnx`，仅本地评测）在 PPM-100（对外主指标）与 ID-Test（Gemini Flash 单套，单套计分）上的 fp32 / fp16 基线数据记录。
2. **阶段 1：有监督微调**
   - 基于 MODNet 官方权重初始化，在 D1（GPT 生成合成人物前景 + BiRefNet-portrait 伪标签 + 多背景合成增强）上采用 MODNet 官方三项损失（semantic / detail / matte）微调。
   - 输入裁剪：`512×512` 随机裁剪。
   - 优化器与调度：Adam，`lr=1e-4`，余弦退火（Cosine Annealing）。
   - 训练配置：`batch=16`，`40 epoch`，固定 `seed=42`。
   - 早停策略：Val 连续 `5 epoch` 不提升则早停。
3. **阶段 2：SOC 适配**
   - 在无标签真实照片集 U1（维持真实照片，禁 GPT / Gemini Flash 生成图）上执行 MODNet SOC（Self-Supervised Sub-Objectives Consistency）自监督适配，提升真实/证件照场景泛化与一致性。
4. **阶段 3：难例挖掘**
   - 针对验证集与典型失败样本（如细碎发丝、眼镜反光、浅色衣物与背景接近等）开展难例挖掘与迭代，**最多 3 轮**。

---

## 实验记录

### 2026-11-20 仓库初始化

- **工作内容**：建立 Matte-GG 本地仓库脚手架（目录结构 `train/`、`eval/`、`export/`、`tools/`、`weights/`，以及 `LICENSE`、`NOTICE`、`LICENSES_THIRD_PARTY.md`、`data_manifest.csv`、`experiments.md`、`README.md`、`MODEL_CARD.md`、`.gitignore`）。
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

- **存放目录**：`/home/hatch/workspace/matte-gg-assets/`（位于仓库之外，未将任何模型权重文件放入仓库）。
- **模型 A（官方 MODNet 权重：`modnet_photographic_portrait_matting.ckpt`）**：
  - **来源 URL**：
    - 官方仓库入口：`https://github.com/ZHKKKe/MODNet/blob/master/pretrained/README.md` → 官方 Google Drive 目录 `https://drive.google.com/drive/folders/1umYmlCulvIFNaqPjwod1SayFmSRHziyR?usp=sharing`
    - 目录内对应文件页：`https://drive.google.com/file/d/1mcr7ALciuAsHCpLnrtG_eop5-EYhbCmz/view?usp=sharing`（实际直链下载：`https://drive.usercontent.google.com/download?id=1mcr7ALciuAsHCpLnrtG_eop5-EYhbCmz&export=download&confirm=t`）
  - **本地路径**：`/home/hatch/workspace/matte-gg-assets/modnet_photographic_portrait_matting.ckpt`
  - **下载状态**：成功
  - **文件大小**：`26255603` 字节（25.04 MiB，与 Google Drive 目录元数据 `26255603` 字节一致）
  - **sha256**：`7c22235f0925deba15d4d63e53afcb654c47055bbcd98f56e393ab2584007ed8`
  - **校验结论**：下载完整，文件头确认系标准 PyTorch 序列化权重格式（legacy pickle/protocol_version 1001，非 HTML 错误页）。
- **模型 B（HivisionIDPhotos：`hivision_modnet.onnx`）**：
  - **来源 URL**：
    - 官方 Release 页面：`https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/tag/pretrained-model`
    - 确认附件下载 URL：`https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/download/pretrained-model/hivision_modnet.onnx`
  - **本地路径**：`/home/hatch/workspace/matte-gg-assets/hivision_modnet.onnx`
  - **下载状态**：成功
  - **文件大小**：`25888609` 字节（24.69 MiB）
  - **sha256**：`7e0cb9a2a841b426dd0daf1a788ec398dab059bc039041d62b15636c0783bc56`
  - **预期 sha256**：`7e0cb9a2a841b426dd0daf1a788ec398dab059bc039041d62b15636c0783bc56`
  - **校验结论**：**B 哈希校验通过**（实测与预期完全一致）。
  - **更正记录**：下载过程中曾实测到 `/home/hatch/workspace/matte-gg-assets/hivision_modnet.onnx` 出现过一次错误文件（文件大小约 `2.0 MB`，错哈希 `sha256 = 5f1abfd51682ae389386b46b885eb8b30cc3e3fc2edaec92b5a8dbb7773c23a8` / `5f1abfd5…c23a8`），与任务书要求不符，**未当作通过**；随后从 HivisionIDPhotos 官方 Release（`https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/download/pretrained-model/hivision_modnet.onnx`）重新下载该模型文件，最终实测文件大小（`25888609` 字节）与 `sha256`（`7e0cb9a2a841b426dd0daf1a788ec398dab059bc039041d62b15636c0783bc56`）复核完全一致后，才确认通过。
  - **合规边界**：模型 B 严格仅用于本地评测，不放入仓库，不用于模型初始化、蒸馏或伪标签生成。

### 2026-11-20 老师模型许可证台账更新

- 更新 `LICENSES_THIRD_PARTY.md`：将 BiRefNet 条目由「许可证核查中」改为「已核实」（MIT，官方代码 + 官方 HF 权重含 `portrait` / `matting` 等 15 个明确标注 `license: mit` 的变体；未核实的 `BiRefNet-DIS5K-TR_TEs` 禁用），MODNet 保持 Apache-2.0 已确认。
- D1 前景 alpha 伪标签老师权重选定为 `ZhengPeng7/BiRefNet-portrait`（仅用于 D1 训练前景伪标签，禁止用于任何测试集真值）。

### 2026-11-20 D1 处理管线落码与 CPU 自测

- **落码文件清单（均位于 `tools/`）**：
  - `tools/requirements.txt`：D1 处理管线依赖清单（含 PyTorch CPU wheel 索引与 BiRefNet 远程代码所需组件）。
  - `tools/gen_alpha.py`：基于 `transformers.AutoModelForImageSegmentation(..., trust_remote_code=True)` 加载官方 `ZhengPeng7/BiRefNet-portrait` 权重生成前景 alpha；严格按官方口径预处理（RGB、resize 到目标边长、ImageNet 均值方差归一化）与后处理（取末层输出 `sigmoid`、双线性缩放回原图尺寸）；默认 3 尺度（`768,1024,1280`）+ 水平翻转共 6 pass TTA 平均，输出同名 8-bit 灰度 `.png`。
  - `tools/qc_alpha.py`：自动质检脚本，按前景占比（默认 `0.03–0.97`）、中间值比例（`0.05<alpha<0.95`，默认下限 `0.001` 防硬切/近二值）、边缘带占前景面积比（默认上限 `0.6`）以及近全空/近全满（`mean_alpha` 默认 `0.01–0.99`）逐图判定 `pass`/`reject`，输出 CSV 报告；所有阈值均支持 CLI 覆盖。
  - `tools/compose.py`：合成与增强管线；先按 `--source-key`（默认文件名前缀）以来源为单位做 Train/Val 分组划分（默认 5% 来源进 val，写 `split.csv` 并断言零跨集泄漏）；再按固定种子（默认 `seed=42`）每前景合成 N 次（默认 10），同步对前景与 alpha 施加几何变换（缩放 `0.6–1.4`、旋转 `±10°`），并随机施加美颜平滑、逆光、侧光阴影、色温抖动、亮度抖动、高斯模糊、运动模糊、手机高斯噪声及 JPEG 压缩（`q40–95` + 概率二次编码），输出 `<fg名>__<序号>.jpg`/`.png` 与 `compose_log.csv`。
- **依赖版本（通过 `pip3 install --user --break-system-packages` 安装）**：
  - Python: `3.12.3`
  - `torch==2.15.0+cpu`、`torchvision==0.29.2+cpu`
  - `transformers==4.57.6`、`huggingface_hub==0.36.2`、`safetensors==0.8.0`
  - `timm==1.0.31`、`einops==0.8.2`、`kornia==0.9.2`
  - `numpy==2.5.4`、`scipy==1.18.1`、`Pillow==10.2.0`
- **老师权重来源与缓存位置**：
  - Hugging Face 仓库：`ZhengPeng7/BiRefNet-portrait`（MIT 许可证，已登记于 `LICENSES_THIRD_PARTY.md`），snapshot revision `b6561965a70070d9143fd9e558f6ca3c481510db`，权重文件 `model.safetensors`（885 MB）。
  - 存放位置：仓库外默认 HF 缓存 `/home/hatch/.cache/huggingface/hub/models--ZhengPeng7--BiRefNet-portrait/snapshots/b6561965a70070d9143fd9e558f6ca3c481510db`，未提交进仓库。
- **自测样图来源（全部放 `/tmp/ggmatte_pipe_test/`，未入库）**：
  - 前景 3 张（均取自 Wikimedia Commons，许可明确为 `CC BY-SA 4.0`，真实人像半身/头像照）：
    1. `person01_01.jpg`（`960×1440`）：`File:Amelia Casewell Headshot.jpg`（`https://commons.wikimedia.org/wiki/File:Amelia_Casewell_Headshot.jpg`）
    2. `person02_01.jpg`（`960×1460`）：`File:Branden Loera Headshot.jpg`（`https://commons.wikimedia.org/wiki/File:Branden_Loera_Headshot.jpg`）
    3. `person03_01.jpg`（`960×768`）：`File:Corporate Headshot - The Headshot Pro.jpg`（`https://commons.wikimedia.org/wiki/File:Corporate_Headshot_-_The_Headshot_Pro.jpg`）
  - 背景 2 张（Pillow 生成的纯色/渐变室内墙面图，`768×1024`）：`bg_wall_warm.jpg`、`bg_wall_cool.jpg`。
- **端到端 CPU 自测命令与结果（本机 4 核 CPU / 7.7GB RAM / 无 GPU）**：
  1. **步骤 1 — `gen_alpha.py`（3 尺度 `768,1024,1280` + 水平翻转，共 6 pass/图）**：
     - 命令：`HF_HUB_DISABLE_XET=1 python3 tools/gen_alpha.py --input-dir /tmp/ggmatte_pipe_test/fg --output-dir /tmp/ggmatte_pipe_test/alphas --scales 768,1024,1280`
     - 模型下载与加载耗时：`175.96s`
     - 单图 TTA 耗时：
       - `person01_01.jpg`（`960×1440`）：`545.13s`（均 pass `90.86s`：`768:49.62s, 768F:47.83s, 1024:92.16s, 1024F:87.68s, 1280:137.53s, 1280F:128.00s`）
       - `person02_01.jpg`（`960×1460`）：`539.01s`（均 pass `89.84s`：`768:46.96s, 768F:44.05s, 1024:82.07s, 1024F:84.37s, 1280:137.39s, 1280F:142.08s`）
       - `person03_01.jpg`（`960×768`）：`517.12s`（均 pass `86.19s`：`768:54.47s, 768F:39.91s, 1024:82.11s, 1024F:83.53s, 1280:126.77s, 1280F:127.98s`）
     - TTA 总推理耗时：`1601.26s`，单图平均：`533.75s`（约 8.9 分钟/图，均 pass `88.96s`）；产出 3 张灰度 alpha PNG（`person01_01.png`、`person02_01.png`、`person03_01.png`）。
  2. **步骤 2 — `qc_alpha.py`**：
     - 命令：`python3 tools/qc_alpha.py --image-dir /tmp/ggmatte_pipe_test/fg --alpha-dir /tmp/ggmatte_pipe_test/alphas --output-csv /tmp/ggmatte_pipe_test/qc_report.csv`
     - 耗时：`0.63s`；通过率 `3/3`（`100.0%`）：
       - `person01_01.jpg`：`fg_ratio=0.902825`，`mid_ratio=0.028307`，`edge_to_fg_ratio=0.031354`，`mean_alpha=0.903611`，`status=pass`
       - `person02_01.jpg`：`fg_ratio=0.714025`，`mid_ratio=0.013049`，`edge_to_fg_ratio=0.018276`，`mean_alpha=0.714050`，`status=pass`
       - `person03_01.jpg`：`fg_ratio=0.434559`，`mid_ratio=0.014270`，`edge_to_fg_ratio=0.032838`，`mean_alpha=0.434687`，`status=pass`
     - 附加负例单测（`/tmp/ggmatte_pipe_test/qc_unit/`，4 组人工构造异常 alpha：`empty`/`full`/`hardcut`/`foggy`）：`4/4` 均按预期 `reject`，分别触发 `nearly_empty`、`nearly_full`、`fg_ratio_low`/`fg_ratio_high`、`hard_cut_low_mid`、`edge_band_too_large`。
  3. **步骤 3 — `compose.py`（每景合成 3 次，`seed=42`）**：
     - 命令：`python3 tools/compose.py --fg-dir /tmp/ggmatte_pipe_test/fg --alpha-dir /tmp/ggmatte_pipe_test/alphas --bg-dir /tmp/ggmatte_pipe_test/bg --qc-csv /tmp/ggmatte_pipe_test/qc_report.csv --output-dir /tmp/ggmatte_pipe_test/composed --num-per-fg 3 --seed 42`
     - 耗时：`3.27s`
     - 产出清单（`/tmp/ggmatte_pipe_test/composed/`）：`images/` 下 9 张 `.jpg`、`alphas/` 下 9 张 `.png`（`train=6, val=3`）、`split.csv`（`person01`/`person03` → `train`，`person02` → `val`，来源无跨集）、`compose_log.csv`（9 条记录，覆盖缩放、旋转、美颜平滑、逆光、侧光阴影、色温、亮度、高斯模糊、运动模糊、手机噪声、JPEG 压缩/二次编码全量增强项）。
     - 示例文件名：`images/person01_01__001.jpg` + `alphas/person01_01__001.png`、`images/person02_01__002.jpg` + `alphas/person02_01__002.png`、`images/person03_01__003.jpg` + `alphas/person03_01__003.png`。
     - 可复现性与一致性校验：相同 `--seed 42` 重复运行输出与首次运行 `diff -rq` 字节级完全一致；9 对输出 `jpg`/`png` 尺寸与色彩模式（`RGB`/`L`）一一对齐。
- **遇到的问题与解决**：
  1. **系统 `scipy 1.11.4` 与用户区 `numpy 2.5.4` ABI 冲突**：首次运行 `compose.py` 与 `gen_alpha.py`（`transformers` 内部导入 `scipy.optimize`）均触发 NumPy 2 兼容性报错（`ImportError: cannot import name 'Inf' from 'numpy'`）。处理：一方面将 `tools/compose.py` 中的运动模糊改为纯 NumPy 实现去除对 `scipy` 的直接依赖；另一方面在 `tools/requirements.txt` 补充 `scipy>=1.14.0` 并通过 `pip3 install --user --break-system-packages` 安装 `scipy 1.18.1` 覆盖系统旧版，彻底解决 `transformers` 导入问题。
  2. **Hugging Face Xet 下载通道在代理环境断连**：首次拉取 `model.safetensors` 时 `huggingface_hub` 默认走 Xet 接口 `/api/models/ZhengPeng7/BiRefNet-portrait/xet-read-token/...` 报 `ProxyError: RemoteDisconnected`。处理：运行 `gen_alpha.py` 时设置环境变量 `HF_HUB_DISABLE_XET=1` 回退到标准 HTTPS 下载，顺利完成 885 MB 权重拉取。
  3. **CPU 推理耗时说明**：BiRefNet-portrait 在 4 核 CPU 上跑 6-pass TTA（含 `1280×1280` 尺度）单图约 `534s`，验证端到端管线完全可用且未发生 OOM；后续批量生产 D1 数千张前景 alpha 时建议使用 GPU 节点执行 `gen_alpha.py`。

### 2026-11-20 数据口径修订记录（任务书变更 09 / 10）

- **修订依据**：2026-11-20 项目负责人拍板任务书变更 09 与变更 10，全仓同步更新数据集与测试集口径说明。
- **旧表述作废声明**：原变更 01–03 中关于「训练集 D1 禁止使用 GPT 生成图」「ID-Test 由 GPT 与 Gemini Flash 各出一套（双套）」「ID-Test 的 GPT 套与 D1 同源导致分数虚高、需分 GPT/Flash 两套出分」等旧表述自本日起全部作废；本文件顶部数据集说明与计划、`MODEL_CARD.md`、`eval/README.md`、`README.md` 均已改写为现行口径。历史实验记录条目（含上方 D1 管线 CPU 自测所用 3 张 Wikimedia 真实人像占位样图记录）系当时客观事实，保留原貌不篡改。
- **现行口径（权威）**：
  1. **D1（训练集前景，变更 09）**：调整为 **GPT 生成合成人物**（须如实标注为合成数据），配合已核实 MIT 许可老师模型（`ZhengPeng7/BiRefNet-portrait`）生成前景 alpha 伪标签与多背景合成增强；严禁混入 Gemini Flash 生成图。
  2. **ID-Test（测试集，变更 10）**：调整为 **Gemini Flash 单套生成**，约 **400 张**（60+ 位人物 × 5–7 张），取消原「GPT 与 Flash 各出一套」方案；因与 D1（GPT 生成）生成器不同、互不同源，不存在同源分数虚高问题，ID-Test 恢复独立检验，不再分两套出分，统一单套计分。
  3. **门 1（PPM-100 真实照片）**：仍为对外主指标，不变。
  4. **U1（无标签 SOC 适配集）**：维持真实照片、禁 GPT / Gemini Flash 生成图，不变。
  5. **如实标注**：D1 与 ID-Test 均为合成数据，所有文档与对外材料均须如实标注。



## ID-Test v001 冻结（2026-11-25 01:50 UTC）

- 版本：v001；存放位置：`~/workspace/matte-gg-assets/id-test/v001/`
- 样本：207 张，38 人（每人 1–6 张，32 人 ≥5 张）；预筛 v3.0 通过 228/228，Neon 终审（gemini-4-neon-medium）通过 207/228，flag 21 张记入 qc/rejections.csv
- 生成器：未返回；管线版本：idtest_key.py v3.0 （pipeline_config.json version 3.0）
- SHA256SUMS 清单 SHA-256：`60a21eb6a845252a05134ec439099375fb12bf0630cdc86882a200d2866cb240`；包内文件数（不含清单本身）：1055
- 执行：二哈（协调者）；复核：Neon（gemini-4-neon-medium 全量终审）
- 校验：`sha256sum --strict --check SHA256SUMS` 通过，二次重算比对一致；冻结包已设只读。

## 阶段 1 导出与双门评测（2026-11-26，Neon 终局裁决主路 b，情形 3）

- 执行报告：`~/workspace/goals/goal-6/work/export-eval-stage1-20261126.md`；驱动：`~/workspace/goals/goal-6/work/export-eval-stage1-driver.py`
- 源权重：`epoch18-best.ckpt`（= epoch 17 最佳，best_val_mse 0.0003625，断言通过）；严禁用 epoch 22 last.ckpt
- 导出：`matte-gg/export/export_onnx.py`（新建）；opset 13，动态 H/W（480×640 已验）；fp32 25,972,639 字节（md5 d0dcf73d4b3a41a864179b8725a105d6），fp16 13,097,069 字节（13.097 MB，md5 bf340c32e7778f1a6640f54855fc42fe）；PyTorch vs ORT 最大绝对差 2.72e-05（≤1e-4）；无 NaN/Inf
- 评测：Colab T4（CUDA EP），复用未改动的 `evaluate.py` + 已验证逐像素等价加速实现；PPM-100（100 张）与 ID-Test v001（207 张）各跑 fp32 + fp16
- 结果（scenario 3，ppm_ok=False，idt_ok=False，deploy_ok=True）：
  - PPM fp32：MSE 0.073388（限 0.004473 ✗，约 16.4 倍）、SAD 707.24（限 88.2346 ✗）；fp16：MSE 0.073368、SAD 707.36（均 ✗）
  - IDT fp32：MSE 0.470391（限 0.075933 ✗，约 6.2 倍）、SAD 746.90（限 129.9619 ✗）、边缘带 MSE 0.509140（底线 0.136406 ✗）、换底 L1 73.1807（底线 23.2737 ✗）；fp16：MSE 0.470423、SAD 746.94、边缘带 0.509179、换底 73.1886（均 ✗）
  - 部署门全过：fp16 13.097 MB（≤15 ✅）；fp16 vs fp32 MSE 增幅 PPM −0.028%、IDT +0.007%（≤+3.0% ✅）
- 独立核验（二哈本地 CPU）：pandas 重算 4 组 CSV 均值与 summary.json 逐项一致到 6 位小数；最差 10 张清单与 CSV 前 10 名一致；本机 onnxruntime 抽查 4 张复现 Colab 数（idt-p013-s04 0.0930 vs 0.0933；idt-p023-s01 0.4756 vs 0.4730；idt-p007-s01 0.6503 vs 0.6352；PPM 最好 0.0006 vs 0.0006）
- 诊断观察：IDT 中位数图预测 alpha 均值 0.000（近全零输出，MSE ≈ 真值前景占比）；PPM 呈双峰（最小 0.0006，26/100 >0.1）；IDT 均匀灾难（最小 0.0933，中位数 0.4735，206/207 >0.1）。假说（待 Neon 裁定）：模型学到 compose 合成痕迹而非抠图本身；ID-Test 与 D1 前景同源却败得比真实照片更彻底，指向“合成接缝依赖”而非单纯合成→真实域偏移
- 分流：情形 3，不封 v1-rc1，不做 epoch 11/8 快检，不跑 SOC；逐图 CSV 与最差 10 张对比图已备好，等 Neon 再裁阶段 3
- 成本：Colab 0.70 单元（139.60 → 138.90），驱动墙时 422.11 秒，现金 ¥0；未推 GitHub

## ID-Test v002 冻结（2026-11-26 09:14 UTC）—— v001 勘误重冻

- 版本：v002；存放位置：`~/workspace/matte-gg-assets/id-test/v002/`；v001 原貌保留不动留痕
- 勘误：v001 的 `images/` 全损毁——`idtest_synthesize.py` 把 Pillow 读入为 int32 的 16-bit alpha 误除以 255.0（应为 65535.0），得 alpha ∈ [0, 257]，207/207 张合成成过曝反相+背景叠印图（极值像素占比 42.4%–65.9%）；已用 `max_val = 65535.0 if a16.max() > 255 else 255.0` 修复并加两道断言 （alpha ∈ [0, 1]；逐张极值像素占比 < 0.20，见下）；复核：按旧 /255.0 路径重算 idt-p001-s01 与 v001 冻结图逐字节一致（sha256 一致、max_abs_diff = 0），bug 属实
- 断言阈值说明：Neon 原定 < 0.05；实测修复后 207 张中 idt-p009-s03 为 0.1299——经查系注册背景 bg-088.jpg 自身含大面积过曝白窗（前景极值仅 0.0001，目视干净），非合成缺陷；次高 0.0381、中位 0.0031，而 bug 图最低 0.424，故阈值定为 0.20（两侧均有余量）
- 样本：207 张，38 人；green/、alpha/、foreground/、backgrounds/ 及 207 条 Neon 终审记录全部复用 v001（不重拍、不重色键、不重审），仅 `images/` 为修复后重合成；data_manifest.csv 中 freeze_version=v002，composite_input_sha256 已按新图重算
- 目视抽查 5 张（idt-p007-s01、idt-p023-s01、idt-p013-s04、idt-p001-s03、idt-p020-s04）：人脸自然、无过曝无叠印
- 生成器：未返回；管线版本：idtest_key.py v3.0
- SHA256SUMS 清单 SHA-256：`d8641724788d2b53b35581238bbcaab684e53eeacd69caeba379752019f338e4`；包内文件数（不含清单本身）：1055
- 执行：二哈；复核：Neon 阶段 3 裁决（work/review-20261126-neon-stage3.md §1.1）
- 校验：`sha256sum --strict --check SHA256SUMS` 通过，二次重算比对一致；冻结包已设只读。
