# Matte-GG 基线与模型评测协议说明

本目录包含 Matte-GG 统一基线评测脚本 [`evaluate.py`](evaluate.py)，用于在 **PPM-100**（真实照片测试集）与 **ID-Test**（AI 合成人物测试集）上公平对比：

- **模型 A**：官方 [MODNet](https://github.com/ZHKKKe/MODNet)（ONNX 版，fp32 / fp16）
- **模型 B**：[HivisionIDPhotos](https://github.com/Zeyi-Lin/HivisionIDPhotos) 的 `hivision_modnet.onnx`（fp32 / fp16，仅本地基线对比，不进入仓库）
- **Matte-GG**：本项目自训练模型（fp32 / fp16，与 MODNet 官方 ONNX 规格一致）

---

## 1. 预处理与官方实现查证

脚本通过 `--model-type {modnet,hivision}` 选择对应模型的官方预处理配置，全部配置差异集中定义在 `eval/evaluate.py` 的 `PREPROCESS_CONFIGS` 字典中：

| 配置项 | `modnet`（模型 A / Matte-GG） | `hivision`（模型 B） |
| :--- | :--- | :--- |
| 官方代码出处 | `ZHKKKe/MODNet`<br>`onnx/inference_onnx.py` | `Zeyi-Lin/HivisionIDPhotos`<br>`hivision/creator/human_matting.py` (`read_modnet_image`)<br>`hivision/creator/tensor2numpy.py` (`NNormalize`) |
| 归一化公式 | `im / 127.5 - 1.0`（等价 `(im - 127.5) / 127.5`，范围 `[-1, 1]`） | `(im / 255.0 - 0.5) / 0.5`（`mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]`，范围 `[-1, 1]`） |
| 通道顺序 | RGB | RGB（见下方查证说明） |
| 输入张量名 | 动态读取 `session.get_inputs()[0].name`（官方导出为 `"input"`） | 动态读取 `session.get_inputs()[0].name` |
| 张量排布与精度 | `NCHW`（`1×3×H×W`）；自动适配 ONNX 输入类型（`float32` / `float16`） | `NCHW`（`1×3×H×W`）；自动适配 ONNX 输入类型（`float32` / `float16`） |

### HivisionIDPhotos 官方实现查证与本评测口径差异说明

核查 `Zeyi-Lin/HivisionIDPhotos` 上游源码后，确认以下 3 处实现细节及本协议处理方式：

1. **归一化公式一致**：`human_matting.py` 中 `read_modnet_image` 调用 `tensor2numpy.py` 的 `NNormalize(im, mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])`，即 `(im / 255.0 - 0.5) / 0.5`（数值上与 MODNet 的 `im / 127.5 - 1.0` 仅差 float32 舍入误差 ~1e-7），本脚本按其原式实现。
2. **输入通道顺序**：`read_modnet_image` 内部调用 `image2bgr()`（实际仅做单通道/四通道到三通道规整，**不做 R/B 通道交换**），且 `hivision_modnet.onnx` 与官方 `modnet_photographic_portrait_matting.onnx` 共用同一函数。上游 `deploy_api.py`（`/idphoto` 接口第 74 行 `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`）与 Gradio WebUI（`demo/processor.py`）均向其传入 **RGB**；仅其 CLI `inference.py`（`cv2.imread`）未转换 BGR→RGB。为与 MODNet 架构及 WebUI/API 主路径保持一致，本脚本统一输入 **RGB**。
3. **缩放与后处理按本协议统一**：
   - 上游 `read_modnet_image` 将图像直接拉伸至固定 `(512, 512)`（`cv2.INTER_AREA`）；为公平对比模型本体能力，本评测按协议第 2 节统一为「短边 512 + 宽高取 32 倍数」。
   - 上游 `extract_human` 在 `get_modnet_matting` 之后额外调用形态学修补 `hollow_out_fix`；为避免后处理干扰模型对比，本评测按协议第 3 节统一关闭专属后处理，仅保留双线性还原尺寸与 `[0, 1]` 裁剪。

---

## 2. 统一尺寸规则

所有对比模型（A、B、Matte-GG）均采用一致的输入缩放规则（对应 MODNet `ref_size = 512` 约束）：

1. 设原图宽为 $W$、高为 $H$：
   - 若 $W \ge H$：$H' = 512$，$W' = \lfloor W / H \times 512 \rfloor$
   - 若 $W < H$：$W' = 512$，$H' = \lfloor H / W \times 512 \rfloor$
2. 长宽再向下取整到 `32` 的倍数（保底为 `32`）：
   - $W_{\text{in}} = \max(32,\; W' - (W' \bmod 32))$
   - $H_{\text{in}} = \max(32,\; H' - (H' \bmod 32))$
3. 使用 Pillow `Image.Resampling.BILINEAR` 将输入 RGB 图像缩放到 $(W_{\text{in}}, H_{\text{in}})$。

> 注：当 $\min(W, H) > 512$ 或 $\max(W, H) < 512$ 时，该规则与 `ZHKKKe/MODNet` 官方 `get_scale_factor` 结果完全一致；对介于其间的图像则统一将短边缩放到 512，确保评测尺度一致。

---

## 3. 统一后处理与真值对齐

- **模型输出后处理**：
  1. 提取 ONNX 输出张量并压缩至二维 `(H_out, W_out)`（`float32`）。
  2. 以 Pillow `mode="F"` + `Image.Resampling.BILINEAR`（双线性插值）缩放回原图尺寸 $(W, H)$，避免 uint8 中间量化误差。
  3. 裁剪到 `[0.0, 1.0]`。
- **真值 Alpha 对齐**：
  - 读取真值 alpha 并归一化至 `[0.0, 1.0]`（`float32`）。
  - 若真值 alpha 尺寸与原图不一致，先用双线性插值（`Image.Resampling.BILINEAR`）缩放到原图尺寸 $(W, H)$ 并裁剪至 `[0.0, 1.0]` 再计算指标。

---

## 4. 评测指标定义

所有指标均在预测 alpha $\hat{\alpha} \in [0, 1]^{H \times W}$ 与真值 alpha $\alpha \in [0, 1]^{H \times W}$ 上计算：

1. **MSE（全图均方误差）**：
   $$\text{MSE} = \frac{1}{H \cdot W} \sum_{y,x} \left(\hat{\alpha}_{y,x} - \alpha_{y,x}\right)^2$$
   全集结果取所有样本的算术平均。

2. **SAD（绝对误差和，千像素归一化）**：
   $$\text{SAD} = \frac{1}{1000} \sum_{y,x} \left|\hat{\alpha}_{y,x} - \alpha_{y,x}\right|$$
   单张图像按 `sum(|pred - gt|) / 1000` 计算，**全集取各图 SAD 的算术平均**（与 MODNet / DIM 论文常用千像素尺度一致）。

3. **边缘带 MSE（Edge-Band MSE）**：
   - **边缘带定义**：取真值 alpha 严格满足 $0 < \alpha_{y,x} < 1$ 的二值掩码，使用 Pillow `ImageFilter.MaxFilter(21)` 向外膨胀 `10px`（`21×21` 窗口半径为 10 像素，不依赖 scipy / opencv），得到边缘带区域 $E$。
   - 在区域 $E$ 内计算逐像素均方误差：
     $$\text{MSE}_{\text{edge}} = \frac{1}{|E|} \sum_{(y,x) \in E} \left(\hat{\alpha}_{y,x} - \alpha_{y,x}\right)^2$$

4. **换底合成误差（核心指标，Composite L1 Error）**：
   - 选取三种标准证件照底色（RGB，0–255 尺度）：
     - 纯白：`B_white = (255, 255, 255)`
     - 证件蓝：`B_blue = (67, 142, 219)`
     - 证件红：`B_red = (255, 0, 0)`
   - 分别用预测 alpha 与真值 alpha 将原图前景 $I \in [0, 255]^{H \times W \times 3}$ 合成到每种底色 $B_c$ 上：
     $$\hat{C}_c = \hat{\alpha} \cdot I + (1 - \hat{\alpha}) \cdot B_c, \qquad C_c = \alpha \cdot I + (1 - \alpha) \cdot B_c$$
   - 在边缘带 $E$ 内计算 RGB 三通道平均 L1 误差（0–255 尺度）：
     $$\text{L1}_c = \frac{1}{3 \cdot |E|} \sum_{(y,x) \in E} \sum_{k \in \{R,G,B\}} \left|\hat{C}_{c}(y,x,k) - C_{c}(y,x,k)\right|$$
   - 最终换底合成误差为三种底色的平均值：
     $$\text{Composite L1} = \frac{\text{L1}_{\text{white}} + \text{L1}_{\text{blue}} + \text{L1}_{\text{red}}}{3}$$

---

## 5. 测试集目录约定与来源说明

本脚本对 **PPM-100** 与 **ID-Test** 使用同一套目录约定：

```text
<dataset_root>/
├── images/     # 原图（支持 .png / .jpg / .jpeg / .bmp / .webp / .tif / .tiff）
└── alpha/      # 真值 alpha 图（与 images/ 下文件同名、允许不同后缀）
```

若原图或真值目录名称不同，可通过 `--image-dir` 与 `--alpha-dir` 显式覆盖。**所有测试集数据均受 `.gitignore` 保护，严禁提交进本仓库。**

### 5.1 PPM-100（真实照片测试集，达标门 1 / 对外主指标）

- **来源与性质**：[MODNet](https://github.com/ZHKKKe/MODNet) 发布的真实人像拍摄基准集（100 张真人照片及独立人工精细标注真值 alpha），仍为本项目**对外主指标**，用于评估真实拍摄场景下的泛化精度（核心关注 MSE 与 SAD）。
- **本地放置方式**：建议放置于仓库外资产目录（如 `../matte-gg-assets/ppm100/`）或被 `.gitignore` 忽略的 `datasets/ppm100/`：
  ```text
  datasets/ppm100/
  ├── images/   # 如 0001.jpg ...
  └── alpha/    # 如 0001.png ...（或使用 --alpha-dir 指向原包 matte/ 目录）
  ```

### 5.2 ID-Test（AI 合成人物测试集，达标门 2）

- **来源与性质（按任务书变更 09–10 现行口径如实说明）**：
  - ID-Test 为 **AI 合成人物测试集**（合成数据，非真人实拍数据集，文档与对外材料均须如实标注；训练集前景 D1 亦为 GPT 生成合成数据，同样须如实标注）。
  - 构成：由 **Gemini Flash 单套生成**，约 **400 张**（60+ 位不同人物 × 每位 5–7 张），统一单套计分。
  - 独立性说明：ID-Test 采用 Gemini Flash 单套生成，训练集前景 D1 采用 GPT 生成，二者生成器不同、互不同源，ID-Test 作为独立检验集参与评测。
  - 真值生成方式：所有人物均在纯绿底 `#00B140` 上生成，**真值 alpha 由色键（Chroma Key）算法提取并经人工复核发丝细节**；色键无法干净提取的样本直接剔除。
  - **红线约束**：**严禁使用任何老师模型生成测试集真值**；训练集前景 D1 严禁混入 Gemini Flash 生成图；无标签适配集 U1 维持真实照片、严禁使用 GPT 或 Gemini Flash 生成图。
  - 核心关注指标：**换底合成误差**（同时记录 MSE、SAD、边缘带 MSE），单套统一出分。
- **本地放置方式**：同样放置于仓库外或被忽略目录（如 `datasets/id_test/`）：
  ```text
  datasets/id_test/
  ├── images/   # 合成人物原图（含换底或绿底待测图，按评测批次组织）
  └── alpha/    # 色键提取并人工复核后的真值 alpha 图
  ```

---

## 6. 安装与运行方法

### 安装依赖

```bash
pip3 install -r eval/requirements.txt
```

### 查看帮助

```bash
python3 eval/evaluate.py --help
```

### 运行评测示例

```bash
# 评测模型 A（官方 MODNet ONNX）在 PPM-100 上
python3 eval/evaluate.py \
  --model ../matte-gg-assets/modnet_photographic_portrait_matting.onnx \
  --model-type modnet \
  --dataset datasets/ppm100 \
  --alpha-dir datasets/ppm100/matte \
  --output results/ppm100_modnet_fp32.csv

# 评测模型 B（HivisionIDPhotos hivision_modnet.onnx，仅本地对比）在 ID-Test 上
python3 eval/evaluate.py \
  --model ../matte-gg-assets/hivision_modnet.onnx \
  --model-type hivision \
  --dataset datasets/id_test \
  --output results/idtest_hivision_fp32.csv
```

### 输出产物

- **stdout**：格式化汇总指标表格（含 MSE、SAD、边缘带 MSE、换底合成误差总均值及白/蓝/红三底色分项）。
- **逐图明细 CSV**（默认 `./eval_result_<model-type>.csv` 或 `--output` 指定路径）：包含每张图的原图尺寸、推理尺寸、边缘带像素数及全部指标。
- **汇总 JSON**（与 CSV 同路径同名的 `.json`）：记录模型信息、预处理配置、全集均值与标准差、耗时及 Python/NumPy/Pillow/ONNX Runtime 版本，便于复现与归档至 `experiments.md`。
