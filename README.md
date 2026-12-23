# 🎮 Game Character Detection - YOLO

基于 Ultralytics YOLO 的游戏角色识别与区分系统，支持多版本目标检测训练、推理、实时屏幕检测。

---

## 目录

- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [环境配置](#环境配置)
- [数据准备](#数据准备)
  - [标注工具](#标注工具)
  - [从视频提取帧](#从视频提取帧)
  - [划分数据集](#划分数据集)
- [训练模型](#训练模型)
- [模型推理](#模型推理)
- [Rust 实时检测](#rust-实时检测)
- [实时屏幕检测](#实时屏幕检测)
- [图形界面](#图形界面)
- [常用命令](#常用命令)

---

## 快速开始

```bash
# 1. 创建 conda 环境
conda create -n yolo-game python=3.10 -y
conda activate yolo-game

# 2. 安装 PyTorch（CUDA 12.4）
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# 3. 安装依赖
pip install -r requirements.txt

# 4. 启动图形界面
python main.py gui
```

---

## 项目结构

```
game-collimation/
├── main.py                     # 项目统一入口
├── requirements.txt            # Python 依赖
│
├── config/
│   └── train_config.yaml       # 训练超参数配置
├── rust-overlay/               # Windows 原生截屏、推理和透明绘框
├── start-rust-screen.cmd       # 双击使用 best.pt，或拖入模型
│
├── data/
│   ├── dataset.yaml            # YOLO 数据集配置（类别名、路径）
│   ├── classes.txt             # 类别名列表（labelImg 自动读取）
│   ├── raw/                    # 原始数据
│   │   ├── images/             #   原始截图
│   │   └── labels/             #   原始 YOLO 标注
│   ├── processed/              # 中间处理数据
│   └── dataset/                # 划分后的训练/验证/测试集
│       ├── images/  {train,val,test}/
│       └── labels/  {train,val,test}/
│
├── src/
│   ├── train.py                # 训练脚本
│   ├── yolo_models.py          # YOLO 检测模型版本、规模和文件名
│   ├── predict.py              # 推理脚本（图片/视频/摄像头）
│   ├── screen_detect.py        # 实时屏幕检测（透明覆盖层）
│   ├── dataset.py              # 数据集管理工具
│   ├── utils.py                # 通用工具函数
│   ├── gui_app.py              # 图形界面
│   └── gui_theme.py            # 界面样式与图标
│
├── scripts/
│   ├── prepare_data.py         # 数据集划分 & 检查
│   ├── label_converter.py      # 标注格式转换（VOC/COCO → YOLO）
│   └── extract_frames.py       # 视频帧提取
│
├── models/                     # 模型权重文件
└── runs/                       # 训练/推理输出
    ├── train/                  #   训练结果
    ├── predict/                #   推理结果
    └── logs/                   #   训练日志
```

---

## 环境配置

### 依赖安装

```bash
pip install -r requirements.txt
```

主要依赖：

| 库 | 用途 |
|---|---|
| `ultralytics` | YOLO 训练推理 |
| `torch` / `torchvision` | 深度学习框架 |
| `opencv-python` | 图像视频处理 |
| `mss` | 屏幕截取（高性能） |
| `PyYAML` | 配置文件解析 |
| `matplotlib` | 训练图表 |

### 检查环境

```bash
python main.py env
```

---

## 数据准备

### 标注工具

推荐使用 **labelImg**：

```bash
pip install labelImg
labelImg
```

启动后配置：
1. **Open Dir** → 选择 `data/raw/images/`
2. **Change Save Dir** → 选择 `data/raw/labels/`
3. 点击 **PascalVOC** 切换为 **YOLO** 格式

快捷键：

| 按键 | 功能 |
|------|------|
| `W` | 创建标注框 |
| `A` / `D` | 上一张 / 下一张 |
| `Ctrl + S` | 保存 |
| `Ctrl + D` | 复制上一张的框 |
| `Del` | 删除选中框 |

`data/raw/labels/classes.txt` 会在标注时自动生成，文件内容会被 `prepare` 命令同步到 `dataset.yaml`。

### 从视频提取帧

录制游戏视频后提取标注帧：

```bash
# 每1秒提取1帧
python main.py extract --video gameplay.mp4

# 每0.5秒提取1帧
python main.py extract --video gameplay.mp4 --interval 0.5

# 均匀提取100帧
python main.py extract --video gameplay.mp4 --count 100
```

### 划分数据集

```bash
# 划分 train/val/test（同时同步类别到 dataset.yaml）
python main.py prepare

# 仅检查数据集
python main.py check
```

---

## 训练模型

### 选择 YOLO 版本

在「模型训练」页选择「YOLO 版本」和「模型规模」，下方的「模型文件」会同步更新。切换版本时会保留可用的规模。如果新版本没有该规模，则选用该版本最小的模型。

| 版本 | 可选规模 | 预训练权重示例 |
|------|----------|----------------|
| YOLOv5u | n、s、m、l、x | `yolov5nu.pt` |
| YOLOv8 | n、s、m、l、x | `yolov8n.pt` |
| YOLOv9 | t、s、m、c、e | `yolov9t.pt` |
| YOLOv10 | n、s、m、b、l、x | `yolov10n.pt` |
| YOLO11 | n、s、m、l、x | `yolo11n.pt` |
| YOLO12 | n、s、m、l、x | `yolo12n.pt` |
| YOLO26 | n、s、m、l、x | `yolo26n.pt` |

- 勾选「使用预训练权重」会优先使用项目根目录或 `models/` 下的同名权重。缺少权重时，Ultralytics 会在开始训练时将其下载到 `models/`。
- 取消勾选后，使用对应的内置 `.yaml` 结构从头训练。也可以点「浏览」选择自己的检测权重（如 `best.pt`）或模型结构文件。
- 启动 GUI 会读取默认训练配置。切换版本后点击「开始训练」会写回当前配置，并关闭旧模型的断点续训。要继续原来的训练，请保留原配置中的 `resume` 和检查点。

### 配置训练参数

编辑 [`config/train_config.yaml`](config/train_config.yaml)，关键参数：

| 参数 | 说明 | 建议值 |
|------|------|--------|
| `model` | 预训练权重或模型结构 | 默认 `yolov8n.pt`，也可填 `yolo26n.pt` 或 `yolo11s.yaml` |
| `epochs` | 训练轮数 | 数据少 200~300，数据多 80~100 |
| `batch` | 批大小 | 4GB 显存=4，8GB=8，12GB=16 |
| `imgsz` | 输入尺寸 | 1440p 游戏建议 960~1280 |
| `patience` | 早停耐心值 | 30（连续30轮不提升则停止） |
| `lr0` | 初始学习率 | 0.001 |

### 开始训练

```bash
# 使用默认配置训练
python main.py train

# 临时指定模型，覆盖配置中的模型和断点续训选项，配置文件保持原样
python main.py train --model yolo26n.pt
python main.py train --model yolo11s.yaml
python main.py train --model runs/train/game_char_train/weights/best.pt

# 在 GUI 中训练
python main.py gui
```

训练输出默认保存在 `runs/train/game_char_train/`。重复训练时目录名会自动追加序号，推理或屏幕检测时可按训练日志里的实际路径选择权重。
- `weights/best.pt` — 最佳模型
- `weights/last.pt` — 最后一轮模型
- `results.png` — 训练曲线图
- `confusion_matrix.png` — 混淆矩阵

---

## 模型推理

```bash
# 图片推理
python main.py predict --source test.jpg --show

# 视频推理并保存结果
python main.py predict --source video.mp4 --output result.mp4 --show

# 批量推理目录
python main.py predict --source data/test_images/

# 摄像头实时推理
python main.py predict --source 0 --show

# 使用自定义模型
python main.py predict --source test.jpg --model runs/train/game_char_train/weights/best.pt
```

参数说明：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `yolov8n.pt` | 模型权重路径 |
| `--source` | `0` | 推理源（图片/视频/目录/摄像头ID） |
| `--conf` | `0.25` | 置信度阈值 |
| `--output` | — | 输出路径 |
| `--show` | — | 弹窗显示结果 |

---

## Rust 实时检测

Windows x64 上可用 Rust 直接加载 ONNX 模型。选择可信的 Ultralytics 检测权重 .pt 时，程序调用 Python 导出 ONNX，再由 Rust 执行截屏、预处理、推理、后处理和绘框。缓存保存在工作目录的 `runs/onnx/` 中，按权重内容、输入尺寸和精度区分。原权重不会被覆盖。

### 启动与操作

构建好程序后，双击项目根目录的 `start-rust-screen.cmd` 就会加载 `runs/train/game_char_train/weights/best.pt`。将 .pt 或 .onnx 拖到该文件上可换模型。也可以双击 `rust-overlay/target/release/yolo-overlay.exe` 打开文件选择器，或在现有 GUI 的「屏幕检测」页选择「Rust · 自动测速」。

- 按 **F8** 暂停或继续。暂停时会清空方框。按 **F10** 或点击 GUI 的「停止」退出。
- 日志有目标但本机看不到框时，先停止检测，在「屏幕检测」页选择 Rust 引擎，点击「绘框自检」。选定的屏幕中央应出现 5 秒绿色测试框。自检不加载模型，也不采集画面。
- 覆盖窗口置顶、鼠标穿透，不抢游戏焦点。游戏使用窗口或无边框全屏模式时，系统可以正常合成覆盖窗口。独占全屏或禁止捕获的窗口可能无法显示或采集。
- 检测框被其他置顶窗口遮挡时，程序会自动恢复窗口层级。画面静止时也会响应系统重绘。默认将覆盖层排除在屏幕采集之外，以免模型重复识别检测框，截图和录屏中可能看不到框。
- 默认检测主屏幕，用 `--monitor 2` 选择第二块屏幕。显示模式切换后如程序退出，重新启动即可。
- DXGI 只处理桌面更新，静止画面下 FPS 会降低。日志中的处理耗时从取得新帧算到提交绘图，包含预处理、推理和后处理，不包含等待新帧或显示器呈现时间。

```powershell
# 单独测试主屏幕绘框
python main.py screen --test-overlay --monitor 1

# 自动预热和测速，选择推理耗时中位数最低的可用后端
python main.py screen --rust

# 指定 TensorRT RTX 和自定义权重。0 表示不主动限速
python main.py screen --rust --model runs/train/game_char_train/weights/best.pt --device rtx --fps 0

# 直接打开 ONNX，使用 DirectML。此路径无需 Python
.\rust-overlay\target\release\yolo-overlay.exe --model .\models\game.onnx --device dml

# 离线复测。每张图片重复 20 次，输出检测框与 P50、P95 耗时
.\rust-overlay\target\release\yolo-overlay.exe --model .\runs\train\game_char_train\weights\best.pt --image .\data\dataset\images\test --frames 20
```

| 选项 | 用法 |
|---|---|
| `--device` | auto 自动测速，rtx 为 TensorRT RTX，dml 为 DirectML，cpu 为 CPU |
| `--imgsz` | 默认长边 704，短边按屏幕比例对齐至 32 的倍数。固定尺寸的 ONNX 使用模型输入尺寸 |
| `--fp32` | .pt 导入时保留 FP32。默认优先 FP16，转换失败回退 FP32，指定 CPU 时使用 FP32 |
| `--conf` / `--iou` | 置信度阈值默认 0.25，同类别 NMS 的 IoU 阈值默认 0.45 |
| `--fps` / `--frames` | 限制每秒处理帧数或处理指定帧数后退出 |
| `--gdi` | 直接运行 exe 时强制使用兼容截屏方式。DXGI 不可用时也会自动切换 |

支持 Ultralytics YOLOv8、YOLO11 的常规检测输出和 YOLO26 的端到端检测输出。模型需为单输入、单输出，输入采用 FP32 或 FP16 的 NCHW 图像，batch 为 1。原始检测输出为 [1,4+类别数,N] 或其转置，已筛选的检测输出为 [1,N,6]，每行含 xyxy、置信度和类别编号。类别名取自 ONNX 元数据，缺失时显示编号。分割、姿态和旋转框模型暂未接入。

### 从源码构建

安装 Rust 1.92 或更新的 MSVC x64 工具链、Visual Studio C++ 构建工具和 Windows SDK。激活项目环境后执行下列命令。构建脚本会在程序旁记录 Python 解释器路径，方便双击导入 .pt，也可通过 `YOLO_PYTHON` 指定解释器。

```powershell
conda activate yolo-game
python -m pip install -r rust-overlay/requirements.txt
python scripts/rust_screen.py --build --rtx
```

无 RTX 显卡可以省略 `--rtx`。首次构建需联网下载 Rust 依赖和推理运行库。`--rtx` 额外下载 NVIDIA 的运行库并校验，保存在本项目的构建目录中。旧版 MSVC 遇到 `__std_find_first_of_trivial_pos_1` 链接错误时，给构建命令加上 `--compat-msvc`，在本项目使用微软 14.44 链接库。不要单独移动 exe 文件，它需要同目录的运行库。

仅处理 ONNX 时，可以直接使用 `cargo build --release --locked --manifest-path rust-overlay/Cargo.toml` 构建 DirectML 和 CPU 版本。单元测试命令为 `cargo test --release --locked --manifest-path rust-overlay/Cargo.toml`。在可交互的 Windows 桌面上，追加 `-- --include-ignored` 可同时验证检测框四条边的颜色、局部重绘、窗口恢复和清框。

---

## 实时屏幕检测

在游戏画面上叠加透明检测框，鼠标可穿透操作：

```bash
# 透明覆盖层模式（默认）
python main.py screen

# 窗口模式（调试用）
python main.py screen --window

# 自定义参数
python main.py screen --model best.pt --conf 0.4 --scale 0.5 --fps 60
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `yolov8n.pt` | 模型权重 |
| `--conf` | `0.25` | 置信度阈值 |
| `--scale` | `1.0` | 截图缩放（0.5=半分辨率加速） |
| `--fps` | `30` | 目标帧率上限 |
| `--monitor` | `1` | 显示器编号 |
| `--window` | — | 使用 OpenCV 窗口模式 |

按 **Esc** 退出。

---

## 图形界面

```bash
python main.py gui
```

通过左侧导航切换页面，也可以按 `Ctrl + Tab` 切到下一页，按 `Ctrl + Shift + Tab` 返回上一页。底部运行日志支持自动滚动、复制、清空和折叠。

| 页面 | 功能 |
|--------|------|
| **模型训练** | 选择 YOLO 版本、规模和预训练权重，或加载其他 YAML 配置。开始训练时会将表单参数写回该配置文件。点击「停止」后等待当前轮次结束 |
| **数据集** | 划分、检查和统计数据集，从视频提取帧到图像目录 |
| **模型推理** | 选择图片、视频或目录，指定输出目录。摄像头模式下按 Q 退出预览 |
| **屏幕检测** | 配置检测参数。装有可选 Rust 模块时，可切换引擎并执行绘框自检 |
| **运行环境** | 查看显卡、CUDA、Python、PyTorch、Ultralytics 和 OpenCV 信息 |
| **数据清理** | 预览清单并确认要清理的目录。`runs/` 包含训练权重和推理结果 |

---

## 常用命令

```bash
python main.py train                  # 训练模型
python main.py predict                # 模型推理
python main.py screen                 # 实时屏幕检测
python main.py prepare                # 划分数据集
python main.py check                  # 检查数据集
python main.py extract --video v.mp4  # 从视频提取帧
python main.py convert                # 标注格式转换
python main.py env                    # 检查运行环境
python main.py cleanup                # 清理缓存
python main.py gui                    # 启动图形界面
```

---

## 标注格式转换

支持 VOC XML 和 COCO JSON 转为 YOLO 格式：

```bash
# VOC XML → YOLO
python main.py convert --format voc2yolo \
    --label_dir data/voc_labels \
    --output data/raw/labels \
    --class_map '{"player":0,"enemy":1}'

# COCO JSON → YOLO
python main.py convert --format coco2yolo \
    --coco_json annotations.json \
    --output data/raw/labels
```

---

## 标注与训练完整流程

```
录制游戏视频 → 提取帧 → labelImg 标注 → 划分数据集 → 训练 → 推理/屏幕检测

  extract      labelImg    prepare       train      predict/screen
     ↓            ↓           ↓            ↓             ↓
  data/raw/   data/raw/   data/        runs/train/   实时检测框
  images/     labels/     dataset/     best.pt       覆盖在游戏上
```

---

## License

MIT
