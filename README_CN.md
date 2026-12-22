# NeDO Character Physics (`nedo-character-physics` v0.8.0)

> **AMD 本地解算预览（`v0.7.0` 起）**：仅针对 [安装指南](docs/amd_opencl_setup.md) 列出的 Windows 10 x64 + RX 6650 XT 配置，默认关闭；支持落地摩擦、Z/XY 弹性钉、逐笼重力、双域/统一归一化、特定缝线附着 CLI、帧边界暂停续算及已验证缓存手动重挂。其他显卡、系统和驱动未验证，NVIDIA CUDA 与 Colab 路线保持独立不受影响。

[English](README.md) | **简体中文**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Blender: 4.2 - 5.x](https://img.shields.io/badge/Blender-4.2%20--%205.x-orange.svg?logo=blender&logoColor=white)](blender_nedo/blender_manifest.toml)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![CI](https://github.com/sanjiayi314/nedo-character-physics/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sanjiayi314/nedo-character-physics/blob/main/notebooks/nedo_colab_worker.ipynb)

---

一个 Blender 插件：让带骨架角色的柔软部位（胸、臀）能晃动、被挤压、再弹回来；紧身或飘逸的衣服会压进去、滑过去。底层物理求解器来自上游 [`zhojyu/nedo`](https://github.com/zhojyu/nedo)（Apache-2.0）。

- **简易模式（`[简易 | 专业]`）**：一键自动识别角色与服装可用性分诊（自动标记 `需注意` / `不建议模拟` 服装）、一键准备（建笼/代理/清穿模/避笼自动固定/深度体检）、一键切仅模拟软体、无损拆分服装部件、内置测试动作与体检问题一键修复。
- **解剖级分层软体、无折痕软体笼与视口实时预览（`v0.8.0`）**：新增四场静息态组织分层（`均匀均质` / `自然柔软分层` / `解剖级分层肉感` / `紧致支撑分层`）、自动与纯手动选区全模式贴胸壁无折痕建笼（`0.000 mm` 左右镜像对称、紫色软体笼覆盖与编辑模式加选/橡皮擦画笔工具条），以及基于 WebGPU（`tinyNeDO v2` on D3D12 / Vulkan / Metal）的视口实时预览，支持播放动画、暂停拖骨骼并实时热调 `kPa`/阻尼/组织分布，满意后再离线烘焙。
- **人类与大语言模型 100% 功能对齐（38 个 `blender_nedo.api` 公开函数）**：面板中人类可执行的全部操作均提供确定性 JSON-first Python 接口（含 `describe_capabilities()` 能力自描述、微调选区、体检一键修复、实时预览启停与笼几何诊断），方便任意 LLM、MCP Server 与无头脚本零猜参数直接调用。
- **简单好调**：`kPa` 软硬滑块、软体阻尼滑块（稳态防乱颤）、左右对称同步，以及回放幅度滑块。
- **默认本地 GPU + 云端随时切换**：默认本地 GPU 解算（`LOCAL_SOLVE`，支持 NVIDIA CUDA 或实验性 Windows AMD OpenCL 预览），无强力本机显卡时可一键切换 Google Colab 免费/Pro GPU。
- 支持 Rigify、UE、MMD、VRoid、Mixamo、KKBP、FBX 骨架，Blender 4.2 LTS – 5.x。

---

## 演示

| 深酒红细织带深勒再松开 | 双环错峰解扣（`Cloth→Soft→Cloth` 间接地传力） |
| :---: | :---: |
| ![深酒红细织带深勒与回弹](docs/images/demo_strap_squeeze.gif) | ![双环错峰解扣双向耦合演示](docs/images/demo_double_ring.gif) |
| 窄织带横勒进胸部中部，压出明显凹槽与上下两瓣鼓肉；松开后迅速弹性回弹。 | 两圈互不接触的弹力带（间距 `>= 5.12 mm`）将 `2.5 kPa` 软体手臂深勒出 `14.41 / 12.25 mm` 凹槽与明显鼓肉；仅解开红环时，蓝环在软组织体积回弹驱动下向外弹开 `+1.192 mm`。 |

所有演示都是在 Google Colab NVIDIA GPU（A100 / L4 / T4）上真实解算的结果，没有加隐形推力。具体测量数字见 [技术细节](#技术细节)。

---

## Blender 面板

在 3D 视口按 **`N`** 打开 **`NeDO Physics`** 标签页。默认进入 **简易模式（4 张引导卡片）**，顶部支持一键切换 **`[ 简易 | 专业 ]`** 与 **`[ 中文 | English ]`**；界面内直接集成**紫色**软体笼与**青色**代理独立显隐、解剖级组织分布、编辑模式**微调画笔**以及 **`▶ 实时预览`**。

![NeDO Character Physics v0.8.0 中文简易模式面板](docs/images/ui_panel_zh.png)

---

## 安装指南

无需克隆仓库，支持 Windows / macOS / Linux 上的 **Blender 4.2 LTS – 5.x**。

1. 前往 [GitHub Releases](https://github.com/sanjiayi314/nedo-character-physics/releases) 下载最新版 `blender_nedo-0.8.0.zip`。
2. 在 Blender 中打开 **`编辑 > 偏好设置 > 获取扩展（Edit > Preferences > Get Extensions）`**，点击右上角下拉菜单选择 **`从磁盘安装...（Install from Disk...）`**，选中 `blender_nedo-0.8.0.zip`。
3. 或使用命令行一键安装并启用：

   - **Windows (PowerShell)**：
     ```powershell
     & "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe" --command extension install-file -r user_default --enable .\blender_nedo-0.8.0.zip
     ```
   - **macOS**：
     ```bash
     /Applications/Blender.app/Contents/MacOS/Blender --command extension install-file -r user_default --enable blender_nedo-0.8.0.zip
     ```
   - **Linux**：
     ```bash
     blender --command extension install-file -r user_default --enable blender_nedo-0.8.0.zip
     ```

---

## 快速上手 · 简易模式与四步专业工作流

第一次用？请看带图的 [新手教程](docs/GETTING_STARTED_CN.md)，一步步跑通第一次解算。

在 3D 视口按 **`N`** 打开侧边栏，切换到 **`NeDO Physics`** 面板；顶部可随时切换 **`[ 简易 | 专业 ]`** 与 **`[ 中文 | English ]`**：

### 简易模式 *（新手默认）*
1. **卡片 1 · 角色与测试动作**：点击 **`自动识别场景`** 自动选中身体并对候选衣服做可用性体检，可一键添加 **`跳跃`** / **`转身`** / **`慢跑`** 测试动作（完整保护原有 Action/Slot）。
2. **卡片 2 · 软硬、组织分层、一键准备与实时预览**：选择软硬预设（含 `极软 2 kPa` 至 `紧实 15 kPa`）或拖动 **`弹性 (kPa)`**（`1.0–100.0 kPa`），按需切换 **`组织分布`**（`均匀均质` / `自然柔软分层` / `解剖级分层肉感` / `紧致支撑分层`）并展开 **`高级组织微调`**，通过避笼 **`自动固定（Auto-Pin）`**（`+更多`/`-更少`/橙灰预览）配置服装固定点，再点击 **`一键准备`** 自动完成对称紫色软体笼 + 青色代理生成、清穿模、大纲眼睛安全隐藏辅助体并执行深度体检。需要补修软体范围时，可直接点 **`微调：胸部`** / **`微调：臀部`** 打开统一编辑模式画笔工具条（**`加选画笔 (+)` / `橡皮擦 (-)` / `左右镜像补齐`**）。建笼完成后直接在下方点击 **`▶ 实时预览`** 播动画、拖骨骼、实时热调参数；被标出需注意或不建议模拟的衣服会直接展示 **`拆分衣服部件`** 与 **`仅模拟软体`** 快捷入口。
3. **卡片 3 · 体检与开始解算**：设置帧范围、选择本地 GPU（默认，带一键打开 GPU 设置入口）或 Colab 直连，对体检列出的问题点右侧一键修复按钮，再点击 **`开始解算`**。
4. **卡片 4 · 回放预览与一键导片**：时间轴 60 fps 拖动预览，无损调节 **`软体回放幅度`**，一键布置预览机位（全身/半身/特写）并导出 Workbench H.264 `.mp4` 或 Alembic / USD 烘焙缓存。

### 专业模式 *（完整四步精细控制）*

1. **Step 1 · 身体、碰撞范围与软体区域**：
   - 选择角色身体网格，选定软硬预设（`极软 2 kPa` – `紧实 15 kPa`）或拖动 **`弹性 (kPa)`** 滑块（`1.0–100.0 kPa`），选择 **`组织分布`**（`均匀均质` / `自然柔软分层` / `解剖级分层肉感` / `紧致支撑分层`），点击 **`一键自动生成软体笼`**（或点 **`微调：胸部` / `微调：臀部`** 在编辑模式用 **`加选画笔 (+)` / `橡皮擦 (-)` / `左右镜像补齐`** 微调选区）。仅当需要裁剪或偏置水密代理碰撞体时，再展开 **`高级：自定义碰撞体范围`**（全身 / 躯干与手臂 / 包含或排除顶点组 / 身高区间 / `-5..+10 mm`）。
   - 可针对单个软体区域微调参数（默认开启 **`左右镜像同步`**），并通过 **`软体笼 (紫)`** 与 **`碰撞代理 (青)`** 独立控制显隐。
2. **Step 2 · 服装布料与清穿模**：
   - 将服装网格加入 **布料列表（Cloth Items）**，指定可选固定顶点组 `Pin`（留空即可解算 0-Pin 自由落布）与分件布料参数；若存在 T 型非流形接缝可点击 **`修复非流形接缝`**（完整保留形态键与 UV），再点击 **`一键清理布料静息穿模`** 确保初始帧零穿插。
3. **Step 3 · 选择算力后端**：
   - 按需选择 **Colab 一键直连（GPUDock）**、**Google Drive / 本地文件夹同步** 或 **本地 NVIDIA CUDA 直算**，并点击对应的连接/环境检测按钮（真实 NeDO 物理需要 NVIDIA CUDA 与权重；若本机无 N 卡或缺少权重，本地直算会直接拦截并引导切换至 Colab 直连，不再静默产出假结果）。
4. **Step 4 · 体检、求解、回放与导出**：
   - 点击 **`运行导出前体检`** 核验角色尺寸（半身胸像 `[0.20, 1.2) m` 仅提示警告不阻塞）、代理水密性与布料流形质量。
   - 点击 **`开始解算`**；求解完成后插件自动通过 SHA-256 校验并挂载 `MESH_CACHE`（`.pc2`）修改器（自动排在骨骼后变形修改器之后并保留导出 `frame_start`）。
   - 时间轴流畅 60 fps 预览，拖动 **`软体回放幅度`** 滑块（`0.0–1.0`）无损微调幅度；需要导入 Unreal Engine / Unity / Maya / Houdini 时，直接点击 **`导出 Alembic (.abc)`** 或 **`导出 USD (.usd)`** 一键导出烘焙动画。

---

## 算力后端与实时预览环境配置

| 模式 | 适用场景 | 硬件支持 | 前置依赖 |
| --- | --- | --- | --- |
| **视口实时预览（`WebGPU / tinyNeDO v2`）** | 离线烘焙前实时播放动画、暂停拖骨骼、热调 `kPa`/阻尼/组织分层 | **任意现代显卡**（NVIDIA / AMD / Apple Silicon，自动选 D3D12 / Vulkan / Metal） | 独立虚拟环境执行 `pip install wgpu numpy scipy`（着色器与 45 KB 权重已内置 zip） |
| **本地 NVIDIA CUDA（`LOCAL_SOLVE`，默认）** | 本机完整 `布料 ↔ 软体` 双向耦合离线高精烘焙 | 本机 NVIDIA CUDA 独显 | Python 3.11+、CUDA `torch`、`scipy`、`numpy`、`wildmeshing`/`pytetwild`、上游 `nedo`、`warp-lang` 与 `.pt` 权重 |
| **Colab 一键直连（`GPUDOCK_DIRECT`）** | 本机算力不足时在 Blender 内一键排队 Colab L4/A100/T4 完成全流程烘焙并自动释放 | Google Colab NVIDIA GPU | 已完成 Colab 登录的本机 `gpudock-core` Python 环境 |
| **文件夹 / Drive 同步（`FOLDER_SYNC`）** | 希望直接在浏览器跑 Colab Notebook 或对接共享目录算力节点 | Google Colab / 远端 CUDA 显卡 | [`notebooks/nedo_colab_worker.ipynb`](notebooks/nedo_colab_worker.ipynb) + 本地同步目录 |
| **实验性 AMD OpenCL（`v0.7.0`，默认关闭）** | 可选本机离线耦合解算 *（不影响 CUDA 与 Colab 路线）* | **仅限 Windows 10 x64 + RX 6650 XT** | 独立审查的本地运行环境，详见 [AMD OpenCL 安装指南](docs/amd_opencl_setup.md) |

> **偏好设置路径说明**：插件偏好设置中的所有 Python 路径默认留空，只需配置你实际使用的那一项——**NVIDIA CUDA 用户**保持计算设备为 `AUTO / CUDA` 即可（无需勾选或填写 AMD OpenCL 路径，不受 AMD 预览配置影响）；**Colab 直连用户**只需配置 `gpudock`（留空亦可自动探测）；**视口实时预览**只需一个独立轻量虚拟环境执行 `pip install wgpu numpy scipy`（NVIDIA / AMD / Apple Silicon 通用）。

### 1. 本地 NVIDIA CUDA 直算（`LOCAL_SOLVE`）

```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate

pip install -e ".[solver,meshing]"
```

在 Blender `偏好设置 > 插件 > NeDO Character Physics > 本地 NVIDIA CUDA 解算设置` 中指定本地 Python 路径（留空则自动探测），回到面板 Step 3 点击 **`检测本地环境`** 即可确认就绪状态。真实 NeDO 耦合物理依赖 NVIDIA CUDA 与预训练 `.pt` 权重；若本机缺少 CUDA 或权重，插件将明确拦截并引导切换至 **Colab 一键直连（`GPUDOCK_DIRECT`）** 或 **文件夹同步（`FOLDER_SYNC`）**，避免静默产出假动画。

### 2. Colab 一键直连（`GPUDOCK_DIRECT`）

在独立的本地虚拟环境中安装并完成 `gpudock-core` 的 Colab OAuth 登录。在 Blender 偏好设置中填写（或留空自动探测）`gpudock` Python 路径，在面板 Step 3 点击 **`检测 GPUDock`** 后即可一键提交求解。桥接器会自动排队 `L4,A100,T4`，实时同步进度，并在 `finally:` 中无条件释放 GPU。

### 3. Google Drive / 文件夹同步（`FOLDER_SYNC`）

1. 在 Google Colab 打开 [`notebooks/nedo_colab_worker.ipynb`](notebooks/nedo_colab_worker.ipynb)（支持 **NVIDIA L4**、**A100** 或 **T4**）。
2. 依次运行 **Cell 1**（创建隔离 `micromamba` `nedo` 环境，首次打包缓存到 Drive 后二次启动仅需 ~20 秒）、**Cell 2**（拉取官方 [`zhojyu/nedo`](https://github.com/zhojyu/nedo) 与官方权重 `checkpoints/2026-12-05.pt` 并同步 `nedo-character-physics`）、可选 **Cell 3**（M0/M1a/M1b GPU 验收），以及 **Cell 4**（启动 `worker.folder_watcher`）。
3. 在 Blender 偏好设置中将同步目录指向本地映射的 Drive 路径（如 `G:\My Drive\nedo_sync` 或 `~/Google Drive/My Drive/nedo_sync`）。

### 4. 视口实时预览 GPU 环境（`tinyNeDO v2` WebGPU：D3D12 / Vulkan / Metal）

实时视口预览运行在独立的外部 Python 虚拟环境中，不污染 Blender 内置 Python。只需执行一次预编译 wheel 安装：

```bash
python -m venv .venv_live
# Windows (PowerShell): .\.venv_live\Scripts\Activate.ps1
# Linux / macOS: source .venv_live/bin/activate

pip install wgpu numpy scipy
```

在 Blender `偏好设置 > 插件 > NeDO Character Physics > 实时视口预览 GPU（WebGPU / tinyNeDO v2）` 中将 **实时预览 Python 路径** 指向 `.venv_live\Scripts\python.exe`（或 `.venv_live/bin/python`），保持 **实时预览图形后端** 为 **`自动选择 (推荐)`**（Windows AMD 自动优先 **D3D12**，NVIDIA/Linux 使用 **Vulkan**，macOS 使用 **Metal**），并点击 **`检测实时预览 GPU`**。随后在简易卡片 2 或专业 Step 3 点击 **`▶ 实时预览`**，即可在视口播放动画、暂停拖骨骼、实时热调 `kPa`/阻尼/组织分布，满意后直接点击 **`开始解算`** 跑完整离线耦合烘焙。

---

## AI 代理与无头自动化接口（`blender_nedo.api`）

Blender 面板中人类可执行的所有操作，均已同步封装为 **38 个** 确定性 JSON-first Python 公开函数（`blender_nedo.api`），支持 Claude / Codex / Gemini、Blender MCP Server 与自动化脚本直接调用。完整契约见 [`docs/AI_AGENT_GUIDE.md`](docs/AI_AGENT_GUIDE.md)。

```python
import bl_ext.user_default.blender_nedo as nedo

caps = nedo.api.describe_capabilities()  # 自描述能力清单与参数契约（38 个函数）
report = nedo.api.setup_character(soft_mode="BUST_AUTO", young_kpa=4.0, tissue_preset="ANATOMICAL_LAYERED")
diag = nedo.api.inspect_soft_cage_diagnostics()
```

---

## 当前能力边界与注意事项

- **视口实时预览（`v0.8.0`）** 当前聚焦**软体 + 动态骨架 Pin + 骨骼胶囊体碰撞**，用于快速定调软硬手感与回弹；完整 **`布料 ↔ 软体` 双向耦合**仍由离线解算管线负责。
- **实验性 Windows AMD OpenCL 离线解算**仅面向 Windows 10 x64 + RX 6650 XT 且默认关闭，不影响 NVIDIA CUDA 或 Colab；在 Blender 5.4 Alpha 下运行长时间重负载 OpenCL 解算时，建议将 Blender 视口后端切为 OpenGL 以避免 Vulkan TDR 触发显卡掉驱动。
- **上游预训练权重**（`checkpoints/2026-12-05.pt`，仅离线 CUDA/Colab 耦合解算需要）不随插件压缩包分发，按文档直接从 [`zhojyu/nedo`](https://github.com/zhojyu/nedo) 获取。

---

## 技术细节

以下内容面向想看测量数字、内部实现，或想自己构建和测试的读者。

### 四联管线展示

![NeDO Character Physics 真实 Colab GPU 四联展示](docs/images/showcase_pipeline.png)

*上图：真实 **Google Colab NVIDIA GPU（A100 / L4）** 纯物理四联管线展示（`docs/images/showcase_pipeline.png`，`0` 隐形外力、`soft_external_accel=None`、无后置 `SOLIDIFY`），基于 Blender Studio 官方 **CC0 1.0** `GEO-body_female_realistic` 裁切而成的 100% 静止水密哑光石膏胸像（`0` 骨骼动画，`scripts/build_torso_interaction_demo.py` + `scripts/render_torso_demos.py`）：依次呈现贴肤紧身软体笼与凹陷代理、深酒红细织带勒陷与上下鼓肉、松带弹性回弹，以及 0-Pin 自由落巾撞击对比。*

### 真实 Colab NVIDIA GPU 纯物理双向耦合演示（`0` 隐形外力）

| Demo A · 纯 `Cloth→Soft→Cloth` 深酒红细织带勒陷与上下双鼓 | Demo B · 双环错峰解扣（`Cloth→Soft→Cloth` 软组织间接反向传力） |
| :---: | :---: |
| **90 帧（动图 `F01–F73`）· `7.5 kPa`（`ν=0.475`、`damping=14.0/s`）· `12` 后系带固定点（`98.55%` 自由）· `0` 外力**<br>纯靠后系带直线拉紧释放（`2.6 cm` 深酒红细织带、`stretch_scale=420`、`friction=0.64`）配合 240 Hz 逐子步粘弹阻尼：峰值勒压（`F51`）在胸峰中部平稳压出深邃水平凹槽 **`indent = -21.55 mm`**（`max = 28.73 mm`、`RMS = 12.36 mm`，保持期抖动 `< 0.05 mm`），清晰挤出上下两瓣软肉（**`upper_bulge = +3.34 mm`**、**`lower_bulge = +7.12 mm`**）；释放后柔和单次回弹 **`+16.43 mm`**（`F58`）即稳稳静止，无持续乱颤。**`0`** 布-四面体/布-布穿插、**`0.0 mm`** 身体穿透、**`0.0 mm`** 固定点漂移（全 90 帧 `min_sd = +2.21 mm`）。 | **120 帧（960 子步）· Colab T4 `gpu_nedo` · `2.5 kPa` · `shrink_ratio=0.72` + `seam_open_frame` · `0` 外力**<br>三组严格对照（刚体 / 软体耦合 / 保持对照，同网格同权重）：红环（勒陷 `14.41 mm`）与蓝环（勒陷 `12.25 mm`，中点 `11.55 mm`）全 960 子步最小间距 **`>= 5.12 mm`**（大于 `2× contact_radius = 3.0 mm`，零直接接触）。`F55` 仅解开红环时，未触碰的蓝环于 `F56` 被回弹软组织向外顶出 **`+1.192 mm`**（保持对照波动仅 `0.089 mm`，信噪比 `13.4×`）；`F85` 蓝环解开后软体残余位移平滑归零至 **`0.008 mm`**。 |

---

## `v0.8.0` 核心亮点

- **解剖级异质软体组织场（`nedo_hybrid/tissue_field.py`、`runner.py`、`blender_nedo/properties.py`、`exporter.py`、`ui.py`、`api.py`）**：
  - 在严格 SO(3) 旋转不变局部几何坐标中（自动锚定求值脊柱向上轴）合成四组连续静息态空间影响场——胸壁基底过渡场、表层皮下脂肪场、内部核心场与上部悬韧带支撑场，经对数空间混合、共享面邻接平滑（相邻刚度跳变 `<= 1.8×`）、粗网格自动衰减与体积加权归一化（保持 `vol_mean_scale = 1.0` 与总质量守恒，`density ∈ [920, 1060] kg/m³`），在保留 `kPa` 整体软硬语义的同时消除均质“果冻感”。
  - 提供 4 套预设（**`均匀均质`** 默认 `0`，100% 兼容旧 `.blend` 场景；**`自然柔软分层`**、**`解剖级分层肉感`**、**`紧致支撑分层`**）与 3 个折叠 **`高级组织微调`** 滑块（**`表层柔软度`**、**`核心紧实度`**、**`上部悬韧带支撑`**），支持按 `target_body_obj` 隔离的左右镜像同步。
  - 在 `lame_shift=True` 下严格解耦真实质量 `vertex_mass` 与有效弹性体积 `V_eff = s_i · V_i`，零修改 `amd_opencl/runtime/`（SHA-256 锁定清单零变更，RX 6650 XT 实测对比精确 FP64 最大相对 L2 误差 `2.769e-05`），在 CUDA、CPU、WebGPU 与 AMD OpenCL 上保持统一物理语义。
- **视口实时互动预览（`blender_nedo/live_preview.py`、`nedo_hybrid/live_protocol.py`、`nedo_hybrid/live_assets/`、`worker/live_preview_worker.py`）**：
  - 由独立常驻 WebGPU Worker（基于 Apache-2.0 协议引入 [`wrong-nebula/tinyNeDO`](https://github.com/wrong-nebula/tinyNeDO) 固定提交 `4add69b0a58375a8cace0a77036ca5d99e071dfa` 的 WGSL 计算着色器与 45 KB FP32 权重）驱动，经跨 Python 版本零 pickle 双缓冲共享内存（`NDLP` v1）+ 鉴权本地环回 TCP JSONL 与 Blender 通信，单进程仅持有一个常驻 `GPUDevice` 并支持多笼合批步进与 NaN/翻转自动安全恢复。
  - 与离线烘焙共享四面体网格制备（`tet_builder.build_soft_body_tets` + 静息几何 SHA-256 热缓存 `.npz`）、`lame_parameters(..., lame_shift=True)`、`compute_tissue_field(...)`、最多 10 根骨骼驱动解剖胶囊碰撞体、Kabsch 胸壁刚性帧 Pin 追踪以及多笼 `relative_damping.wgsl` 相对阻尼；支持时间轴播放、暂停拖骨骼与实时热更新 `kPa`/阻尼/密度/重力比例/组织分布。*（首版实时预览聚焦软体 + 动态骨架 Pin + 胶囊体碰撞；完整软布双向耦合保持在离线烘焙管线中。）*
  - 非破坏性临时预览网格（`_NeDO_LivePreview_<body_name>`，`hide_render = True`，大纲眼睛 `hide_set(True)` 保持骨架 Depsgraph 实时活跃，Blender 5.4 `attributes["position"]` 高速刷新并兼容 4.2、`depsgraph_update_post` 防递归过滤），确保在 `停止预览`、`Esc`、撤销（`Undo`）、渲染、读档、卸载插件、启动正式烘焙或 Worker 崩溃时 100% 零残留还原。
  - **RX 6650 XT D3D12 实测一致性与帧率**：对照精确 FP64 SNH 隐式欧拉基准全面通过门禁（`UNIFORM` 静息下垂差 `0.24%`、主频差 `1.12%`、首波回弹差 `0.26%`、动态 RMS `0.101% L`；`ANATOMICAL_LAYERED` 静息下垂差 `0.10%`、主频差 `1.85%`、首波回弹差 `0.15%`、动态 RMS `0.111% L`，`0` 翻转、`0` NaN）。1,024 顶点 / 4,550 四面体 6:1 软体笼 + 8 胶囊体在 D3D12 `2x8` 下 Worker `P50 = 3.06 ms / P95 = 3.49 ms`（比未改动的 OpenCL Resident `39.67 ms` 快 `13.0×`，比 AMD Vulkan FP32 `21.64 ms` 快 `7.1×`）；31,324 顶点角色在 Blender 5.4 `attributes["position"]` 主线程刷新耗时仅 `P50 = 1.13 ms / P95 = 2.14 ms`。
- **全模式无折痕软体笼、紫色辅助覆盖与手动笔刷/橡皮擦交互（`blender_nedo/soft_cage_builder.py`、`express_tools.py`、`ui.py`、`operators.py`）**：
  - 镜像对建笼实现 `0.000 mm` 左右对称并消除乳沟漏选；基于局部代理外法线的贴胸壁 Pin 重构彻底禁止前侧/外侧皮肤被误钉（`outer_front_pin_count = 0`，全模式 `pin_y_min` 后移至胸壁，其中 `FOOTPRINT_REMESH` 后移 `+17.8 mm`）；真 3D 边界距离 + `BVHTree` 表面防贴死 + 8 轮受约束拉普拉斯平滑与手动选区 `feather_rings=4` 余弦羽化联合消除自动与纯手动选区的侧面塌陷折痕（`max_skin_outside_mm = 0.0`、`max_1ring_weight_jump <= 0.237`）。
  - 软体笼永久采用**紫色**显示（与编辑模式橙色选中、青色代理彻底区分），进入身体编辑模式自动暂停叠加；统一提供编辑模式 **`加选画笔 (+)` / `橡皮擦 (-)` / `笔刷大小` / `清空` / `左右镜像补齐`** 工具条及 **`微调：胸部` / `微调：臀部`** 入口；新增 **`极软 2 kPa`** 预设（滑块下限 `1.0 kPa`）、时长自适应测试动作（`<= 1.5 g`）以及体检警告完整自动折行（零 `...` 截断）。
- **人类与大语言模型 100% 功能对齐（`blender_nedo/api.py`、[`docs/AI_AGENT_GUIDE.md`](docs/AI_AGENT_GUIDE.md)）**：
  - 显式导出 **38 个** 确定性 JSON-first 公开函数，新增能力自描述 `describe_capabilities()`、`refine_soft_region()`、`enter_manual_selection()`、`exit_manual_selection()`、`set_helper_visibility()`、`run_preflight()`、`fix_all_preflight_issues()`、`soft_body_only()`、`configure_solver()`、`check_environment()`（递归密钥脱敏）、`inspect_soft_cage_diagnostics()` 与全算子结构化 JSON 报告。
- **单包 `.zip` 独立安装**：直接下载 `blender_nedo-0.8.0.zip` 安装至 Blender 4.2 LTS – 5.x（内置 `_bundled_runtime/` 含 `live_preview_worker.py` 与 Apache-2.0 `tinyNeDO v2` 资产，无需克隆代码仓库）。

### 往期里程碑（`v0.4` – `v0.7`）

各版本完整技术变更与验证记录见 [`CHANGELOG.md`](CHANGELOG.md)：

| 版本 | 核心能力 |
| --- | --- |
| **`v0.7.0`** | 实验性 Windows AMD OpenCL 功能对齐：布料落地摩擦、分轴弹性钉与脱锚、分笼重力补偿、可选双域/统一归一化、CLI 帧边界断点续算、特定缝线附着输入及已验证缓存手动重挂。 |
| **`v0.6.2`** | 简易模式（`[简易 \| 专业]`）、服装体检分诊（`需注意`/`不建议模拟`）、避笼自动固定 Auto-Pin、无损拆衣部件、仅模拟软体降级、内置测试动作、快速 MP4 预览、根治 `hide_viewport` 代理冻结，并将默认后端切换为 `LOCAL_SOLVE`。 |
| **`v0.6.0` – `v0.6.1`** | 局部足迹凹陷（`FOOTPRINT_REMESH`）、Kabsch 刚性帧 Pin、分笼重力补偿、跨布料可断缝合、薄层跟随、五门本地深度预检、Colab 断线续连与首批 RX 6650 XT OpenCL 预览。 |
| **`v0.5.0`** | 分笼多域归一化（`K = 1 + S`）、短四面体接触过滤、布料收缩（`shrink_ratio`）与指定帧解缝、KKT 地面接触、锚点相对阻尼及 `4.08×` 稀疏目标传输。 |
| **`v0.4.x`** | `DualDomainOptimizer` + float32 下溢保护、贴肤软体笼（`0` 笼外点、`2.8–3.1 mm` 前悬）、5 种水密代理范围、Rigify/UE4/MMD/VRoid/Mixamo/KKBP 多骨架支持、Alembic/USD 导出与单包独立安装。 |

### 真实 Colab NVIDIA A100 GPU 同勒压刚度梯度对照（`刚体 0.0 mm` / `偏软 7.5 kPa: -21.6 mm` / `偏硬 22.0 kPa: -11.2 mm`）

![真实 Colab NVIDIA A100 GPU 刚体与 7.5 kPa / 22.0 kPa 深酒红细织带勒压对照](docs/images/stiffness_comparison.png)

*在同一静止哑光石膏胸像上执行完全相同的 90 帧后系带深酒红细织带勒压动作（`F51`，`0` 隐形外力，逐子步原生阻尼 `damping_rate = 14.0/s`），并在 **Google Colab NVIDIA A100 GPU** 上完成三组对照求解（全组 **`0`** 布-四面体/布-布穿插、**`0.0 mm`** 身体穿透深度）：*

| 求解作业（`90` 帧，`F51`，Colab A100 GPU） | 软体刚度 | 胸峰勒陷深度 | 软体峰值位移 | 软体 RMS | 穿插数 / 身体穿透 |
| --- | --- | --- | --- | --- | --- |
| **`torso_strap_rigid`**（刚体对照） | — *（刚体）* | **`0.00 mm`** | `0.00 mm` | `0.00 mm` | `0`（`min_sd = +1.71 mm`） / `0.0 mm` |
| **`torso_strap_75kpa`**（偏软深酒红织带勒陷） | `7.5 kPa` | **`-21.55 mm`** | `28.73 mm` | `12.36 mm` | `0`（`min_sd = +2.21 mm`） / `0.0 mm` |
| **`torso_strap_22kpa`**（偏硬深酒红织带勒陷） | `22.0 kPa` | **`-11.20 mm`** | `17.82 mm` | `7.01 mm` | `0`（`min_sd = +2.51 mm`） / `0.0 mm` |

*在完全相同的纯布料拉紧力下，软组织勒陷深度随有界 `kPa` 刚度呈清晰单调梯度：`刚体 0.0 mm` < `偏硬 22.0 kPa (-11.20 mm)` < `偏软 7.5 kPa (-21.55 mm)`。*

---

## 定位对比与相关项目

GitHub 社区已有多个优秀的 NeDO 或布料模拟项目。**`nedo-character-physics`** 专注于**带骨架角色的解剖级软组织 + 服装双向耦合**，将一键无折痕预处理、跨显卡 WebGPU 视口实时预览、38 函数 LLM API 对齐与灵活的本地/云端离线烘焙整合成完整工作流。

| 项目 | 核心定位与优势 | 算力后端 | 带骨架角色一键预处理（建笼 / 代理 / 静息清穿模） |
| --- | --- | --- | --- |
| [`zhojyu/nedo`](https://github.com/zhojyu/nedo) | 上游研究框架与预训练 `LearnedOptimizer` 权重（Apache-2.0） | PyTorch + NVIDIA Warp (CUDA) | 底层物理研究仓库（无 Blender 插件） |
| [`Ni-zav/nedo-blender`](https://github.com/Ni-zav/nedo-blender) | 零依赖通用布料与软体求解器，自带原生 C99 多线程 CPU 内核、视口回放与撕裂 | 本机 CPU（C99 / NumPy，免装 PyTorch） | 通用物理引擎，需用户自行准备网格 |
| [`LUKE-hyungjin/newton-blender`](https://github.com/LUKE-hyungjin/newton-blender) | 对接 NeDO + Newton 双求解器，支持视口 Live 实时拖动碰撞体 | 本机 Apple Metal / NVIDIA WSL2 | 当前侧重布料与碰撞体（软体规划中） |
| [`tsist/blender-garment-pattern-workflow`](https://github.com/tsist/blender-garment-pattern-workflow) | 2D 毫米服装打板 CAD、AAMA/ASTM DXF 互通、28 款面料、拉链与分步装衣 | 本机 NVIDIA Warp GPU | 服装制版 CAD 工作台 |
| **`nedo-character-physics`（本项目）** | **带骨架角色解剖级分层软体 + 紧身/飘逸服装双向耦合**，支持 WebGPU 视口实时预览、简易模式与 38 函数 AI 代理接口 | **实时预览：WebGPU（N/A/Apple 全平台）** · **离线烘焙：本地 CUDA、Colab 直连、云盘同步与可选 RX 6650 XT OpenCL** | **全流程一键自动完成**：左右镜像无折痕软体笼（自动 + 手动画笔/橡皮擦）、5 范围无折叠代理、避笼 Auto-Pin 与静息清穿模 |

---

## 零版权可复现展示脚本体验

既可零联网生成 100% Apache-2.0 程序化绑定展示角色（`scripts/generate_demo_character.py`），也可一键复现上述 **静态 CC0 石膏胸像 + 丝绸束带勒压 / 0-Pin 自由落巾** 场景（`scripts/build_torso_interaction_demo.py`）：

- **Windows (PowerShell)**：
  ```powershell
  $BLENDER = "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"

  # 零联网 Apache-2.0 程序化角色 + 自动 NeDO 配置
  & $BLENDER --background --factory-startup --python-exit-code 1 `
    --python scripts\generate_demo_character.py -- `
    --output .\showcase_character.blend --run-nedo-setup

  # 静态 CC0 石膏胸像 + 丝绸束带勒压 / 0-Pin 落巾演示场景
  & $BLENDER --background --factory-startup --python-exit-code 1 `
    --python scripts\build_torso_interaction_demo.py -- `
    --mode strap_squeeze --output .\torso_strap_55kpa.blend
  ```
- **Linux / macOS**：
  ```bash
  blender --background --factory-startup --python-exit-code 1 \
    --python scripts/generate_demo_character.py -- \
    --output ./showcase_character.blend --run-nedo-setup

  blender --background --factory-startup --python-exit-code 1 \
    --python scripts/build_torso_interaction_demo.py -- \
    --mode strap_squeeze --output ./torso_strap_55kpa.blend
  ```

---

## 从源码构建

```bash
git clone https://github.com/sanjiayi314/nedo-character-physics.git
cd nedo-character-physics

# 构建内置 _bundled_runtime 的独立发布包到 dist/
python scripts/build_release.py --output-dir dist

# 可选：调用本机 Blender 执行官方 extension validate + build
python scripts/build_release.py --output-dir dist --blender /path/to/blender
```

随后通过偏好设置或 `--command extension install-file` 安装 `dist/blender_nedo-0.8.0.zip`。

---

## 目录结构

```text
nedo-character-physics/
├── blender_nedo/                  # 零外部依赖 Blender 4.2–5.x 扩展插件（内部扩展 ID: blender_nedo）
│   ├── blender_manifest.toml      # 扩展清单（v0.8.0, blender_version_min = "4.2.0"）
│   ├── properties.py              # 场景与软体属性（简易/专业、kPa、组织分层与实时预览状态）
│   ├── ui.py / i18n.py            # 简易模式、编辑模式笔刷工具条与四步专业中英双语 N-Panel
│   ├── express_tools.py           # 自动识别分诊、紫色辅助覆盖、避笼 Auto-Pin、拆部件、动作与 MP4
│   ├── live_preview.py            # Blender 4.2–5.x 非破坏性视口实时预览控制器与零残留清理
│   ├── amd_opencl_client.py / amd_rebind.py  # 可选 AMD OpenCL 硬件探测与已验证缓存手动重挂
│   ├── operators.py               # 一键准备、实时预览算子、笔刷选区、一键修复、求解与导出
│   ├── soft_cage_builder.py       # 无折痕镜像对与手动羽化软体笼 + 几何诊断 + 清穿模
│   ├── proxy_collider.py          # 5 种范围水密代理碰撞体（重网格前偏置、自动封口与累加凹陷）
│   ├── bake_exporter.py           # Step 4 一键 Alembic (.abc) / USD (.usd) 烘焙缓存导出
│   ├── cloth_controls.py          # 分件布料收缩、指定帧解缝与地面接触界面/导出控制
│   ├── deep_preflight.py          # 五门本地深度预检（下垂、偏离、基底拉伸、钉点净空、静息相交）
│   ├── garment_transfer.py        # k-NN IDW 薄层跟随 PC2、外带勒痕凹槽与 C2 双三次升采样
│   ├── sparse_transport.py        # 活跃软体目标稀疏打包与 .sparse.pc2 无损还原导入
│   ├── api.py                     # 38 个确定性 JSON-first 公开接口（人类与 LLM 100% 功能对齐）
│   ├── gpudock_client.py          # 内置运行时探测 + 本地 CUDA / GPUDock 子进程客户端
│   ├── exporter.py / importer.py  # 导出前体检、job.npz 打包与 SHA-256 校验 PC2 回灌
├── nedo_hybrid/                   # 四面体软体 + 布料混合耦合求解核心库
│   ├── coords.py / pc2.py         # Z-up <-> Y-up 坐标变换与纯 NumPy .pc2 读写
│   ├── manifest.py / sanitizer.py # SHA-256 清单、无 pickle NPZ 与无损网格清洗
│   ├── tet_builder.py             # wildmeshing/pytetwild 四面体化与重心蒙皮
│   ├── tissue_field.py            # 纯 NumPy 四场解剖级分层刚度与密度场生成器
│   ├── broadphase_budget.py       # 常驻 OpenCL 宽相位自适应查询半径安全预算
│   ├── native_checkpoint.py / native_attachment_input.py  # OpenCL 断点续算与特定缝线附着 CLI 输入
│   ├── live_protocol.py           # 零 pickle NDLP v1 共享内存 + TCP JSONL 实时预览通信协议
│   ├── live_assets/               # Apache-2.0 tinyNeDO v2 WGSL 着色器、45 KB 权重与 NOTICE
│   ├── hybrid_model.py            # HybridModelBuilder ([Cloth|Tet])、Morton 重排与短四面体过滤
│   ├── hybrid_solver.py           # 分笼/双域归一化优化器、HybridSolver、预卷与断点检查点
│   ├── cloth_controls.py          # 静息边长收缩、指定帧解缝与 KKT 地面接触能量封装
│   ├── relative_damping.py        # Tikhonov 稳定的锚点相对软体粘弹阻尼
│   ├── soft_gravity.py            # NeDO Y-up 分笼软体重力补偿能量封装
│   ├── stability.py / baseline.py # CageMonitor、运动学基底翻转分离、失效快照与基准锁
│   ├── dynamic_pins.py / sparse_transport.py  # 定时脱锚与稀疏目标编解码器
│   └── runner.py                  # 端到端作业入口（GPU NeDO + soft_external_accel + 0-pin + mock-solve）
├── worker/
│   ├── live_preview_worker.py     # 独立常驻 WebGPU（tinyNeDO v2 D3D12/Vulkan/Metal）实时预览 Worker
│   ├── local_runner.py            # 本地 NVIDIA CUDA 直算桥接脚本（无 CUDA/权重直接拦截）
│   ├── opencl_runner.py           # 实验性 Windows AMD OpenCL 本地解算桥接脚本
│   ├── gpudock_bridge.py          # GPUDock Colab 直连桥接器（finally 无条件释放 GPU）
│   ├── folder_watcher.py          # Google Drive / 本地文件夹两段式监听守护进程
│   └── requirements-extra.txt     # Apache-2.0 兼容增量依赖清单
├── scripts/
│   ├── build_release.py                 # 单包独立发布扩展打包脚本
│   ├── spikes/                          # 可复现 RX 6650 XT WebGPU 与 Blender 5.4 显示压测基准
│   ├── double_ring_demo.py              # 可复现三组对照双环反向耦合 GPU 基准与验收工具
│   ├── render_double_ring.py            # Demo B 三联对照与细部测量条渲染脚本
│   ├── build_torso_interaction_demo.py  # 静态 CC0 石膏胸像束带勒压与 0-Pin 落巾构建脚本
│   ├── render_torso_demos.py            # 静态胸像演示定量审计与演播室渲染脚本
│   ├── build_cc0_showcase.py            # CC0 写实全身角色 + 露背罗纹毛衣演示构建脚本
│   ├── generate_demo_character.py       # 零版权纯脚本程序化展示角色生成器
│   └── render_showcase.py               # 四联管线展示图自动渲染脚本
├── notebooks/
│   └── nedo_colab_worker.ipynb    # Colab Pro CUDA 12 工作端 Notebook（micromamba + Drive 缓存）
├── docs/
│   ├── AI_AGENT_GUIDE.md          # 面向外部 AI 代理 / MCP 的结构化调用手册
│   └── images/
│       ├── ui_panel_en.png            # Blender 四步工作流 N-Panel 实机截图（英文）
│       ├── ui_panel_zh.png            # Blender 四步工作流 N-Panel 实机截图（简体中文）
│       ├── showcase_pipeline.png      # 真实 Colab GPU 贴肤四联展示图（深酒红细织带勒陷 + 落巾）
│       ├── demo_strap_squeeze.gif     # 双视角纯 Cloth->Soft->Cloth 深酒红细织带勒陷与回弹动图
│       ├── demo_double_ring.gif       # Colab T4 三组对照双环错峰解扣（2.5 kPa、14.41 mm 深勒、+1.192 mm 软体反传）
│       ├── showcase_motion.gif        # demo_strap_squeeze.gif 同步主展示别名
│       └── stiffness_comparison.png   # 真实 Colab A100 GPU 刚体 0.0 vs 7.5 kPa vs 22.0 kPa 勒陷对照
├── demo_interactive/              # 可选独立 Three.js 浏览器交互演示沙盒
├── tests/                         # CPU 单测、桥接单测、Blender 无头集成测试与 Colab GPU 验收脚本
└── .github/workflows/ci.yml       # GitHub Actions 自动化单测、扩展打包校验与 Tag 自动发布
```

---

## 本地测试与验证

```bash
# 安装开发依赖与 CPU 版 PyTorch
pip install -e ".[dev]"
pip install --index-url https://download.pytorch.org/whl/cpu torch

# 1. 全量 CPU 单元测试、组织分层一致性、实时预览协议与发布卫生检查（非 Blender 环境自动跳过 bpy 用例）
pytest -v -W error

# 1b. 专项运行 v0.8.0 解剖组织分层、实时预览与 LLM API 对齐套件（含 wgpu 环境可同时跑真实 GPU 门禁）
pytest -v -W error tests/test_anatomical_tissue_parity.py tests/test_live_preview_parity.py tests/test_llm_api_parity.py tests/test_v070_fixes.py

# 2. 文件夹同步 Watcher 离线端到端冒烟测试
python -m worker.folder_watcher --sync-dir ./tmp_sync --mock-solve --once

# 3. Blender 无头集成与实时预览生命周期测试（Windows / macOS / Linux）
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_live_preview_lifecycle.py
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_express_and_fixes.py
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_v030_headless.py
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_headless.py
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_extended_regions_and_export.py
```

---

## 开源协议与合规声明

- 本仓库代码采用 **Apache License 2.0** 协议发布，完整条款见 [`LICENSE`](LICENSE)。
- 第三方依赖归属、协议边界说明（Blender GPL-3.0 宿主 vs. Apache-2.0 扩展源码、`wildmeshing`/`pytetwild`、上游 `zhojyu/nedo`、引入自 `wrong-nebula/tinyNeDO` 的 Apache-2.0 实时预览着色器与 45 KB 权重见 [`nedo_hybrid/live_assets/NOTICE`](nedo_hybrid/live_assets/NOTICE)、Blender Studio CC0 1.0 `human-base-meshes-bundle-v1.4.1`）及零第三方版权角色资产声明详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
- 上游预训练权重（`checkpoints/2026-12-05.pt`）**不**随本仓库二次分发，请按文档直接从 [`zhojyu/nedo`](https://github.com/zhojyu/nedo) 官方仓库获取。
- 版本更新记录见 [`CHANGELOG.md`](CHANGELOG.md)，参与贡献请参阅 [`CONTRIBUTING.md`](CONTRIBUTING.md)。
