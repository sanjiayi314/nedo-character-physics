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

在 3D 视口按 **`N`**，打开 **`NeDO Physics`** 标签页。面板按四步引导操作，可在中文和英文之间切换。

![NeDO Character Physics 中文面板](docs/images/ui_panel_zh.png)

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
   - 选择角色身体网格，按需选择水密代理碰撞范围（全身 / 躯干与手臂 / 包含或排除顶点组 / 身高区间）与毫米级表面偏置（`-5..+10 mm`），选定弹性预设或拖动 **`弹性 (kPa)`** 滑块（`1.0–100.0 kPa`），按需选择 **`组织分布`**（`均匀均质` / `自然柔软分层` / `解剖级分层肉感` / `紧致支撑分层`），点击 **`一键自动生成软体笼`**（或直接从编辑模式选区建笼）。
   - 可针对单个软体区域微调参数（默认开启 **`左右镜像同步`**），随时点击 **`显示/隐藏软体笼与代理`** 清爽查看视口。
2. **Step 2 · 服装布料与清穿模**：
   - 将服装网格加入 **布料列表（Cloth Items）**，指定可选固定顶点组 `Pin`（留空即可解算 0-Pin 自由落布）与分件布料参数；若存在 T 型非流形接缝可点击 **`修复非流形接缝`**（完整保留形态键与 UV），再点击 **`一键清理布料静息穿模`** 确保初始帧零穿插。
3. **Step 3 · 选择算力后端**：
   - 按需选择 **Colab 一键直连（GPUDock）**、**Google Drive / 本地文件夹同步** 或 **本地 NVIDIA CUDA 直算**，并点击对应的连接/环境检测按钮（真实 NeDO 物理需要 NVIDIA CUDA 与权重；若本机无 N 卡或缺少权重，本地直算会直接拦截并引导切换至 Colab 直连，不再静默产出假结果）。
4. **Step 4 · 体检、求解、回放与导出**：
   - 点击 **`运行导出前体检`** 核验角色尺寸（半身胸像 `[0.20, 1.2) m` 仅提示警告不阻塞）、代理水密性与布料流形质量。
   - 点击 **`开始解算`**；求解完成后插件自动通过 SHA-256 校验并挂载 `MESH_CACHE`（`.pc2`）修改器（自动排在骨骼后变形修改器之后并保留导出 `frame_start`）。
   - 时间轴流畅 60 fps 预览，拖动 **`软体回放幅度`** 滑块（`0.0–1.0`）无损微调幅度；需要导入 Unreal Engine / Unity / Maya / Houdini 时，直接点击 **`导出 Alembic (.abc)`** 或 **`导出 USD (.usd)`** 一键导出烘焙动画。

---

## 三大算力后端配置

| 后端模式 | 适用场景 | 前置依赖 |
| --- | --- | --- |
| **Colab 一键直连（`GPUDOCK_DIRECT`）** *（本机算力不足推荐）* | 轻薄本/无独显/本机算力不足时，在 Blender 内一键排队 Colab L4/A100/T4 完成高模解算并自动回导释放 | 本机已安装并登录 Colab 的 `gpudock-core` Python 环境 |
| **文件夹 / Drive 同步（`FOLDER_SYNC`）** | 本机算力不足且希望直接在浏览器跑 Colab Notebook，或接入共享目录算力节点 | [`notebooks/nedo_colab_worker.ipynb`](notebooks/nedo_colab_worker.ipynb) + 本地同步目录（如 Google Drive 桌面版） |
| **本地 NVIDIA CUDA（`LOCAL_SOLVE`）** | 本机配备 NVIDIA CUDA 独显且已配置 NeDO Warp + `.pt` 权重（缺少时直接拦截并引导切至 Colab，绝不静默出假结果） | Python 3.11+、NVIDIA CUDA 版 `torch`、`scipy`、`numpy`、`wildmeshing`/`pytetwild`、上游 `nedo`、`warp-lang` 与 `.pt` 权重 |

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

### 往期亮点（`v0.7.0`）

- **实验性 Windows AMD OpenCL 功能对齐工作流（`amd_opencl/runtime/`、`blender_nedo/amd_rebind.py`、`nedo_hybrid/native_checkpoint.py`、`native_attachment_input.py`、`worker/opencl_runner.py`）**：
  - 在 Windows 10 x64 RX 6650 XT 预览后端中补齐布料地面接触与库仑摩擦、分轴弹性布料钉点与定时脱锚、分笼软体重力补偿以及显式可选的双域/统一归一化（默认流程不静默切换设备或模式）。
  - 新增本地 OpenCL CLI 帧边界断点续算（暂停不发布残缺缓存，续算校验任务与硬件一致性）、特定点-边动态附着缝线 CLI 输入，以及 Blender 内手动重挂已验证 AMD 本地缓存（免重算）。详见 [AMD OpenCL 安装及验收范围](docs/amd_opencl_setup.md)。

### 往期亮点（`v0.6.2`）

- **简易模式（`[简易 | 专业]`，默认简易）与服装体检分诊（`blender_nedo/express_tools.py`、`ui.py`、`operators.py`、`api.py`）**：
  - 新增 4 卡片新手引导工作流：双通道 BVH + 多语种关键词自动识别、带上限的快速服装可用性分诊（在面板中自动标记 `需注意` / `不建议模拟` 服装）、**`一键准备`**、**`仅模拟软体`** 快速降级、父级变换安全的无损 **`拆分衣服部件`**、避开软体笼的 **`自动固定（Auto-Pin）`**（支持 `+更多`/`-更少`、不覆盖用户已有颜色属性的橙灰预览、动态防刺穿修剪与无权重服装自动稀疏绑骨）、带所有权保护的 **`跳跃`/`转身`/`慢跑`** 测试动作、预览机位 + 隔离合成器/临时相机的 Workbench H.264 `.mp4` 导出，以及按目标精准作用并强制深度复检的体检一键修复。
- **P0 根治 `hide_viewport` 导致代理体冻结与残余布-笼相交修复（`blender_nedo/proxy_collider.py`、`express_tools.py`）**：
  - 将隐藏辅助体由 `hide_viewport = True`（显示器图标，会禁用 Blender 依赖图导致带动画角色的代理碰撞体锁死在首帧）改为大纲眼睛图标隐藏（`hide_set(True)`），并在 `disable_export_modifiers` / `restore_modifiers` 中防御性临时恢复并还原目标网格、父级与骨骼修改器的 `hide_viewport`。
  - 新增布料与软体笼残余三角形相交局部 1-ring 外推修复，自带共享网格单用户分离、手动 Pin 保护与自相交回滚保护。
- **默认本地 GPU 解算与 AMD OpenCL 体验优化（`blender_nedo/properties.py`、`exporter.py`、`amd_opencl_client.py`、`worker/local_runner.py`）**：
  - 新场景默认使用 `LOCAL_SOLVE` 并保留旧 `.blend` 枚举序号 `0/1/2`（已显式保存的值保持不变；从未显式保存该字段的旧场景升级后沿用新默认 `LOCAL_SOLVE`），AMD 多笼场景自动切 `PER_CAGE` 并提供体检一键修复，AMD OpenCL 探测缓存有效期延长至 15 分钟，新增简易模式 GPU 设置直达入口，并修复 `worker/local_runner.py` 的 `stage=` 参数转发报错。

### 往期亮点（`v0.6.0` – `v0.6.1`）

- **局部足迹凹陷（`FOOTPRINT_REMESH`）与多笼刚体核同步（`blender_nedo/proxy_collider.py`、`soft_cage_builder.py`）**：
  - 新增 `FOOTPRINT_REMESH` 代理凹陷模式（追加在旧枚举末尾，完整兼容旧 `.blend` 文件），通过平滑支撑距离包络将凹陷严格约束在软体足迹内（Blender 5.4 实测非软体胸骨/锁骨/大腿边缘外溢由 `26.00 mm` 降至 `0.33 mm`）；为 `RADIAL_NORMAL` 强制落盘 `4.0 mm` 后壁底线与出笼前钉点外推修复；新增 `sync_rigid_cores_to_body_and_proxy` 统一同步身体、代理体与多软体笼刚体核权重。
- **Kabsch 刚性帧固定与分笼重力补偿（`nedo_hybrid/dynamic_pins.py`、`soft_gravity.py`）**：
  - 新增平移不变的 `pin_mode="rigid_kabsch"` 与分笼 `pin_attachment_mode`（`AUTO` / `TRIANGLE` / `RIGID_KABSCH`，分笼显式设置优先），通过四元数 SLERP + 质心线性插值消除多骨骼代理面片拉伸（`1.0000×` 无虚位移）；新增分笼 `gravity_scale`（`[0.0, 1.0]`，支持左右镜像同步）借助 `SoftGravityCompensationEnergy` 消除静态下垂而不改变惯性质量与弹性。
- **跨布料可断缝合、弹性限轴钉点与分段释放摩擦（`nedo_hybrid/cloth_controls.py`、`hybrid_solver.py`）**：
  - 新增跨布料可断缝合 `cross_stitches`（支持 `break_frame`、刚度配置、删布自动重映射与等顶点数校验）、弹性/限轴布料钉点（`pin_stiffness`、`pin_axes` 支持 `"XYZ"|"Z"|"XY"|"X"|"Y"` 自动映射至 NeDO Y-up）以及释放后自动切换接触摩擦（`post_release_friction`、`post_release_frame`，同步更新布料与四面体材质）。
- **薄层软体跟随、双三次织带升采样与五门本地深度预检（`blender_nedo/garment_transfer.py`、`deep_preflight.py`）**：
  - 新增纯 NumPy/SciPy k-NN IDW 薄层服装 PC2 跟随（`sync_thin_garment`，保留外层模拟织带 `NeDO_*` 缓存实现真实勒痕凹槽）与 C2 双三次升采样；新增五门本地深度预检（重力下垂解析预警、裁剪代理体感知的非软体偏离、防刚体旋转误报的分笼基底拉伸、布料钉点轨迹净空及精确三角形静息相交检测），提交求解与 `api.setup_character` 均严格生效。
- **Colab 断线续连、暖机复用与快速草稿预览（`worker/gpudock_bridge.py`、`nedo_hybrid/runner.py`）**：
  - 远端解算升级为 `flock` 幂等分离执行 + 字节偏移日志续读与 WebSocket 瞬断自动重连（`--max-reconnects`），同时严格维持异常/取消时的 GPU 无条件释放不变式；新增可选 `--keep-runtime` / `--reuse-runtime`（与 Blender 退出监听器打通保温逻辑）以及不修改原 `inbox/job.npz` 的 `--draft` 快速预览模式（`substeps <= 3`、`iterations <= 24`）。
- **实验性 Windows AMD OpenCL 预览（`v0.6.1`）**：面向 Windows 10 + RX 6650 XT 的显式可选本地 OpenCL 解算后端，带硬件校验与逐任务 GPU 回执（绝不静默回退 CPU/CUDA）。

### 往期亮点（`v0.5.0`）

- **分笼多域归一化 + 短四面体接触过滤（`nedo_hybrid/hybrid_solver.py`、`hybrid_model.py`、`runner.py`）**：
  - **`normalization_mode="per_cage"`（`K = 1 + S` 独立归一化域）**：共享上游预训练 `LearnedOptimizer` 权重的同时，为布料与每个独立软体笼分别维护 `(rms, pool, log_scale, history)`，消除多软体角色中胸、臀、大腿体量差异导致的跨笼梯度淹没。
  - **`short_tet_contact_filter`（Colab Tesla T4 实测 A/B 验收）**：对极短四面体边跨度精确计算接触排除对（`short_tet_excluded_vt` / `short_tet_excluded_ee`），根治 6 笼实拍算例 `F6` 边长拉爆（`3.599× -> 2.63×` 稳定），8/8 帧零翻转、`0.000 mm` 六笼零穿透、零布-四面体与布-布穿插、零丢接触（预热后 `~2.05 s/帧`）。
- **布料收缩、错峰解扣与 KKT 地面接触（`nedo_hybrid/cloth_controls.py`、`blender_nedo/cloth_controls.py`、`dynamic_pins.py`）**：
  - **静息边长收缩（`shrink_ratio`）与指定帧解缝（`seam_open_frame`）**：支持闭合织带/束带随时间自动勒紧软体并在指定帧瞬间崩断/解扣，Demo B 在 Colab T4 上实测证明了 `2.5 kPa` 软体 `14.41 / 12.25 mm` 深勒变形与纯经软组织传递的 `+1.192 mm` 跨布料反向耦合。
  - **精确 KKT 地面接触（`ground_enabled`、`ground_z`、`ground_friction`）**：仅对触地自由顶点（`y <= level + contact_tol`）执行法向互补截断（与闭合缝线共存时包裹于最外层），彻底杜绝高刚度织带在半空中被截断内力引发的向上窜飞，让崩断/掉落的服装平稳落于地面并带有库仑摩擦。
  - **定时脱锚（`dynamic_pins.py`）与锚点相对阻尼（`relative_damping.py`）**：支持分件布料定时松开 Pin 锚点，并通过 Tikhonov 稳定的锚点相对粘弹阻尼在不拖累角色大范围位移的前提下消除软体高频颤动。
- **稀疏目标传输与生产诊断体系（`nedo_hybrid/sparse_transport.py`、`stability.py`、`baseline.py`）**：
  - **`sparse_target_transfer` 稀疏打包**：仅导出/回传受软体笼影响的 `active_target_indices` 而非整身全量网格帧（405 帧 6 笼角色作业包从 `160.4 MB` 降至 `39.34 MB`，压缩 **`4.08×`**），Blender 5.4 实测 `.sparse.pc2` 无损还原误差 **`0.000 mm`**。
  - **失效现场快照与运动学基底翻转分离（`stability.py`）**：`CageMonitor` 自动区分由骨骼挤压造成的 `>= 3` 锚定凹折基底翻转（记入 `pinned_base_inversions`）与求解器自由顶点翻转，并支持 `cage_diagnostics` 逐子步诊断快照、`fixed_baseline` 基准锁定及可复现 `scripts/double_ring_demo.py` 验收工具。
- **单包 `.zip` 独立安装**：内置 `_bundled_runtime/` 的单包扩展压缩包，开箱即用。

### 底层核心基础（`v0.4.x`）

- **四面体 Neo-Hookean 软体 + 布料统一耦合求解 (`nedo_hybrid`)**：
  - **`DualDomainOptimizer` 双域解耦 + Float32 步长下溢防锁死（`SAFE_MIN_LOG_SCALE = -11.0`）**：共享上游预训练 `LearnedOptimizer` 权重，独立维护布料与四面体的 `(rms, pool, log_scale, history)` 统计量；彻底消除 70–250× 顶点质量比导致的布料梯度淹没，以及静止保持/预卷后接高速旋转时 `log_scale` 下溢造成的 float32 更新死锁（完全兼容 CUDA Graph，零侵入上游 `nedo` 代码）。
  - **可选软体外力加速度（`soft_external_accel`）+ 0-Pin / `pre_roll_seconds=0.0` 支持（`nedo_hybrid/runner.py`）**：支持在 `job.npz` 中传入有限 `float32` 软体外力加速度（`(T, 3)` 广播或 `(T, S, 3)` 分区域 NeDO 世界坐标），基于 Morton 重排后的精确自由软体掩码逐子步注入 `dv = a * dt` 并在活跃推力帧重置 `iteration_graph.resident = None`（零推力帧保持原批量 `step_many` 零开销），同时完整支持 `soft_accel_sha256` 检查点校验、0-Pin 100% 自由落布与裸软体拓扑，以及 `pre_roll_seconds <= 0.0` 第 0 帧精确静息态保持。
  - 强制开启 `SolverConfig(dat=True, vt_buffer_size=None, ee_buffer_size=None, rest_exclusion_radius=0.0, iterations=30)`，确保 `cloth↔tet` 与 `cloth↔cloth` 零穿模。
- **人机与 AI 双向友好的碰撞范围、手动选区与自动化工具（`proxy_collider.py` / `soft_cage_builder.py` / `api.py`）**：
  - **5 种水密碰撞体范围 + 重网格前表面偏置（`-5..+10 mm`）**：支持**全身水密代理**、**躯干与手臂（防捏合凹口封口重网格）**、**仅包含选区/顶点组**、**排除选区/顶点组（严格内点过滤，一键剔除头发/头部/饰品）**、**自定义身高比例区间（`Z_min..Z_max`）**。
  - **编辑模式一键选区 + `AUTO_ALL` 胸臀同建 + 无骨几何兜底**：在 3D 视口选中任意面即可一键设置**碰撞体包含 / 排除 / 凹陷范围**或**从选区生成软体笼**（跨中线自动拆分左右）；支持 **`AUTO_ALL`** 一键同建胸+臀（无胸骨角色可无缝仅建臀部），无胸骨的雕刻/石膏胸像亦可通过几何胸丘检测兜底自动建笼（支持低至 `0.25 m` 的半身胸像）。
  - **外部 AI 代理结构化接口（`blender_nedo.api` + [`docs/AI_AGENT_GUIDE.md`](docs/AI_AGENT_GUIDE.md)）**：提供确定性 JSON 接口（`inspect_scene`、`set_collider_range`、`build_soft_region` 支持顶点索引或 `frame_start` 姿态世界包围盒、`setup_character` 支持 `soft_mode="NONE"` 自动清理旧软体状态及碰撞范围参数、`get_last_report`），全部 22 个 `bpy.ops.nedo.*` 算子与 `api.*` 入口均自动回写规范化 `last_report_json`。
- **贴肤紧身软体笼核心升级（`blender_nedo/soft_cage_builder.py`、`properties.py` — Blender 5.4 `23/23` 全量通过）**：
  - **消除空气浮隙，实现毫米级贴肤包裹**：软体笼前悬裕量 `front_overhang_mm` 从 `+21.4 mm` 压缩至 **`2.84–3.10 mm`**，刚性前移 `rigid_shift_mm` 从 `12.6 mm` 归零至 **`0.0 mm`**，默认参数同步校准为 **`recess_depth = 24 mm`**、**`auto_cage_voxel_size = 6.5 mm`**、**`cloth_clearance_gap_mm = 2.5 mm`**，彻底消除紧身衣悬空感。
  - **高曲率尖端局部鼓包保护（`_apply_localized_apex_puff`）**：最多 6 轮重建 BVH 迭代，仅在突出尖端（如 `6–8 mm` 小而尖的凸起）内深 `< 1.8 mm` 时局部触发（平滑曲面零改动），将尖端内深稳稳抬升至 `>= 2.25 mm`（权重 `w_tgt = 0.999`、`0` 笼外点、`ov = 2.46–3.10 mm`）。
  - **厚度安全后壁精雕与零缺陷兜底**：引入法向平滑 `rear_mask` 与射线回退背平面二分（完整兼容 `RADIAL_NORMAL`、`recess_depth = 0.0` 与自定义代理）、对壁 BVH 最小厚度钳位（`>= 3.6 mm`）、切向等值面钝缘抛光 `_polish_blunt_rim` 及零缺陷重网格兜底，确保 `0` 自交与 `0` `<25°` 尖折（Blender 5.4 `test_blender_v030_headless.py` **`23/23`** 全过）。
- **生产级加固（Blender 5.4 复测通过）**：
  - **拓扑修改器全量检测**：`TOPOLOGY_CHANGING_MODIFIER_TYPES` 补充覆盖 `MULTIRES`、`NODES`（几何节点）、`BOOLEAN`、`SKIN`、`SCREW`、`WIREFRAME`、`BUILD`，并在 `eval_bind_mesh_with_shapekeys` 中强制校验绑定网格顶点数一致。
  - **编辑模式全链路安全（`ensure_object_mode`）**：所有修改几何/顶点组的算子（含 `CLEAR`）、布料静息清穿模、非流形修复、导出器与 `api.*` 均统一安全切回对象模式，消除 `VertexGroup.add()`/`to_mesh()` 崩溃与 `BMEditMesh` 静默丢弃清穿模结果的隐患。
  - **重网格前表面偏置防自交**：将 `proxy_surface_offset_mm` 移至体素重网格与凹陷通道**之前**执行，配合 BVH 内向中轴钳位与凹陷领口过渡——在 `Showcase_Body` 上实测 `0.0`、`+8.0`、`-5.0 mm` 均达到 **`0`** 对非相邻自交三角形且无软体笼前漂。
  - **半身胸像 / 裁切躯干原生支持**：导出前体检对 `[0.20, 1.2) m` 半身胸像（及 `(2.2, 3.5] m` 超大角色）改为非阻塞警告而非硬报错，无骨胸丘检测下探至 `0.25 m`。
  - **扩展软体部位（腹部 / 大腿 / 上臂）+ 选区单侧独立骨骼锚定**：在胸、臀之外新增 **`ABDOMEN_AUTO`**（前腹几何兜底）、**`THIGHS_AUTO`**（左右大腿前外侧软肉独立锚定左右大腿骨）、**`ARMS_AUTO`**（左右上臂后侧独立锚定左右上臂骨），并升级编辑选区与自定义顶点组按单侧自动匹配真实四肢/脊柱骨骼且不剥离代理碰撞体骨架权重。
  - **一键导出 Alembic（`.abc`）与 USD（`.usd`）烘焙缓存（`blender_nedo/bake_exporter.py`、`api.export_baked_cache`）**：Step 4 新增一键导出按钮，自动仅导出带 `NeDO_*` `MESH_CACHE` 的角色本体与服装（自动排除辅助笼与代理体），直接对接 Unreal Engine / Unity / Maya / Houdini。
  - **本地无 CUDA 严格拦截（杜绝静默假结果）**：`probe_local_env`、`nedo.submit_solve` 与 `worker/local_runner.py` 在缺少 NVIDIA CUDA 或 NeDO Warp/`.pt` 权重时直接报错拦截并引导使用 Colab 直连，不再静默回退至假下垂（`--mock-solve` 仅保留给开发者离线测试）。
  - **修改器顺序、起始帧与界面细节完善**：`NeDO_SoftBody_Cache` 精准挂载于骨骼后变形修改器（如 `CORRECTIVE_SMOOTH`）之后、拓扑修改器之前；导入自动还原 `outbox/metrics.json`/`job.npz` 记录的导出 `frame_start`；建笼后自动隐藏 Step 1 顶部冗余软硬滑块；统一 `1–100 kPa`（`1,000–100,000 Pa`）边界同步；补全中文代理范围与运行状态本地化。
- **多骨架实战鲁棒性加固**：
  - 支持 **胸（`-Y`）+ 臀（`+Y`）** 累加无折叠代理凹陷、**Rigify / UE4 / MMD / VRoid / Mixamo / Koikatsu (KKBP)** 多骨链截断权重累加（`clip(sum, 0, 1)`）、高曲率尖端防漏保护（`0` 笼外点、`0` 左右重叠），以及保形态键/UV 的一键 **`修复非流形接缝`**。
- **四步中英双语 N-Panel 与三大算力后端**：
  - `1.0–100.0 kPa` 有界弹性滑块与预设双向同步、**左右镜像同步**、Step 4 无损 **`软体回放幅度`**（`0.0–1.0`）、一键显隐辅助体。
  - **Colab 一键直连（`GPUDOCK_DIRECT`）**（自动排队 `L4,A100,T4`、SHA-256 校验、`finally:` 无条件释放 GPU）、**文件夹 / Drive 同步（`FOLDER_SYNC`）**、**本地 NVIDIA CUDA 直算（`LOCAL_SOLVE`）**。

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

GitHub 社区已有多个优秀的 NeDO 或布料模拟项目。**`nedo-character-physics`** 专注一个明确的细分痛点：**带骨架角色的一键软体预处理闭环（自动建笼 / 无折叠代理 / 静息清穿模）+ 本机无独显也能跑的云端 Colab GPU 算力方案**。

| 项目 | 核心定位与优势 | 算力后端 | 带骨架角色一键预处理（建笼 / 代理 / 静息清穿模） |
| --- | --- | --- | --- |
| [`zhojyu/nedo`](https://github.com/zhojyu/nedo) | 上游研究框架与预训练 `LearnedOptimizer` 权重（Apache-2.0） | PyTorch + NVIDIA Warp (CUDA) | 底层物理研究仓库（无 Blender 插件） |
| [`Ni-zav/nedo-blender`](https://github.com/Ni-zav/nedo-blender) | 零依赖通用布料与软体求解器，自带原生 C99 多线程 CPU 内核、视口回放与撕裂 | 本机 CPU（C99 / NumPy，免装 PyTorch） | 通用物理引擎，需用户自行准备网格 |
| [`LUKE-hyungjin/newton-blender`](https://github.com/LUKE-hyungjin/newton-blender) | 对接 NeDO + Newton 双求解器，支持视口 Live 实时拖动碰撞体 | 本机 Apple Metal / NVIDIA WSL2 | 当前侧重布料与碰撞体（软体规划中） |
| [`tsist/blender-garment-pattern-workflow`](https://github.com/tsist/blender-garment-pattern-workflow) | 2D 毫米服装打板 CAD、AAMA/ASTM DXF 互通、28 款面料、拉链与分步装衣 | 本机 NVIDIA Warp GPU | 服装制版 CAD 工作台 |
| **`nedo-character-physics`（本项目）** | **带骨架角色的解剖级软组织 + 紧身/飘逸服装耦合**，提供 `kPa` 有界滑块、左右镜像同步、AI 代理接口与无损回放幅度控制 | **三后端：Colab 一键直连（本机算力不足首选）、云盘同步、本地 GPU/CPU** | **全流程一键自动完成**：胸/臀/选区自动建笼（`0` 笼外点）、5 范围无折叠代理、形态键/姿态 LBS 兼容静息清穿模 |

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
