# NeDO Character Physics (`nedo-character-physics` v0.4.0)

[English](README.md) | **简体中文**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Blender: 4.2 - 5.x](https://img.shields.io/badge/Blender-4.2%20--%205.x-orange.svg?logo=blender&logoColor=white)](blender_nedo/blender_manifest.toml)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![CI](https://github.com/sanjiayi314/nedo-character-physics/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sanjiayi314/nedo-character-physics/blob/main/notebooks/nedo_colab_worker.ipynb)

专为 **带骨架动画角色（Rigify / UE / MMD / VRoid / Mixamo / KKBP / FBX）** 打造的 Blender 4.2 LTS – 5.x **角色解剖级软体 + 紧身/飘逸布料统一耦合工作流**，基于上游 [`zhojyu/nedo`](https://github.com/zhojyu/nedo)（Apache-2.0）构建。面向手头只有绑定角色模型、没有手工捏制四面体笼和无穿模服装的创作者，提供**一键自动建笼、无折叠代理体、静息衣襟清穿模、有界 `kPa` 软硬滑块、AI 代理结构化接口**，并在**本机算力不足时支持一键借用 Colab GPU 求解并自动回导**。

![NeDO Character Physics 真实 Colab L4 GPU 四联展示](docs/images/showcase_pipeline.png)

*上图：真实 **Google Colab NVIDIA L4 GPU** 纯物理四联管线展示（`docs/images/showcase_pipeline.png`，`0` 隐形外力、`soft_external_accel=None`、无后置 `SOLIDIFY`），基于 Blender Studio 官方 **CC0 1.0** `GEO-body_female_realistic` 裁切而成的 100% 静止水密哑光石膏胸像（`0` 骨骼动画，`scripts/build_torso_interaction_demo.py` + `scripts/render_torso_demos.py`）：依次呈现贴肤紧身软体笼与凹陷代理、丝绸束带勒压形变、松带弹性回弹，以及 0-Pin 自由落巾撞击对比。*

### 真实 Colab NVIDIA L4 GPU 纯物理双向耦合演示（`0` 隐形外力）

| Demo A · 纯 `Cloth→Soft→Cloth` 贴肤丝绸束带勒压与回弹 | Demo B · `0-Pin` 自由丝绸方巾空降压陷、滑脱与弹性回弹（`6.0 kPa`） |
| :---: | :---: |
| ![双视角纯 Cloth-Soft-Cloth 丝绸束带勒压与弹性回弹实拍](docs/images/demo_strap_squeeze.gif) | ![双视角 0-Pin 自由丝绸方巾空降压陷软体石膏胸像并滑脱回弹实拍](docs/images/demo_cloth_drop.gif) |
| **90 帧 · `5.5 kPa` · `20` 后系带固定点（`98.27%` 自由）· `0` 外力**<br>纯靠后系带运动学收紧释放（`stretch_scale=75.0`、`bcr=ccr=4.2 mm`）配合贴肤软体笼：峰值勒压（`F26`）压陷 **`indent = -11.29 mm`**（`max = 24.57 mm`、`RMS = 11.70 mm`、下沿挤出 `4.21 mm`、上沿 `0.60 mm`），贴肤距离 **`min_3d_dist = 2.36 mm`**（`front_apex_air_gap_min = 4.80 mm`）；释放后 **`rebound = 9.56 mm`**（`F29`）。**`0`** 穿插、**`0.0 mm`** 身体穿透、**`0.0 mm`** 固定点漂移。 | **105 帧 · `6.0 kPa` · `0` 固定点（`100%` 自由）· `pre_roll=0.0` · `0.33×` 慢放**<br>双视角（**3/4 落布特写** \| **纯侧轮廓 + 静息基准虚线 `DASH=REST`**）呈现 `44×44`（`1,936` 顶点）翡翠金纹丝绸方巾（`density=0.45`、`friction=0.12`）自由空降至静止暖白石膏软体胸像：撞击（`F11`）使双峰向下压陷 **`-16.67 mm`**、向内 **`+6.29 mm`**（`max = 19.45 mm`），顺曲面丝滑滑落并于 `F22` 越峰脱落后触发 **`+5.64 mm`** 向上弹起与阻尼余震。**`0`** 布-四面体穿插、**`0.0 mm`** 身体穿透。 |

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

## `v0.4.0` 核心亮点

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
  - **高曲率尖端局部鼓包保护（`_apply_localized_apex_puff`）**：最多 6 轮重建 BVH 迭代，仅在突出尖端（如 `6–8 mm` 尖锐乳头）内深 `< 1.8 mm` 时局部触发（平滑曲面零改动），将尖端内深稳稳抬升至 `>= 2.25 mm`（权重 `w_tgt = 0.999`、`0` 笼外点、`ov = 2.46–3.10 mm`）。
  - **厚度安全后壁精雕与零缺陷兜底**：引入法向平滑 `rear_mask` 与射线回退背平面二分（完整兼容 `RADIAL_NORMAL`、`recess_depth = 0.0` 与自定义代理）、对壁 BVH 最小厚度钳位（`>= 3.6 mm`）、切向等值面钝缘抛光 `_polish_blunt_rim` 及零缺陷重网格兜底，确保 `0` 自交与 `0` `<25°` 尖折（Blender 5.4 `test_blender_v030_headless.py` **`23/23`** 全过）。
- **Carbon 独立对抗审计生产级加固（Blender 5.4 复测通过：`0 P0`、`0 P1`）**：
  - **拓扑修改器全量检测**：`TOPOLOGY_CHANGING_MODIFIER_TYPES` 补充覆盖 `MULTIRES`、`NODES`（几何节点）、`BOOLEAN`、`SKIN`、`SCREW`、`WIREFRAME`、`BUILD`，并在 `eval_bind_mesh_with_shapekeys` 中强制校验绑定网格顶点数一致。
  - **编辑模式全链路安全（`ensure_object_mode`）**：所有修改几何/顶点组的算子（含 `CLEAR`）、布料静息清穿模、非流形修复、导出器与 `api.*` 均统一安全切回对象模式，消除 `VertexGroup.add()`/`to_mesh()` 崩溃与 `BMEditMesh` 静默丢弃清穿模结果的隐患。
  - **重网格前表面偏置防自交**：将 `proxy_surface_offset_mm` 移至体素重网格与凹陷通道**之前**执行，配合 BVH 内向中轴钳位与凹陷领口过渡——在 `Showcase_Body` 上实测 `0.0`、`+8.0`、`-5.0 mm` 均达到 **`0`** 对非相邻自交三角形且无软体笼前漂。
  - **半身胸像 / 裁切躯干原生支持**：导出前体检对 `[0.20, 1.2) m` 半身胸像（及 `(2.2, 3.5] m` 超大角色）改为非阻塞警告而非硬报错，无骨胸丘检测下探至 `0.25 m`。
  - **本地算力诚实能力探测**：`probe_local_env` 与 `worker/local_runner.py` 实检本机 NeDO Warp 与 `.pt` 权重，缺失时明确提示 **`Preview/Mock Elastic Fallback（本地无完整 NeDO 权重，完整耦合接触请使用 Colab 直连）`**，不再误报完整 CUDA NeDO 就绪。
  - **修改器顺序、起始帧与界面细节完善**：`NeDO_SoftBody_Cache` 精准挂载于骨骼后变形修改器（如 `CORRECTIVE_SMOOTH`）之后、拓扑修改器之前；导入自动还原 `outbox/metrics.json`/`job.npz` 记录的导出 `frame_start`；建笼后自动隐藏 Step 1 顶部冗余软硬滑块；统一 `1–100 kPa`（`1,000–100,000 Pa`）边界同步；补全中文代理范围与运行状态本地化。
- **多骨架实战鲁棒性加固**：
  - 支持 **胸（`-Y`）+ 臀（`+Y`）** 累加无折叠代理凹陷、**Rigify / UE4 / MMD / VRoid / Mixamo / Koikatsu (KKBP)** 多骨链截断权重累加（`clip(sum, 0, 1)`）、高曲率尖端防漏保护（`0` 笼外点、`0` 左右重叠），以及保形态键/UV 的一键 **`修复非流形接缝`**。
- **四步中英双语 N-Panel 与三大算力后端**：
  - `1.0–100.0 kPa` 有界弹性滑块与预设双向同步、**左右镜像同步**、Step 4 无损 **`软体回放幅度`**（`0.0–1.0`）、一键显隐辅助体。
  - **Colab 一键直连（`GPUDOCK_DIRECT`）**（自动排队 `L4,A100,T4`、SHA-256 校验、`finally:` 无条件释放 GPU）、**文件夹 / Drive 同步（`FOLDER_SYNC`）**、**本地 GPU / CPU 直算（`LOCAL_SOLVE`）**。
- **单包 `.zip` 独立安装**：直接下载 `blender_nedo-0.4.0.zip` 安装至 Blender 4.2 LTS – 5.x（内置 `_bundled_runtime/`，无需克隆代码仓库）。

### 真实 Colab NVIDIA L4 GPU 同勒压刚度梯度对照（`刚体 0.0 mm` / `偏软 5.5 kPa: -11.29 mm` / `偏硬 18.0 kPa: -5.87 mm`）

![真实 Colab NVIDIA L4 GPU 刚体与 5.5 kPa / 18.0 kPa 丝绸束带勒压对照](docs/images/stiffness_comparison.png)

*在同一静止哑光石膏胸像上执行完全相同的 90 帧后系带丝绸勒压动作（`F26`，`0` 隐形外力），并在 **Google Colab NVIDIA L4 GPU** 上完成三组对照求解（全组 **`0`** 穿插、**`0.0 mm`** 身体穿透深度）：*

| 求解作业（`90` 帧，`F26`，Colab L4 GPU） | 软体刚度 | 胸峰压陷深度 | 软体峰值位移 | 软体 RMS | 穿插数 / 身体穿透 |
| --- | --- | --- | --- | --- | --- |
| **`torso_strap_rigid`**（刚体对照） | — *（刚体）* | **`0.00 mm`** | `0.00 mm` | `0.00 mm` | `0`（`min_sd = +1.34 mm`） / `0.0 mm` |
| **`torso_strap_55kpa`**（偏软丝绸勒压） | `5.5 kPa` | **`-11.29 mm`** | `24.57 mm` | `11.70 mm` | `0` / `0.0 mm`（`min_3d_dist = 2.36 mm`） |
| **`torso_strap_18kpa`**（偏硬丝绸勒压） | `18.0 kPa` | **`-5.87 mm`** | `13.89 mm` | `6.72 mm` | `0` / `0.0 mm` |

*在完全相同的纯布料拉紧力下，软组织压陷随有界 `kPa` 刚度呈清晰单调梯度：`刚体 0.0 mm` < `偏硬 18.0 kPa (-5.87 mm)` < `偏软 5.5 kPa (-11.29 mm)`。*

---

## 安装指南

### 方式一：单包 `.zip` 直接安装（推荐）

无需克隆仓库，支持 Windows / macOS / Linux 上的 **Blender 4.2 LTS – 5.x**。

1. 前往 **GitHub Releases** 下载最新版 `blender_nedo-0.4.0.zip`。
2. 在 Blender 中打开 **`编辑 > 偏好设置 > 获取扩展（Edit > Preferences > Get Extensions）`**，点击右上角下拉菜单选择 **`从磁盘安装...（Install from Disk...）`**，选中 `blender_nedo-0.4.0.zip`。
3. 或使用命令行一键安装并启用：

   - **Windows (PowerShell)**：
     ```powershell
     & "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe" --command extension install-file -r user_default --enable .\blender_nedo-0.4.0.zip
     ```
   - **macOS**：
     ```bash
     /Applications/Blender.app/Contents/MacOS/Blender --command extension install-file -r user_default --enable blender_nedo-0.4.0.zip
     ```
   - **Linux**：
     ```bash
     blender --command extension install-file -r user_default --enable blender_nedo-0.4.0.zip
     ```

### 方式二：从源码构建扩展包

```bash
git clone https://github.com/sanjiayi314/nedo-character-physics.git
cd nedo-character-physics

# 构建内置 _bundled_runtime 的独立发布包到 dist/
python scripts/build_release.py --output-dir dist

# 可选：调用本机 Blender 执行官方 extension validate + build
python scripts/build_release.py --output-dir dist --blender /path/to/blender
```

随后通过偏好设置或 `--command extension install-file` 安装 `dist/blender_nedo-0.4.0.zip`。

---

## 快速上手 · 四步 Blender 工作流

在 3D 视口按 **`N`** 打开侧边栏，切换到 **`NeDO Physics`** 面板：

1. **Step 1 · 身体、碰撞范围与软体区域**：
   - 选择角色身体网格，按需选择水密代理碰撞范围（全身 / 躯干与手臂 / 包含或排除顶点组 / 身高区间）与毫米级表面偏置（`-5..+10 mm`），选定弹性预设或拖动 **`弹性 (kPa)`** 滑块（`1.0–100.0 kPa`），点击 **`一键自动生成软体笼`**（或直接从编辑模式选区建笼）。
   - 可针对单个软体区域微调参数（默认开启 **`左右镜像同步`**），随时点击 **`显示/隐藏软体笼与代理`** 清爽查看视口。
2. **Step 2 · 服装布料与清穿模**：
   - 将服装网格加入 **布料列表（Cloth Items）**，指定可选固定顶点组 `Pin`（留空即可解算 0-Pin 自由落布）与分件布料参数；若存在 T 型非流形接缝可点击 **`修复非流形接缝`**（完整保留形态键与 UV），再点击 **`一键清理布料静息穿模`** 确保初始帧零穿插。
3. **Step 3 · 选择算力后端**：
   - 按需选择 **Colab 一键直连（GPUDock）**、**Google Drive / 本地文件夹同步** 或 **本地 GPU / CPU 直算**，并点击对应的连接/环境检测按钮（若本地缺少完整 NeDO Warp 或 `.pt` 权重，检测将明确提示 `Preview/Mock Elastic Fallback` 并建议使用 Colab 直连）。
4. **Step 4 · 体检、求解与无损回放**：
   - 点击 **`运行导出前体检`** 核验角色尺寸（半身胸像 `[0.20, 1.2) m` 仅提示警告不阻塞）、代理水密性与布料流形质量。
   - 点击 **`开始解算`**；求解完成后插件自动通过 SHA-256 校验并挂载 `MESH_CACHE`（`.pc2`）修改器（自动排在骨骼后变形修改器之后并保留导出 `frame_start`）。
   - 时间轴流畅 60 fps 预览，拖动 **`软体回放幅度`** 滑块（`0.0–1.0`）无损微调幅度。

---

## 三大算力后端配置

| 后端模式 | 适用场景 | 前置依赖 |
| --- | --- | --- |
| **Colab 一键直连（`GPUDOCK_DIRECT`）** *（本机算力不足推荐）* | 轻薄本/无独显/本机算力不足时，在 Blender 内一键排队 Colab L4/A100/T4 完成高模解算并自动回导释放 | 本机已安装并登录 Colab 的 `gpudock-core` Python 环境 |
| **文件夹 / Drive 同步（`FOLDER_SYNC`）** | 本机算力不足且希望直接在浏览器跑 Colab Notebook，或接入共享目录算力节点 | [`notebooks/nedo_colab_worker.ipynb`](notebooks/nedo_colab_worker.ipynb) + 本地同步目录（如 Google Drive 桌面版） |
| **本地 GPU / CPU（`LOCAL_SOLVE`）** | 本机配备 NVIDIA CUDA 独显且已配置 NeDO Warp + `.pt` 权重（缺少时明确回退为 `Preview/Mock Elastic Fallback`） | Python 3.11+，`torch`、`scipy`、`numpy`（完整接触需 `wildmeshing`/`pytetwild`、上游 `nedo`、`warp-lang` 与 `.pt` 权重） |

### 1. 本地 GPU / CPU 直算（`LOCAL_SOLVE`）

```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate

pip install -e ".[solver,meshing]"
```

在 Blender `偏好设置 > 插件 > NeDO Character Physics > Local GPU / CPU` 中指定本地 Python 路径（留空则自动探测）与计算设备（`AUTO` / `CUDA` / `CPU`），回到面板 Step 3 点击 **`检测本地环境`** 即可确认能力状态。若本机未安装上游 NeDO Warp 或 `.pt` 权重，检测将明确提示 **`Preview/Mock Elastic Fallback`**——需要真实布料-软体接触解算时，请切换至 **Colab 一键直连（`GPUDOCK_DIRECT`）** 或 **文件夹同步（`FOLDER_SYNC`）**。

### 2. Colab 一键直连（`GPUDOCK_DIRECT`）

在独立的本地虚拟环境中安装并完成 `gpudock-core` 的 Colab OAuth 登录。在 Blender 偏好设置中填写（或留空自动探测）`gpudock` Python 路径，在面板 Step 3 点击 **`检测 GPUDock`** 后即可一键提交求解。桥接器会自动排队 `L4,A100,T4`，实时同步进度，并在 `finally:` 中无条件释放 GPU。

### 3. Google Drive / 文件夹同步（`FOLDER_SYNC`）

1. 在 Google Colab 打开 [`notebooks/nedo_colab_worker.ipynb`](notebooks/nedo_colab_worker.ipynb)（支持 **NVIDIA L4**、**A100** 或 **T4**）。
2. 依次运行 **Cell 1**（创建隔离 `micromamba` `nedo` 环境，首次打包缓存到 Drive 后二次启动仅需 ~20 秒）、**Cell 2**（拉取官方 [`zhojyu/nedo`](https://github.com/zhojyu/nedo) 与官方权重 `checkpoints/2026-12-05.pt` 并同步 `nedo-character-physics`）、可选 **Cell 3**（M0/M1a/M1b GPU 验收），以及 **Cell 4**（启动 `worker.folder_watcher`）。
3. 在 Blender 偏好设置中将同步目录指向本地映射的 Drive 路径（如 `G:\My Drive\nedo_sync` 或 `~/Google Drive/My Drive/nedo_sync`）。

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

## 可选实时 WebGL 交互演示（`demo_interactive/`）

`demo_interactive/` 提供了一个基于 Three.js + Vite 的轻量浏览器交互工作台，实时呈现体四面体 XPBD 软体形变（`730` 四面体）、**活布料↔软体双向耦合**（`2,161` 布料顶点，其中 `239` 为胸部耦合布料顶点 + 实时双向反作用力）、连续 `kPa` 软硬滑块（`1.0–30.0 kPa`），Chrome 实测稳定 **`164–180 FPS`**（`0` 控制台/页面/网络报错）。

`v0.4.0` 新增中英双语 **`软体推力 / Soft Impulse`** 快捷按钮（及 **`I` / `Space`** 快捷键）：在不移动骨骼、不向布料注入初速度的前提下，循环触发 **3 种纯软体胸部推力**——**(1) 横向扫推**（`+X`/`-X` 交替）、**(2) 托举下落**（`+Y, +Z`）、**(3) 非对称脉冲**（若当前处于 `arm_bust`/`bounce`/`spin` 动作将自动切换至 `idle` 静止态展示纯软体交互）。

3×3 刚度×推力实测矩阵（全程 `0` 翻转四面体、`minClearance = 6.00 mm`、`0` 穿模）：
- **`4.0 kPa`**：峰值位移 `33.0 / 39.1 / 39.8 mm`（`minVolRatio >= 0.792`），最多 `242` 耦合顶点（布料滑移 `5.4–8.8 mm`）
- **`8.0 kPa`**：峰值位移 `26.0 / 22.2 / 27.5 mm`（`minVolRatio >= 0.787`），最多 `185` 耦合顶点（布料滑移 `4.8–5.2 mm`）
- **`15.0 kPa`**：峰值位移 `19.9 / 21.9 / 22.3 mm`（`minVolRatio >= 0.766`），最多 `112` 耦合顶点（布料滑移 `4.5–6.1 mm`）

![NeDO 实时 WebGL 交互工作室](docs/images/webgl_studio_preview.png)

> **资产合规说明**：本仓库不提交任何 `.glb` 或第三方版权模型资产。运行前可用以下两行命令在本地生成零版权 Apache-2.0 程序化展示角色并启动：

```bash
# 1. 本地生成并导出零版权 Apache-2.0 程序化展示角色
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/generate_demo_character.py -- --output ./tmp_showcase.blend
blender --background --factory-startup --python-exit-code 1 \
  --python demo_interactive/export_demo_glb.py -- --blend ./tmp_showcase.blend

# 2. 启动实时 WebGL 交互工作室
cd demo_interactive
npm install
npm run dev
```

---

## 目录结构

```text
nedo-character-physics/
├── blender_nedo/                  # 零外部依赖 Blender 4.2–5.x 扩展插件（内部扩展 ID: blender_nedo）
│   ├── blender_manifest.toml      # 扩展清单（v0.4.0, blender_version_min = "4.2.0"）
│   ├── properties.py              # 场景与软体属性（kPa 滑块、L/R 镜像、幅度滑块、多后端模式）
│   ├── ui.py / i18n.py            # 四步中英双语 N-Panel 界面
│   ├── operators.py               # 自动建笼、选区工具、一键显隐、本地/GPUDock/同步求解与取消
│   ├── soft_cage_builder.py       # 胸/臀/选区自动建笼 + 无骨几何兜底 + 零悬崖蒙皮 + 清穿模
│   ├── proxy_collider.py          # 5 种范围水密代理碰撞体（重网格前偏置、自动封口与累加凹陷）
│   ├── api.py                     # 面向 AI 代理与无头脚本的确定性 JSON 公开接口
│   ├── gpudock_client.py          # 内置运行时探测 + 诚实本地/GPUDock 子进程客户端
│   ├── exporter.py / importer.py  # 导出前体检、job.npz 打包与 SHA-256 校验 PC2 回灌
├── nedo_hybrid/                   # 四面体软体 + 布料混合耦合求解核心库
│   ├── coords.py / pc2.py         # Z-up <-> Y-up 坐标变换与纯 NumPy .pc2 读写
│   ├── manifest.py / sanitizer.py # SHA-256 清单、无 pickle NPZ 与无损网格清洗
│   ├── tet_builder.py             # wildmeshing/pytetwild 四面体化与重心蒙皮
│   ├── hybrid_model.py            # HybridModelBuilder ([Cloth|Tet]) 与分域 Morton 重排
│   ├── hybrid_solver.py           # DualDomainOptimizer、HybridSolver、预卷与断点检查点
│   └── runner.py                  # 端到端作业入口（GPU NeDO + soft_external_accel + 0-pin + mock-solve）
├── worker/
│   ├── local_runner.py            # 本地 GPU / CPU 直算桥接脚本
│   ├── gpudock_bridge.py          # GPUDock Colab 直连桥接器（finally 无条件释放 GPU）
│   ├── folder_watcher.py          # Google Drive / 本地文件夹两段式监听守护进程
│   └── requirements-extra.txt     # Apache-2.0 兼容增量依赖清单
├── scripts/
│   ├── build_release.py                 # 单包独立发布扩展打包脚本
│   ├── build_torso_interaction_demo.py  # 静态 CC0 石膏胸像束带勒压与 0-Pin 落巾构建脚本
│   ├── render_torso_demos.py            # 静态胸像演示定量审计与演播室渲染脚本
│   ├── build_cc0_showcase.py            # CC0 写实全身角色 + 露背罗纹毛衣演示构建脚本
│   ├── generate_demo_character.py       # 零版权纯脚本程序化展示角色生成器
│   └── render_showcase.py               # 四联管线展示图自动渲染脚本
├── notebooks/
│   └── nedo_colab_worker.ipynb    # Colab Pro CUDA 12 工作端 Notebook（micromamba + Drive 缓存）
├── demo_interactive/              # 可选 Three.js + Vite 实时 XPBD WebGL 交互演示（含软体推力）
├── docs/
│   ├── AI_AGENT_GUIDE.md          # 面向外部 AI 代理 / MCP 的结构化调用手册
│   └── images/
│       ├── showcase_pipeline.png      # 真实 Colab L4 GPU 贴肤四联展示图（静态 CC0 石膏胸像）
│       ├── demo_strap_squeeze.gif     # 双视角纯 Cloth->Soft->Cloth 丝绸束带勒压与回弹动图
│       ├── demo_cloth_drop.gif        # 分屏对照刚体 vs 5.5 kPa 软体 0-Pin 丝巾落压动图
│       ├── showcase_motion.gif        # demo_strap_squeeze.gif 同步主展示别名
│       ├── stiffness_comparison.png   # 真实 Colab L4 GPU 刚体 0.0 vs 5.5 kPa vs 18.0 kPa 勒压对照
│       └── webgl_studio_preview.png   # 实时 WebGL 工作室预览图（软体推力 + 双向耦合）
├── tests/                         # CPU 单测、桥接单测、Blender 无头集成测试与 Colab GPU 验收脚本
└── .github/workflows/ci.yml       # GitHub Actions 自动化单测、扩展打包校验与 Tag 自动发布
```

---

## 本地测试与验证

```bash
# 安装开发依赖与 CPU 版 PyTorch
pip install -e ".[dev]"
pip install --index-url https://download.pytorch.org/whl/cpu torch

# 1. CPU 几何、混合求解器与 GPUDock 桥接单元测试（非 Blender 环境自动跳过 bpy 用例）
pytest -v -W error

# 2. 文件夹同步 Watcher 离线端到端冒烟测试
python -m worker.folder_watcher --sync-dir ./tmp_sync --mock-solve --once

# 3. Blender v0.4.0 与经典无头集成测试（Windows / macOS / Linux）
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_v030_headless.py
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_headless.py
```

---

## 开源协议与合规声明

- 本仓库代码采用 **Apache License 2.0** 协议发布，完整条款见 [`LICENSE`](LICENSE)。
- 第三方依赖归属、协议边界说明（Blender GPL-3.0 宿主 vs. Apache-2.0 扩展源码、`wildmeshing`/`pytetwild`、上游 `zhojyu/nedo`、Blender Studio CC0 1.0 `human-base-meshes-bundle-v1.4.1`）及零第三方版权角色资产声明详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
- 上游预训练权重（`checkpoints/2026-12-05.pt`）**不**随本仓库二次分发，请按文档直接从 [`zhojyu/nedo`](https://github.com/zhojyu/nedo) 官方仓库获取。
- 版本更新记录见 [`CHANGELOG.md`](CHANGELOG.md)，参与贡献请参阅 [`CONTRIBUTING.md`](CONTRIBUTING.md)。
