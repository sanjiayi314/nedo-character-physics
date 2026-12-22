# NeDO Character Physics (`nedo-character-physics` v0.8.0)

**English** | [简体中文](README_CN.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Blender: 4.2 - 5.x](https://img.shields.io/badge/Blender-4.2%20--%205.x-orange.svg?logo=blender&logoColor=white)](blender_nedo/blender_manifest.toml)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![CI](https://github.com/sanjiayi314/nedo-character-physics/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sanjiayi314/nedo-character-physics/blob/main/notebooks/nedo_colab_worker.ipynb)

---

A Blender add-on that makes the soft parts of a rigged character (bust, glutes) jiggle, squash and bounce back, while tight or flowing clothes press into them and slide over them. It is built on the upstream [`zhojyu/nedo`](https://github.com/zhojyu/nedo) physics solver (Apache-2.0).

- **Express Easy Mode (`[Easy | Pro]`)**: one-click scene auto-detect with cloth suitability triage (`Caution` / `Unsuitable` alerts), one-click Prepare (cages, proxy, clearance, cage-aware Auto-Pin & deep Pre-Flight), Soft-Body Only fallback, non-destructive Split Cloth Parts, built-in test motions, and 1-click Pre-Flight auto-fixes.
- **Anatomical Layered Soft Tissue, Zero-Crease Cages & Live Viewport Preview (`v0.8.0`)**: four-field rest-pose tissue layering (`Uniform` / `Natural Soft` / `Anatomical Layered` / `Athletic Firm`), zero-crease deep chest-wall pinning & mirror-symmetric (`0.000 mm`) soft cages across both auto and pure manual Edit-Mode brush/eraser selections, plus an interactive WebGPU (`tinyNeDO v2` on D3D12 / Vulkan / Metal) viewport preview for scrubbing animations, dragging bones, and hot-tuning `kPa`, damping, and tissue distribution before offline baking.
- **Full Human <-> AI Agent Parity (`38` public `blender_nedo.api` functions)**: every UI panel action is exposed as deterministic JSON-first Python calls (`describe_capabilities()`, `refine_soft_region()`, `configure_solver()`, `run_preflight()`, `fix_all_preflight_issues()`, Live Preview controls, and cage diagnostics) for LLMs, MCP servers, and headless pipelines.
- **Plain controls**: a softness slider in `kPa`, a soft-tissue damping slider (zero jitter), left/right mirror, and a playback strength slider.
- **Local GPU default + Cloud GPU ready**: defaults to local GPU solving (`LOCAL_SOLVE`, NVIDIA CUDA or experimental Windows AMD OpenCL preview), or switch to free/Pro Google Colab GPU (`GPUDOCK_DIRECT` / `FOLDER_SYNC`) straight from Blender.
- Works with Rigify, UE, MMD, VRoid, Mixamo, KKBP and FBX rigs on Blender 4.2 LTS – 5.x.

---

## Demos

| Narrow burgundy ribbon bites in, then releases | Double-ring staggered unfasten (`Cloth→Soft→Cloth`) |
| :---: | :---: |
| ![Narrow burgundy ribbon pinch and rebound](docs/images/demo_strap_squeeze.gif) | ![Double-ring staggered unfasten](docs/images/demo_double_ring.gif) |
| The narrow ribbon pulls in, digs a deep horizontal groove with soft upper & lower tissue bulge, then springs back on release. | Two non-touching bands (`gap >= 5.12 mm`) deeply indent a `2.5 kPa` soft arm (`14.41 / 12.25 mm`); unfastening Red drives Blue outward `+1.192 mm` purely through soft-tissue back-coupling. |

All demos are real physics solves on Google Colab NVIDIA GPUs (A100 / L4 / T4), with no hidden pushing forces. Measured numbers are in [Technical Details](#technical-details).

---

## The Blender Panel

Press **`N`** in the 3D Viewport and open the **`NeDO Physics`** tab. It opens in **Express Mode** (4 guided cards) with one-click **`[ Easy | Pro ]`** and **`[ English | 中文 ]`** toggles, **Purple** soft cages, **Cyan** proxy collider, anatomical tissue layering, **Refine** brush tools, and **▶ Live Preview** right inside the panel.

![NeDO Character Physics v0.8.0 Express panel in Blender (English)](docs/images/ui_panel_en.png)

---

## Installation

No Git checkout is needed. Works on **Blender 4.2 LTS – 5.x** across Windows, macOS, and Linux.

1. Download `blender_nedo-0.8.0.zip` from [GitHub Releases](https://github.com/sanjiayi314/nedo-character-physics/releases).
2. In Blender, open **`Edit > Preferences > Get Extensions`**, click the top-right dropdown menu, select **`Install from Disk...`**, and choose `blender_nedo-0.8.0.zip`.
3. Alternatively, install from the command line:

   - **Linux**:
     ```bash
     blender --command extension install-file -r user_default --enable blender_nedo-0.8.0.zip
     ```
   - **macOS**:
     ```bash
     /Applications/Blender.app/Contents/MacOS/Blender --command extension install-file -r user_default --enable blender_nedo-0.8.0.zip
     ```
   - **Windows (PowerShell)**:
     ```powershell
     & "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe" --command extension install-file -r user_default --enable .\blender_nedo-0.8.0.zip
     ```

---

## Quick Start · Express Mode & 4-Step Pro Workflow

New here? Follow the illustrated [Beginner Guide](docs/GETTING_STARTED.md) for a full first run.

Open the 3D Viewport sidebar (**`N`**) and select the **`NeDO Physics`** tab. Use the top bar to switch **`[ Easy | Pro ]`** and **`[ English | 中文 ]`**:

### Express Mode *(Default for Beginners)*
1. **Card 1 · Character & Test Motion**: Click **`Auto-Detect Scene`** to pick the character body and run cloth suitability checks on candidate outfits, and optionally apply a **`Bounce`** / **`Twist`** / **`Jog`** test motion (Action/Slot protected).
2. **Card 2 · Softness, Tissue, One-Click Prepare & Live Preview**: Pick a softness preset (`Very Soft 2 kPa` through `Athletic 15 kPa`) or drag **`Softness (kPa)`** (`1.0–100.0 kPa`), optionally switch **`Tissue Distribution`** (`Uniform` / `Natural Soft` / `Anatomical Layered` / `Athletic Firm`) and expand **`Advanced Tissue`**, tune garments with cage-aware **`Auto-Pin`** (`+More` / `-Less` / orange-gray preview), and click **`One-Click Prepare`** to build mirror-symmetric purple soft cages + cyan proxy, clear rest penetration, hide helpers safely (Outliner Eye icon), and run deep Pre-Flight. Need to tweak the soft region? Click **`Refine: Bust`** / **`Refine: Glutes`** to open the unified Edit-Mode **`Add Brush (+)` / `Eraser (-)` / `Mirror L/R`** toolbar. Right below Prepare, click **`▶ Live Preview`** to play animations, drag bones, and tune `kPa`/damping/tissue live before baking. Flagged `Caution` / `Unsuitable` garments surface 1-click **`Split Cloth Parts`** and **`Soft-Body Only`** actions.
3. **Card 3 · Check & Solve**: Set frame range, choose Local GPU (default, with 1-click GPU Setup) or Colab Direct, resolve any Pre-Flight diagnostics via their 1-click repair buttons, and click **`Solve`**.
4. **Card 4 · Playback & Fast MP4 Preview**: Scrub at 60 fps, adjust **`Soft-Body Amplitude`**, set up a studio preview camera (`Full` / `Upper` / `Close-up`), or export a fast Workbench H.264 `.mp4` / Alembic / USD cache.

### Pro Mode *(Full 4-Step Controls)*

1. **Step 1 · Body, Collider Scope & Soft Regions**:
   - Pick your character body mesh, pick a stiffness preset (`Very Soft 2 kPa` – `Athletic 15 kPa`) or drag **`Softness (kPa)`** (`1.0–100.0 kPa`), choose **`Tissue Distribution`** (`Uniform` / `Natural Soft` / `Anatomical Layered` / `Athletic Firm`), and click **`Auto-Build Soft Cages`** (or click **`Refine: Bust` / `Refine: Glutes`** to paint with **`Add Brush (+)` / `Eraser (-)` / `Mirror L/R`** in Edit Mode). Expand **`Advanced: Custom Collider Scope`** only if you need to restrict or offset the watertight proxy (`Full Body`, `Torso & Arms`, `Include/Exclude VG`, `Height Range`, `-5..+10 mm`).
   - Fine-tune individual left/right regions (with **Mirror L/R Changes** enabled by default) and toggle visibility independently with **`Soft Cages (Purple)`** and **`Body Proxy (Cyan)`**.
2. **Step 2 · Garments & Clearance**:
   - Add tight or flowing cloth meshes to **Cloth Items**, configure optional `Pin` vertex group (leave blank for `0`-pin free cloth) and per-garment material parameters, run **`Repair Non-Manifold Seams`** (preserves Shape Keys & UVs) if T-junction seams exist, and click **`Clear Rest Penetration`** to guarantee clean rest-pose clearance.
3. **Step 3 · Choose Compute Backend**:
   - Select **Colab Direct (GPUDock)**, **Folder / Drive Sync**, or **Local NVIDIA CUDA Direct**, and run the built-in connection or environment check (real NeDO physics requires NVIDIA CUDA + Warp/Triton; without local CUDA + `.pt` weights, local solve fails fast and steers you to Colab Direct instead of silently returning fake mock output).
4. **Step 4 · Pre-Flight, Solve, Playback & Export**:
   - Click **`Run Pre-Flight Check`** to verify character dimensions (cropped torsos `[0.20, 1.2) m` warn cleanly without blocking), watertight proxy, and clean cloth topology.
   - Click **`Solve`**—verified `.pc2` caches are auto-mounted via `MESH_CACHE` modifiers (`NeDO_Cloth_Cache`, `NeDO_SoftBody*_Cache`) with post-Armature deform ordering and preserved `frame_start`.
   - Scrub at 60 fps, dial the live **`Soft-Body Amplitude`** slider (`0.0–1.0`) non-destructively, and optionally click **`Export Alembic (.abc)`** or **`Export USD (.usd)`** to send baked geometry caches straight to Unreal Engine, Unity, Maya, or Houdini.

---

## Compute Backends & Live Preview Setup

| Mode | Purpose | GPU / Hardware | Requirements |
| --- | --- | --- | --- |
| **Live Viewport Preview (`WebGPU / tinyNeDO v2`)** | Interactive soft-body tuning, timeline playback & paused bone dragging before baking | **Any modern GPU** (NVIDIA, AMD, Apple Silicon via D3D12 / Vulkan / Metal) | Isolated external venv: `pip install wgpu numpy scipy` (Apache-2.0 shaders & 45 KB weights bundled in zip) |
| **Local NVIDIA CUDA (`LOCAL_SOLVE`, Default)** | Full two-way `Cloth ↔ Soft-Body` offline baking on your own PC | Local NVIDIA CUDA GPU | Python 3.11+ with CUDA `torch`, `scipy`, `numpy`, `wildmeshing`/`pytetwild`, upstream `nedo`, `warp-lang`, and `.pt` weights |
| **Colab Direct (`GPUDOCK_DIRECT`)** | One-click cloud L4/A100/T4 full baking directly from Blender when local GPU is unavailable | Google Colab NVIDIA GPU | Local `gpudock-core` Python environment authenticated with Google Colab |
| **Folder / Drive Sync (`FOLDER_SYNC`)** | Full baking via Colab Notebook or shared-folder render node without local CLI setup | Google Colab / remote CUDA GPU | [`notebooks/nedo_colab_worker.ipynb`](notebooks/nedo_colab_worker.ipynb) + synced folder |
| **Experimental AMD OpenCL (`v0.7.0`, Opt-in)** | Opt-in local offline coupled baking *(off by default; does not affect CUDA or Colab)* | **Windows 10 x64 RX 6650 XT only** | Externally prepared vetted runtime — see [AMD OpenCL setup](docs/amd_opencl_setup.md) |

> **Preferences Note**: All Python paths in Add-on Preferences default to blank. You only configure the backend you actually use: **NVIDIA CUDA** users keep Compute Device on `Auto / CUDA` (leaving AMD OpenCL unchecked and blank); **Colab Direct** users only configure `gpudock` (or leave blank for auto-detection); **Live Preview** only requires a small external venv with `pip install wgpu numpy scipy` (works across NVIDIA, AMD, and Apple Silicon).

### 1. Local NVIDIA CUDA Direct (`LOCAL_SOLVE`)

Install the Python solver environment locally:

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1

pip install -e ".[solver,meshing]"
```

In Blender (`Edit > Preferences > Add-ons > NeDO Character Physics > Local NVIDIA CUDA Solve`), optionally point **Local Python** to `.venv/bin/python` (or `.venv\Scripts\python.exe`), keep Compute Device on `AUTO` / `CUDA`, then click **`Check Local Environment`** in Step 3. Real coupled NeDO physics requires an NVIDIA CUDA GPU together with upstream `nedo`, `warp-lang`, and pretrained `.pt` weights; if any component is absent, Step 3 and `Solve` fail fast and direct you to **Colab Direct (`GPUDOCK_DIRECT`)** or **Folder / Drive Sync (`FOLDER_SYNC`)** rather than silently outputting mock geometry.

### Experimental local AMD OpenCL

In v0.7.0 this preview adds cloth ground contact/friction, axis-specific compliant pins, per-cage gravity, opt-in dual/unified normalization, curated attachment CLI input, frame-boundary CLI checkpoints, and verified manual cache rebind. See [qualification and usage](docs/amd_opencl_setup.md#6-use-the-v070-preview-features).

Separate opt-in for the Windows 10 AMD Radeon RX 6650 XT configuration listed in the [setup guide](docs/amd_opencl_setup.md). It is not AUTO and does not change the NVIDIA CUDA or Colab routes. The driver runs the inner coupled solver; Blender still uses CPU for setup and PC2 I/O. Other GPUs and OS configurations are not qualified.

### 2. One-Click Colab Direct (`GPUDOCK_DIRECT`)

Install `gpudock-core` in a separate local Python environment and authenticate your Colab account. In Blender Preferences, set the `gpudock` Python path (or leave blank for auto-detection), click **`Check GPUDock`** in Step 3, and click **`Solve`**. The bridge automatically queues `L4,A100,T4`, streams live progress, verifies SHA-256 manifests, and unconditionally releases the Colab GPU in a `finally:` block.

### 3. Google Drive / Folder Sync (`FOLDER_SYNC`)

1. Open [`notebooks/nedo_colab_worker.ipynb`](notebooks/nedo_colab_worker.ipynb) in Google Colab (**NVIDIA L4**, **A100**, or **T4**).
2. Run **Cell 1** (creates or restores cached `micromamba` `nedo` env in ~20 s after first run), **Cell 2** (clones official [`zhojyu/nedo`](https://github.com/zhojyu/nedo) + official `checkpoints/2026-12-05.pt` and syncs `nedo-character-physics`), optional **Cell 3** (M0/M1a/M1b GPU checks), and **Cell 4** (`worker.folder_watcher`).
3. Point Blender Preferences' sync directory to your locally mounted Google Drive folder (e.g., `~/Google Drive/My Drive/nedo_sync` or `G:\My Drive\nedo_sync`).

### 4. Real-Time Live Viewport Preview (`tinyNeDO v2` WebGPU: D3D12 / Vulkan / Metal)

Live Viewport Preview runs in an isolated external Python environment so Blender's embedded Python stays clean. Install the prebuilt wheels once:

```bash
python -m venv .venv_live
# Linux / macOS: source .venv_live/bin/activate
# Windows (PowerShell): .\.venv_live\Scripts\Activate.ps1

pip install wgpu numpy scipy
```

In Blender (`Edit > Preferences > Add-ons > NeDO Character Physics > Live Viewport Preview GPU (WebGPU / tinyNeDO v2)`), point **Live Preview Python** to `.venv_live/bin/python` (or `.venv_live\Scripts\python.exe`), keep **Live Preview Backend** on **`Auto (Recommended)`** (automatically prefers **D3D12** on Windows AMD, **Vulkan** on NVIDIA/Linux, and **Metal** on macOS), and click **`Check Live Preview GPU`**. Then click **`▶ Live Preview`** in Express Card 2 or Pro Step 3 to scrub/play animations, drag bones while paused, and hot-update `kPa`, damping, and `Tissue Distribution` live before clicking **`Solve`** for full offline coupled baking.

---

## AI Agent & Headless Automation (`blender_nedo.api`)

Every workflow in the Blender panel is also exposed as a deterministic, JSON-first Python API (**38** public functions in `blender_nedo.api`), designed for LLMs, MCP servers, and automated render pipelines. See [`docs/AI_AGENT_GUIDE.md`](docs/AI_AGENT_GUIDE.md) for the full contract.

```python
import bl_ext.user_default.blender_nedo as nedo

caps = nedo.api.describe_capabilities()  # self-describing schema (38 functions)
report = nedo.api.setup_character(soft_mode="BUST_AUTO", young_kpa=4.0, tissue_preset="ANATOMICAL_LAYERED")
diag = nedo.api.inspect_soft_cage_diagnostics()
```

---

## Known Scope & Limitations

- **Live Viewport Preview (`v0.8.0`)** simulates soft bodies, dynamic skeleton pins, and bone-driven body capsule colliders for instant lookdev; full two-way `Cloth ↔ Soft-Body` contact runs in **Offline Solve**.
- **Experimental Windows AMD OpenCL** offline baking is scoped strictly to Windows 10 x64 + RX 6650 XT and disabled by default (NVIDIA CUDA and Colab routes are unaffected; on Blender 5.4 Alpha, switching the Blender viewport backend to OpenGL avoids Vulkan TDR driver resets during long heavy OpenCL bakes).
- **Upstream Pretrained Weights** (`checkpoints/2026-12-05.pt`) for full offline CUDA/Colab NeDO solves are downloaded from [`zhojyu/nedo`](https://github.com/zhojyu/nedo) and are not bundled inside the extension zip.

---

## Technical Details

Everything below is for readers who want the measured numbers, the internals, or to build and test the project.

### Four-Panel Pipeline Showcase

![NeDO Character Physics Real Colab GPU 4-Panel Showcase](docs/images/showcase_pipeline.png)

*4-panel real **Google Colab NVIDIA GPU (A100 / L4)** pure-physics showcase (`docs/images/showcase_pipeline.png`, `0` invisible external forces, `soft_external_accel=None`, no post-cache `SOLIDIFY`) on a 100% static watertight matte-alabaster plaster torso (`0` skeletal animation) cropped from Blender Studio's **CC0 1.0** `GEO-body_female_realistic` (`scripts/build_torso_interaction_demo.py`, `scripts/render_torso_demos.py`): tight skin-hugging soft cages & recessed proxy, narrow burgundy woven ribbon pinch & upper/lower tissue bulge, elastic snap-back rebound, and 0-pin silk scarf drop.*

### Real Colab NVIDIA GPU Pure-Physics Coupling Demos (`0` External Forces)

| Demo A · Pure `Cloth→Soft→Cloth` Narrow Burgundy Ribbon Deep Pinch & Bulge | Demo B · Double-Ring Staggered Unfasten (`Cloth→Soft→Cloth` Back-Coupling) |
| :---: | :---: |
| **90f (GIF `F01–F73`) · `7.5 kPa` (`ν=0.475`, `damping=14.0/s`) · `12` rear pins (`98.55%` free) · `0` external force**<br>Pure kinematic straight-back pull (`2.6 cm` fine-woven deep burgundy ribbon, `stretch_scale=420`, `friction=0.64`) with native per-substep viscoelastic damping: peak pinch (`F51`) carves a calm, jitter-free horizontal groove **`indent = -21.55 mm`** (`max = 28.73 mm`, `RMS = 12.36 mm`, `<0.05 mm` hold ripple) with pronounced upper & lower tissue pillowing (**`upper_bulge = +3.34 mm`**, **`lower_bulge = +7.12 mm`**), followed by a single smooth elastic rebound **`+16.43 mm`** (`F58`) that settles calmly to rest. **`0`** cloth-tet / cloth-cloth intersections, **`0.0 mm`** body depth, **`0.0 mm`** pin drift (`min_sd = +2.21 mm`). | **120f (960 substeps) · Colab T4 `gpu_nedo` · `2.5 kPa` · `shrink_ratio=0.72` + `seam_open_frame` · `0` external force**<br>Controlled 3-case study (`Rigid`, `Coupled Soft`, `Hold Control`, identical weights & mesh): Red (`14.41 mm` indent) and Blue (`12.25 mm` indent, midpoint `11.55 mm`) bands stay **`>= 5.12 mm`** apart across all 960 substeps (`> 2× contact_radius = 3.0 mm`, zero direct band contact). Unfastening Red at `F55` drives untouched Blue outward by **`+1.192 mm`** at `F56` (`13.4×` above `0.089 mm` hold ripple); after Blue opens at `F85`, residual arm displacement settles to **`0.008 mm`**. |

---

## Highlights in `v0.8.0`

- **Anatomical Layered Soft Tissue (`nedo_hybrid/tissue_field.py`, `runner.py`, `blender_nedo/properties.py`, `exporter.py`, `ui.py`, `api.py`)**:
  - Replaces uniform single-`kPa` "jelly" deformation with four continuous rest-pose spatial influence fields—chest-wall base transition, subcutaneous surface fat, inner core, and upper suspension ligament support—computed in strictly SO(3) rotation-invariant local geometry coordinates (anchored to the evaluated spine up-axis) with shared-face adjacency smoothing (`<= 1.8×` jump cap), coarse-mesh contrast attenuation, and bounded volume-weighted normalization preserving `vol_mean_scale = 1.0` and total cage mass (`density ∈ [920, 1060] kg/m³`).
  - Exposes 4 presets (**`Uniform`** default `0` for 100% legacy `.blend` compatibility, **`Natural Soft`**, **`Anatomical Layered`**, **`Athletic Firm`**) and 3 collapsible **`Advanced Tissue`** sliders (**`Surface Softness`**, **`Core Firmness`**, **`Upper Support`**) with `target_body_obj`-scoped L/R mirror sync.
  - Decouples real `vertex_mass` from effective elastic volume `V_eff = s_i · V_i` under `lame_shift=True`, running identically across CUDA, CPU, WebGPU, and the unmodified SHA-256-locked AMD OpenCL runtime (`0` lines edited under `amd_opencl/runtime/`, max relative L2 error `2.769e-05` on RX 6650 XT vs exact FP64 reference).
- **Real-Time Live Viewport Preview (`blender_nedo/live_preview.py`, `nedo_hybrid/live_protocol.py`, `nedo_hybrid/live_assets/`, `worker/live_preview_worker.py`)**:
  - Launches an isolated resident WebGPU worker (`tinyNeDO v2` WGSL compute shaders + 45 KB FP32 weights, Apache-2.0 vendored from [`wrong-nebula/tinyNeDO`](https://github.com/wrong-nebula/tinyNeDO) commit `4add69b0a58375a8cace0a77036ca5d99e071dfa`) communicating over cross-version zero-pickle double-buffered `SharedMemory` (`NDLP` v1) + authenticated loopback TCP JSONL.
  - Shares tetrahedral preparation (`tet_builder.build_soft_body_tets` + rest-geometry SHA-256 warm `.npz` cache), `lame_parameters(..., lame_shift=True)`, `compute_tissue_field(...)`, bone-driven analytical body capsule colliders (up to 10 capsules), rigid Kabsch chest-wall pin tracking, and multi-cage `relative_damping.wgsl` with offline baking. Supports timeline playback, paused interactive bone dragging, timeline jump reset, and non-blocking hot updates of `kPa`, damping, density, gravity scale, and tissue presets without recreating the GPU device. *(First-release live preview focuses on soft bodies + dynamic skeleton pins + body capsule collisions; full two-way cloth-soft coupling stays in offline baking.)*
  - Non-destructive viewport display (`_NeDO_LivePreview_<body_name>`, `hide_render = True`, Outliner Eye-icon `hide_set(True)` keeping Armature Depsgraph live, fast Blender 5.4 `attributes["position"]` upload with 4.2 fallback, zero-recursion `depsgraph_update_post` filtering, and 100% zero-pollution cleanup on `STOP`, `Esc`, `Undo`, `Render`, file load, `unregister()`, Bake start, or worker crash).
  - **Verified RX 6650 XT D3D12 Parity & Speed**: Matches exact FP64 SNH implicit Euler reference well inside parity gates (`UNIFORM`: sag `0.24%`, freq `1.12%`, rebound `0.26%`, RMS `0.101% L`; `ANATOMICAL_LAYERED`: sag `0.10%`, freq `1.85%`, rebound `0.15%`, RMS `0.111% L`; `0` inverted tets, `0` NaNs). Standalone 1,024-vert / 4,550-tet 6:1 cage + 8 capsules steps at `P50 = 3.06 ms / P95 = 3.49 ms` on D3D12 (`13.0×` faster than OpenCL Resident `39.67 ms` at `2x8`, `7.1×` faster than AMD Vulkan FP32 `21.64 ms`), and Blender 5.4 `attributes["position"]` display overhead measures `P50 = 1.13 ms / P95 = 2.14 ms` on a 31,324-vert character.
- **Zero-Crease Soft Cages, Purple Overlays & Edit-Mode Brush/Eraser UX (`blender_nedo/soft_cage_builder.py`, `express_tools.py`, `ui.py`, `operators.py`)**:
  - Mirror-pair L/R cage generation (`0.000 mm` symmetry, zero cleavage gap), curved chest-wall Pin classification (`outer_front_pin_count = 0`, pulling `pin_y_min` up to `+17.8 mm` deeper across auto & manual modes), and 3D Euclidean boundary + `BVHTree` pin-clearance weight blending with 8-pass constrained smoothing (`max_skin_outside_mm = 0.0`, `max_1ring_weight_jump <= 0.237`) and `feather_rings=4` cosine feathering for pure manual selections.
  - Permanently renders soft cages in **Purple** (auto-hidden during body Edit Mode), adds a unified Edit-Mode **`Add Brush (+)` / `Eraser (-)` / `Mirror L/R`** toolbar with direct per-region **`Refine: Bust` / `Refine: Glutes`** entrypoints, adds **`Very Soft (2 kPa)`** preset (`1.0 kPa` slider min) + duration-aware test motions (`<= 1.5 g`), and wraps all Pre-Flight warnings cleanly without truncation.
- **100% Human <-> LLM API Parity (`blender_nedo/api.py`, [`docs/AI_AGENT_GUIDE.md`](docs/AI_AGENT_GUIDE.md))**:
  - Exposes **38** deterministic JSON-first functions including self-describing `describe_capabilities()`, `refine_soft_region()`, `enter_manual_selection()`, `exit_manual_selection()`, `set_helper_visibility()`, `run_preflight()`, `fix_all_preflight_issues()`, `soft_body_only()`, `configure_solver()`, `check_environment()` (recursive secret redaction), `inspect_soft_cage_diagnostics()`, and uniform operator JSON reporting.
- **Single-Zip Standalone Install**: Download `blender_nedo-0.8.0.zip` from GitHub Releases and install directly into Blender 4.2+ / 5.x—`_bundled_runtime/` (including `live_preview_worker.py` and Apache-2.0 `tinyNeDO v2` assets) is embedded, requiring zero repository clone.

### Prior Milestones (`v0.4` – `v0.7`)

Full technical release notes for every version live in [`CHANGELOG.md`](CHANGELOG.md):

| Version | Core Milestones |
| --- | --- |
| **`v0.7.0`** | Experimental Windows AMD OpenCL parity: cloth ground friction, axis-locked compliant pins, per-cage gravity, opt-in dual/unified normalization, frame-boundary CLI checkpoints, curated stitch CLI input, and verified manual AMD cache rebinding. |
| **`v0.6.2`** | Express Easy Mode (`[Easy \| Pro]`), cloth suitability triage (`Caution`/`Unsuitable`), cage-aware Auto-Pin, non-destructive Split Cloth Parts, Soft-Body Only fallback, test motions, fast MP4 preview, P0 `hide_viewport` Depsgraph fix, and `LOCAL_SOLVE` default. |
| **`v0.6.0` – `v0.6.1`** | Local footprint proxy recess (`FOOTPRINT_REMESH`), rigid-frame Kabsch pins, per-cage gravity compensation, cross-cloth breakable stitches, thin-layer follower, 5-gate deep Pre-Flight, resilient Colab detach/reconnect, and initial RX 6650 XT OpenCL preview. |
| **`v0.5.0`** | Per-cage multi-domain normalization (`K = 1 + S`), short-tet contact filtering, rest-length tightening (`shrink_ratio`), staggered seam unfasten, KKT ground contact, anchor-relative viscoelastic damping, and `4.08×` sparse target transport. |
| **`v0.4.x`** | Core `DualDomainOptimizer` + float32 underflow guard, tight skin-hugging cages (`0` outside verts, `2.8–3.1 mm` overhang), 5 watertight proxy scopes, Rigify/UE4/MMD/VRoid/Mixamo/KKBP auto-rigging, Alembic/USD bake export, and single-zip packaging. |

### Real Colab NVIDIA A100 GPU Identical-Pinch Stiffness Comparison (`Rigid 0.0 mm` vs `Soft 7.5 kPa: -21.6 mm` vs `Firm 22.0 kPa: -11.2 mm`)

![Bounded kPa Stiffness & Rigid-vs-Soft Narrow Burgundy Ribbon Pinch Comparison on Real Colab NVIDIA A100 GPU](docs/images/stiffness_comparison.png)

*Identical 90-frame kinematic rear-tie narrow burgundy ribbon pinch (`F51`, `0` invisible external forces, native per-substep `damping_rate = 14.0/s`) solved on **Google Colab NVIDIA A100 GPU** across three controlled runs on the static matte-alabaster plaster torso (`0` cloth-tet / cloth-cloth intersections, `0.0 mm` body depth across all runs):*

| Run (`90` frames, `F51`, Colab A100 GPU) | Soft Stiffness | Apex Indentation | Soft Max Disp | Soft RMS | Intersections / Body Depth |
| --- | --- | --- | --- | --- | --- |
| **`torso_strap_rigid`** (Rigid Body Control) | — *(rigid)* | **`0.00 mm`** | `0.00 mm` | `0.00 mm` | `0` (`min_sd = +1.71 mm`) / `0.0 mm` |
| **`torso_strap_75kpa`** (Soft Burgundy Ribbon Pinch) | `7.5 kPa` | **`-21.55 mm`** | `28.73 mm` | `12.36 mm` | `0` (`min_sd = +2.21 mm`) / `0.0 mm` |
| **`torso_strap_22kpa`** (Firm Burgundy Ribbon Pinch) | `22.0 kPa` | **`-11.20 mm`** | `17.82 mm` | `7.01 mm` | `0` (`min_sd = +2.51 mm`) / `0.0 mm` |

*Under the exact same pure cloth-driven ribbon tension, groove depth scales monotonically with bounded `kPa` stiffness: `Rigid 0.0 mm` < `Firm 22.0 kPa (-11.20 mm)` < `Soft 7.5 kPa (-21.55 mm)`.*

---

## Positioning & Related Projects

Several excellent open-source projects bring NeDO or garment simulation into Blender. **`nedo-character-physics`** focuses on **rigged-character anatomical soft-tissue + garment coupling**, combining 1-click zero-crease preprocessing, interactive WebGPU Live Preview on any modern GPU, full 38-function LLM API parity, and flexible local/Colab offline baking.

| Project | Focus & Strength | Compute Backend | Automated Rigged-Character Prep (Auto Cages / Proxy / Rest Clearance) |
| --- | --- | --- | --- |
| [`zhojyu/nedo`](https://github.com/zhojyu/nedo) | Upstream research framework & pretrained `LearnedOptimizer` weights (Apache-2.0) | PyTorch + NVIDIA Warp (CUDA) | Core physics research repo (no Blender addon) |
| [`Ni-zav/nedo-blender`](https://github.com/Ni-zav/nedo-blender) | Zero-dependency general cloth & soft-body simulator with native C99 multi-threaded CPU kernels, viewport playback & tearing | Local CPU (C99 / NumPy, zero PyTorch) | General solver; expects user-prepared meshes |
| [`LUKE-hyungjin/newton-blender`](https://github.com/LUKE-hyungjin/newton-blender) | Dual NeDO + Newton cloth solver with live interactive collider dragging | Local Apple Metal / NVIDIA WSL2 | Cloth + collider focused (soft bodies planned) |
| [`tsist/blender-garment-pattern-workflow`](https://github.com/tsist/blender-garment-pattern-workflow) | 2D millimeter sewing pattern CAD, AAMA/ASTM DXF I/O, 28 fabrics, zippers & staged dressing | Local NVIDIA Warp GPU | Garment CAD & tailoring workflow |
| **`nedo-character-physics` (This Repo)** | **Rigged-character anatomical layered soft-tissue + tight/flowing garment coupling**, real-time WebGPU Live Preview, Express Easy Mode & 38-function LLM API | **Live Preview: WebGPU (NVIDIA/AMD/Apple Silicon)** · **Offline Bake: Local CUDA, Colab Direct, Drive Sync & opt-in RX 6650 XT OpenCL** | **Full 1-click automation**: mirror-symmetric zero-crease cages (auto + manual brush/eraser), 5-scope fold-free proxy, Auto-Pin & rest clearance |

---

## Try the Reproducible Showcase Scripts (Zero Copyright)

Reproduce either the **static CC0 matte-alabaster plaster torso interaction demos** (`scripts/build_torso_interaction_demo.py`, using Blender Studio's CC0 1.0 `GEO-body_female_realistic`) or the **100% offline Apache-2.0 procedural studio figure** (`scripts/generate_demo_character.py`):

- **Linux / macOS**:
  ```bash
  # Zero-network Apache-2.0 procedural rigged studio figure + NeDO setup
  blender --background --factory-startup --python-exit-code 1 \
    --python scripts/generate_demo_character.py -- \
    --output ./showcase_character.blend --run-nedo-setup

  # Static CC0 matte-alabaster plaster torso + silk strap cinch / 0-pin scarf drop
  blender --background --factory-startup --python-exit-code 1 \
    --python scripts/build_torso_interaction_demo.py -- \
    --mode strap_squeeze --output ./torso_strap_55kpa.blend
  ```
- **Windows (PowerShell)**:
  ```powershell
  $BLENDER = "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"

  & $BLENDER --background --factory-startup --python-exit-code 1 `
    --python scripts\generate_demo_character.py -- `
    --output .\showcase_character.blend --run-nedo-setup

  & $BLENDER --background --factory-startup --python-exit-code 1 `
    --python scripts\build_torso_interaction_demo.py -- `
    --mode strap_squeeze --output .\torso_strap_55kpa.blend
  ```

---

## Build from Source

```bash
git clone https://github.com/sanjiayi314/nedo-character-physics.git
cd nedo-character-physics

# Package self-contained extension zip into dist/
python scripts/build_release.py --output-dir dist

# Optional: validate & build using your local Blender executable
python scripts/build_release.py --output-dir dist --blender /path/to/blender
```

Then install `dist/blender_nedo-0.8.0.zip` via Preferences or `--command extension install-file`.

---

## Repository Layout

```text
nedo-character-physics/
├── blender_nedo/                  # Zero-dependency Blender 4.2–5.x extension (internal id: blender_nedo)
│   ├── blender_manifest.toml      # Extension metadata (v0.8.0, blender_version_min = "4.2.0")
│   ├── properties.py              # Scene/item properties (Easy/Pro, kPa, tissue layering, Live Preview state)
│   ├── ui.py / i18n.py            # Express Easy Mode, Edit-Mode brush toolbar & 4-step Pro bilingual N-Panel
│   ├── express_tools.py           # Auto-detect triage, purple helper overlay, Auto-Pin, split islands, motions, MP4
│   ├── live_preview.py            # Non-destructive Blender 4.2–5.x live viewport preview controller & teardown
│   ├── amd_opencl_client.py / amd_rebind.py  # Opt-in AMD OpenCL probe & verified cache rebinding
│   ├── operators.py               # Express prepare, live preview ops, brush selection, 1-click fixes, solve & export
│   ├── soft_cage_builder.py       # Zero-crease mirror-pair & manual feathered cages + diagnostics + clearance
│   ├── proxy_collider.py          # Watertight proxy collider (5 scopes, pre-remesh offset, cumulative recess)
│   ├── bake_exporter.py           # One-click Alembic (.abc) & USD (.usd) export for baked caches
│   ├── cloth_controls.py          # Per-cloth shrink_ratio, seam_open_frame & ground plane UI/export
│   ├── deep_preflight.py          # 5-gate local pre-flight (sag, divergence, stretch, pins, intersections)
│   ├── garment_transfer.py        # k-NN IDW thin-layer PC2 follower, ribbon groove & bicubic upsampler
│   ├── sparse_transport.py        # Sparse active-target vertex export & lossless .sparse.pc2 import
│   ├── api.py                     # 38-function deterministic JSON-first API (100% Human <-> LLM parity)
│   ├── gpudock_client.py          # Bundled runtime discovery + Local CUDA / GPUDock subprocess client
│   ├── exporter.py / importer.py  # Pre-flight check, job.npz export, SHA-256 verified PC2 import
├── nedo_hybrid/                   # Coupled tetrahedral soft-body + cloth solver library
│   ├── coords.py / pc2.py         # Z-up <-> Y-up transforms & pure-NumPy .pc2 I/O
│   ├── manifest.py / sanitizer.py # SHA-256 manifests, pickle-free NPZ, lossless mesh sanitizer
│   ├── tet_builder.py             # wildmeshing/pytetwild tetrahedralization & barycentric skinning
│   ├── tissue_field.py            # Pure-NumPy 4-field anatomical layered stiffness & density generator
│   ├── broadphase_budget.py       # Adaptive broadphase query-radius budget for resident OpenCL jobs
│   ├── native_checkpoint.py / native_attachment_input.py  # OpenCL checkpoints & curated stitch CLI input
│   ├── live_protocol.py           # Zero-pickle NDLP v1 SharedMemory + TCP JSONL live preview protocol
│   ├── live_assets/               # Vendored Apache-2.0 tinyNeDO v2 WGSL shaders, 45 KB weights & NOTICE
│   ├── hybrid_model.py            # HybridModelBuilder ([Cloth|Tet]), Morton reorder & short-tet filter
│   ├── hybrid_solver.py           # Per-cage/dual-domain optimizer, HybridSolver, pre-roll & checkpoints
│   ├── cloth_controls.py          # Tightening shrink, seam unfasten & KKT ground contact wrappers
│   ├── relative_damping.py        # Tikhonov-stabilized anchor-relative soft-tissue damping
│   ├── soft_gravity.py            # Per-cage Y-up soft-body gravity compensation energy wrapper
│   ├── stability.py / baseline.py # CageMonitor, kinematic pinned-base separation, diagnostics & baseline
│   ├── dynamic_pins.py / sparse_transport.py  # Scheduled pin release & sparse target codec
│   └── runner.py                  # End-to-end solver CLI (GPU NeDO + soft_external_accel + 0-pin + mock-solve)
├── worker/
│   ├── live_preview_worker.py     # Standalone resident WebGPU (tinyNeDO v2 D3D12/Vulkan/Metal) preview worker
│   ├── local_runner.py            # Local NVIDIA CUDA direct solver bridge (fail-fast without CUDA/weights)
│   ├── opencl_runner.py           # Experimental Windows AMD OpenCL local solver bridge
│   ├── gpudock_bridge.py          # GPUDock Colab direct bridge with unconditional GPU teardown
│   ├── folder_watcher.py          # Two-phase Google Drive / local folder sync daemon
│   └── requirements-extra.txt     # Apache-2.0 compatible extra dependencies
├── scripts/
│   ├── build_release.py                 # Self-contained single-zip extension packager
│   ├── spikes/                          # Reproducible RX 6650 XT WebGPU & Blender 5.4 display benchmarks
│   ├── double_ring_demo.py              # Reproducible 3-case double-ring back-coupling GPU benchmark & checker
│   ├── render_double_ring.py            # Comparison & detail-strip renderer for Demo B
│   ├── build_torso_interaction_demo.py  # Static CC0 plaster torso strap-cinch & 0-pin scarf-drop builder
│   ├── render_torso_demos.py            # Quantitative audit & studio showcase renderer for torso demos
│   ├── build_cc0_showcase.py            # Full-body CC0 realistic female + open-back rib-knit sweater builder
│   ├── generate_demo_character.py       # Zero-copyright procedural rigged studio figure generator
│   └── render_showcase.py               # Automated 4-panel showcase pipeline renderer
├── notebooks/
│   └── nedo_colab_worker.ipynb    # Colab Pro CUDA 12 worker notebook (micromamba + Drive cache)
├── docs/
│   ├── AI_AGENT_GUIDE.md          # Deterministic Python / MCP tool contract for external AI agents
│   └── images/
│       ├── ui_panel_en.png            # Blender N-Panel walkthrough screenshot (English)
│       ├── ui_panel_zh.png            # Blender N-Panel walkthrough screenshot (Simplified Chinese)
│       ├── showcase_pipeline.png      # Real Colab GPU 4-panel tight-cage & ribbon-pinch showcase (CC0 torso)
│       ├── demo_strap_squeeze.gif     # Dual-view pure Cloth->Soft->Cloth narrow burgundy ribbon deep pinch & rebound
│       ├── demo_double_ring.gif       # Colab T4 3-case double-ring staggered unfasten (2.5 kPa, 14.41 mm pinch, +1.192 mm back-coupling)
│       ├── showcase_motion.gif        # Synced showcase motion alias of demo_strap_squeeze.gif
│       └── stiffness_comparison.png   # Real Colab A100 GPU Rigid 0.0 vs Soft 7.5 kPa vs Firm 22.0 kPa
├── demo_interactive/              # Optional standalone Three.js interactive browser playground
├── tests/                         # CPU unit tests, bridge tests, headless Blender & Colab GPU tests
└── .github/workflows/ci.yml       # CI test matrix, extension packaging check & tagged Releases
```

---

## Testing & Verification

```bash
# Install dev deps + CPU PyTorch
pip install -e ".[dev]"
pip install --index-url https://download.pytorch.org/whl/cpu torch

# 1. Full CPU unit, tissue parity, live preview protocol & release hygiene tests (skips bpy tests outside Blender)
pytest -v -W error

# 1b. Focused v0.8.0 anatomical tissue, live preview & LLM API parity suites (use wgpu venv for GPU parity gate)
pytest -v -W error tests/test_anatomical_tissue_parity.py tests/test_live_preview_parity.py tests/test_llm_api_parity.py tests/test_v070_fixes.py

# 2. Offline folder-watcher mock-solve smoke test
python -m worker.folder_watcher --sync-dir ./tmp_sync --mock-solve --once

# 3. Headless Blender integration & live preview lifecycle tests (Linux / macOS / Windows)
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_live_preview_lifecycle.py
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_express_and_fixes.py
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_v030_headless.py
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_headless.py
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_extended_regions_and_export.py
```

---

## License & Notices

- Released under the **Apache License 2.0** — see [`LICENSE`](LICENSE).
- Third-party attributions, license boundaries (Blender GPL host vs. Apache-2.0 extension scripts, `wildmeshing`/`pytetwild`, upstream `zhojyu/nedo`, vendored Apache-2.0 `wrong-nebula/tinyNeDO` live-preview shaders & 45 KB weights in [`nedo_hybrid/live_assets/NOTICE`](nedo_hybrid/live_assets/NOTICE), Blender Studio CC0 1.0 `human-base-meshes-bundle-v1.4.1`), and the zero-copyright asset policy are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- Pretrained upstream weights (`checkpoints/2026-12-05.pt`) are **not** redistributed here and are downloaded directly from [`zhojyu/nedo`](https://github.com/zhojyu/nedo).
- See [`CHANGELOG.md`](CHANGELOG.md) for release history and [`CONTRIBUTING.md`](CONTRIBUTING.md) to get involved.
