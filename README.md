# NeDO Character Physics (`nedo-character-physics` v0.9.1)

**English** | [简体中文](README_CN.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Blender: 4.2 - 5.x](https://img.shields.io/badge/Blender-4.2%20--%205.x-orange.svg?logo=blender&logoColor=white)](blender_nedo/blender_manifest.toml)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![CI](https://github.com/sanjiayi314/nedo-character-physics/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sanjiayi314/nedo-character-physics/blob/main/notebooks/nedo_colab_worker.ipynb)

---

A Blender add-on that makes the soft parts of a rigged character (bust, glutes) jiggle, squash and bounce back, while tight or flowing clothes press into them and slide over them. It is built on the upstream [`zhojyu/nedo`](https://github.com/zhojyu/nedo) physics solver (Apache-2.0).

- **Express Easy Mode (`[Easy | Pro]`)**: one-click scene auto-detect with cloth suitability triage (`Caution` / `Unsuitable` alerts), one-click Prepare (cages, proxy, clearance, cage-aware Auto-Pin & deep Pre-Flight), Soft-Body Only fallback, non-destructive Split Cloth Parts, built-in test motions, and 1-click Pre-Flight auto-fixes.
- **Multi-Part Garment Proxy, Piping & Cord Followers (`v0.8.1`)**: automatic garment role classification (`SIM_CLOTH` / `FOLLOWER_TRIM` / `RIGID_ACCESSORY` / `FIXED_KINEMATIC`), non-destructive single-layer simulation proxy preserving exact Pin identities/weights, 1-call visual follower binding (high-res `SURFACE_DEFORM` bodice + poke-through guard, rigid-section centerline `RING_PC2` piping, smooth body-wrapping `SOFT_TIE_PC2` back cords), `< 0.3 s` AMD OpenCL broadphase budget preflight, and proxy-aware Alembic/USD export.
- **Anatomical Layered Soft Tissue, Zero-Crease Cages & Live Viewport Preview (`v0.8.0` – `v0.8.1`)**: depth-calibrated four-field rest-pose tissue layering (`Uniform` / `Natural Soft` / `Anatomical Layered` / `Athletic Firm`) without front-to-back stiffness cliffs, full lower-rear overhang coverage + automatic undercut split-normal repair, shared offline/live strain-limited `SkinPatch` with Kabsch rotation sync, mirror-symmetric (`0.000 mm`) soft cages across auto & Edit-Mode brush/eraser selections, and interactive WebGPU (`tinyNeDO v2` on D3D12 / Vulkan / Metal) viewport preview.
- **Full Human <-> AI Agent Parity (`49` public `blender_nedo.api` functions)**: every UI panel action is exposed as deterministic JSON-first Python calls (`describe_capabilities()`, `smart_detect_scene()`, `build_cloth_sim_proxy()`, `bind_cloth_followers()`, `restore_cloth_sources()`, `refine_soft_region()`, `configure_solver()`, `run_preflight()`, `fix_all_preflight_issues()`, Live Preview controls, and cage diagnostics) for LLMs, MCP servers, and headless pipelines.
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

![NeDO Character Physics v0.9.0 Express panel in Blender (English)](docs/images/ui_panel_en.png)

---

## Installation

[Managed local Python setup (development branch)](docs/MANAGED_RUNTIME.md)

No Git checkout is needed. Works on **Blender 4.2 LTS – 5.x** across Windows, macOS, and Linux.

1. Download `blender_nedo-0.9.1.zip` from [GitHub Releases](https://github.com/sanjiayi314/nedo-character-physics/releases).
2. In Blender, open **`Edit > Preferences > Get Extensions`**, click the top-right dropdown menu, select **`Install from Disk...`**, and choose `blender_nedo-0.9.1.zip`.
3. Alternatively, install from the command line:

   - **Linux**:
     ```bash
     blender --command extension install-file -r user_default --enable blender_nedo-0.9.1.zip
     ```
   - **macOS**:
     ```bash
     /Applications/Blender.app/Contents/MacOS/Blender --command extension install-file -r user_default --enable blender_nedo-0.9.1.zip
     ```
   - **Windows (PowerShell)**:
     ```powershell
     & "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe" --command extension install-file -r user_default --enable .\blender_nedo-0.9.1.zip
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

Every workflow in the Blender panel is also exposed as a deterministic, JSON-first Python API (**42** public functions in `blender_nedo.api`), designed for LLMs, MCP servers, and automated render pipelines. See [`docs/AI_AGENT_GUIDE.md`](docs/AI_AGENT_GUIDE.md) for the full contract.

```python
import bl_ext.user_default.blender_nedo as nedo

caps = nedo.api.describe_capabilities()  # self-describing schema (42 functions)
report = nedo.api.setup_character(soft_mode="BUST_AUTO", young_kpa=4.0, tissue_preset="ANATOMICAL_LAYERED")
diag = nedo.api.inspect_soft_cage_diagnostics()
```

---

## Known Scope & Limitations

- **Live Viewport Preview (`v0.8.0`+)** simulates soft bodies, dynamic skeleton pins, and bone-driven body capsule colliders for instant lookdev; full two-way `Cloth ↔ Soft-Body` contact runs in **Offline Solve**.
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

## Highlights in `v0.9.0`

- **Messy-Garment Auto-Prep & Dance Pre-Roll (`preroll.py`, `proxy_preprocess.py`, `initial_overlap.py`)**: Automatic cosine Pre-Roll (`preroll_frames`, e.g. `15` frames for posed Frame-1 dances with automatic `+K` seam shifting and `63 -> 48` PC2/Alembic/USD trim), single-layer shell extraction + topology cleanup preserving exact Pins & untouched high-res garments, hidden-proxy outward auto-clearance push-out (`>= 2.5 mm`), and scoped static rest-overlap exemptions (`ignored_self_pairs`) that retire upon separation.
- **Long-Dance Broadphase Scaling & Local Pinch Recovery (`broadphase_budget.py`, `amd_opencl/runtime/`)**: Dynamic VRAM-aware broadphase scaling breaking the legacy `524,288` pair cap (verified at `746k–771k` EE pairs with `0` cloth-body/cloth-cage penetrations on RX 6650 XT), component & proven-zero-force pre-broadphase filtering, native AMD OpenCL A1/A4 support, and opt-in `soft_pinch_recovery` preventing mid-dance aborts with structured receipts.
- **1-Click Managed Runtime Bootstrapper & Anatomical Thigh Capsule Fix (`runtime_bootstrap.py`, `live_preview.py`)**: Pure-stdlib GPU detection + isolated `uv` runtime installer (`LIVE_PREVIEW`, `LOCAL_CPU`, `LOCAL_CUDA`, `LOCAL_AMD_OPENCL`) with pre-download IPC handshake protection, plus hip-to-knee anatomical thigh capsule alignment (`4.30 mm` clearance on real rigs).
- **Offline Bake Presets & Conservative Closed-Cage Volume Conservation (`bake_presets.py`, `closeup_metrics.py`, `amd_opencl/runtime/`)**: Reversible **`STANDARD` / `LONG_DANCE` / `CLOSEUP_HIGH_PRECISION`** presets across UI and **49-function** `blender_nedo.api`; opt-in closed-cage volume conservation (`closeup_volume_bulk_pa = 250 kPa`) raises peak volume retention from `94.16%` to **`98.93%` / `99.27%`** and produces real same-frame dual-shoulder outward bulge (`+3.29 / +3.34 mm` cage, `+2.75 / +2.88 mm` visible skin) with `0.000000 mm` CPU <-> RX 6650 XT parity and `0.000000 mm` zero-regression on legacy jobs (`source_manifest.json` SHA `021270d4…`).
- **Verified**: `1,453` pytest (`0` failed in isolated venv), RX 6650 XT OpenCL byte-exact parity + real 63-frame clothed dance bake (`178.6 s`), and official Blender 5.4 CLI archive verification (`128` allowlisted sources).

## Highlights in `v0.8.3`

- **Faster Skinning & Broadphase Preflight (`nedo_hybrid/skin_transfer.py`, `broadphase_budget.py`, PR `#27`, `#28`)**: Pure-NumPy CSR active-frontier `SkinPatch.transfer` (`0.0 m` max abs diff across 1,000 parity checks) and 1D sort-and-sweep broadphase budget scanning (600 parity checks + strict invalid-index/underflow guards).
- **Structured Garment Follower Panel, Express Colab Reuse & Custom Cage Fixes (PR `#18`, `#21`, `#22`, `#25`, `#26`)**: Added structured sidebar lists & 1-click smart-detect candidate prefill for `SKIN_CONFORM`/`RIGID_ACCESSORY`/`SOFT_TIE` followers, surfaced Colab warm-runtime lifecycle controls in Express mode, preserved `CUSTOM` soft-cage regions with vertex-group selectors, fixed world-metric `2 mm` midline guards under non-uniform/mirrored transforms, and unified scene discovery with explicit role overrides.
- **Accurate Cloth Preflight, Incremental Live Sync & Unified Archive Security (PR `#16`, `#17`, `#19`, `#20`, `#23`, `#24`)**: Eliminated false-positive `CLOTH_SELF_INTERSECT`/`CLOTH_PIN_STAB` blocks for valid seams & compliant spring pins, hardened destructive auto-fix guards, unified NPY/ZIP bounded streaming across job loading, baselines, GPUDock drafts, and AMD `config_json.npy`, added incremental per-cage Live Preview hot-param sync, and kept `amd_opencl/runtime/` at `0` diff.
- **Verified**: `1,232` pytest (`0` failed), `35/35` RX 6650 XT D3D12 WebGPU, `6/6` headless Blender 5.4 integration suites, and Blender 5.4 CLI archive verification.

## Highlights in `v0.8.2`

- **AMD OpenCL Async Transfers & Byte-Exact Parity (`amd_opencl/runtime/`, PR `#6`)**: Ordered async host-device transfers, packed status readbacks, immutable resident history snapshots, and fail-closed epoch checks (`source_manifest.json` SHA `fd5bed68…`), verified `0.000000 mm` byte-exact against CPU & prior OpenCL on real RX 6650 XT (blocking reads `405 -> 40`).
- **Live Preview Stability & Certified Partial Recovery (`worker/live_preview_worker.py`, `planar_dat.wgsl`, `volume_guard.wgsl`)**: Volume proposals routed through DAT + continuous cubic Bernstein `0.18` orientation proof + isolated per-cage partial recovery preserving healthy cages' device velocities and history bytes (`30/30` RX 6650 XT WebGPU parity), plus optional budgeted smooth-fan normal transport (`normal_transport.py`).
- **Workflow Safety, Security & Performance (PR `#2`, `#4`, `#9`, `#11`–`#15`)**:
  - Unified bounded safe `.npz` archive loader (`safe_npz.py`), `ensure_live_preview_stopped` lifecycle auto-stop guard, unified cloth-proxy read-only guards, AMD-only rebind routing fix, unified `seam_open_frame >= 0` & positive `stitch_stiffness` checks, and 100% `configure_cloth` / `configure_solver` LLM API parity.
  - Shared `cKDTree` spatial indexing + batched skinning projection, NumPy 1D sort-and-sweep CPU broadphase, and optional `SKIN_CONFORM` / `RIGID_ACCESSORY` triangle-frame follower binding + `>= 2.5 mm` body & soft-cage clearance gate.
  - Verified: `1,098` pytest + `30/30` RX 6650 XT WebGPU + real RX 6650 XT OpenCL parity + `19/19` headless Blender 5.4 integration tests (`0` failures).

## Highlights in `v0.8.1`

- **Multi-Part Garment Simulation Proxy & Unified Visual Followers (`blender_nedo/garment_roles.py`, `cloth_proxy.py`, `cloth_proxy_effects.py`, `ring_centerline.py`, `soft_tie_transport.py`, `bake_exporter.py`)**:
  - Automatically classifies complex outfits into `SIM_CLOTH`, `FOLLOWER_TRIM`, `RIGID_ACCESSORY`, `FIXED_KINEMATIC`, and `EXCLUDED_DIRTY` so closed-shell piping, cuffs, and rigid accessories do not corrupt raw cloth solving.
  - Non-destructively builds a clean single-layer simulation proxy (`build_cloth_sim_proxy`) preserving exact Pin positions/weights/1-rings, then mounts all visual layers in one call (`bind_cloth_followers`): high-res `SURFACE_DEFORM` bodice (retaining `SOLIDIFY`, local poke-through protection & co-rotating `_pin_frame` strain relief), rigid-section centerline `RING_PC2` gold piping, and anchored smooth body-wrapping `SOFT_TIE_PC2` cords—plus `restore_cloth_sources`, dangling receipt recovery, and proxy-aware Alembic/USD export.
- **Depth-Calibrated Anatomical Tissue, Lower-Rear Overhang Coverage & Shared `SkinPatch` (`nedo_hybrid/tissue_field.py`, `nedo_hybrid/skin_transfer.py`, `blender_nedo/soft_cage_builder.py`, `exporter.py`, `live_preview.py`)**:
  - Eliminated the `3.8×` front-to-back stiffness cliff in `ANATOMICAL_LAYERED` (`base_scale 2.30 -> 1.22`, shallow base band, real free-surface depth scaling `a0/a1/c0/c1`) so large soft domes deform as a smooth teardrop without mid-breast collapse.
  - Extended soft-cage weight coverage across the lower-rear overhang, added `repair_undercut_normals` (restoring dynamic shading normals while backing up original custom split normals), and unified offline baking + WebGPU Live Preview on a shared strain-limited `SkinPatch` with Kabsch `det=+1` `nedo_outward_dir` Armature rotation sync (`0.0000037 mm` offline/live parity).
- **Pre-Flight Hardening, AMD Broadphase Budget & 42-Function LLM API (`blender_nedo/amd_broadphase_preflight.py`, `deep_preflight.py`, `api.py`)**:
  - Added `< 0.3 s` pure-NumPy AMD OpenCL 524,288 broadphase pair preflight estimation, fixed `fix_all_preflight_issues` deep-error preservation and destructive `fix_soft_only` opt-in guards, split `intra_cloth` vs `inter_cloth` rest-intersection checks, and expanded `blender_nedo.api` to **42** public functions (`937` pytest + `12/12` headless Blender 5.4 suites green; `amd_opencl/runtime/` `0` diff).

### Prior Milestones (`v0.4` – `v0.8.0`)

Full technical release notes for every version live in [`CHANGELOG.md`](CHANGELOG.md):

| Version | Core Milestones |
| --- | --- |
| **`v0.8.0`** | Four-field anatomical layered tissue (`Uniform`/`Natural Soft`/`Anatomical Layered`/`Athletic Firm`), real-time WebGPU (`tinyNeDO v2`) viewport preview, mirror-symmetric zero-crease cages, purple overlays, Edit-Mode brush/eraser toolbar, and 38-function Human <-> LLM API parity. |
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

Several excellent open-source projects bring NeDO or garment simulation into Blender. **`nedo-character-physics`** focuses on **rigged-character anatomical soft-tissue + garment coupling**, combining 1-click zero-crease preprocessing, multi-part garment proxy & trim followers, interactive WebGPU Live Preview on any modern GPU, full 42-function LLM API parity, and flexible local/Colab offline baking.

| Project | Focus & Strength | Compute Backend | Automated Rigged-Character Prep (Auto Cages / Proxy / Rest Clearance) |
| --- | --- | --- | --- |
| [`zhojyu/nedo`](https://github.com/zhojyu/nedo) | Upstream research framework & pretrained `LearnedOptimizer` weights (Apache-2.0) | PyTorch + NVIDIA Warp (CUDA) | Core physics research repo (no Blender addon) |
| [`Ni-zav/nedo-blender`](https://github.com/Ni-zav/nedo-blender) | Zero-dependency general cloth & soft-body simulator with native C99 multi-threaded CPU kernels, viewport playback & tearing | Local CPU (C99 / NumPy, zero PyTorch) | General solver; expects user-prepared meshes |
| [`LUKE-hyungjin/newton-blender`](https://github.com/LUKE-hyungjin/newton-blender) | Dual NeDO + Newton cloth solver with live interactive collider dragging | Local Apple Metal / NVIDIA WSL2 | Cloth + collider focused (soft bodies planned) |
| [`tsist/blender-garment-pattern-workflow`](https://github.com/tsist/blender-garment-pattern-workflow) | 2D millimeter sewing pattern CAD, AAMA/ASTM DXF I/O, 28 fabrics, zippers & staged dressing | Local NVIDIA Warp GPU | Garment CAD & tailoring workflow |
| **`nedo-character-physics` (This Repo)** | **Rigged-character anatomical layered soft-tissue + multi-part tight/flowing garment coupling**, real-time WebGPU Live Preview, Express Easy Mode & 42-function LLM API | **Live Preview: WebGPU (NVIDIA/AMD/Apple Silicon)** · **Offline Bake: Local CUDA, Colab Direct, Drive Sync & opt-in RX 6650 XT OpenCL** | **Full 1-click automation**: mirror-symmetric zero-crease cages (auto + manual brush/eraser), 5-scope fold-free proxy, garment proxy/follower binding, Auto-Pin & rest clearance |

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

Then install `dist/blender_nedo-0.9.1.zip` via Preferences or `--command extension install-file`.

---

## Repository Layout

```text
nedo-character-physics/
├── blender_nedo/                  # Zero-dependency Blender 4.2–5.x extension (internal id: blender_nedo)
│   ├── blender_manifest.toml      # Extension metadata (v0.9.1, blender_version_min = "4.2.0")
│   ├── properties.py              # Scene/item properties (Easy/Pro, kPa, tissue layering, Live Preview state)
│   ├── ui.py / i18n.py            # Express Easy Mode, Edit-Mode brush toolbar & 4-step Pro bilingual N-Panel
│   ├── express_tools.py           # Auto-detect triage, purple helper overlay, Auto-Pin, split islands, motions, MP4
│   ├── garment_roles.py / cloth_proxy.py / cloth_proxy_effects.py  # Multi-part garment roles, sim proxy & visual followers
│   ├── ring_centerline.py / soft_tie_transport.py                  # Rigid-section centerline piping & smooth body-wrapping cords
│   ├── amd_broadphase_preflight.py / _amd_budget_sanitize.py       # Pure-NumPy <0.3 s AMD OpenCL broadphase budget preflight
│   ├── live_preview.py            # Non-destructive Blender 4.2–5.x live viewport preview controller & teardown
│   ├── amd_opencl_client.py / amd_rebind.py  # Opt-in AMD OpenCL probe & verified cache rebinding
│   ├── operators.py               # Express prepare, live preview ops, proxy/followers, brush selection, fixes & export
│   ├── soft_cage_builder.py       # Zero-crease mirror-pair & manual feathered cages + undercut normal repair
│   ├── proxy_collider.py          # Watertight proxy collider (5 scopes, pre-remesh offset, cumulative recess)
│   ├── bake_exporter.py           # Proxy-aware Alembic (.abc) & USD (.usd) export for baked caches
│   ├── cloth_controls.py          # Per-cloth shrink_ratio, seam_open_frame & ground plane UI/export
│   ├── deep_preflight.py          # 5-gate local pre-flight (sag, divergence, stretch, pins, intra/inter intersections)
│   ├── garment_transfer.py        # k-NN IDW thin-layer PC2 follower, ribbon groove & bicubic upsampler
│   ├── sparse_transport.py        # Sparse active-target vertex export & lossless .sparse.pc2 import
│   ├── api.py                     # 42-function deterministic JSON-first API (100% Human <-> LLM parity)
│   ├── gpudock_client.py          # Bundled runtime discovery + Local CUDA / GPUDock subprocess client
│   ├── exporter.py / importer.py  # Pre-flight check, job.npz export, SHA-256 verified PC2 import
├── nedo_hybrid/                   # Coupled tetrahedral soft-body + cloth solver library
│   ├── coords.py / pc2.py         # Z-up <-> Y-up transforms & pure-NumPy .pc2 I/O
│   ├── manifest.py / sanitizer.py # SHA-256 manifests, pickle-free NPZ, lossless mesh sanitizer
│   ├── tet_builder.py             # wildmeshing/pytetwild tetrahedralization & barycentric skinning
│   ├── tissue_field.py / skin_transfer.py  # Depth-calibrated 4-field anatomical tissue & shared offline/live SkinPatch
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

# 1b. Focused v0.8.1 garment proxy, tissue parity, live preview & LLM API parity suites (use wgpu venv for GPU parity gate)
pytest -v -W error tests/test_v081_*.py tests/test_anatomical_tissue_parity.py tests/test_live_preview_parity.py tests/test_llm_api_parity.py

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
