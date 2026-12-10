# NeDO Character Physics (`nedo-character-physics` v0.4.0)

**English** | [简体中文](README_CN.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Blender: 4.2 - 5.x](https://img.shields.io/badge/Blender-4.2%20--%205.x-orange.svg?logo=blender&logoColor=white)](blender_nedo/blender_manifest.toml)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![CI](https://github.com/sanjiayi314/nedo-character-physics/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sanjiayi314/nedo-character-physics/blob/main/notebooks/nedo_colab_worker.ipynb)

An **end-to-end character soft-tissue + tight/flowing garment coupled physics pipeline** for rigged Blender characters (**Rigify / UE / MMD / VRoid / Mixamo / KKBP / FBX**, Blender 4.2 LTS – 5.x), built atop upstream [`zhojyu/nedo`](https://github.com/zhojyu/nedo) (Apache-2.0). Designed specifically for character animators who start from a rigged mesh (with no hand-sculpted tet cages or clearance-ready clothes) and need **one-click auto-cages, fold-free proxy colliders, rest cloth clearance, human-friendly bounded `kPa` sliders, structured AI-agent automation, and free/Pro Colab GPU compute when local hardware is insufficient**.

![NeDO Character Physics Real Colab L4 GPU 4-Panel Showcase](docs/images/showcase_pipeline.png)

*4-panel real **Google Colab NVIDIA L4 GPU** pure-physics showcase (`docs/images/showcase_pipeline.png`, `0` invisible external forces, `soft_external_accel=None`, no post-cache `SOLIDIFY`) on a 100% static watertight matte-alabaster plaster torso (`0` skeletal animation) cropped from Blender Studio's **CC0 1.0** `GEO-body_female_realistic` (`scripts/build_torso_interaction_demo.py`, `scripts/render_torso_demos.py`): tight skin-hugging soft cages & recessed proxy, silk strap cinch indentation, elastic snap-back rebound, and 0-pin silk scarf drop.*

### Real Colab NVIDIA L4 GPU Pure-Physics Coupling Demos (`0` External Forces)

| Demo A · Pure `Cloth→Soft→Cloth` Skin-Hugging Silk Strap Cinch | Demo B · 0-Pin Free Silk Square Drop, Slide-Off & Elastic Rebound (`6.0 kPa`) |
| :---: | :---: |
| ![Dual-View Pure Cloth-Soft-Cloth Silk Strap Cinch and Elastic Rebound](docs/images/demo_strap_squeeze.gif) | ![Dual-View 0-Pin Free Silk Square Drop Indenting and Rebounding Soft Plaster Bust](docs/images/demo_cloth_drop.gif) |
| **90f · `5.5 kPa` · `20` rear pins (`98.27%` free) · `0` external force**<br>Pure kinematic rear-tie pullback (`stretch_scale=75.0`, `bcr=ccr=4.2 mm`) on tight skin-hugging cages: peak cinch (`F26`) drives **`indent = -11.29 mm`** (`max = 24.57 mm`, `RMS = 11.70 mm`, `lower_bulge = 4.21 mm`, `upper_bulge = 0.60 mm`) at **`min_3d_dist = 2.36 mm`** (`front_apex_air_gap_min = 4.80 mm`), followed by **`rebound = 9.56 mm`** (`F29`). **`0`** intersections, **`0.0 mm`** body depth, **`0.0 mm`** pin drift. | **105f · `6.0 kPa` · `0` pins (`100%` free) · `pre_roll=0.0` · `0.33×` slow-mo**<br>Dual-view (**3/4 Drop** \| **Pure Side Profile** with `DASH=REST` contour) of a `44×44` (`1,936`-vert) emerald-gold plaid silk square (`density=0.45`, `friction=0.12`) dropping onto the static matte-alabaster soft plaster bust: impact (`F11`) depresses the domes **`-16.67 mm`** downward & **`+6.29 mm`** inward (`max = 19.45 mm`), glides cleanly across the curves, and clears at `F22` triggering **`+5.64 mm`** upward snap-back & damped oscillation. **`0`** cloth-tet intersections, **`0.0 mm`** body depth. |

---

## Positioning & Related Projects

Several excellent open-source projects bring NeDO or garment simulation into Blender. **`nedo-character-physics`** intentionally focuses on a distinct niche: **automated rigged-character preprocessing (soft cages, proxy colliders, rest clearance) + free/Pro cloud GPU offload for creators without high-end local GPUs**.

| Project | Focus & Strength | Compute Backend | Automated Rigged-Character Prep (Auto Cages / Proxy / Rest Clearance) |
| --- | --- | --- | --- |
| [`zhojyu/nedo`](https://github.com/zhojyu/nedo) | Upstream research framework & pretrained `LearnedOptimizer` weights (Apache-2.0) | PyTorch + NVIDIA Warp (CUDA) | Core physics research repo (no Blender addon) |
| [`Ni-zav/nedo-blender`](https://github.com/Ni-zav/nedo-blender) | Zero-dependency general cloth & soft-body simulator with native C99 multi-threaded CPU kernels, viewport playback & tearing | Local CPU (C99 / NumPy, zero PyTorch) | General solver; expects user-prepared meshes |
| [`LUKE-hyungjin/newton-blender`](https://github.com/LUKE-hyungjin/newton-blender) | Dual NeDO + Newton cloth solver with live interactive collider dragging | Local Apple Metal / NVIDIA WSL2 | Cloth + collider focused (soft bodies planned) |
| [`tsist/blender-garment-pattern-workflow`](https://github.com/tsist/blender-garment-pattern-workflow) | 2D millimeter sewing pattern CAD, AAMA/ASTM DXF I/O, 28 fabrics, zippers & staged dressing | Local NVIDIA Warp GPU | Garment CAD & tailoring workflow |
| **`nedo-character-physics` (This Repo)** | **Rigged character anatomical soft-tissue + tight/flowing garment coupling** with bounded `kPa` sliders, L/R mirror sync, AI-agent API & live amplitude control | **3 Backends: Colab Pro/Free Direct (recommended when local compute is insufficient), Drive Sync, & Local GPU/CPU** | **Full 1-click automation**: auto bust/glute/selection cages (`0` outside verts), 5-scope fold-free proxy, rest cloth clearance (shape-key & pose LBS aware) |

---

## Highlights in `v0.4.0`

- **Coupled Tetrahedral Neo-Hookean Soft-Body + Cloth Solver (`nedo_hybrid`)**:
  - **`DualDomainOptimizer` + Float32 Underflow Guard (`SAFE_MIN_LOG_SCALE = -11.0`)**: Splits cloth and tetrahedral optimizer statistics (`rms`, `pool`, `log_scale`, `history`) while sharing upstream pretrained `LearnedOptimizer` weights—eliminating both 70–250× mass-ratio gradient swamping and the float32 `log_scale` underflow deadlock during static holds or pre-roll before fast rotations (100% CUDA-Graph safe, zero upstream `nedo` edits).
  - **Optional `soft_external_accel` + 0-Pin / `pre_roll_seconds=0.0` Solver Support (`nedo_hybrid/runner.py`)**: Supports optional finite `float32` external soft-body acceleration arrays (`(T, 3)` broadcast or `(T, S, 3)` per-soft in NeDO world space) with exact post-Morton per-soft free-vertex masks, per-substep impulse injection (`dv = a * dt`) with CUDA-Graph cache invalidation (`iteration_graph.resident = None`) on active frames while keeping untouched batched `step_many` on zero frames, `soft_accel_sha256` checkpointing, 0-pin 100%-free cloth & bare soft-only topologies, and exact frame-0 rest pose preservation when `pre_roll_seconds <= 0.0`.
  - Enforces `SolverConfig(dat=True, vt_buffer_size=None, ee_buffer_size=None, rest_exclusion_radius=0.0, iterations=30)` for intersection-free `cloth↔tet` and `cloth↔cloth` contact.
- **Human & AI-Friendly Collider Scope, Manual Selection & Automation (`blender_nedo/proxy_collider.py`, `soft_cage_builder.py`, `api.py`)**:
  - **5 Watertight Collider Scopes + Pre-Remesh Surface Offset (`-5..+10 mm`)**: Switch between **Full Body**, **Torso & Arms** (fast upper-body crop with pinch-safe concave boundary capping), **Include Selection/VG**, **Exclude Selection/VG** (strict interior filtering to drop head/hair/accessories), and **Normalized Height Range (`Z_min..Z_max`)**.
  - **1-Click Edit-Mode Selection Tools + `AUTO_ALL` + Boneless Fallback**: Select any region directly on the character body in Edit Mode to set **Collider Include / Exclude / Recess** or **Build Soft Cage from Selection** (with automatic L/R midline splitting), run **`AUTO_ALL`** to build Bust + Glutes in one click (with bust-less glute fallback), or run **`BUST_AUTO`** on boneless sculpted meshes via geometric chest-dome detection down to `0.25 m` cropped busts.
  - **Structured AI-Agent API (`blender_nedo.api` + [`docs/AI_AGENT_GUIDE.md`](docs/AI_AGENT_GUIDE.md))**: Deterministic JSON-first calls (`inspect_scene`, `set_collider_range`, `build_soft_region` with vertex indices or posed `frame_start` 3D world bounds, `setup_character` including `soft_mode="NONE"` with clean soft-state reset and collider kwargs, `get_last_report`) plus normalized `last_report_json` persisted automatically across all 22 `bpy.ops.nedo.*` operators and `api.*` entrypoints.
- **Tight Skin-Hugging Soft-Cage Builder (`blender_nedo/soft_cage_builder.py`, `properties.py` — `23/23` Blender 5.4 Checks)**:
  - **Zero-Air-Gap Skin-Hugging Envelope**: Cut cage front overhang from `+21.4 mm` down to **`2.84–3.10 mm`** (`front_overhang_mm`) and eliminated rigid forward drift (`rigid_shift_mm: 12.6 mm -> 0.0 mm`), paired with refined defaults **`recess_depth = 24 mm`**, **`auto_cage_voxel_size = 6.5 mm`**, and **`cloth_clearance_gap_mm = 2.5 mm`** so tight garments sit directly on skin without floating.
  - **Localized Apex Puff for Protruding Nipples (`_apply_localized_apex_puff`)**: Up to 6 iterative BVH passes trigger exclusively on sharp front-facing apexes sitting `< 1.8 mm` inside (0-op on smooth domes), raising protruding `6–8 mm` nipple tips to `>= 2.25 mm` interior depth (`apex w_tgt = 0.999`, `0` outside verts, `ov = 2.46–3.10 mm`).
  - **Thickness-Safe Back-Only Carving & Rear Clearance**: Normal-oriented `rear_mask` with ray-cast fallback back-plane bisection (`RADIAL_NORMAL`, `recess_depth = 0.0`, custom proxies), opposite-wall BVH thickness clamps (`>= 3.6 mm`), tangential `_polish_blunt_rim`, and zero-defect re-remesh fallback—verified at `0` self-intersections and `0` sharp `<25°` creases across Blender 5.4 (`23/23` checks in `test_blender_v030_headless.py`).
- **Carbon-Audited Production Hardening (Independent Adversarial Blender 5.4 Audit — `0 P0`, `0 P1`)**:
  - **Topology-Changing Modifier Guard**: Expanded `TOPOLOGY_CHANGING_MODIFIER_TYPES` to detect `MULTIRES`, `NODES` (Geometry Nodes), `BOOLEAN`, `SKIN`, `SCREW`, `WIREFRAME`, and `BUILD` alongside `SUBSURF`/`SOLIDIFY`/`MIRROR`, plus bind-mesh vertex-count validation in `eval_bind_mesh_with_shapekeys`.
  - **Edit-Mode Safety**: Shared `ensure_object_mode` across all mutating operators (including `CLEAR`), cloth rest clearance, non-manifold seam repair, export, and `api.*`, eliminating `VertexGroup.add()`/`to_mesh()` crashes and silent `BMEditMesh` clearance overwrites.
  - **Zero-Self-Intersection Pre-Remesh Surface Offset**: Applies `proxy_surface_offset_mm` with BVH inward medial-axis clamping and recess-pocket collar taper *before* voxel remeshing and recess passes—verified on `Showcase_Body` with **`0`** non-adjacent self-intersecting proxy triangle pairs across `0.0`, `+8.0`, and `-5.0 mm` and zero cage float.
  - **Cropped Torso & Bust Support**: Preflight emits non-blocking warnings for cropped torsos/busts in `[0.20, 1.2) m` (and oversized figures in `(2.2, 3.5] m`) instead of failing, and boneless chest-dome detection supports cropped busts down to `0.25 m`.
  - **Honest Local Preview Capability Probe**: `probe_local_env` and `worker/local_runner.py` check for local NeDO Warp and `.pt` weights and explicitly surface **`Preview/Mock Elastic Fallback`** (recommending Colab Direct for full coupled contact) rather than reporting full CUDA NeDO when weights/Warp are absent.
  - **Modifier Ordering, Frame-Start & UI Polish**: Places `NeDO_SoftBody_Cache` after post-Armature deform modifiers (e.g. `CORRECTIVE_SMOOTH`) and before topology modifiers, restores exported `frame_start` from `outbox/metrics.json` / `job.npz` on import, hides redundant top-level Step-1 stiffness sliders once cages exist, unifies `1–100 kPa` (`1,000–100,000 Pa`) clamping, and localizes proxy scope & runtime status text in ZH mode.
- **Multi-Rig Production Hardening (Validated on Diverse Stress Rigs + Real Colab GPU Solves)**:
  - **Multi-Region Cumulative Proxy Recess**: Build **Bust (`-Y`) + Glutes (`+Y`)** simultaneously on one cumulative fold-free watertight proxy with per-region anatomical recess normal alignment.
  - **Broader Skeleton Support & Multi-Bone Chain Summation**: Auto-detects **Rigify / UE4 / MMD / VRoid / Mixamo / Koikatsu (KKBP)** bone chains (`cf_j_bust01/02`, `cf_j_bnip02`, `cf_j_siri`, `mixamorig:*`, Japanese & Romaji names) with clamped multi-bone weight summation (`clip(sum, 0, 1)`).
  - **Protruding High-Curvature Apex Guard & Shape-Key-Preserving Seam Repair**: Post-remesh front-apex coverage guard with medial protection (`0` outside vertices, `0` L/R cleavage overlap) plus one-click `Repair Non-Manifold Seams` that splits `> 2`-face T-junction edges while preserving Vertex Groups, UVs, Materials, and Shape Keys.
- **4-Step Bilingual (EN / ZH) Blender N-Panel & 3 Compute Backends**:
  - Bounded `1.0–100.0 kPa` elasticity slider synced with presets (`Soft 4 kPa`, `Medium 8 kPa`, `Firm 13.5 kPa`, `Athletic 15 kPa`, `Custom`), **L/R Mirror Sync**, live non-destructive **`Soft-Body Amplitude`** (`0.0–1.0`), and one-click helper visibility toggle.
  - **Colab Direct (`GPUDOCK_DIRECT`)** (auto-queues `L4,A100,T4`, SHA-256 verification, unconditional `finally:` GPU teardown), **Folder / Drive Sync (`FOLDER_SYNC`)**, and **Local GPU / CPU (`LOCAL_SOLVE`)**.
- **Single-Zip Standalone Install**: Download `blender_nedo-0.4.0.zip` from GitHub Releases and install directly into Blender 4.2+ / 5.x—`_bundled_runtime/` is embedded, requiring zero repository clone.

### Real Colab NVIDIA L4 GPU Identical-Cinch Stiffness Comparison (`Rigid 0.0 mm` vs `Soft 5.5 kPa: -11.29 mm` vs `Firm 18.0 kPa: -5.87 mm`)

![Bounded kPa Stiffness & Rigid-vs-Soft Strap Cinch Comparison on Real Colab NVIDIA L4 GPU](docs/images/stiffness_comparison.png)

*Identical 90-frame kinematic rear-tie silk strap cinch (`F26`, `0` invisible external forces) solved on **Google Colab NVIDIA L4 GPU** across three controlled runs on the static matte-alabaster plaster torso (`0` cloth-tet intersections, `0.0 mm` body depth across all runs):*

| Run (`90` frames, `F26`, Colab L4 GPU) | Soft Stiffness | Apex Indentation | Soft Max Disp | Soft RMS | Intersections / Body Depth |
| --- | --- | --- | --- | --- | --- |
| **`torso_strap_rigid`** (Rigid Body Control) | — *(rigid)* | **`0.00 mm`** | `0.00 mm` | `0.00 mm` | `0` (`min_sd = +1.34 mm`) / `0.0 mm` |
| **`torso_strap_55kpa`** (Soft Silk Strap Cinch) | `5.5 kPa` | **`-11.29 mm`** | `24.57 mm` | `11.70 mm` | `0` / `0.0 mm` (`min_3d_dist = 2.36 mm`) |
| **`torso_strap_18kpa`** (Firm Silk Strap Cinch) | `18.0 kPa` | **`-5.87 mm`** | `13.89 mm` | `6.72 mm` | `0` / `0.0 mm` |

*Under the exact same pure cloth-driven strap tension, tissue indentation scales monotonically with bounded `kPa` stiffness: `Rigid 0.0 mm` < `Firm 18.0 kPa (-5.87 mm)` < `Soft 5.5 kPa (-11.29 mm)`.*

---

## Installation

### Option A · Single-Zip Standalone Install (Recommended)

No Git checkout is needed. Works on **Blender 4.2 LTS – 5.x** across Windows, macOS, and Linux.

1. Download `blender_nedo-0.4.0.zip` from **GitHub Releases**.
2. In Blender, open **`Edit > Preferences > Get Extensions`**, click the top-right dropdown menu, select **`Install from Disk...`**, and choose `blender_nedo-0.4.0.zip`.
3. Alternatively, install from the command line:

   - **Linux**:
     ```bash
     blender --command extension install-file -r user_default --enable blender_nedo-0.4.0.zip
     ```
   - **macOS**:
     ```bash
     /Applications/Blender.app/Contents/MacOS/Blender --command extension install-file -r user_default --enable blender_nedo-0.4.0.zip
     ```
   - **Windows (PowerShell)**:
     ```powershell
     & "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe" --command extension install-file -r user_default --enable .\blender_nedo-0.4.0.zip
     ```

### Option B · Build from Source

```bash
git clone https://github.com/sanjiayi314/nedo-character-physics.git
cd nedo-character-physics

# Package self-contained extension zip into dist/
python scripts/build_release.py --output-dir dist

# Optional: validate & build using your local Blender executable
python scripts/build_release.py --output-dir dist --blender /path/to/blender
```

Then install `dist/blender_nedo-0.4.0.zip` via Preferences or `--command extension install-file`.

---

## Quick Start · 4-Step Blender Workflow

Open the 3D Viewport sidebar (**`N`**) and select the **`NeDO Physics`** tab:

1. **Step 1 · Body, Collider Scope & Soft Regions**:
   - Pick your character body mesh, choose a watertight collider scope (`Full Body`, `Torso & Arms`, `Include/Exclude VG`, `Height Range`) and optional `Surface Offset` (`-5..+10 mm`), pick a stiffness preset or drag **`Softness (kPa)`** (`1.0–100.0 kPa`), and click **`Auto-Build Soft Cages`** (or build directly from Edit-Mode selection).
   - Fine-tune individual left/right regions (with **Mirror L/R Changes** enabled by default) and toggle helper visibility any time with **`Show/Hide Cages & Proxy`**.
2. **Step 2 · Garments & Clearance**:
   - Add tight or flowing cloth meshes to **Cloth Items**, configure optional `Pin` vertex group (leave blank for `0`-pin free cloth) and per-garment material parameters, run **`Repair Non-Manifold Seams`** (preserves Shape Keys & UVs) if T-junction seams exist, and click **`Clear Rest Penetration`** to guarantee clean rest-pose clearance.
3. **Step 3 · Choose Compute Backend**:
   - Select **Colab Direct (GPUDock)**, **Folder / Drive Sync**, or **Local GPU / CPU**, and run the built-in connection or environment check (note: local environments without NeDO Warp + `.pt` weights explicitly report `Preview/Mock Elastic Fallback` and recommend Colab Direct for full coupled contact).
4. **Step 4 · Pre-Flight, Solve & Playback**:
   - Click **`Run Pre-Flight Check`** to verify character dimensions (cropped torsos `[0.20, 1.2) m` warn cleanly without blocking), watertight proxy, and clean cloth topology.
   - Click **`Solve`**—verified `.pc2` caches are auto-mounted via `MESH_CACHE` modifiers (`NeDO_Cloth_Cache`, `NeDO_SoftBody*_Cache`) with post-Armature deform ordering and preserved `frame_start`.
   - Scrub at 60 fps and dial the live **`Soft-Body Amplitude`** slider (`0.0–1.0`) non-destructively.

---

## Compute Backends Setup

| Backend | Best For | Requirements |
| --- | --- | --- |
| **Colab Direct (`GPUDOCK_DIRECT`)** *(Recommended when local GPU compute is insufficient)* | High-poly characters / full shots on laptops or PCs without a strong local NVIDIA GPU — one-click remote L4/A100/T4 queuing directly from Blender | Local `gpudock-core` Python environment authenticated with Google Colab |
| **Folder / Drive Sync (`FOLDER_SYNC`)** | Colab Pro/Free without local CLI setup, or shared-folder render nodes when local compute is insufficient | [`notebooks/nedo_colab_worker.ipynb`](notebooks/nedo_colab_worker.ipynb) + synced folder (e.g., Google Drive Desktop) |
| **Local GPU / CPU (`LOCAL_SOLVE`)** | Machines with a dedicated local NVIDIA CUDA GPU + NeDO Warp & `.pt` weights (falls back explicitly to `Preview/Mock Elastic Fallback` when Warp/weights are absent) | Python 3.11+ with `torch`, `scipy`, `numpy` (+ `wildmeshing`/`pytetwild`, upstream `nedo`, `warp-lang`, and `.pt` weights for full GPU contact) |

### 1. Local GPU / CPU Direct (`LOCAL_SOLVE`)

Install the Python solver environment locally:

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1

pip install -e ".[solver,meshing]"
```

In Blender (`Edit > Preferences > Add-ons > NeDO Character Physics > Local GPU / CPU`), optionally point **Local Python** to `.venv/bin/python` (or `.venv\Scripts\python.exe`), choose `AUTO` / `CUDA` / `CPU`, then click **`Check Local Environment`** in Step 3. If local NeDO Warp or pretrained `.pt` weights are not installed, the probe clearly reports **`Preview/Mock Elastic Fallback`**—switch Step 3 to **Colab Direct (`GPUDOCK_DIRECT`)** or **Folder / Drive Sync (`FOLDER_SYNC`)** for full GPU coupled contact solves.

### 2. One-Click Colab Direct (`GPUDOCK_DIRECT`)

Install `gpudock-core` in a separate local Python environment and authenticate your Colab account. In Blender Preferences, set the `gpudock` Python path (or leave blank for auto-detection), click **`Check GPUDock`** in Step 3, and click **`Solve`**. The bridge automatically queues `L4,A100,T4`, streams live progress, verifies SHA-256 manifests, and unconditionally releases the Colab GPU in a `finally:` block.

### 3. Google Drive / Folder Sync (`FOLDER_SYNC`)

1. Open [`notebooks/nedo_colab_worker.ipynb`](notebooks/nedo_colab_worker.ipynb) in Google Colab (**NVIDIA L4**, **A100**, or **T4**).
2. Run **Cell 1** (creates or restores cached `micromamba` `nedo` env in ~20 s after first run), **Cell 2** (clones official [`zhojyu/nedo`](https://github.com/zhojyu/nedo) + official `checkpoints/2026-12-05.pt` and syncs `nedo-character-physics`), optional **Cell 3** (M0/M1a/M1b GPU checks), and **Cell 4** (`worker.folder_watcher`).
3. Point Blender Preferences' sync directory to your locally mounted Google Drive folder (e.g., `~/Google Drive/My Drive/nedo_sync` or `G:\My Drive\nedo_sync`).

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

## Optional Real-Time WebGL Demo (`demo_interactive/`)

`demo_interactive/` provides an interactive Three.js + Vite studio showcasing real-time volumetric tetrahedral XPBD soft-body deformation (`730` XPBD tets), **live two-way cloth↔soft-body coupling** (`2,161` cloth vertices, `239` bust cloth vertices, active two-way containment reaction), continuous bounded `kPa` stiffness control (`1.0–30.0 kPa`), and live browser telemetry verified at **`164–180 FPS`** (`0` console/page/network errors).

New in `v0.4.0`: click the bilingual **`Soft Impulse` / `软体推力`** button (or press **`I`** / **`Space`**) to cycle **3 pure soft-body bust impulses** without moving the skeleton or injecting cloth velocity—**(1) Lateral Swipe** (`+X`/`-X` alternating), **(2) Upward Lift & Drop** (`+Y, +Z`), and **(3) Asymmetric Pulse** (auto-switching scripted demos `arm_bust`/`bounce`/`spin` back to `idle`).

Verified 3×3 stiffness × impulse sweep (`0` inverted tets, `minClearance = 6.00 mm`, `0` poke-through):
- **`4.0 kPa`**: peak disp `33.0 / 39.1 / 39.8 mm` (`minVolRatio >= 0.792`), up to `242` coupled verts (`5.4–8.8 mm` cloth slide)
- **`8.0 kPa`**: peak disp `26.0 / 22.2 / 27.5 mm` (`minVolRatio >= 0.787`), up to `185` coupled verts (`4.8–5.2 mm` cloth slide)
- **`15.0 kPa`**: peak disp `19.9 / 21.9 / 22.3 mm` (`minVolRatio >= 0.766`), up to `112` coupled verts (`4.5–6.1 mm` cloth slide)

![NeDO Interactive WebGL Studio](docs/images/webgl_studio_preview.png)

> **Asset Policy**: No `.glb` or third-party character assets are committed to this repository. Generate the Apache-2.0 procedural studio figure locally in two commands before launching:

```bash
# 1. Generate & export the Apache-2.0 procedural studio figure (zero copyright)
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/generate_demo_character.py -- --output ./tmp_showcase.blend
blender --background --factory-startup --python-exit-code 1 \
  --python demo_interactive/export_demo_glb.py -- --blend ./tmp_showcase.blend

# 2. Launch the interactive WebGL studio
cd demo_interactive
npm install
npm run dev
```

---

## Repository Layout

```text
nedo-character-physics/
├── blender_nedo/                  # Zero-dependency Blender 4.2–5.x extension (internal id: blender_nedo)
│   ├── blender_manifest.toml      # Extension metadata (v0.4.0, blender_version_min = "4.2.0")
│   ├── properties.py              # Scene/item properties (kPa sliders, L/R mirror, amplitude, modes)
│   ├── ui.py / i18n.py            # 4-step bilingual (EN / ZH) N-Panel
│   ├── operators.py               # Auto-build, selection tools, helper toggle, local/GPUDock/sync solve
│   ├── soft_cage_builder.py       # Auto bust/glute/selection cage builder + boneless fallback + clearance
│   ├── proxy_collider.py          # Watertight proxy collider (5 scopes, pre-remesh offset, cumulative recess)
│   ├── api.py                     # Deterministic JSON-first public API for AI agents & headless scripts
│   ├── gpudock_client.py          # Bundled runtime discovery + honest Local/GPUDock subprocess client
│   ├── exporter.py / importer.py  # Pre-flight check, job.npz export, SHA-256 verified PC2 import
├── nedo_hybrid/                   # Coupled tetrahedral soft-body + cloth solver library
│   ├── coords.py / pc2.py         # Z-up <-> Y-up transforms & pure-NumPy .pc2 I/O
│   ├── manifest.py / sanitizer.py # SHA-256 manifests, pickle-free NPZ, lossless mesh sanitizer
│   ├── tet_builder.py             # wildmeshing/pytetwild tetrahedralization & barycentric skinning
│   ├── hybrid_model.py            # HybridModelBuilder ([Cloth|Tet]) & per-domain Morton reorder
│   ├── hybrid_solver.py           # DualDomainOptimizer, HybridSolver, pre-roll & checkpoints
│   └── runner.py                  # End-to-end solver CLI (GPU NeDO + soft_external_accel + 0-pin + mock-solve)
├── worker/
│   ├── local_runner.py            # Local GPU / CPU direct solver bridge
│   ├── gpudock_bridge.py          # GPUDock Colab direct bridge with unconditional GPU teardown
│   ├── folder_watcher.py          # Two-phase Google Drive / local folder sync daemon
│   └── requirements-extra.txt     # Apache-2.0 compatible extra dependencies
├── scripts/
│   ├── build_release.py                 # Self-contained single-zip extension packager
│   ├── build_torso_interaction_demo.py  # Static CC0 plaster torso strap-cinch & 0-pin scarf-drop builder
│   ├── render_torso_demos.py            # Quantitative audit & studio showcase renderer for torso demos
│   ├── build_cc0_showcase.py            # Full-body CC0 realistic female + open-back rib-knit sweater builder
│   ├── generate_demo_character.py       # Zero-copyright procedural rigged studio figure generator
│   └── render_showcase.py               # Automated 4-panel showcase pipeline renderer
├── notebooks/
│   └── nedo_colab_worker.ipynb    # Colab Pro CUDA 12 worker notebook (micromamba + Drive cache)
├── demo_interactive/              # Optional Three.js + Vite real-time XPBD WebGL studio (Soft Impulse)
├── docs/
│   ├── AI_AGENT_GUIDE.md          # Deterministic Python / MCP tool contract for external AI agents
│   └── images/
│       ├── showcase_pipeline.png      # Real Colab L4 GPU 4-panel tight-cage showcase (static CC0 torso)
│       ├── demo_strap_squeeze.gif     # Dual-view pure Cloth->Soft->Cloth silk strap cinch & rebound
│       ├── demo_cloth_drop.gif        # Split-screen Rigid vs 5.5 kPa Soft+Cloth 0-pin silk scarf drop
│       ├── showcase_motion.gif        # Synced showcase motion alias of demo_strap_squeeze.gif
│       ├── stiffness_comparison.png   # Real Colab L4 GPU Rigid 0.0 vs Soft 5.5 kPa vs Firm 18.0 kPa
│       └── webgl_studio_preview.png   # Interactive WebGL studio preview (Soft Impulse + two-way coupling)
├── tests/                         # CPU unit tests, bridge tests, headless Blender & Colab GPU tests
└── .github/workflows/ci.yml       # CI test matrix, extension packaging check & tagged Releases
```

---

## Testing & Verification

```bash
# Install dev deps + CPU PyTorch
pip install -e ".[dev]"
pip install --index-url https://download.pytorch.org/whl/cpu torch

# 1. CPU geometry, solver & GPUDock bridge unit tests (skips bpy tests outside Blender)
pytest -v -W error

# 2. Offline folder-watcher mock-solve smoke test
python -m worker.folder_watcher --sync-dir ./tmp_sync --mock-solve --once

# 3. Headless Blender v0.4.0 & legacy integration tests (Linux / macOS / Windows)
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_v030_headless.py
blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_headless.py
```

---

## License & Notices

- Released under the **Apache License 2.0** — see [`LICENSE`](LICENSE).
- Third-party attributions, license boundaries (Blender GPL host vs. Apache-2.0 extension scripts, `wildmeshing`/`pytetwild`, upstream `zhojyu/nedo`, Blender Studio CC0 1.0 `human-base-meshes-bundle-v1.4.1`), and the zero-copyright asset policy are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- Pretrained upstream weights (`checkpoints/2026-12-05.pt`) are **not** redistributed here and are downloaded directly from [`zhojyu/nedo`](https://github.com/zhojyu/nedo).
- See [`CHANGELOG.md`](CHANGELOG.md) for release history and [`CONTRIBUTING.md`](CONTRIBUTING.md) to get involved.
