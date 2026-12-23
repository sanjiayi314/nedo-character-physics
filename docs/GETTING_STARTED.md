# Beginner Guide: Your First Solve, Step by Step (`v0.8.1`)

**English** | [简体中文](GETTING_STARTED_CN.md)

This guide walks you from installing `blender_nedo-0.8.1.zip` to watching your character's soft tissue and clothes move naturally in Blender. It uses **Express Mode** and **Local GPU (`Local Solve`)** by default; **Google Colab / Cloud GPU** is included below as an optional route if your PC does not have a supported local NVIDIA GPU.

---

## What You Need

| Item | Notes |
| --- | --- |
| **Blender 4.2 – 5.x** | Download from [blender.org](https://www.blender.org/download/) |
| **Add-on `.zip`** | Download `blender_nedo-0.8.1.zip` from [GitHub Releases](https://github.com/sanjiayi314/nedo-character-physics/releases) |
| **Compute GPU (Default: Local NVIDIA CUDA)** | Local NVIDIA CUDA GPU with the local Python solver env (`pip install -e ".[solver,meshing]"` + upstream `nedo` & `.pt` weights). **No local NVIDIA GPU?** Use the optional **Google Colab** cloud GPU route in Step 5 |
| **Live Preview GPU *(Optional, Recommended)*** | Works on **any modern GPU** (NVIDIA, AMD, Apple Silicon) via WebGPU: create a tiny venv and run `pip install wgpu numpy scipy` |
| **A character** | A rigged body mesh (plus optional separate garment mesh). No character yet? Step 2 generates a built-in demo figure |

> **Preferences tip**: All Python paths in Add-on Preferences default to blank. Only fill in the backend you actually use—**NVIDIA CUDA** users keep Compute Device on `Auto / CUDA` and leave AMD OpenCL unchecked and blank.

---

## Step 1: Install the Add-on

1. Open Blender and go to **`Edit > Preferences > Get Extensions`**.
2. Click the top-right dropdown menu and choose **`Install from Disk...`**.
3. Select `blender_nedo-0.8.1.zip`.
4. Close Preferences and press **`N`** in the 3D Viewport to open the right sidebar.
5. Click the **`NeDO Physics`** tab. At the top you can switch **`[ Easy | Pro ]`** and **`[ English | 中文 ]`** any time.

---

## Step 2: Get a Character Ready

**Using your own character**: open your `.blend` in Blender. Make sure:
- The character body is a mesh driven by an **Armature** (Rigify, UE, MMD, VRoid, Mixamo, KKBP, or FBX).
- Any garment you want simulated is a **separate mesh object** worn over the body (or run Soft-Body Only without clothes).
- The character is roughly real human height (~1.5–1.9 m; apply scale with `Ctrl + A` if needed).

**No character yet?** Generate the zero-copyright built-in demo figure from the cloned repository (replace `blender` with your `blender.exe` path), then open `showcase_character.blend`:

```bash
blender --background --factory-startup --python scripts/generate_demo_character.py -- --output ./showcase_character.blend --run-nedo-setup
```

> The demo file already has soft cages and dress clearance prepared, so you can jump straight to Live Preview (Step 4) or Local Solve (Step 5).

---

## Step 3: Auto-Detect Character & Optional Test Motion (Card 1)

![Express Card 1 — Character & Motion](images/guide_step1_en.png)

1. Click **`Auto-Detect Character & Clothes`**. The add-on picks your body mesh and grades candidate garments (`Recommended` / `Caution` / `Unsuitable`).
2. Need quick motion to test jiggle? Pick **`Gentle Hop`**, **`Twist`**, or **`Jog`** and click **`Add Test Motion`** (your existing Actions are backed up and restored when you click `×`).

---

## Step 4: Tune Softness, Prepare & Try Live Preview (Card 2)

![Express Card 2 — Softness, Tissue, Prepare & Live Preview](images/guide_step2_en.png)

1. **Choose Soft Region & Softness**:
   - Keep **Bust** (or switch to **Auto All: Bust + Glutes**).
   - Pick a stiffness preset or drag **`Stiffness (kPa)`** (`2–4 kPa` very soft jiggle, `6–8 kPa` natural bounce, `13.5 kPa` firmer).
   - Set **`Tissue Distribution`** to **`Anatomical Layered`** (or **`Natural Soft`**) for realistic surface-soft / core-firm tissue behavior instead of uniform jelly; expand **`Advanced Tissue`** if you want finer control.
   - Keep **`Soft Damping`** near `6.0` for calm, jitter-free settling.
2. **Garments (Optional)**:
   - Select each garment in the list, pick its **Fabric** preset (e.g. `Silk`), and use **`Auto-Pin`** (`+More` / `-Less`) if straps or waistbands should stay attached to the body.
   - If a complex outfit is flagged `Caution` or `Unsuitable`, click **`Split Cloth Parts`** to separate loose accessories, or click **`Soft-Body Only`** to simulate soft tissue cleanly without that garment.
3. **Click `One-Click Prepare All`**:
   - Automatically builds mirror-symmetric **Purple** zero-crease soft cages + a **Cyan** watertight proxy collider, clears rest cloth penetration, hides helpers cleanly (Eye icon), and runs deep Pre-Flight.
   - Toggle **`Soft Cages (Purple)`** and **`Body Proxy (Cyan)`** independently any time.
   - Want to expand or trim a soft area? Click **`Refine: Bust`** (or **`Refine: Glutes`**) to enter Edit Mode with the built-in **`Add Brush (+)` / `Eraser (-)` / `Mirror L/R`** toolbar, then click **`Apply & Update`**.
4. **Click `▶ Live Preview` *(Optional, Recommended)***:
   - Point **Preferences > Live Preview Python** once to a venv with `pip install wgpu numpy scipy`.
   - Play your animation or pause and drag bones while tweaking **`Stiffness (kPa)`**, **`Soft Damping`**, and **`Tissue Distribution`** in real time before running a full offline bake. *(First-release Live Preview covers soft bodies + skeleton pins + body capsule colliders; full two-way cloth coupling runs in Step 5.)*

---

## Step 5: Check & Solve on Local GPU — or Optional Cloud GPU (Card 3)

![Express Card 3 — Check & Solve (Local GPU Default)](images/guide_step3_en.png)

### Default Route: Local NVIDIA CUDA GPU (`Local Solve`)

1. Set **`Start`** and **`End`** frames (try a short range like `1–60` on your first run).
2. Keep **`Mode`** on **`Local Solve`** (default).
3. Click **`GPU Setup`** once if you haven't set your **Local Python** path yet (see [README · Compute Backends](../README.md#compute-backends--live-preview-setup)), then click **`Check Local Env`**.
4. Click **`Pre-Flight`**. If any issue appears, click its 1-click fix button right beside the warning and re-check until it says **`All checks passed — ready to solve`**.
5. *(Optional)* Tick **`Draft Preview (fast)`** for a quicker rough check before your final bake.
6. Click **`Solve Locally (NVIDIA CUDA)`**. When finished, the add-on verifies and mounts the `.pc2` caches automatically.

> **Experimental Windows AMD OpenCL (RX 6650 XT only)**: Off by default and separate from CUDA. Enable it in Add-on Preferences only if you match the exact Windows 10 x64 RX 6650 XT setup in [`docs/amd_opencl_setup.md`](amd_opencl_setup.md). On Blender 5.4 Alpha, switching Blender's viewport backend to OpenGL avoids Vulkan TDR driver resets during long heavy OpenCL bakes.

### Optional Route: No Local NVIDIA GPU? Use Cloud GPU (Google Colab)

If your PC does not have a dedicated NVIDIA CUDA GPU, switch **`Mode`** to a cloud backend instead:

- **Option A · Colab Direct (`GPUDOCK_DIRECT`)**: Install and authenticate `gpudock-core` in a small local Python venv, click **`Check GPUDock`**, and click **`Solve on Colab`**. Blender queues a Colab GPU (`L4 / A100 / T4`), downloads results automatically, and releases the GPU on exit.
- **Option B · Folder / Drive Sync (`FOLDER_SYNC`, browser-only Colab)**:
  1. Install Google Drive for desktop and create a top-level `nedo_sync` folder (e.g. `G:\My Drive\nedo_sync`).
  2. Open [`nedo_colab_worker.ipynb`](https://colab.research.google.com/github/sanjiayi314/nedo-character-physics/blob/main/notebooks/nedo_colab_worker.ipynb) in Google Colab, choose **`Runtime > Change runtime type > GPU`**, and run **Cell 1**, **Cell 2**, and **Cell 4** (keep the tab open).
  3. In Blender Card 3, switch **`Mode`** to **`Folder / Drive Sync`**, pick your `nedo_sync` folder, run **`Pre-Flight`**, and click **`Solve`**.
  4. When finished, disconnect the Colab runtime (**`Runtime > Disconnect and delete runtime`**) to stop using GPU quota.

---

## Step 6: Play Back, Tune Amplitude & Export (Card 4)

![Express Card 4 — Preview & Export](images/guide_step4_en.png)

1. Press **Space** to play back at 60 fps—your character's soft tissue and clothes now move together.
2. Want slightly stronger or subtler jiggle without re-solving? Drag **`Soft-Body Amplitude`** (`0.0–1.0`) live.
3. Click **`Full` / `Upper` / `Close-up`** to frame a studio preview camera, then click **`Export MP4`** for a fast Workbench H.264 video—or click **`Alembic`** / **`USD`** to send baked caches to Unreal Engine, Unity, Maya, or Houdini.

---

## Common Problems

| What you see | What to do |
| --- | --- |
| No `NeDO Physics` tab | Enable the extension under **`Edit > Preferences > Get Extensions`** |
| `Live Preview` says `No module named 'wgpu'` | Create a small external venv, run `pip install wgpu numpy scipy`, and set **Live Preview Python** in Add-on Preferences |
| `Check Local Env` says CUDA or `.pt` weights are missing | Either install the local CUDA solver + upstream `nedo` weights, or switch **Mode** in Card 3 to **Colab Direct** / **Folder Sync** |
| Pre-Flight reports scale, proxy, or cloth warnings | Click the **1-click fix button** next to the warning, or run `Ctrl + A > Apply Scale` on your character |
| Garment marked `Caution` / `Unsuitable` | Click **`Split Cloth Parts`** to drop problematic accessories, or click **`Soft-Body Only`** to simulate soft tissue cleanly |
| Soft area misses part of the bust or needs tweaking | Click **`Refine: Bust`** (or **`Refine: Glutes`**) and paint/erase with **`Add Brush (+)` / `Eraser (-)` / `Mirror L/R`** |
| Motion is too strong or too subtle | Lower **`Stiffness (kPa)`** (`2–4 kPa`) for softer motion, raise it for firmer motion, or dial **`Soft-Body Amplitude`** in Card 4 |

Still stuck? Open a discussion or issue on [GitHub Issues](https://github.com/sanjiayi314/nedo-character-physics/issues).
