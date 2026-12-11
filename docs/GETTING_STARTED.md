# Beginner Guide: Your First Solve, Step by Step

**English** | [简体中文](GETTING_STARTED_CN.md)

This guide takes you from installing the add-on to watching your character's body and clothes move in Blender. No coding and no strong GPU needed. It takes about 30 minutes, most of it waiting for Colab to set up the first time.

## What You Need

| Item | Notes |
| --- | --- |
| Blender 4.2 – 5.x | Download from [blender.org](https://www.blender.org/download/) |
| The add-on zip | Download `blender_nedo-*.zip` from [GitHub Releases](https://github.com/sanjiayi314/nedo-character-physics/releases) |
| A Google account | For the free Google Colab GPU |
| Google Drive for desktop | Keeps a folder on your PC in sync with Colab. [Download](https://www.google.com/drive/download/) |
| A character | A rigged body mesh plus a separate garment mesh. No character? Step 2 makes a demo one |

> This guide uses the **Folder / Drive Sync** backend. It only needs a browser and Drive for desktop, so it is the easiest start. The other two backends (Colab Direct, Local GPU / CPU) need an extra Python setup; see the [README](../README.md#compute-backends-setup).

---

## Step 1: Install the Add-on

1. Open Blender and go to **`Edit > Preferences > Get Extensions`**.
2. Click the dropdown arrow at the top right and choose **`Install from Disk...`**.
3. Pick the `blender_nedo-*.zip` you downloaded.
4. Close Preferences and press **`N`** in the 3D Viewport to open the sidebar.
5. If you see a **`NeDO Physics`** tab on the right, it worked.

You can switch the panel between **English / 中文** at the top.

---

## Step 2: Get a Character Ready

**Using your own character**: open it in Blender. It should have:

- A body mesh driven by an Armature.
- Clothes as a separate mesh object, worn over the body.
- Roughly real human size (the add-on warns you if the size looks wrong).

**No character?** Make the built-in demo one. Run this from the downloaded source folder (replace `blender` with the full path to your `blender.exe`), then open the new `showcase_character.blend` in Blender:

```bash
blender --background --factory-startup --python scripts/generate_demo_character.py -- --output ./showcase_character.blend --run-nedo-setup
```

> The demo file already has Steps 3 and 4 done, so you can jump to Step 5.

---

## Step 3: Build the Soft Cages (Panel Step 1)

![Panel step 1](images/guide_step1_en.png)

1. **Body Mesh**: use the eyedropper to pick the character's body.
2. **Collider Scope**: keep **Full Body (Default)**.
3. **Soft Region**: choose **Bust**, **Glutes**, or both.
4. **Softness**: start with the default **Realistic (13.5 kPa)**. Lower numbers are softer.
5. Click **`Auto-Build Soft Cages & Proxy`** and wait a few seconds.
6. When a left and a right entry show up under **Active Soft Regions**, it worked.

Click **`Show/Hide Cages & Proxy`** to clean up the viewport.

---

## Step 4: Add the Clothes (Panel Step 2)

![Panel step 2](images/guide_step2_en.png)

1. Click **`+`** next to the list to add a garment.
2. **Garment Mesh**: pick the clothing mesh.
3. **Fabric Preset**: choose a fabric, such as **Silk (Light Flowing)**.
4. **Pin Group (Opt.)**: put the parts that should stay attached (like straps) in a vertex group and pick it here. Leave it blank for cloth that falls freely.
5. Click **`Clear Cloth Rest Penetration`** so the cloth starts with a small gap from the body.

If the add-on reports non-manifold seams, click **`Repair Non-Manifold Seams`** first, then repeat step 5.

---

## Step 5: Set Up the Colab Solve (Panel Step 3)

![Panel step 3](images/guide_step3_en.png)

**First, start the solver machine in Colab:**

1. Open Google Drive for desktop and make sure your Drive shows up as a folder on your PC (for example `G:\My Drive`).
2. Create a folder named exactly `nedo_sync` at the top level of your Drive.
3. Open the notebook: [nedo_colab_worker.ipynb](https://colab.research.google.com/github/sanjiayi314/nedo-character-physics/blob/main/notebooks/nedo_colab_worker.ipynb).
4. In Colab, choose **`Runtime > Change runtime type`** and pick a GPU (free accounts usually get **T4**).
5. Run **Cell 1**, **Cell 2**, and **Cell 4** in order. Cell 3 is a self-check you can skip.
6. Cell 1 asks for access to your Google Drive; allow it. The first run installs the environment and takes a few minutes. Later starts take about 20 seconds.
7. Cell 4 keeps running and waits for jobs. **Leave this tab open.**

**Then, back in Blender:**

1. **Start / End**: set your animation range. Keep it short the first time, for example 1 to 60.
2. **Mode**: choose **Sync Folder (Drive / Local)**.
3. **Sync Folder**: pick the `nedo_sync` folder (for example `G:\My Drive\nedo_sync`).

---

## Step 6: Solve and Play Back (Panel Step 4)

![Panel step 4](images/guide_step4_en.png)

1. Click **`Pre-Flight`**. When it says **OK**, go on. If it shows errors, fix them as it says.
2. Click the **solve button**. The add-on drops the job into the sync folder and Colab picks it up.
3. Wait. The status line shows progress. A short scene of a few dozen frames usually takes a few minutes.
4. When it finishes, the add-on attaches the result to the body and clothes for you.
5. Press **Space** to play. The clothes and soft body now move together.
6. Too much or too little jiggle? Drag **`Soft-Body Amplitude`** (`0.0–1.0`). No re-solve needed.

When you are done, go back to Colab and choose **`Runtime > Disconnect and delete runtime`** to free the GPU.

---

## Common Problems

| What you see | What to do |
| --- | --- |
| No `NeDO Physics` tab | Check the add-on is enabled in **Preferences > Get Extensions** |
| Pre-Flight says the proxy collider is missing | Go back to Step 3 and click **`Auto-Build Soft Cages & Proxy`** again |
| Pre-Flight says the character size is wrong | Apply scale with `Ctrl + A`, or scale the character to real human size |
| Nothing happens after clicking solve | Check Colab's Cell 4 is still running and the sync folder is correct |
| Cloth pokes into the body | Click **`Clear Cloth Rest Penetration`** before solving |
| Motion is too strong | Raise **Elasticity** (firmer) or lower **Soft-Body Amplitude** |
| Local solve shows `Preview/Mock Elastic Fallback` | Your PC lacks the full NeDO setup and weights, so it only previews. Use the Colab route in this guide |

Still stuck? Ask in [Issues](https://github.com/sanjiayi314/nedo-character-physics/issues).
