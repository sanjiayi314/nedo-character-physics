# Third-Party Notices & License Boundaries

`nedo-character-physics` (Blender extension `blender_nedo`) is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).

This document summarizes the third-party projects, runtime dependencies, and external tools referenced or optionally integrated by `nedo-character-physics`, along with their license boundaries. None of the external third-party packages or pretrained weights listed below are vendored into this repository's source tree unless explicitly noted.

## Dependency & Attribution Table

| Component | Upstream / Reference | License | Relationship & License Boundary |
| --- | --- | --- | --- |
| **NeDO (Neural Dynamic Objects)** | [`zhojyu/nedo`](https://github.com/zhojyu/nedo) | Apache-2.0 | Academic foundation and upstream neural physics solver (`LearnedOptimizer`, `TetModelBuilder`, Neo-Hookean tetrahedral & cloth elastic formulation). The complete upstream package and pretrained weights (`checkpoints/2026-12-05.pt`) are **not** redistributed here; users fetch them directly from the official upstream repository. The opt-in OpenCL source ports and vendored `tinyNeDO v2` live-preview assets are identified below. |
| **tinyNeDO (`wrong-nebula/tinyNeDO`)** | [`github.com/wrong-nebula/tinyNeDO`](https://github.com/wrong-nebula/tinyNeDO) | Apache-2.0 | Minimal WebGPU tetrahedral soft-body WGSL compute shaders and 45 KB FP32 neural optimizer weights (`tiny_nedo_v2_w32.f32.bin`, pinned commit `4add69b0a58375a8cace0a77036ca5d99e071dfa`) vendored under `nedo_hybrid/live_assets/` for Live Viewport Preview (unmodified except a minor division-free simplification in `tet_grad.wgsl`; full attribution and SHA-256 digests in [`nedo_hybrid/live_assets/NOTICE`](nedo_hybrid/live_assets/NOTICE) and below). |
| **wgpu-py (`wgpu`)** | [`github.com/pygfx/wgpu-py`](https://github.com/pygfx/wgpu-py) | BSD-2-Clause | Optional external WebGPU Python runtime (D3D12 / Vulkan / Metal) installed separately by the user in an isolated Python virtual environment (`pip install wgpu numpy scipy`) to drive `worker/live_preview_worker.py` out-of-process. Not bundled or redistributed in `nedo-character-physics`. |
| **Blender & Blender Extensions Platform** | [`blender.org`](https://www.blender.org/) | GPL-3.0-or-later (host) / Apache-2.0 (extension source) | Blender is the external host application (`GPL-3.0-or-later`). The `blender_nedo/` extension consists of standalone Python scripts licensed under `SPDX:Apache-2.0` interacting with Blender's public Python API (`bpy`, `bmesh`, `mathutils`) and Blender Extensions specification. Note that Blender's GPL terms govern combined distributions where applicable. |
| **PyTorch** | [`pytorch.org`](https://pytorch.org/) | BSD-3-Clause | Optional tensor and CUDA runtime used by `nedo_hybrid` and upstream NeDO (`[solver]` extra or isolated Colab environment). Installed separately by the user. |
| **NVIDIA Warp (`warp-lang`)** | [`github.com/NVIDIA/warp`](https://github.com/NVIDIA/warp) | Apache-2.0 | GPU simulation framework required by upstream `zhojyu/nedo` in CUDA worker environments. `nedo-character-physics` ships zero custom Warp kernels and does not bundle `warp-lang`. |
| **NumPy** | [`numpy.org`](https://numpy.org/) | BSD-3-Clause | Core numerical array library used for coordinate transforms, Point Cache 2 (`.pc2`) I/O, and mesh processing. |
| **SciPy** | [`scipy.org`](https://scipy.org/) | BSD-3-Clause | Spatial KD-tree queries, Delaunay fallback tetrahedralization, and scientific utilities (`[cpu]`, `[meshing]`, `[dev]` extras). |
| **WildMeshing (`wildmeshing`)** | [`github.com/wildmeshing/wildmeshing-python`](https://github.com/wildmeshing/wildmeshing-python) | MIT / BSD-3-Clause | Optional tetrahedralization backend (`[meshing]` extra). Chosen specifically to maintain Apache-2.0 compatibility without AGPL (TetGen) or GPL (Gmsh) libraries. |
| **PyTetWild (`pytetwild`)** | [`github.com/pyvista/pytetwild`](https://github.com/pyvista/pytetwild) | MPL-2.0 | Optional tetrahedralization backend wrapping fTetWild (`[meshing]` extra). Used unmodified as an external library. |
| **Trimesh** | [`trimesh.org`](https://trimesh.org/) | MIT | Optional mesh inspection and geometry helper (`[meshing]` extra). |
| **PyYAML** | [`pyyaml.org`](https://pyyaml.org/) | MIT | YAML configuration parsing for upstream NeDO solver configurations (`[solver]` extra). |
| **pytest** | [`pytest.org`](https://pytest.org/) | MIT | Test runner used for automated CPU and bridge verification (`[dev]` extra). |
| **GPUDock (`gpudock-core`)** | Optional external Colab CLI | Separate third-party license | Optional user-installed CLI / Python environment invoked strictly out-of-process by `worker/gpudock_bridge.py` when using One-Click Colab Direct mode. Not bundled or redistributed in `nedo-character-physics`. |
| **Three.js** | [`threejs.org`](https://threejs.org/) | MIT | Optional WebGL rendering engine used solely by `demo_interactive/` (installed locally via `npm install`, never bundled in the Blender extension). |
| **Vite** | [`vite.dev`](https://vite.dev/) | MIT | Optional frontend build tool and dev server for `demo_interactive/`. |
| **input-switch-polyfill** | [`npmjs.com/package/input-switch-polyfill`](https://www.npmjs.com/package/input-switch-polyfill) | MIT | Optional UI switch control polyfill for `demo_interactive/`. |
| **Blender Studio Human Base Meshes (`v1.4.1`)** | [`download.blender.org/demo/asset-bundles/human-base-meshes/`](https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip) | CC0 1.0 Public Domain | Official Blender Studio CC0 realistic female base mesh (`GEO-body_female_realistic`) used optionally at local runtime by both the full-body showcase (`scripts/build_cc0_showcase.py`) and the cropped static matte-alabaster plaster torso demos (`scripts/build_torso_interaction_demo.py`, `scripts/render_torso_demos.py`) to render the public showcase visuals and local WebGL previews. The `.blend` bundle is **not** committed to this repository; users fetch it directly from `download.blender.org` via `--download`. |

## Live Viewport Preview Assets (`nedo_hybrid/live_assets/`)

The release archive includes minimal Apache-2.0 tetrahedral soft-body live-preview runtime assets under `nedo_hybrid/live_assets/` (mirrored verbatim in [`nedo_hybrid/live_assets/NOTICE`](nedo_hybrid/live_assets/NOTICE)). No external Python wheels, native WebGPU binaries, or GPU driver libraries are bundled; the optional `wgpu-py` (`BSD-2-Clause`, `https://github.com/pygfx/wgpu-py`) runtime is installed separately by the user in an isolated external Python environment and invoked strictly out-of-process by `worker/live_preview_worker.py`.

- **tinyNeDO (`wrong-nebula/tinyNeDO`)** — Copyright 2026 wrong-nebula, licensed under **Apache-2.0** ([`https://github.com/wrong-nebula/tinyNeDO`](https://github.com/wrong-nebula/tinyNeDO), pinned commit `4add69b0a58375a8cace0a77036ca5d99e071dfa`):
  - Vendored unmodified files:
    - `tiny_nedo_v2_w32.f32.bin` (`45,088` bytes, SHA-256: `2553ca0e93ca0bd74ee08b7f1185424c581b4afd8fac3e0b070708eeccc993e0`)
    - `tiny_nedo_v2_w32.manifest.json` (`2,933` bytes, SHA-256: `9e3f9ae04dbcb0fa20b0bb41791eb30e8b0934b7316159d5af4657b19e405065`)
    - `physics_grad.wgsl` (`44,000` bytes, SHA-256: `dcd87b24d8086b2e7d6a99f27cd5a215e40d3e405306580e6028e337c3468a2c`)
    - `planar_dat.wgsl` (`14,730` bytes, SHA-256: `4c613e3bf5de710eb3bba45f02b7a86e5f847221c009d8975a2a2efc0dd948dc`)
    - `tiny_nedo_v2.wgsl` (`17,255` bytes, SHA-256: `77754e7b3cf57f0640595fe7b5705cf4d3545cc290a73225d90e30f6e87db0a9`)
  - Vendored with minor local adaptation (Apache-2.0):
    - `tet_grad.wgsl` (`4,094` bytes; simplified `scale_j = lam * (J - 1.0) - mu` to eliminate small-lambda `mu / max(lam, 1e-6)` division singularity; SHA-256: `ed51c74ff3839890da28e9a4d91a7e0191f4f2971d76594809c8c6a9c904cdf6`)
- **Neural Deformable Optimizer (`zhojyu/nedo`)** — Based on Neural Deformable Optimizer (NeDO) by Jingyu Zhou et al., licensed under **Apache-2.0** ([`https://github.com/zhojyu/nedo`](https://github.com/zhojyu/nedo)).
- **Newton (`newton-physics/newton`)** — Copyright (c) 2025-2026 The Newton Developers, licensed under **Apache-2.0** ([`https://github.com/newton-physics/newton`](https://github.com/newton-physics/newton)); WebGPU collision handling in `planar_dat.wgsl` adapts NeDO's `collision/dat.py` and `collision/separators.py` derived from Newton.
- **NeDO Character Physics Extensions (Apache-2.0)** — `relative_damping.wgsl` implements multi-cage rigid-frame relative damping and per-cage `gravity_scale` compensation matching `nedo_hybrid/relative_damping.py` and `nedo_hybrid/soft_gravity.py`.

## Experimental native AMD OpenCL backend

The release archive includes OpenCL C kernel source plus local orchestration only. No local assets, cache files, prebaked numeric tables, proprietary AMD OpenCL/driver components, NVIDIA CUDA SDK (including NVRTC), Warp DLLs, ZLUDA, or external Python wheel are bundled. The native preview calls the system-installed AMD OpenCL driver, and uses separately sourced CPU-only Warp/NeDO for mesh preparation and diagnostics. Those external packages retain their own terms and notices.

- The ported NeDO geometry routines use public [NeDO](https://github.com/zhojyu/nedo/tree/50b39c715a5ccbe2599a58eaea6a425e58de780c) and [Newton](https://github.com/newton-physics/newton) Apache-2.0 methods, with original attribution retained in individual kernels.
- The strict AVX2 GELU port uses the public [oneDNN 3.3.2 eltwise injector](https://github.com/oneapi-src/oneDNN/blob/v3.3.2/src/cpu/x64/injectors/jit_uni_eltwise_injector.cpp), Copyright 2019–2023 Intel Corporation, Apache-2.0. Optional external Intel/PyTorch CPU binaries and locally regenerated lookup catalogs are not distributed in the archive.
- The qualified FP32 hinge-angle arithmetic is a source port of AMD's public [win-libm atan2f](https://github.com/amd/win-libm/blob/master/atan2f.c). Its MIT notice, also supplied with the source-only builder, follows.

MIT License

Copyright (c) 2002-2019 Advanced Micro Devices, Inc.

Public mathematical reference:
https://github.com/amd/win-libm/blob/master/atan2f.c

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Zero Third-Party Copyrighted Character Assets Policy

- **No copyrighted character models, textures, skeletons, garments, or animations are distributed** anywhere in this repository or in release archives (`blender_nedo-*.zip`).
- The repository's `.gitignore` explicitly blocks binary scene/asset formats (`*.blend`, `*.glb`, `*.gltf`, `*.pc2`, `*.fbx`, `*.vrm`, `*.pmx`) and local benchmark folders from ever being committed.
- All public visual showcase media (`docs/images/showcase_pipeline.png`, `docs/images/demo_strap_squeeze.gif`, `docs/images/demo_double_ring.gif`, `docs/images/showcase_motion.gif`, `docs/images/stiffness_comparison.png`, and `docs/images/webgl_studio_preview.png`) are generated exclusively from Blender Studio's **CC0 1.0 Public Domain** `GEO-body_female_realistic` base mesh (both the full-body showcase figure and the cropped static matte-alabaster plaster torso) combined with our **Apache-2.0** procedural rigs, garments (skin-hugging silk compression strap, 0-pin narrow weighted silk scarf, wide-shoulder backless rib-knit sweater), and studio renderers (`scripts/build_torso_interaction_demo.py`, `scripts/render_torso_demos.py`, `scripts/build_cc0_showcase.py`, `scripts/render_showcase.py`). For zero-network offline CI testing, `scripts/generate_demo_character.py` also provides a 100% pure-script Apache-2.0 procedural studio figure.
- To reproduce the cropped static CC0 plaster torso interaction demos locally:

  ```bash
  blender --background --factory-startup --python-exit-code 1 \
    --python scripts/build_torso_interaction_demo.py -- \
    --mode strap_squeeze --output torso_strap_55kpa.blend
  ```

- To reproduce the full-body CC0 showcase scene locally:

  ```bash
  blender --background --factory-startup --python-exit-code 1 \
    --python scripts/build_cc0_showcase.py -- \
    --download --output cc0_sweater_showcase.blend
  ```

- Or generate the zero-network offline Apache-2.0 procedural figure:

  ```bash
  blender --background --factory-startup --python-exit-code 1 \
    --python scripts/generate_demo_character.py -- \
    --output showcase_character.blend --run-nedo-setup
  ```
