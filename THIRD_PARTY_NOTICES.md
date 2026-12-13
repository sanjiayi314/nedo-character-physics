# Third-Party Notices & License Boundaries

`nedo-character-physics` (Blender extension `blender_nedo`) is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).

This document summarizes the third-party projects, runtime dependencies, and external tools referenced or optionally integrated by `nedo-character-physics`, along with their license boundaries. None of the external third-party packages or pretrained weights listed below are vendored into this repository's source tree unless explicitly noted.

## Dependency & Attribution Table

| Component | Upstream / Reference | License | Relationship & License Boundary |
| --- | --- | --- | --- |
| **NeDO (Neural Dynamic Objects)** | [`zhojyu/nedo`](https://github.com/zhojyu/nedo) | Apache-2.0 | Academic foundation and upstream neural physics solver (`LearnedOptimizer`, `TetModelBuilder`, Neo-Hookean tetrahedral & cloth elastic formulation). Upstream code and pretrained weights (`checkpoints/2026-12-05.pt`) are **not** redistributed here; users fetch them directly from the official upstream repository at runtime. |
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
