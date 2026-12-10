# Changelog

All notable changes to `nedo-character-physics` (Blender extension `blender_nedo`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.1] - 2026-12-10

### Added
- **Viscoelastic Soft-Body & Per-Substep Velocity Damping (`nedo_hybrid/runner.py`, `hybrid_solver.py`, `blender_nedo/`)**:
  - Wired upstream NeDO native 240 Hz per-substep `PhysicsConfig.damping_rate` (`Global Damping` in Step 3 Advanced, default `1.5/s`) alongside ribcage-relative soft-tissue-only viscoelastic damping (`Soft Damping` slider in Step 1, default `10.0/s`, zero air-drag lag on moving characters and zero cloth drag).
  - Eliminated continuous post-release vertical oscillation on Demo A (`< 0.05 mm` hold ripple, `0.00 mm` ribbon vibration, single smooth `+16.43 mm` elastic rebound settling calmly to rest across all 90 frames with `0` penetrations and `min_sd = +2.21 mm`).
- **Narrow Deep-Burgundy Woven Ribbon Pinch Showcase (`scripts/build_torso_interaction_demo.py`, `render_torso_demos.py`, `docs/images/`)**:
  - Upgraded **Demo A (`docs/images/demo_strap_squeeze.gif` & synced `docs/images/showcase_motion.gif`)** to a `2.6 cm` narrow deep-burgundy fine-woven ribbon (`12` rear pins / `98.55%` free, `7.5 kPa`, `ν=0.475`, `damping_rate=14.0/s`) carving a deep `-21.55 mm` horizontal groove with pronounced upper (`+3.34 mm`) and lower (`+7.12 mm`) tissue bulge and calm `+16.43 mm` elastic rebound, plus updated `docs/images/stiffness_comparison.png` (`Rigid 0.0 mm` vs `Soft 7.5 kPa: -21.55 mm` vs `Firm 22.0 kPa: -11.20 mm`), `docs/images/showcase_pipeline.png`, and full-width EN/ZH Blender N-Panel screenshots (`docs/images/ui_panel_en.png`, `docs/images/ui_panel_zh.png`).

## [0.4.0] - 2026-12-09

### Added
- **Optional `soft_external_accel` + 0-Pin / `pre_roll_seconds=0.0` Solver Support (`nedo_hybrid/runner.py`, `tests/test_hybrid_model_cpu.py`)**:
  - Added optional finite `float32` `"soft_external_accel"` input (`(T, 3)` broadcast or `(T, S, 3)` per-soft in NeDO world space) with exact post-Morton per-soft free-vertex masks (`orig_mask[perm] & (~model.pinned)`).
  - Keeps untouched batched `solver.step_many` on `None`/all-zero frames; injects `dv = a * dt` per substep with CUDA-Graph invalidation (`solver.iteration_graph.resident = None`) on active frames and records `soft_accel_sha256` in checkpoint metadata.
  - Added 0-pin 100%-free cloth (`_pin_targets_at` empty guard, flat horizontal cloth mock-solve mobility) and bare soft-only topology support, plus exact rest-pose preservation at `f == 0` when `pre_roll_seconds <= 0.0`.
- **Static Matte-Alabaster Plaster Torso Zero-External-Force Pure-Physics Showcase (`scripts/build_torso_interaction_demo.py`, `scripts/render_torso_demos.py`, `docs/images/`)**:
  - Built reproducible 100% static watertight CC0 1.0 matte-alabaster plaster torso (`0` skeletal animation, `0` invisible external forces, `soft_external_accel=None`, no post-cache `SOLIDIFY`) cropped from Blender Studio's `GEO-body_female_realistic`, solved on **Google Colab NVIDIA GPUs** with `0` cloth-tet intersections and `0.0 mm` body depth, including **Demo B (`docs/images/demo_cloth_drop.gif`)** — dual-view `0`-pin (`100%` free) `44×44` emerald-gold plaid square silk scarf drop onto the `6.0 kPa` soft plaster bust (`0.33×` slow-mo, `-16.67 mm` impact depression, `+5.64 mm` slide-off elastic rebound, `0` intersections).
- **WebGL Studio Bilingual `Soft Impulse / 软体推力` Interaction (`demo_interactive/`)**:
  - Added precomputed ribcage-pin distance weights and `applySoftImpulse` / `triggerCycledSoftImpulse` in `src/soft_tet_xpbd.js` and `src/physics_sim.js`, cycling 3 pure soft-body bust impulses (Lateral Swipe, Upward Lift & Drop, Asymmetric Pulse) without moving the skeleton or injecting cloth velocity.
  - Added bilingual **`Soft Impulse / 软体推力`** button (`#btn-soft-impulse`), live impulse-mode pulse feedback, `I` / `Space` hotkeys, and scripted-demo to `idle` auto-switch (`730` XPBD tets, `2,161` cloth verts, `164–180 FPS`, `0` inverted tets, `minClearance = 6.00 mm`, `0` poke-through across `4 / 8 / 15 kPa`).
- **Multi-Region Cumulative Proxy Recess (`blender_nedo/proxy_collider.py`, `soft_cage_builder.py`)**: Characters using both Bust (`-Y`) and Glutes (`+Y`) soft-body regions simultaneously now share one cumulative fold-free watertight proxy (`recess_passes` + `nedo_recess_regions_json`), with direction-aligned recess wall slicing per region instead of overwriting prior regions.
- **One-Click Shape-Key-Preserving Non-Manifold Seam Repair (`nedo.repair_cloth_manifold`)**: Splits T-junction non-manifold cloth edges (`len(link_faces) > 2`, common on community jackets/collars/trims) cleanly while preserving all Vertex Groups, UVs, Materials, and Shape Keys without needing Edit Mode.
- **Koikatsu / KKBP, VRM & Mixamo Rig Coverage**: Expanded auto-detection to Koikatsu/KKBP bone chains (`cf_j_bust01/02`, `cf_j_bnip02`, `cf_j_siri`, `cf_j_spine03`, `cf_j_hips`), VRM (`J_Bip_C_*`), Mixamo (`mixamorig:*`), Romaji (`mune`, `oppai`, `shiri`), and utility-mask exclusions (`selection`, `mask`, `outline`, `helper`).
- **Multi-Model 6-Gate Stress Benchmark (`scripts/generate_stress_rigs.py`, `scripts/benchmark_models.py`)**: Automated 6-gate audit across UE, Rigify 2.0 (+ Shape Keys + Solidify walls), Koikatsu/KKBP, Mixamo Y-up cm-scale FBX, and MMD tight-cleavage archetypes.
- **Colab GPU Positioning & Comparison (`README.md`, `README_CN.md`)**: Renamed package/repo branding to `nedo-character-physics`, added an explicit positioning comparison vs related NeDO/garment Blender repos, and documented Colab GPU as recommended when local compute is insufficient.
- **Human & AI-Friendly Collider Scope, Manual Selection & Public Python API (`blender_nedo/proxy_collider.py`, `soft_cage_builder.py`, `api.py`, `docs/AI_AGENT_GUIDE.md`)**:
  - Added 5 watertight collider scopes (`FULL_BODY`, `TORSO_AND_ARMS`, `INCLUDE_VGROUP`, `EXCLUDE_VGROUP`, `HEIGHT_RANGE` `[z_min, z_max]`) with pinch-safe concave boundary capping, millimeter `surface_offset_mm` (`-5..+10 mm`), and 1-click Edit Mode selection operators (`Sel->Include`, `Sel->Exclude`, `Sel->Recess`, `Build Soft Cage from Selection` with automatic L/R midline splitting).
  - Added `AUTO_ALL` 1-click Bust + Glutes cumulative cage generation (with bust-less glute fallback) and boneless geometric chest-dome fallback for sculpted meshes and cropped busts (`>= 0.25 m`) without breast bones.
  - Exposed deterministic JSON-first `blender_nedo.api` (`inspect_scene`, `set_collider_range`, `build_soft_region` via vertex indices or posed `frame_start` 3D world bounds, `setup_character` including `soft_mode="NONE"` with clean soft-state reset & collider kwargs, `get_last_report`) and persisted normalized `last_report_json` across all 22 `bpy.ops.nedo.*` operators and `api.*` entrypoints.
- **Full-Body CC0 Realistic Female Showcase Builder (`scripts/build_cc0_showcase.py`, `scripts/render_showcase.py`)**: Added reproducible CC0 1.0 full-body showcase builder pairing Blender Studio's `GEO-body_female_realistic` with a boundary-conforming wide-shoulder open-back rib-knit sweater (`0` non-manifold edges, `1,570` free live cloth vertices).

### Fixed
- **Tight Skin-Hugging Soft-Cage Envelope, Localized Apex Puff & Thickness-Safe Rear Clearance (`blender_nedo/soft_cage_builder.py`, `properties.py`, `tests/test_blender_v030_headless.py`)**:
  - Reduced front soft-cage overhang `front_overhang_mm` from `+21.4 mm` to **`2.84–3.10 mm`** and eliminated rigid forward shift (`rigid_shift_mm: 12.6 mm -> 0.0 mm`), updating defaults to `recess_depth = 24 mm`, `auto_cage_voxel_size = 6.5 mm`, and `cloth_clearance_gap_mm = 2.5 mm` so garments hug skin cleanly without floating air gaps.
  - Added iterative localized front-apex puff (`_apply_localized_apex_puff`, up to 6 BVH passes, 0-op on smooth domes) so sharp protruding `6–8 mm` nipple tips stay `>= 2.25 mm` inside (`apex w_tgt = 0.999`, `0` outside verts, `ov = 2.46–3.10 mm`).
  - Added thickness-safe back-only carving & rear clearance: proxy ray-cast fallback back-plane bisection (`RADIAL_NORMAL`, `recess_depth = 0.0`, custom proxies), normal-oriented smooth `rear_mask`, opposite-wall BVH thickness clamps (`>= 3.6 mm` post / `>= 3.8 mm` pre), tangential `_polish_blunt_rim`, and zero-defect re-remesh fallback (`0` self-intersections, `0` sharp `<25°` creases), verified by Check 23 (`23/23` Blender 5.4 headless checks).
- **Topology-Changing Modifier Guard (`blender_nedo/proxy_collider.py`, `exporter.py`, `importer.py`)**: Added `MULTIRES`, `NODES` (Geometry Nodes), `BOOLEAN`, `SKIN`, `SCREW`, `WIREFRAME`, and `BUILD` to `TOPOLOGY_CHANGING_MODIFIER_TYPES` and enforced `len(sk_mesh.vertices) == len(body_obj.data.vertices)` in `eval_bind_mesh_with_shapekeys`, preventing crashes and misplaced `MESH_CACHE` modifiers on Multires/GeoNodes characters.
- **Edit-Mode Crashes & Silent Clearance Overwrites (`blender_nedo/proxy_collider.py`, `operators.py`, `soft_cage_builder.py`, `exporter.py`, `importer.py`, `api.py`)**: Added shared `ensure_object_mode` across all mutating operators (including `action="CLEAR"`), cloth rest clearance, manifold repair, export, and `api.*`, eliminating `VertexGroup.add()`/`to_mesh()` Edit-Mode crashes and silent `BMEditMesh` clearance loss.
- **Pre-Remesh Surface Offset & Zero Proxy Self-Intersection (`blender_nedo/proxy_collider.py`)**: Moved `_apply_surface_offset_local` (with BVH inward medial-axis clamping and positive-offset recess-pocket collar taper) and re-remesh *before* `_run_recess_passes` on both primary and bind-pose rebuild paths—achieving `0` non-adjacent proxy triangle self-intersections across `0.0 / +8.0 / -5.0 mm` with zero soft-cage float.
- **Cropped Torso & Bust Preflight Support (`blender_nedo/exporter.py`, `soft_cage_builder.py`)**: Preflight now blocks only `z_height < 0.20` or `> 3.5 m` and emits non-blocking warnings for `[0.20, 1.2) m` cropped torsos and `(2.2, 3.5] m` figures; boneless geometric bust fallback supports cropped torsos down to `0.25 m`.
- **Honest Local Preview Fallback Reporting (`blender_nedo/gpudock_client.py`, `worker/local_runner.py`)**: Added `.pt` weights discovery in `probe_local_env` and surfaced explicit `"Preview/Mock Elastic Fallback (... — use Colab Direct for full coupled contact)"` status when local NeDO Warp / `.pt` weights are absent instead of falsely claiming full CUDA NeDO readiness.
- **Post-Armature `CORRECTIVE_SMOOTH` Ordering & `frame_start` Preservation (`blender_nedo/importer.py`)**: Inserted `NeDO_SoftBody_Cache` after post-Armature deform modifiers (preventing double smoothing) and before topology modifiers, and resolved exported `frame_start` from `outbox/metrics.json` or `job.npz` during import.
- **Boundary Capping, `EXCLUDE_VGROUP`, Stale VG Cleanup & UI Stiffness Sync (`blender_nedo/proxy_collider.py`, `ui.py`, `properties.py`, `operators.py`, `api.py`, `i18n.py`)**: Upgraded `_cap_boundary_loops_fan` for figure-8 pinch & concave holes, metric-scaled open-sheet solidify (`0.012 / world_scale`), tightened `EXCLUDE_VGROUP` face deletion (`in_cnt < len(f.verts)`), cleared stale body VG names on body switch/`CLEAR`, hid duplicate Step-1 `auto_cage_*` stiffness sliders when cages exist, unified `young_modulus` (`[1000, 100000] Pa`) <-> `young_modulus_kpa` (`[1, 100] kPa`) clamping, localized ZH proxy scope/runtime text, and added `pytest.importorskip("bpy")` plus regression Checks 17–22 in `tests/test_blender_v030_headless.py`.
- **Float32 `log_scale` Underflow Deadlock After Static Holds (`nedo_hybrid/hybrid_solver.py`)**: Enforced a CUDA-Graph-safe lower bound `SAFE_MIN_LOG_SCALE = -11.0` (`~1.67e-5 m`, ~70× above float32 ULP) in `DualDomainOptimizer`, `_SafeScaleOptimizer`, and `HybridSolver.clamp_log_scale`. Eliminates permanent soft-body freezing/tearing when characters pause (e.g. pre-roll or idle/hug hold) before rapid turns (verified on real Colab T4 90-frame solves: end-frame `edge_max` reduced from `44.76×` to `1.11×`, `tet_grad_rms` from `414.77` to `3.97e-5`, `body_max_depth` to `0.0 mm`).
- **Protruding High-Curvature Nipple Tip Coverage (`blender_nedo/soft_cage_builder.py`)**: Added post-remesh front-apex coverage guard with medial clearance protection, raised pre-smooth `front_inflate_m` (`8.5 -> 11.5 mm`), and refined `interior_zero_margin` (`3.8 -> 1.8 mm`), closing rigid nipple-tip islands on high-poly Rigify 2.0 & KKBP characters (`100%` nipple coverage, `0` outside vertices).
- **Multi-Bone Soft-Chain Weight Summation & Shallow-Dome Skinning**: Changed multi-bone soft-group merging from `np.maximum` to clamped summation (`np.clip(sum, 0, 1)`) so split bone chains (`cf_j_bust01 + cf_j_bust02 + cf_j_bnip02`) retain full `1.0` peak weight, and calibrated `w_front_fade` to actual skin depth span for glutes and shallower domes.
- **Deep Rest Cloth Overlap Clearance**: Raised default `NEDO_OT_clear_cloth_penetration` iterations from `6` to `10` (early-exits when clear) to resolve `-20 mm` overlaps cleanly in one click.

## [0.3.0] - 2026-12-08

### Added
- **Bounded kPa Elasticity Slider (`blender_nedo`)**: Direct `1.0–100.0 kPa` (soft range `2.0–30.0 kPa`) slider exposed in Step 1 (`auto_cage_young_kpa`) and on every soft-body region (`young_modulus_kpa`), bidirectionally synchronized with named tissue presets (`Soft 4 kPa`, `Medium 8 kPa`, `Firm 13.5 kPa`, `Athletic 15 kPa`, `Custom`) and underlying Pascal values.
- **L/R Mirror Sync (`soft_mirror_sync`)**: Editing softness, preset, or density on a left/right soft-body region automatically mirrors changes to its opposite-side twin (`_L`/`_R`, `.L`/`.R`, `Left`/`Right`).
- **Non-Destructive Soft-Body Amplitude Slider (`soft_cache_influence`)**: Live `0.0–1.0` factor control in Step 4 that immediately scales `NeDO_SoftBody*` `MESH_CACHE` modifiers for real-time intensity tuning without re-solving.
- **One-Click Helper Visibility Toggle (`nedo.toggle_helpers`)**: Instantly show or hide the proxy collider and all soft cages in the viewport while keeping helper meshes hidden from final renders.
- **Local GPU / CPU Direct Solve Backend (`LOCAL_SOLVE`, `worker/local_runner.py`, `nedo.check_local_env`)**: Execute simulations directly on a local NVIDIA CUDA GPU or CPU fallback with automatic environment probing (`AUTO` / `CUDA` / `CPU`), atomic `status.json` progress reporting, and clean job cancellation.
- **Self-Contained Single-Zip Release Packaging (`scripts/build_release.py`)**: Packages `blender_nedo` alongside a clean `_bundled_runtime/` (`nedo_hybrid/`, `worker/`, `pyproject.toml`) into a standalone `dist/blender_nedo-0.3.0.zip` requiring zero repository checkout.
- **Copyright-Free Procedural Showcase Character & Pipeline Renderer (`scripts/generate_demo_character.py`, `scripts/render_showcase.py`)**: Pure-script Apache-2.0 rigged studio mannequin with flowing dress, 120-frame animation (rest, vertical bounce, arm-across-chest hug, hip sway & twirl), and automated 4-panel showcase figure (`docs/images/showcase_pipeline.png`).
- **Open-Source Release Package**: Full Apache-2.0 `LICENSE`, `THIRD_PARTY_NOTICES.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, bilingual `README.md` / `README_CN.md`, strict `.gitignore`, and GitHub Actions CI + release workflow (`.github/workflows/ci.yml`).

### Changed
- Lowered minimum supported Blender version to **Blender 4.2 LTS** (`blender_version_min = "4.2.0"`, tested through Blender 5.x) in `blender_nedo/blender_manifest.toml`.
- Removed all hardcoded machine-specific paths from `blender_nedo/gpudock_client.py` in favor of bundled runtime (`_bundled_runtime/`), `NEDO_REPO_DIR`, source checkout, and home-directory discovery.
- Replaced the reserved M4 token box in Add-on Preferences with a clean **Local GPU / CPU** configuration panel alongside GPUDock and Folder Sync.
- Updated `notebooks/nedo_colab_worker.ipynb` documentation for cross-platform Blender 4.2+ / 5.x workflows.

## [0.2.2] - 2026-12-07

### Added
- Streamlined 4-step bilingual (English / Simplified Chinese) Blender N-Panel (`blender_nedo/i18n.py`, `blender_nedo/ui.py`) with simplified preset selection and human-readable status messages.
- Comprehensive offline unit tests for GPUDock bridge runtime cancellation, late-materialization sweeps, heartbeat cleanup traps, zip-slip blocking, and strict upload whitelisting (`tests/test_gpudock_bridge.py`).

### Fixed
- Hardened remote runtime teardown guarantees so Colab GPU instances are unconditionally released across success, failure, and user-cancellation paths.
- Tightened pre-flight checks and rest-pose cloth clearance validation across headless Blender integration tests (`tests/test_blender_headless.py`).

## [0.2.0] - 2026-12-06

### Added
- **One-Click Soft Cage Auto-Builder (`blender_nedo/soft_cage_builder.py`)**: Automatically discovers UE4 / Rigify / MMD / VRoid bust and glute vertex groups (or custom groups), evaluates active shape keys, constructs obtuse-angle closed manifold soft cages (`min_interior_dihedral >= 25°`), and computes zero-cliff BFS + cage-depth skinning weights (`0` outside vertices).
- **One-Click Rest Cloth Penetration Clearance (`Clear Rest Penetration`)**: Detects rest-pose garment overlap against body/soft cages and smoothly projects affected vertices outward beyond the contact clearance margin.
- **Fold-Free Monotonic Proxy Collider (`blender_nedo/proxy_collider.py`)**: Dual voxel-remesh recessed watertight collision shell bound cleanly via `Surface Deform` / `Armature`.
- **One-Click Colab Direct Mode via GPUDock (`worker/gpudock_bridge.py`, `blender_nedo/gpudock_client.py`)**: Automatic Colab GPU queuing (`L4,A100,T4`), whitelisted code upload, live progress polling, SHA-256 download verification, and unconditional `finally:` GPU teardown.

## [0.1.0] - 2026-12-05

### Added
- **Hybrid Coupled Solver (`nedo_hybrid/`)**: Unified tetrahedral Neo-Hookean soft-body + tight elastic cloth simulation built on upstream `zhojyu/nedo` with zero custom Warp kernels.
- **`DualDomainOptimizer` (`nedo_hybrid/hybrid_solver.py`)**: Decoupled cloth/tetrahedral optimizer statistics resolving 70–250× vertex-mass gradient swamping, with strict `DAT=True` zero-intersection enforcement and `0.6 s` pre-roll static equilibrium.
- **Geometry & I/O Primitives**: Right-handed `Z-up <-> Y-up` transforms (`coords.py`), pure-NumPy Point Cache 2 (`.pc2`) binary reader/writer (`pc2.py`), pickle-free `job.npz` + SHA-256 two-phase manifests (`manifest.py`), lossless `sim_to_orig` cloth sanitizer (`sanitizer.py`), and Apache-2.0-compatible `wildmeshing`/`pytetwild` tetrahedralization (`tet_builder.py`).
- **Colab Drive Sync Pipeline**: `worker/folder_watcher.py` daemon, `notebooks/nedo_colab_worker.ipynb` (`micromamba` + Drive `conda-pack` cache), and initial `blender_nedo/` extension with pre-flight checks and `MESH_CACHE` auto-import.
- **Automated Verification Suite**: CPU unit tests (`tests/test_coords_and_pc2.py`, `tests/test_sanitizer_and_tet.py`, `tests/test_hybrid_model_cpu.py`), headless Blender integration test (`tests/test_blender_headless.py`), and Colab GPU verification scripts (`colab_m0_baseline.py`, `colab_m1a_tet_kinematic.py`, `colab_m1b_coupled_smoke.py`).
