# Changelog

All notable changes to `nedo-character-physics` (Blender extension `blender_nedo`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.0] - 2026-12-18

This release includes the Express workflow changes already recorded under 0.6.2.

### Added
- Windows AMD OpenCL preview: cloth ground projection and friction, per-axis compliant cloth pins with release, per-cage gravity compensation, and explicit opt-in for dual-domain or unified normalization. Default workflows do not silently switch device or mode.
- Experimental explicit worker CLI for curated point-to-edge stitches with moving body attachment targets. The standard Blender exporter does not author this format. This path cannot be combined with native checkpoints in this release.
- Local OpenCL CLI complete-frame checkpoints. A paused run publishes no PC2 cache; continuation verifies the checkpoint and the same job, implementation, backend and device, and writes a manifest only on completion.
- Blender can manually rebind an existing verified AMD cache from an owned completed local job without rerunning a worker. Rebinding does not reconstruct missing files or accept a changed target mesh or frame range.

### Validation and limits
- Validated on Windows 10 x64 / Radeon RX 6650 XT with matched CPU references and installed Blender short fixtures. Other non-CUDA devices, long production jobs and arbitrary feature combinations are not qualified.
- AMD OpenCL remains opt-in and uses an externally prepared, vetted runtime. The ZIP includes no drivers, worker Python environment, model weights, lookup binaries or private scene assets. See [AMD setup and validation](docs/amd_opencl_setup.md).

## [0.6.2] - 2026-12-18

### Added
- **Express Mode (`[Easy | Pro]` UI toggle, default `EXPRESS`) (`blender_nedo/express_tools.py`, `ui.py`, `operators.py`, `properties.py`, `i18n.py`, `api.py`)**:
  - Added a 4-card beginner-friendly **Express Mode** alongside the full **Pro Mode** (`ui_mode`), with bilingual ZH/EN copy throughout.
  - **Auto-Detect & Cloth Suitability Triage (`nedo.smart_detect_scene`, `api.inspect_cloth_suitability`)**: Two-pass BVH + CJK/multilingual token scene inspection automatically assigns the character body and grades candidate cloth meshes (`RECOMMENDED` / `CAUTION` / `UNSUITABLE`) using capped self-intersection, triangle-count, island-count, and non-manifold checks, flagging `CAUTION` and `UNSUITABLE` outfits directly in the panel.
  - **One-Click Prepare (`nedo.express_prepare`) & Soft-Body Only Fallback (`nedo.express_soft_only`)**: Runs automatic AMD multi-cage `PER_CAGE` configuration, cloth suitability triage, single-user mesh detachment for shared datablocks, soft-cage & proxy generation, clearance push, residual cloth-cage triangle-intersection repair, cage-aware Auto-Pin, dynamic pin-stab pruning, Outliner Eye-icon helper hiding, and full deep Pre-Flight in one click—plus a 1-click **Soft-Body Only** fallback when a garment mesh is unsuitable for cloth simulation.
  - **Non-Destructive Split Cloth Parts (`nedo.split_cloth_islands`, `api.split_cloth_parts`)**: Splits combined multi-island outfits (e.g. dress + accessories/straps) into parent-transform-safe per-island copies sorted by area and scores each part so clean cloth pieces can be kept while dirty accessories are skipped.
  - **Cage-Aware Auto-Pin & Sparse Deform Binding (`express_tools.auto_pin_garment`, `prune_stabbing_auto_pins`, `nedo.auto_pin_cloth`, `nedo.clear_pin_preview`)**: One-click garment pinning (`Top with Straps`, `Strapless / Tube`, `Skirt / Waist`, `Free Scarf`) with `+More` / `-Less` expansion, non-destructive orange/gray pin preview (protecting pre-existing user color attributes), automatic sparse deform-weight transfer for unrigged static clothes, strict soft-cage exclusion (refusing to pin inside active cages), and dynamic Kabsch sampled-frame stab pruning (never mutating manual pin groups).
  - **Universal Test Motions (`nedo.apply_test_motion`, `nedo.clear_test_motion`)**: Generates non-destructive `BOUNCE`, `TWIST`, and `JOG` preview animations with Action/Slot/Fake-User/QUATERNION protection, rename-proof Action backup IDs, and ownership guards so newly switched user Actions are never overwritten.
  - **Studio Preview Camera & Fast MP4 Export (`nedo.setup_preview_camera`, `nedo.export_preview_mp4`)**: Creates owned `FULL` / `UPPER` / `CLOSEUP` preview cameras (never hijacking user objects) and exports fast Workbench H.264 `.mp4` previews through an isolated temporary camera with `use_compositing = False` and `frame_step = 1`, restoring all scene render settings cleanly on success, error, or cancellation.
  - **Structured Pre-Flight Auto-Fixes (`exporter.run_preflight_structured`, `nedo.fix_preflight_issue`, `api.fix_preflight_issue`)**: Classifies standard and `[deep]` pre-flight diagnostics (`PROXY_DIVERGENCE`, `CLOTH_PIN_STAB`, `CLOTH_SELF_INTERSECT`, `CLOTH_CAGE_INTERSECT`, `AMD_REQUIRES_PER_CAGE`, `BODY_SCALE_INVALID`, `PRE_ARMATURE_TOPO_MOD` with `MIRROR` safety guard, `CLOTH_NON_MANIFOLD`, `CLOTH_UNRIGGED_PIN`, `PROXY_*`, `FRAME_RANGE_INVALID`, `SOLVER_ITERATIONS_LOW`, `CONTACT_RADIUS_INVALID`), attaches exact target cloths where applicable, forces deep re-check for deep issue codes, and displays 1-click fix buttons next to auto-fixable issues.
- **Residual Cloth-Cage Local Intersection Repair (`express_tools.repair_residual_cloth_cage_intersections`)**: Detects exact Gate-5 cloth-vs-soft-cage triangle intersections and gently nudges local 1-ring vertices outward along cage normals with single-user mesh protection, manual-pin protection, and self-intersection rollback guards.

### Changed
- **Local GPU (`LOCAL_SOLVE`) as Default Execution Mode (`blender_nedo/properties.py`, `ui.py`)**: Set default `execution_mode` to `LOCAL_SOLVE` while preserving legacy enum indices (`0: GPUDOCK_DIRECT`, `1: FOLDER_SYNC`, `2: LOCAL_SOLVE`) so explicitly saved values in existing `.blend` files remain intact (scenes that never explicitly saved `execution_mode` inherit the new `LOCAL_SOLVE` default), added a 1-click Express GPU Setup preferences shortcut, and increased AMD OpenCL probe cache TTL from `180 s` to `900 s` (`amd_opencl_client.py`).

### Fixed
- **P0 `hide_viewport = True` Depsgraph Freeze on Hidden Helpers (`blender_nedo/proxy_collider.py`, `express_tools.py`, `operators.py`)**: Stopped setting `obj.hide_viewport = True` (Monitor icon) when hiding proxy colliders and soft cages—which froze the Blender Depsgraph and caused animated `proxy_collider` meshes to stay locked at frame 1 (`p95 = 68.81 mm` divergence on animated MMD rigs)—switching to Outliner Eye-icon hiding (`hide_set(True)`) and defensively clearing/restoring `hide_viewport` on targets, parents, and `ARMATURE` rigs inside `disable_export_modifiers` / `restore_modifiers` (verified `< 0.5 mm` dynamic drift under 75 mm `BOUNCE` animation on `Showcase_Body`).
- **Deep Pre-Flight Gate 2 Intentional Recess Pocket Mask (`blender_nedo/deep_preflight.py`)**: Excluded `settings.recess_vgroup` and recorded `nedo_recess_regions_json` vertex groups from Gate 2's non-soft divergence mask so intentionally recessed proxy pockets beneath soft cages are no longer falsely flagged as proxy divergence errors.
- **Atomic `api.setup_character` & Deduplicating `add_cloth` (`blender_nedo/api.py`)**: Validated body/cloth arguments and rejected body-as-cloth before mutating scene state; deduplicated re-registered cloth slots while preserving existing `pin_release_frame`.
- **Local Runner Status Forwarding (`worker/local_runner.py`)**: Updated `_wrapped_write_status` to accept the optional `stage` keyword argument forwarded by `nedo_hybrid/runner.py`, eliminating a `TypeError` at job completion under `run_local_job`.

## [0.6.1] - 2026-12-16

### Added
- Added an experimental, opt-in Windows AMD OpenCL backend for the RX 6650 XT. The selected device shares its iteration buffers across cloth and soft-body forces, contact detection, the learned optimizer, distance-aware step truncation, and position updates. Mesh preparation, body proxy queries at substep boundaries, validation, and PC2 export remain on the CPU.
- Added explicit hardware/setup verification and a per-job GPU execution receipt. Blender only imports caches after the worker exits successfully, the outbox checks pass, and the receipt identifies the actual device and the selected build. No silent CPU/CUDA fallback.
- See the [OpenCL setup and limitations](docs/amd_opencl_setup.md). The preview is scoped to the tested Windows AMD Radeon RX 6650 XT configuration. Other cards, drivers, and OS builds are not qualified. It does not require NVIDIA's CUDA SDK, ZLUDA, or ROCm.

### Verification
- Verified the installed add-on in Blender 5.4 Alpha: standard local submit, automatic PC2 rebinding, save and fresh reopen, and cancellation during a real solve without publishing or binding a partial result.
- The Windows preview is tested on an RX 6650 XT with driver 32.0.21045.16010. It requires at least eight points per independent optimizer domain and refuses smaller domains explicitly.

### Unchanged
- AUTO, NVIDIA CUDA, CPU tools, and Colab/GPUDock keep their existing behavior. The preview is off by default and does not change existing scenes or install GPU drivers.

## [0.6.0] - 2026-12-15

### Added
- **Strict Local Footprint Proxy Recess (`FOOTPRINT_REMESH`) & `RADIAL_NORMAL` Rear-Wall Guard (`blender_nedo/proxy_collider.py`, `soft_cage_builder.py`, `properties.py`, `i18n.py`)**:
  - Added `FOOTPRINT_REMESH` collider recess mode (appended after `RADIAL_NORMAL` to preserve existing `.blend` enum indices), confining proxy recess strictly to soft-region footprints with a smooth support-distance skirt envelope—cutting non-soft sternum/collarbone/thigh-rim spillover from `26.00 mm` down to `0.33 mm` on synthetic Blender 5.4 validation.
  - Enforced the `4.0 mm` rear-wall floor and post-build signed clearance verification/repair on `RADIAL_NORMAL` cages so pinned vertices never sit inside the proxy collider (verified at `0` buried pins and `>= 4.5 mm` clearance across `8–11 mm` radial recesses on protruding domes).
- **Rigid-Frame Kabsch Pin Attachment & Multi-Cage Rigid-Core Sync (`nedo_hybrid/dynamic_pins.py`, `blender_nedo/proxy_collider.py`, `operators.py`, `api.py`)**:
  - Added `pin_mode="rigid_kabsch"` and per-cage `pin_attachment_mode` (`AUTO` / `TRIANGLE` / `RIGID_KABSCH`, with explicit per-cage overrides winning over global `pin_mode`), fitting translation-invariant SVD rigid frames with reflection correction, degenerate-frame fallback, and quaternion SLERP + centroid interpolation (`1.0000×` base stretch, zero off-origin phantom arc motion).
  - Added `sync_rigid_cores_to_body_and_proxy` (exposed via Step-1 operator & `api.sync_rigid_cores`), evaluating body, proxy, and soft cages at `frame_start` under identical sanitized depsgraph state with multi-cage locked-core feathering isolation to eliminate proxy/body dynamic divergence.
- **Per-Cage Soft-Body Gravity Compensation (`nedo_hybrid/soft_gravity.py`, `runner.py`, `blender_nedo/properties.py`, `ui.py`)**:
  - Added per-cage `gravity_scale` (`[0.0, 1.0]`, L/R mirror-synced) backed by `SoftGravityCompensationEnergy` in NeDO Y-up coordinates, canceling static rest-pose gravity droop without altering inertial mass or Neo-Hookean elasticity.
- **Cross-Cloth Breakable Stitches, Compliant Axis-Locked Pins & Staged Post-Release Friction (`nedo_hybrid/cloth_controls.py`, `hybrid_solver.py`, `blender_nedo/exporter.py`, `ui.py`, `api.py`)**:
  - Added `cross_stitches` (`NedoCrossStitchItem`, `api.add_cross_stitch`, automatic index remapping on cloth deletion, and equal positive-weight vertex-group validation) for breakable garment-to-garment couplings (`break_frame`, `stiffness`).
  - Added compliant/axis-locked cloth pins (`pin_stiffness >= 0`, `pin_axes` in Blender `"XYZ"|"Z"|"XY"|"X"|"Y"` mapped to NeDO Y-up `[0, 2, 1]`) via `CompliantPinEnergy`, plus compliant-aware fixed-baseline ordering keys (`baseline.py`) preserving legacy keys when `pin_stiffness == 0`.
  - Added staged post-release contact friction (`use_post_release_friction`, `post_release_friction`, `post_release_frame`) synchronizing both `model.material` and `model.tet_material` in `HybridSolver.set_contact_friction`.
- **Thin-Layer Soft Follower & C2 Bicubic Ribbon Upsampler (`blender_nedo/garment_transfer.py`, `importer.py`, `api.py`)**:
  - Added pure NumPy/SciPy k-NN IDW thin-layer PC2 follower (`sync_thin_garment`, origin-centered NumPy fallback, auto body-center `midline_x`, and outer-ribbon silk-compression groove preserving the ribbon's active `NeDO_*` `MESH_CACHE`) alongside a C2 bicubic ribbon grid upsampler (`upsample_ribbon_sim_to_pc2`).
- **5-Gate Deep Local Pre-Flight (`blender_nedo/deep_preflight.py`, `exporter.py`, `operators.py`, `ui.py`)**:
  - Added always-on analytical gravity-sag warnings plus opt-in `deep_preflight` (honored by both manual Pre-Flight, `nedo.submit_solve`, and `api.setup_character`, failing closed on audit errors) covering all 5 gates: gravity sag, cropped-proxy-aware non-soft divergence with exact BVH/AABB nearest-surface lookup, per-cage rigid-rotation-safe pinned-base stretch, cloth-pin vs soft-cage trajectory clearance, and exact triangle-triangle rest intersections / local tet quality.
- **Colab Bridge Detach/Reconnect, Warm Runtime Reuse & Draft Preview (`worker/gpudock_bridge.py`, `nedo_hybrid/runner.py`, `blender_nedo/gpudock_client.py`)**:
  - Upgraded remote Colab execution to `flock`-idempotent detached solves with byte-offset log tailing and automatic WebSocket reconnect (`--max-reconnects`, default `5`) while preserving unconditional GPU teardown invariants.
  - Added opt-in `--keep-runtime` / `--reuse-runtime` (with `kept_for_reuse` + `done.flag` awareness in Blender's post-exit watcher and safe unacquired-runtime lookup handling) and non-mutating `--draft` staged preview (`substeps <= 3`, `iterations <= 24`, original `inbox/job.npz` untouched).

### Fixed
- **Dual-Model Cross-Review Hardening (`nedo_hybrid/`, `blender_nedo/`, `worker/`)**:
  - Resolved all confirmed P0/P1 findings from parallel Claude Opus 5.5 + GPT-6.3-Astra adversarial audits: off-origin Kabsch SLERP centroid interpolation, `RADIAL_NORMAL` pinned-vertex clearance enforcement, pose-consistent multi-cage `sync_rigid_cores`, Blender warm-runtime watcher `kept_for_reuse` handling, failed reuse lookup teardown protection, `FOOTPRINT_REMESH` enum index preservation and skirt envelope decay, thin-follower ribbon cache sampling, exact rest triangle-triangle intersection checks, cropped-proxy Gate 2 coverage masking, explicit `None` schema compatibility, and compliant-pin fixed-baseline ordering keys.

## [0.5.0] - 2026-12-13

### Added
- **Per-Cage Multi-Domain Normalization (`nedo_hybrid/hybrid_solver.py`, `hybrid_model.py`, `blender_nedo/`)**:
  - Added `normalization_mode="per_cage"` (`K = 1 + S` independent optimizer normalization domains: cloth + each soft cage), sharing upstream pretrained `LearnedOptimizer` weights while isolating `(rms, pool, log_scale, history)` per region—preventing cross-cage gradient swamping and quarantining single-cage anomalies on multi-region characters.
- **Short-Tet Contact Filtering (`nedo_hybrid/hybrid_model.py`, `runner.py`, `blender_nedo/`)**:
  - Added opt-in `short_tet_contact_filter` (exposed across Blender UI, properties, exporter, i18n, and `HybridDomainInfo.short_tet_keys` / `short_tet_added_counts`) to exclude degenerate ultra-short tet-tet contact pairs (`short_tet_excluded_vt` / `short_tet_excluded_ee`).
  - **Real Colab Tesla T4 A/B Proof (`F1–F8`, 6 cages + 5 garments)**: Excludes only `9` VT / `46` EE keys, turning historical `F6-s4` edge-stretch divergence (`3.599×`) into a flat `2.63×` across all `8/8` frames (`~2.05 s/frame` after warmup, `0` inversions, `0.000 mm` penetration across all 6 cages, `0` cloth-tet / cloth-cloth intersections, `0` dropped contacts).
- **Cloth Tightening (`shrink_ratio`), Staggered Seam Unfasten (`seam_open_frame`) & KKT Ground Plane (`nedo_hybrid/cloth_controls.py`, `blender_nedo/cloth_controls.py`)**:
  - Added per-cloth rest-length tightening (`shrink_ratio`), scheduled seam opening (`seam_open_frame`), and scene-wide KKT ground-plane contact with Coulomb friction (`ground_enabled`, `ground_z`, `ground_friction`).
  - **Real Colab Tesla T4 Double-Ring Back-Coupling Benchmark (`scripts/double_ring_demo.py`, `docs/images/demo_double_ring.gif`)**: 3-case controlled GPU verification (`Rigid`, `Coupled Soft 2.5 kPa`, `Hold Control`; `120` frames / `960` substeps, `shrink_ratio = 0.72`, `stretch_scale = 25`, identical `mesh_sha256` & `weights_sha256`, `passed: true`). Two non-touching bands (`substep gap >= 5.12 mm > 2× contact_radius = 3.0 mm`) deeply indent the soft arm (`14.41 mm` red, `11.55 mm` midpoint, `12.25 mm` blue); unfastening Red at `F55` drives untouched Blue outward by **`+1.192 mm`** at `F56` (`13.4×` above `0.089 mm` hold ripple), and after Blue opens at `F85` residual arm displacement recovers to **`0.008 mm`**.
- **Sparse Target Transport (`nedo_hybrid/sparse_transport.py`, `blender_nedo/sparse_transport.py`, `exporter.py`, `importer.py`)**:
  - Packs only `active_target_indices` instead of full body vertex sequences (`4.08×` smaller inbox zip on a 405-frame 6-cage character: `39.34 MB` vs `160.4 MB`; `23.91 MB` total outbox with `9.39 MB` `soft_0_body.sparse.pc2`), with SHA-256 verified lossless `.sparse.pc2` -> `.pc2` expansion (`0.000 mm` world error verified on Blender 5.4).
- **Dynamic Pin Attachment Audit/Correction, Anchor-Relative Damping, Fixed Baseline & Failure Snapshots (`nedo_hybrid/dynamic_pins.py`, `relative_damping.py`, `baseline.py`, `stability.py`, `cpu_reference.py`)**:
  - Added `pin_mode` (`off` / `audit` / `correct`) with full substep `dynamic_pins.json` conflict & minimum-gap auditing (`prepare_pin_motion`), Tikhonov-stabilized anchor-relative viscoelastic soft-body damping (`relative_damping.py`, robust on slender `32:1` anchor geometries), `fixed_baseline.zip` mesh baseline pinning (`baseline.py`), and optional `cage_diagnostics` failure snapshots (`stability.py`).
  - **Real Colab Tesla T4 405-Frame Production Verification (`mode="gpu_nedo"`, `per_cage` + `short_tet_contact_filter` + `relative_damping` + `ground_enabled` + `sparse_target_transfer` + `pin_mode="audit"`)**: Completed all `405/405` frames in `1323.5 s` (`0` `dynamic_pins` conflicts across all 6 cages, `min_gap = +5.60..+12.12 mm`, `short_tet_excluded_vt = 8, ee = 38`, all 6 soft cages within anatomical bounds `max_jump = 5.26 cm`, `cloth_tet_intersections = 0`, and all 3 released lower ribbons pooling flat on the `z = 0.005 m` KKT floor at `z = 0.008–0.009 m`).

### Fixed
- **P0 Real-GPU KKT Ground Contact Mid-Air Elastic Clamping (`nedo_hybrid/cloth_controls.py`)**:
  - Replaced unconditional normal-gradient clamping (`torch.minimum(normal, limit)`) in `_GroundEnergy.gradient` with exact KKT complementarity (`_apply_ground_kkt`: only free vertices with `y <= level + contact_tol` clamp `normal <= 0`) and wrapped `_GroundComplementarity` strictly outermost when closed seams coexist with ground contact. Fixed a Newton's-3rd-law violation where stiff high-stretch ribbons 1 m above the floor lost positive internal `dE/dy` and accelerated upward (`v_Y = +18.26 m/s -> [-0.29, +0.05] m/s`, verified live on Colab Tesla T4).
- **Kinematic Pinned-Base Fold Separation in `CageMonitor` (`nedo_hybrid/stability.py`)**:
  - Distinguished `pin_count == 4` (unconditionally kinematic) and `pin_count == 3` concave-crease base folds (`area_ratio < 0.25` or `normal_dot <= 0` latched via `(tri_folded | collapsed_or_flipped) & still_inverted`, logged under `pinned_base_inversions`) from free-apex solver inversions across healthy 3-pinned bases, eliminating false aborts during deep skeletal creases while preserving strict solver-inversion guards.
- **Multi-Model Cross-Review Hardening (`nedo_hybrid/`, `blender_nedo/`)**:
  - Resolved `HybridDomainInfo.short_tet_keys` / exact `short_tet_added_counts`, `bind(..., positions=...)` on actual initial/transferred poses, slender-anchor Tikhonov fallback in `relative_damping.py`, checkpoint `state.positions` vs `saved_frames[resume_frame - 1]` consistency, and `tests/test_short_tet_contacts.py` / `tests/test_cloth_controls.py` / `tests/test_stability.py` regression coverage (`211 passed` CPU pytest + `5/5` Blender 5.4 headless suites, dual sign-off by Kiro Claude Opus 5.5 and GPT-6.3-Astra).

## [0.4.2] - 2026-12-11

### Added
- **Expanded Soft-Body Regions & Per-Side Bone Anchoring (`blender_nedo/soft_cage_builder.py`, `i18n.py`, `api.py`)**:
  - Added **`ABDOMEN_AUTO`** (dedicated abdomen/belly VG detection + geometric front-belly fallback anchored to lower spine/pelvis), **`THIGHS_AUTO`** (directional anterior-lateral fleshy thigh cushions anchored independently to left/right thigh bones), and **`ARMS_AUTO`** (directional posterior-inferior tricep cushions anchored independently to left/right upper-arm bones) across UE4, Rigify, Mixamo, VRM, MMD, and KKBP naming conventions.
  - Upgraded **`FROM_SELECTION`** and **`CUSTOM`** soft-cage builders with per-side bone anchoring (`detect_anchor_bone` now allows limb/torso deform bones outside bust/glute presets), conservative limb recess depth caps, Blender 63-byte-safe recess vertex-group naming, and non-destructive proxy preservation (structural limb/spine weights are never stripped from the rigid collider).
- **One-Click Alembic (`.abc`) & USD (`.usd` / `.usda` / `.usdc`) Baked Cache Export (`blender_nedo/bake_exporter.py`, `operators.py`, `ui.py`, `api.py`)**:
  - Added Step 4 **`Export Alembic (.abc)`** (`nedo.export_alembic`), **`Export USD (.usd)`** (`nedo.export_usd`), and JSON API `blender_nedo.api.export_baked_cache(...)` exporting only baked character body & garment meshes carrying active `NeDO_*` `MESH_CACHE` modifiers across `[frame_start, frame_end]` (zero proxy/cage helper leaks, synchronous write, full scene state restoration, Blender 4.2–5.4 RNA-filtered operator arguments).
- **Staged Cloth Pin Release (`pin_release_frame`) & High-Stiffness Ribbon Support (`nedo_hybrid/runner.py`, `hybrid_solver.py`, `blender_nedo/`)**:
  - Added per-cloth 1-based `pin_release_frame` (`-1` = never release) across Blender UI/properties, `api.add_cloth` / `api.configure_cloth`, `exporter.py`, and GPU/mock solver re-assembly with permutation-safe `(positions, velocity, previous_velocity)` transfer (`transfer_state_to_new_ordering`), plus raised cloth `stretch_scale` limit (`soft_max=20.0`, `max=1000.0`) for inextensible woven ribbons.
- **Multi-Cage Transfer Deduplication & Colab Transport Hardening (`blender_nedo/exporter.py`, `importer.py`, `nedo_hybrid/runner.py`, `worker/gpudock_bridge.py`)**:
  - Added `target_frames_ref` inbox deduplication and `combined_soft_targets` outbox consolidation (merging >=3 soft cages sharing one target body into a single `.pc2`), plus `ZIP_STORED` packaging, `8 MB` chunked uploads, proactive OAuth token refresh, and resumable downloads.

### Fixed
- **Non-Bone Selection Group Strip Guard (`blender_nedo/proxy_collider.py`)**: Filtered `_strip_soft_bone_weights_on_recess` strictly against real armature `use_deform` bone names so non-bone selection masks (e.g. `NeDO_Sel_*`) are never converted into spurious bone weights on the proxy collider.
- **Tetrahedralizer Sliver Recovery & Optimizer Upper Bound (`nedo_hybrid/tet_builder.py`, `hybrid_solver.py`)**: Added boundary-/pin-preserving interior sliver polishing (`_try_polish_interior_slivers`) with automatic `backend="auto"` refinement retry and SciPy Delaunay fallback for nondeterministic `wildmeshing` corner slivers, plus `SAFE_MAX_LOG_SCALE = -6.5` clamping in `DualDomainOptimizer` / `_SafeScaleOptimizer`.

### Changed
- **Fail-Fast Local CUDA Guard — Zero Silent Mock Fallback (`worker/local_runner.py`, `blender_nedo/gpudock_client.py`, `operators.py`, `ui.py`, `i18n.py`)**:
  - Removed silent fallback to deterministic `_run_mock_solve` when local NVIDIA CUDA GPU, upstream `nedo`, `warp-lang`, or `.pt` weights are absent. Both `nedo.submit_solve` (pre-export) and `worker/local_runner.py` now fail fast with clear guidance to switch to **Colab Direct (GPUDock)**; explicit `--mock-solve` remains available strictly for offline CI/unit pipeline tests.
  - Updated `LOCAL_SOLVE` UI labels to **Local NVIDIA CUDA Direct / 本地 NVIDIA CUDA 直算** and surfaced red error diagnostics in Step 3 when local CUDA/weights are missing.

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
  - Added iterative localized front-apex puff (`_apply_localized_apex_puff`, up to 6 BVH passes, 0-op on smooth domes) so small sharp `6–8 mm` tips stay `>= 2.25 mm` inside (`apex w_tgt = 0.999`, `0` outside verts, `ov = 2.46–3.10 mm`).
  - Added thickness-safe back-only carving & rear clearance: proxy ray-cast fallback back-plane bisection (`RADIAL_NORMAL`, `recess_depth = 0.0`, custom proxies), normal-oriented smooth `rear_mask`, opposite-wall BVH thickness clamps (`>= 3.6 mm` post / `>= 3.8 mm` pre), tangential `_polish_blunt_rim`, and zero-defect re-remesh fallback (`0` self-intersections, `0` sharp `<25°` creases), verified by Check 23 (`23/23` Blender 5.4 headless checks).
- **Topology-Changing Modifier Guard (`blender_nedo/proxy_collider.py`, `exporter.py`, `importer.py`)**: Added `MULTIRES`, `NODES` (Geometry Nodes), `BOOLEAN`, `SKIN`, `SCREW`, `WIREFRAME`, and `BUILD` to `TOPOLOGY_CHANGING_MODIFIER_TYPES` and enforced `len(sk_mesh.vertices) == len(body_obj.data.vertices)` in `eval_bind_mesh_with_shapekeys`, preventing crashes and misplaced `MESH_CACHE` modifiers on Multires/GeoNodes characters.
- **Edit-Mode Crashes & Silent Clearance Overwrites (`blender_nedo/proxy_collider.py`, `operators.py`, `soft_cage_builder.py`, `exporter.py`, `importer.py`, `api.py`)**: Added shared `ensure_object_mode` across all mutating operators (including `action="CLEAR"`), cloth rest clearance, manifold repair, export, and `api.*`, eliminating `VertexGroup.add()`/`to_mesh()` Edit-Mode crashes and silent `BMEditMesh` clearance loss.
- **Pre-Remesh Surface Offset & Zero Proxy Self-Intersection (`blender_nedo/proxy_collider.py`)**: Moved `_apply_surface_offset_local` (with BVH inward medial-axis clamping and positive-offset recess-pocket collar taper) and re-remesh *before* `_run_recess_passes` on both primary and bind-pose rebuild paths—achieving `0` non-adjacent proxy triangle self-intersections across `0.0 / +8.0 / -5.0 mm` with zero soft-cage float.
- **Cropped Torso & Bust Preflight Support (`blender_nedo/exporter.py`, `soft_cage_builder.py`)**: Preflight now blocks only `z_height < 0.20` or `> 3.5 m` and emits non-blocking warnings for `[0.20, 1.2) m` cropped torsos and `(2.2, 3.5] m` figures; boneless geometric bust fallback supports cropped torsos down to `0.25 m`.
- **Honest Local Preview Fallback Reporting (`blender_nedo/gpudock_client.py`, `worker/local_runner.py`)**: Added `.pt` weights discovery in `probe_local_env` and surfaced explicit `"Preview/Mock Elastic Fallback (... — use Colab Direct for full coupled contact)"` status when local NeDO Warp / `.pt` weights are absent instead of falsely claiming full CUDA NeDO readiness.
- **Post-Armature `CORRECTIVE_SMOOTH` Ordering & `frame_start` Preservation (`blender_nedo/importer.py`)**: Inserted `NeDO_SoftBody_Cache` after post-Armature deform modifiers (preventing double smoothing) and before topology modifiers, and resolved exported `frame_start` from `outbox/metrics.json` or `job.npz` during import.
- **Boundary Capping, `EXCLUDE_VGROUP`, Stale VG Cleanup & UI Stiffness Sync (`blender_nedo/proxy_collider.py`, `ui.py`, `properties.py`, `operators.py`, `api.py`, `i18n.py`)**: Upgraded `_cap_boundary_loops_fan` for figure-8 pinch & concave holes, metric-scaled open-sheet solidify (`0.012 / world_scale`), tightened `EXCLUDE_VGROUP` face deletion (`in_cnt < len(f.verts)`), cleared stale body VG names on body switch/`CLEAR`, hid duplicate Step-1 `auto_cage_*` stiffness sliders when cages exist, unified `young_modulus` (`[1000, 100000] Pa`) <-> `young_modulus_kpa` (`[1, 100] kPa`) clamping, localized ZH proxy scope/runtime text, and added `pytest.importorskip("bpy")` plus regression Checks 17–22 in `tests/test_blender_v030_headless.py`.
- **Float32 `log_scale` Underflow Deadlock After Static Holds (`nedo_hybrid/hybrid_solver.py`)**: Enforced a CUDA-Graph-safe lower bound `SAFE_MIN_LOG_SCALE = -11.0` (`~1.67e-5 m`, ~70× above float32 ULP) in `DualDomainOptimizer`, `_SafeScaleOptimizer`, and `HybridSolver.clamp_log_scale`. Eliminates permanent soft-body freezing/tearing when characters pause (e.g. pre-roll or idle/hug hold) before rapid turns (verified on real Colab T4 90-frame solves: end-frame `edge_max` reduced from `44.76×` to `1.11×`, `tet_grad_rms` from `414.77` to `3.97e-5`, `body_max_depth` to `0.0 mm`).
- **Protruding High-Curvature Tip Coverage (`blender_nedo/soft_cage_builder.py`)**: Added post-remesh front-apex coverage guard with medial clearance protection, raised pre-smooth `front_inflate_m` (`8.5 -> 11.5 mm`), and refined `interior_zero_margin` (`3.8 -> 1.8 mm`), closing rigid tip islands on high-poly Rigify 2.0 & KKBP characters (`100%` tip coverage, `0` outside vertices).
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
