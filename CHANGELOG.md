# Changelog

All notable changes to `nedo-character-physics` (Blender extension `blender_nedo`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.1] - 2027-01-02

Close-up soft-tissue bulge & deep-pinch contact upgrade plus consolidated bugfixes (`#29`–`#31`, `#38`, `#40`–`#42`, `#47`, `#49`, `#50`, `#52`, `#53`) on top of `v0.9.0`. Preserves `0.000000 mm` zero-regression on `STANDARD`, `LONG_DANCE`, and legacy jobs (all existing certified `.cl` kernels remain 0-byte unchanged).

### Added
- **Local Averaged Nodal Pressure (`ANP`) Volume Preservation (`nedo_hybrid/cage_volume.py`, `amd_opencl/runtime/resident_host/nodal_volume_221.cl`, `native_volume.py`)**:
  - Added opt-in `closeup_volume_mode = "nodal"` (Bonet–Burton conservative $C^1$ per-node dual-volume penalty) alongside legacy `"cage"` mode across CPU, CUDA, and native AMD OpenCL (FP64 ordered reduction with bit-exact CPU <-> RX 6650 XT parity).
  - Localizes displaced flesh immediately beside tight bands/garters instead of leaking volume to far boundaries: on RX 6650 XT 360° thigh-garter verification, dual-shoulder adjacent bulge improves from `+0.54 mm` to `+0.95 mm` (at `ν=0.47`) / `+1.32 mm` (at `ν=0.25`), and on real textured Xiaoyu right-thigh garter bakes achieves `6.11 mm` (max `9.36 mm`) groove depth with `+1.61 / +2.93 mm` (max `+4.09 mm`) adjacent bulge, `0` intersections across all 36 frames (down from `791` / max `818` in `v0.9.0`), and `100%` elastic rebound.
- **Cloth Triangle Surface-Sample Rigid Contact (`nedo_hybrid/body_surface_contact.py`, `amd_opencl/runtime/resident_host/body_surface_contact_221.cl`)**:
  - Added opt-in `body_contact_surface_samples` evaluating exact cubic normal barriers at each cloth triangle's 3 edge midpoints and centroid per substep (with `body_surface_max_depth_mm` diagnostics), preventing coarse cloth triangle chords from slicing through curved rigid proxies while vertex depth reports `0.0 mm`.
  - Upgraded `CLOSEUP_HIGH_PRECISION` preset (`_RECEIPT_VERSION = 3` with full v1/v2 restore-receipt migration) to enable `closeup_volume_mode="NODAL"` + `body_contact_surface_samples=True` while keeping `global_poisson=0.47` for real-character gravity inversion safety.
- **SkinPatch Plateau Protection & Close-Up Signed Proxy Preflight (`nedo_hybrid/skin_transfer.py`, `blender_nedo/deep_preflight.py`, `nedo_hybrid/closeup_metrics.py`)**:
  - Added opt-in `SkinPatch(preserve_plateau=True)` (enabled when `closeup_volume_bulk_pa > 0`) restricting Laplacian smoothing to the attachment transition ramp so deep `w == 1` pinch grooves are not smeared outward through tight straps.
  - Added `audit_closeup_proxy_signed_gap` rejecting non-soft render skin protruding `> 2.0 mm` outside a recessed/coarse rigid proxy under cloth coverage in close-up mode, plus Kabsch `decompose_rigid_motion` helper in `closeup_metrics.py`.

### Fixed
- **CUDA Multi-Cage History Initialization (`nedo_hybrid/hybrid_solver.py`)**: Overrode `ensure_history()` for multi-domain hybrid models so multi-cage Colab CUDA solves no longer fail with `history.log_scale` component count mismatches (verified on Colab Tesla T4 330/330 frames).
- **Detector Rebuild, Pre-Roll Export & Backend Preflight (`#47`, `#49`, `#50`, `#52`, `#53`)**: Restored `broadphase_component_filter` on seam/native-attachment detector rebuilds; fixed `bake_exporter` regex for AMD locked `preroll_playback` directories; added preflight error/quick-fix/UI hints/runner fast-fail for unsupported CUDA/Colab `broadphase_component_filter`; unified non-negative frame `0` semantics for `pin_release_frame`, `break_frame`, and `post_release_frame`; resolved Blender `//` relative paths in `NEDO_OT_measure_closeup`.
- **Auto-Clearance, Pre-Roll Alignment & Runtime Hygiene (`#29`–`#31`, `#38`, `#40`–`#42`)**: Enforced strict auto-clearance checks, aligned Pre-Roll preflight coordinates, resolved Blender `//` runtime paths, propagated `pinch_recovery_receipt`, fixed `SKIP_SAVE` operator props, UTF-8 subprocess decoding, and anti-poke smooth reset.

## [0.9.0] - 2026-12-29

Major **Animation & Close-Up Baking** release built on top of `v0.8.3`, delivering a complete messy-garment preprocessing pipeline, dynamic broadphase & long-dance pinch recovery, 1-click managed runtime bootstrapping, anatomical thigh-capsule fixes, reversible offline bake presets, and conservative closed-cage volume conservation for close-up squeeze-bulge-rebound bakes.

### Added
- **Messy-Garment Auto-Preprocessing & Dance Pre-Roll (`blender_nedo/preroll.py`, `proxy_preprocess.py`, `cloth_proxy.py`, `exporter.py`, `importer.py`, `bake_exporter.py`, `nedo_hybrid/initial_overlap.py`)**:
  - **Automatic Dance Pre-Roll (`preroll_frames`, `0..30`, default `0`; `LONG_DANCE` preset `15`)**: smoothly interpolates from Armature rest/bind pose into a posed `frame_start` using cosine ease-in-out, shifts `seam_open_frame` by `+K` during solving, and automatically trims the `K` pre-roll frames during PC2 re-import and Alembic/USD bake export so output timelines stay 1:1 aligned.
  - **Single-Layer Shell Extraction, Topology Sanitization & Proxy Auto-Clearance**: strips overlapping inner shells on double-sided garments, cleans degenerate/duplicate faces, decimates cleanly to target triangle budget while preserving exact Pin positions/weights/1-rings, and optionally pushes hidden Sim Proxy vertices outward to `>= 2.5 mm` clearance against Body + rigid proxy + soft cages without touching the original high-res visual garment.
  - **Scoped Rest Initial-Overlap Exemption**: records deterministic static rest-pose self-overlap exemptions (`ignored_self_pairs`) across preflight, exporter, CPU reference, runner, and native AMD OpenCL so inherently overlapping folds/ruffles do not abort solving, while retiring exemptions upon separation so new dynamic penetrations remain strictly blocked.
- **Long-Dance Broadphase Scaling & Local Pinch Recovery (`nedo_hybrid/broadphase_budget.py`, `amd_opencl/runtime/`, `blender_nedo/amd_broadphase_preflight.py`, `nedo_hybrid/cpu_reference.py`, `runner.py`)**:
  - Raised broadphase pair capacity beyond the legacy `524,288` ceiling via bounded dynamic VRAM-aware scaling (verified up to `1,048,576` capacity accepting `360,592` VT / `771,416` EE pairs per substep with `0` penetrations on RX 6650 XT) plus component-layer and proven-zero-force pre-broadphase filtering (`9.93M` VT / `20.58M` EE pairs pruned on the 13-ribbon fixture with byte-identical PC2 outputs).
  - Added opt-in **`soft_pinch_recovery`** (default `False` for legacy fail-closed compatibility) that downgrades localized infeasible cloth pinches to bounded compliant recovery with a structured `pinch_recovery_receipt` (recording exact pinched frames, pair counts, and residual mm) while still failing closed on global instability or non-finite values.
  - Wired `preroll_frames` and `initial_overlap_exemption` natively into AMD OpenCL alongside long-sequence host-write reduction (`60`-frame bench `30.69 -> 27.28 s`, `549 -> 493` host writes).
- **1-Click Managed Runtime Bootstrapper (`blender_nedo/runtime_bootstrap.py`, `ui.py`, `operators.py`, `api.py`)**:
  - Pure-stdlib hardware probe (`detect_gpu_hardware`) and explicit-consent managed `uv` installer supporting `LIVE_PREVIEW`, `LOCAL_CPU`, `LOCAL_CUDA`, and `LOCAL_AMD_OPENCL` in isolated user directories (zero pollution of Blender's embedded Python, list-only `subprocess` args, redacted logs, live cancel, and non-destructive path autofill).
  - Runs a real cross-process shared-memory IPC round-trip check before downloading `LIVE_PREVIEW` dependencies, cleanly rejecting restricted hosts (e.g. WindowsApps/isolated headless sessions encountering `WinError 5`) without overwriting user paths.
- **Reversible Offline Bake Presets, Close-Up Metrology & Conservative Closed-Cage Volume Conservation (`blender_nedo/bake_presets.py`, `nedo_hybrid/closeup_metrics.py`, `nedo_hybrid/cpu_reference.py`, `amd_opencl/runtime/`)**:
  - Added explicit reversible presets **`STANDARD`** (legacy default), **`LONG_DANCE`** (15-frame Pre-Roll, overlap exemption, soft pinch recovery, 1M broadphase capacity, proxy auto-prep), and **`CLOSEUP_HIGH_PRECISION`** (`8` substeps, `90` iterations, `ν=0.47`, `closeup_volume_bulk_pa = 250000`, strict zero-pinch mode) across Express UI, Pro UI, and `blender_nedo.api` (expanded to **49** public functions with 100% Human <-> LLM parity).
  - Added opt-in conservative closed soft-cage volume energy (`closeup_volume_bulk_pa`, default `0` / disabled on `STANDARD`, `LONG_DANCE`, and legacy jobs) raising peak volume retention from `94.162%` to **`98.930%`** (original fixture) / **`99.271%`** (refined mesh) and unlocking genuine same-frame dual-shoulder outward bulge (**`+3.293 / +3.339 mm`** cage, **`+2.751 / +2.877 mm`** visible Blender skin, **`+1.424 / +1.535 mm`** refined mesh) with crisp seam-open rebound (**`8.529 mm`**, `0.0266 mm` final residual) and `0.000000 mm` CPU <-> RX 6650 XT parity.
  - Updated native OpenCL `source_manifest.json` (`38` files, SHA-256 `021270d49be4ee6c6f76f8a05f4b104f7e3241e18f25dcbd3c707fb185a8eca6`).

### Fixed
- **Anatomical Thigh Capsule Alignment (`blender_nedo/live_preview.py`, `exporter.py`)**: Fitted thigh collision capsules along the true anatomical hip-to-knee joint axis instead of inverted bone display tails, achieving `4.298 / 4.313 mm` body clearance on real Xiaoyu rigs and passing RX 6650 XT D3D12 `34/34` + Blender 5.4 `5/5` capsule verification.

### Verification & Transparent Boundaries
- Verified on the release candidate: `1,453 passed, 109 skipped, 36 subtests passed, 0 failed` (`pytest` in isolated non-Store venv; `1,401 passed / 1 failed` under WindowsApps Store Python due to OS cross-process SharedMemory restriction explicitly guarded by the `LIVE_PREVIEW` pre-check), RX 6650 XT OpenCL byte-exact `0.000000 mm` zero-regression across both historical normalization suites (`16/16` PC2, `144/144` state arrays), real Xiaoyu 63-frame clothed dance bake (`178.6 s`, `746,256` EE peak, `0` cloth-cage/cloth-body penetrations, automatic `63 -> 48` Pre-Roll trim), and official Blender 5.4 CLI build + `--verify-archive` (`128` allowlisted source files, `85` bundled runtime files).
- Transparent limits: NVIDIA CUDA paths were validated via CPU/unit contracts (no local CUDA GPU); Windows managed `LIVE_PREVIEW` auto-install remains gated on host cross-process SharedMemory support; dual-shoulder bulge is certified on closed-cage volume-conserving fixtures (real full-body garments still depend on strap anchoring and garment fit).

## [0.8.3] - 2026-12-28

Consolidates all 13 reviewed PRs (`#16`–`#28`) on top of `v0.8.2` with **zero changes under `amd_opencl/runtime/`** (`source_manifest.json` unchanged). Delivers faster skinning and broadphase preflight, structured sidebar follower binding, Express Colab warm-runtime lifecycle closure, custom soft-cage UX fixes, unified bounded archive security, and accurate cloth-control preflight semantics.

### Added
- **Structured Sidebar Follower Binding & Smart-Detect Prefill (`blender_nedo/ui.py`, `properties.py`, `operators.py`, `express_tools.py`, `i18n.py`, PR `#26`)**:
  - Added structured sidebar lists and add/remove operators for `SKIN_CONFORM`, `RIGID_ACCESSORY`, and `SOFT_TIE` followers plus a 1-click smart-detect candidate prefill operator (`NEDO_OT_prefill_detected_followers`) that populates verified scene candidates without auto-binding or overriding user choices.
- **Express Mode Colab Warm-Runtime Closure (`blender_nedo/gpudock_client.py`, `operators.py`, `ui.py`, `i18n.py`, `worker/gpudock_bridge.py`, PR `#25`)**:
  - Surfaced Colab warm-runtime status, reuse, and explicit clear/release controls directly in Express mode while reconciling state strictly against matching runtime receipts so transient disconnects or local cancellations never misreport remote releases.

### Changed & Optimized
- **Pure-NumPy CSR Active-Frontier `SkinPatch.transfer` (`nedo_hybrid/skin_transfer.py`, PR `#28`)**:
  - Pre-indexed active boundary incidence in pure-NumPy CSR format and restricted iterations to active frontiers while preserving exact constraint order and summation (`0.0 m` max abs vertex diff across 1,000 independent parity checks).
- **1D Sort-and-Sweep Broadphase Budget Scan (`nedo_hybrid/broadphase_budget.py`, PR `#27`)**:
  - Replaced all-pairs broadphase preflight scanning with bounded 1D sort-and-sweep (matching legacy counts across 600 independent checks) and hardened topology/margin validation against invalid indices and float underflow.
- **Incremental Live Preview Hot-Param Sync (`blender_nedo/live_preview.py`, `nedo_hybrid/live_protocol.py`, `tissue_field.py`, PR `#23`)**:
  - Syncs only changed per-cage hot parameters and skips redundant tissue-field rebuilds when normalized `tissue_up_axis` is equivalent.
- **Unified Bounded ZIP/NPY Security (`blender_nedo/safe_npz.py`, `nedo_hybrid/safe_npz.py`, `manifest.py`, `baseline.py`, `amd_rebind.py`, `worker/gpudock_bridge.py`, `worker/opencl_runner.py`, PR `#16`, `#20`, `#24`)**:
  - Consolidated NPY header prechecks, `PortableBaseline` atomic bounded streaming, `_stage_draft_inbox` pure-stdlib ZIP verification, and `config_json.npy` bounded reads onto one shared `safe_npz` implementation without duplicating decompressors.

### Fixed
- **Deep Preflight Cloth Controls & Auto-Fix Safety (`blender_nedo/deep_preflight.py`, `exporter.py`, `express_tools.py`, `api.py`, `operators.py`, PR `#17`)**:
  - Aligned preflight `seam_pairs` and compliant spring pin (`pin_stiffness > 0`) exemptions with the authoritative solver contract, eliminating false-positive `CLOTH_SELF_INTERSECT` / `CLOTH_PIN_STAB` blocks, and hardened destructive slot removal behind explicit authorization.
- **Express `CUSTOM` Soft-Cage Preservation & Vertex Group Selectors (`blender_nedo/operators.py`, `ui.py`, PR `#18`)**:
  - Preserved `CUSTOM` soft-cage regions across Express flows, exposed custom vertex group pickers, and ensured invalid custom selections reject cleanly without stopping active Live Preview or silently falling back to auto-cages.
- **World-Metric Body Midline Guard & Unified Scene Discovery (`blender_nedo/garment_transfer.py`, `garment_roles.py`, `api.py`, PR `#21`, `#22`)**:
  - Computed the `2 mm` body midline guard band using the world-metric dual normal axis (handling non-uniform scale, shear, and mirror transforms while rejecting singular transforms) and unified scene auto-discovery with explicit garment role overrides.
- **Interactive Demo Mobile Drawer & Linux CI EOL (`demo_interactive/`, `tests/test_v090_live_orientation.py`, PR `#19`)**:
  - Hid the mobile hint pill when the drawer opens with proper focus restoration, synced `--topbar-height`, and normalized fixture line endings for cross-platform SHA-256 checks.

### Verification
- Verified on the release candidate: `1,232 passed, 108 skipped, 36 subtests passed, 0 failed` (`pytest`), `demo_interactive/tests/test_a11y.mjs` pass, RX 6650 XT D3D12 WebGPU `35/35` (including live D3D12 -> `SkinPatch` 24-frame hot-update chain), headless Blender 5.4 `6/6` integration suites (including `3/3` new PR entry-point tests), `amd_opencl/runtime/` `0` diff, and Blender 5.4 CLI extension build + `--verify-archive` pass.

## [0.8.2] - 2026-12-27

Consolidates 11 reviewed community/automation PRs (`#2`, `#4`, `#5`, `#6`, `#9`, `#10`, `#11`, `#12`, `#13`, `#14`, `#15`, plus targeted modal/focus fixes from `#1`/`#3` preserving single-key `I`/`R`/`Space` shortcuts) together with verified Live Preview stability, multi-part garment binding, and AMD OpenCL async-transfer improvements.

### Added
- **Live GPU Preview Orientation Proof & Certified Partial Recovery (`worker/live_preview_worker.py`, `nedo_hybrid/live_assets/planar_dat.wgsl`, `volume_guard.wgsl`)**:
  - Volume proposals now route through the existing DAT path with a continuous cubic Bernstein orientation proof (`0.18` healthy-state floor), quantized trial checks, and per-tetrahedron FP64 readback verification.
  - Added certified discrete partial recovery: when an isolated cage faults while sibling cages remain healthy and separated, only the failed cage resets while healthy cages preserve their exact device velocity and history bytes.
- **Multi-Part Garment Extensions & Live Preview Normal Transport (`blender_nedo/garment_roles.py`, `garment_transfer.py`, `cloth_proxy.py`, `normal_transport.py`, `preview_normal_adapter.py`)**:
  - Added explicit `SKIN_CONFORM` and `RIGID_ACCESSORY` review roles, exact triangle-frame follower binding, and an opt-in strict `>= 2.5 mm` initial rest clearance gate against the actual body mesh and all registered soft cages.
  - Added default-off budgeted Live Preview smooth-fan normal transport preserving original UV/non-target normals with automatic whole-target fallback on invalid input or budget exhaustion.
- **Unified Safe `.npz` Loader & Workflow Guards (`blender_nedo/safe_npz.py`, `nedo_hybrid/safe_npz.py`, `blender_nedo/live_preview.py`, `cloth_proxy.py`, `api.py`)**:
  - Added pure-stdlib + NumPy bounded `.npz` archive pre-screening and streaming materialization across `blender_nedo`, `nedo_hybrid`, and `worker` (defending against decompression bombs / malformed ZIP headers while keeping structured audit failures).
  - Added unified `ensure_live_preview_stopped` auto-stop lifecycle guard across mutating, brush, prepare, import, and export entry points, plus unified cloth simulation proxy read-only guards and bilingual recovery guidance.
  - Extended `blender_nedo.api.configure_cloth` and `configure_solver` to 100% Human <-> LLM parameter parity (`15/15` cloth and `31/31` solver properties).

### Changed & Optimized
- **AMD OpenCL Async Transfers & Safe Resident History (`amd_opencl/runtime/`, PR `#6`)**:
  - Enabled ordered asynchronous host-device transfers, packed accepted-state/status readbacks, immutable host history snapshots, and fail-closed epoch poisoning (`source_manifest.json` 36-file SHA-256: `fd5bed6810b8e176f63d6dfa40066918942179097c2183563c9b18c832d0ee64`).
  - Verified on real AMD Radeon RX 6650 XT (CPython 3.12.5 isolated runtime): byte-for-byte identical PC2 caches (`max/rms = 0.000000 mm`) against both prior native OpenCL and the CPU reference across two 6-frame cloth/soft-body jobs; blocking reads dropped from `405 -> 40` on the 13-ribbon fixture (final substep wall time `42.10 -> 35.94 ms` small, `199.50 -> 166.75 ms` ribbons, with run-to-run variance).
- **Spatial Indexing & CPU Broadphase (`nedo_hybrid/sanitizer.py`, `tet_builder.py`, `cpu_reference.py`, PR `#2` & `#4`)**:
  - Replaced unindexed linear triangle/tet scans with shared `scipy.spatial.cKDTree` indexing (with deterministic face-ID tie breaking) and batched near-boundary skinning projection.
  - Replaced all-pairs CPU broadphase with memory-bounded NumPy 1D sort-and-sweep (`_PAIR_BATCH_CAP = 524288`) and fail-closed non-finite geometry rejection.
- **Interactive Demo Polish (`demo_interactive/`, PR `#5`, `#10`, partial `#1`/`#3`)**:
  - Upgraded border contrast tokens, slider hit targets, floating status pill hover/Escape/rail avoidance, and modal focus/inert guards while retaining single-key `I`/`R`/`Space` shortcuts.

### Fixed
- **AMD Rebind Routing (`blender_nedo/operators.py`, `ui.py`, PR `#11`)**: Restricted AMD verified cache rebinding strictly to active AMD OpenCL mode so switching to `GPUDOCK_DIRECT`, `FOLDER_SYNC`, or local `CUDA` no longer rejects manual job imports.
- **Cloth Seam & Stitch Validation (`blender_nedo/cloth_controls.py`, `exporter.py`, `properties.py`, `nedo_hybrid/cloth_controls.py`, PR `#12`)**: Unified `seam_open_frame >= 0` semantics and strict positive `stitch_stiffness` validation across UI, exporter, broadphase preflight, and solver.

### Verification & Roadmap Note
- Verified on the release candidate commit: `1,098 passed` (`pytest`, `0 failed`, `108 skipped` for optional/platform-specific environments), `30/30` RX 6650 XT D3D12 WebGPU live preview parity + GPU partial recovery, real RX 6650 XT OpenCL probe + 2-job byte-exact CPU parity, `19/19` headless Blender 5.4 integration tests, and Blender CLI extension archive build/verification. (NVIDIA CUDA changes were validated on CPU/unit suites; no local CUDA GPU was available.)
- Deferred to `v0.9.0`: 360° upper-thigh sleeves, deeper glutes, and three-backend thigh-garter skindentation remain on the `v0.9.0` roadmap pending full closed-manifold remeshing and multi-backend physical acceptance.

## [0.8.1] - 2026-12-23

Built on top of `v0.8.0` with **zero edits under `amd_opencl/runtime/`** (`source_manifest.json` unchanged). Focuses on real multi-part garment coupling (simulation proxy + high-res bodice + gold piping + back cords), eliminating mid-breast collapse & undercut normal artifacts across offline baking and WebGPU live preview, and hardening Pre-Flight + AMD OpenCL budget safety.

### Added
- **Multi-Part Garment Role Classification & Non-Destructive Simulation Proxy Workflow (`blender_nedo/garment_roles.py`, `cloth_proxy.py`, `cloth_proxy_effects.py`, `ring_centerline.py`, `soft_tie_transport.py`, `bake_exporter.py`, `operators.py`, `ui.py`, `i18n.py`, `api.py`)**:
  - Classifies scene garment parts into `SIM_CLOTH`, `FOLLOWER_TRIM`, `RIGID_ACCESSORY`, `FIXED_KINEMATIC`, and `EXCLUDED_DIRTY`, protecting standalone closed-shell garments while keeping trims, piping, and hardware out of raw cloth solve slots during `smart_detect_scene`.
  - Added `nedo.build_cloth_sim_proxy` / `api.build_cloth_sim_proxy(cloth_name, target_tris=4500)` to build a clean single-layer simulation proxy preserving exact Pin vertex positions, weights, IDs, and native Pin 1-rings before swapping slots cleanly for solving.
  - Added `nedo.bind_cloth_followers` / `api.bind_cloth_followers(...)` to mount all visual garment layers from solved proxy/body caches in one call: rest-state `SURFACE_DEFORM` high-res visual bodice (preserving `SOLIDIFY`) with local chest/neck poke-through guard and co-rotating `_pin_frame` strain relief, 4× subsampled centerline rigid-section `RING_PC2` trim transport (piping/edges), and anchored smooth body-wrapping `SOFT_TIE_PC2` cords (`soft_tie_anchors`, zero floating cord loops).
  - Added `nedo.restore_cloth_sources` / `api.restore_cloth_sources()`, dangling/broken proxy slot recovery guards (`allow_broken_proxy_slot_removal`), `is_running` UI locking, and Alembic/USD proxy-aware export in `bake_exporter.py`.
- **Pure-NumPy AMD OpenCL Broadphase Budget Pre-Flight (`blender_nedo/amd_broadphase_preflight.py`, `_amd_budget_sanitize.py`, `exporter.py`)**:
  - Adds `< 0.3 s` local preflight estimation against AMD OpenCL's 524,288 broadphase pair budget (with Policy A cage surface estimation and pool-starvation guards), flagging over-budget high-poly garments early and steering users to `build_cloth_sim_proxy`.
- **42-Function Human <-> LLM API Parity (`blender_nedo/api.py`, `docs/AI_AGENT_GUIDE.md`)**:
  - Expanded `blender_nedo.api.__all__` from 38 to **42** deterministic JSON-first functions by adding `smart_detect_scene`, `build_cloth_sim_proxy`, `bind_cloth_followers`, and `restore_cloth_sources`, plus `deep` and `allow_destructive` parameters on `fix_all_preflight_issues`.

### Changed
- **Re-Balanced Anatomical Layered Soft Tissue (`nedo_hybrid/tissue_field.py`)**:
  - Eliminated the `3.8×` front-to-back stiffness cliff that caused mid-breast collapse under `ANATOMICAL_LAYERED` by tightening `base_scale` (`2.30 -> 1.22`), confining chest-wall base transition `b0/b1` to the first layer (`0.015–0.18 * char_len`), and measuring radial subcutaneous/core bands (`a0/a1`, `c0/c1`) against actual free-surface depth (`max_ds`) rather than attachment axis length (`NATURAL_SOFT` `base_scale 1.60 -> 1.10`, `ATHLETIC_FIRM` `2.80 -> 1.26`).
- **Shared Rotation-Invariant Skin Transfer (`nedo_hybrid/skin_transfer.py`, `runner.py`, `blender_nedo/live_preview.py`, `exporter.py`)**:
  - Unified offline baking and WebGPU live preview on a shared strain-limited `SkinPatch` with smooth transition ramps and Kabsch `det = +1` `nedo_outward_dir` bind-to-`frame_start` Armature rotation sync (`0.0000037 mm` offline/live parity).

### Fixed
- **Lower-Rear Breast Overhang Coverage & Undercut Shading Normals (`blender_nedo/soft_cage_builder.py`)**:
  - Extended soft-cage weight coverage across the lower-rear breast belly (`37/37` previously unsimulated overhang vertices included) and compacted the boundary weight ramp.
  - Added `repair_undercut_normals` to restore dynamic smooth shading normals on soft patches affected by inverted custom split normals (preserving original normal bytes in `"NeDO Original Split Normals"`), eliminating cleavage vertical pinch wrinkles and rear-lateral puckering.
- **Pre-Flight Deep Preservation & Safe Auto-Fix (`blender_nedo/api.py`, `deep_preflight.py`, `express_tools.py`)**:
  - Fixed `api.fix_all_preflight_issues` silently dropping deep preflight errors when re-checking (`deep=True` preserved) and guarded destructive `fix_soft_only` behind explicit opt-in (`allow_destructive=True`).
  - Split `audit_rest_intersections` into object-level `intra_cloth` vs `inter_cloth` diagnostics so self-overlapping trims are separated cleanly from garment-to-garment intersections.

### Verification
- **Full Automated Matrix**: `python -m pytest -q` passed **`937 passed, 107 skipped, 36 subtests passed, 0 failed`**; **12/12** headless Blender 5.4 Alpha integration/proxy/recovery/live-preview suites passed; `scripts/build_release.py --verify-archive` and isolated Blender 5.4 install/enable/disable passed (`version == "0.8.1"`, `amd_opencl/runtime/` 0 diff).
- **RX 6650 XT 28-Frame Multi-Part Coupled Visual Acceptance**: Real GPU solve (`gpu_verified=true`, `fallback=false`, `8 kPa ANATOMICAL_LAYERED` + 4-layer garment mount via single `api.bind_cloth_followers`) passed **217/217** playback instants: continuous teardrop side contour (`0` Y-reversed edges, `0` `>90°` flipped faces, `0` skin poke), eyelet piping outer turn `68.6° -> 22.0°` (hairpin kink resolved), cleavage/rear normal deviation `140.5°/89.4° -> 0.0012°/0.0017°`, and back cord `cap_error = 0.0000006 mm` (`0` floating front cord loops, `0` skin penetration).

## [0.8.0] - 2026-12-23

Built on top of `v0.7.0` (preserving all `v0.7.0` experimental Windows AMD OpenCL parity workflows and zero edits under `amd_opencl/runtime/`).

### Added
- **Anatomical Layered Soft Tissue (`nedo_hybrid/tissue_field.py`, `runner.py`, `blender_nedo/properties.py`, `exporter.py`, `ui.py`, `i18n.py`, `api.py`, `operators.py`)**:
  - Added pure-NumPy (+ optional SciPy `cKDTree` + vectorized `_TriangleBVH`) rest-pose anatomical tissue field generator shared identically by offline baking (`nedo_hybrid/runner.py`) and live viewport preview (`nedo_hybrid/live_protocol.py`), eliminating uniform-`kPa` "jelly/water-balloon" artifacts while keeping **zero modifications** under `amd_opencl/runtime/` (SHA-256 `source_manifest.json` unchanged).
  - Synthesizes four continuous `smoothstep` spatial influence fields in SO(3) rotation-invariant local cage coordinates—chest-wall base transition ($B_i$), subcutaneous surface fat ($A_i$), inner core ($C_i$), and upper suspension ligament support ($U_i$, anchored to evaluated spine up-axis rotated via right-handed `bl_to_nedo`)—blended in log space with coarse-mesh automatic attenuation, shared-face adjacency smoothing (capping adjacent stiffness jumps `<= 1.8×`), and bounded volume-weighted normalization preserving `vol_mean_scale = 1.0` (so `kPa` still controls global softness) and total cage mass across `density ∈ [920, 1060] kg/m³`.
  - Exposed 4 `tissue_preset` modes (`UNIFORM` default `0` for 100% legacy `.blend` compatibility, `NATURAL_SOFT`, `ANATOMICAL_LAYERED`, `ATHLETIC_FIRM`) plus 3 collapsible `Advanced Tissue` sliders (`tissue_surface_softness = 0.60`, `tissue_core_firmness = 0.55`, `tissue_upper_support = 0.35`) with `target_body_obj`-scoped L/R mirror sync, `auto_cage_tissue_preset` applied strictly to newly created cages, UI lock while `is_running`, bilingual ZH/EN copy, `export_v070_soft_fields`, and full `blender_nedo.api` support.
  - **Multi-Backend Mathematical & GPU Parity (`tests/test_anatomical_tissue_parity.py`)**: Decouples physical `tet_volume * tet_density / 4` (`vertex_mass`) from effective elastic volume `V_eff = s_i * V_i` under `lame_shift=True` (`λ_SNH = λ_0 + μ`); verified `V_eff` vs independent `(s_i·μ, s_i·λ_SNH)` max relative L2 error `3.190e-16` (FP64) / `2.267e-08` (FP32), exact `16.667%` (`1/6`) uniaxial compression bias guard when `lame_shift` is omitted, and real AMD Radeon RX 6650 XT (`gfx1032`) locked `tet_grad_221.cl` vs FP64 oracle max relative L2 error `2.769e-05` (`< 1e-4` gate).
- **Real-Time Live Viewport Preview (`blender_nedo/live_preview.py`, `nedo_hybrid/live_protocol.py`, `nedo_hybrid/live_assets/`, `worker/live_preview_worker.py`, `operators.py`, `properties.py`, `ui.py`, `i18n.py`, `api.py`)**:
  - Added 5 registered Blender operators (`nedo.start_live_preview`, `nedo.stop_live_preview`, `nedo.reset_live_preview`, `nedo.check_live_preview_env`, `nedo.live_preview_modal`), corresponding `blender_nedo.api` wrappers (`check_live_preview_env`, `start_live_preview`, `stop_live_preview`, `reset_live_preview`, `get_live_preview_status`), `SKIP_SAVE` runtime scene properties, Add-on Preferences (`live_preview_python_path`, `live_preview_backend`: `AUTO` / `D3D12` / `VULKAN` / `METAL` / `MOCK`), and Express Card 2 / Pro Step 3 launch & reset controls placed directly below One-Click Prepare.
  - Added standalone resident WebGPU physics worker (`worker/live_preview_worker.py`) running in an isolated external Python environment (`pip install wgpu numpy scipy`, zero pollution of Blender's embedded Python) powered by vendored Apache-2.0 `tinyNeDO v2` WGSL compute shaders and 45 KB FP32 weights (`nedo_hybrid/live_assets/`). Uses zero-pickle cross-version binary IPC (`NDLP` v1 64B-aligned double-buffered `SharedMemory` + authenticated loopback TCP JSONL), automatically prefers **D3D12** on Windows AMD (`vendor_id == 0x1002`), **Vulkan** on NVIDIA/Linux, and **Metal** on macOS (plus `--backend mock` CPU test fallback), retains **1 persistent `GPUDevice`** per session with single-submit batched multi-cage stepping (`1..32` cages), A/B async staging readback, and automatic NaN/inversion recovery (`OUT_FLAG_INVERSION_RECOVERED`).
  - Shares tetrahedral preparation (`tet_builder.build_soft_body_tets` + rest-geometry SHA-256 warm `.npz` cache, `allow_pickle=False`), `lame_parameters(..., lame_shift=True)`, `compute_tissue_field(...)`, bone-driven analytical body capsule colliders (up to 10 capsules with `>= 4 mm` rest clearance), rigid Kabsch chest-wall pin tracking, and multi-cage `relative_damping.wgsl` so preview behavior matches offline baking. Supports timeline playback, paused interactive bone dragging, live `kPa`/damping/tissue hot-updates, and timeline jump reset. *(First-release live preview covers soft bodies + dynamic skeleton pins + body capsule collisions; full two-way cloth-soft coupling remains in offline baking.)*
  - Displays deformations non-destructively via a temporary preview mesh (`_NeDO_LivePreview_<body_name>`, `hide_render = True`, preserved materials, Eye-icon `hide_set(True)` keeping Armature Depsgraph live, fast Blender 5.4 `attributes["position"]` vector upload with Blender 4.2 fallback, zero-recursion `depsgraph_update_post` filtering), guaranteeing 100% zero-pollution cleanup across `STOP`, `Esc`, `Undo`, `Render`, file load, `unregister()`, offline Bake auto-stop, and abrupt worker crash.
- **100% Human <-> LLM API Parity (`blender_nedo/api.py`, `operators.py`, `docs/AI_AGENT_GUIDE.md`, `tests/test_llm_api_parity.py`)**:
  - Exported an explicit 38-function `__all__` covering every human panel workflow: self-describing `describe_capabilities()`, `refine_soft_region()`, `enter_manual_selection()`, `exit_manual_selection()`, `set_helper_visibility()`, `run_preflight()`, `fix_all_preflight_issues()`, `soft_body_only()`, `configure_solver()`, `check_environment()` (with shared recursive secret redaction across tokens/keys/passwords/URIs), `inspect_soft_cage_diagnostics()`, enriched `get_status()`, and uniform `_store_report_json` persistence across operators.
- **Unified Edit-Mode Brush/Eraser Selection Toolbar & Direct Region Refine (`blender_nedo/ui.py`, `operators.py`, `properties.py`, `express_tools.py`, `i18n.py`)**:
  - Added a global body Edit-Mode selection toolbar (`Add Brush (+)`, `Eraser (-)`, `Brush Size`, `Clear Selection`, `Mirror L/R`, live face counter, full-selection alert, explicit `Apply & Update` and `Cancel & Exit` via `NEDO_OT_cancel_body_edit`), direct per-region `Refine: Bust` / `Refine: Glutes` buttons (loading existing cage weights into Edit Mode for additive/subtractive fine-tuning), and a default-collapsed Pro-Mode `Advanced: Custom Collider Scope` section with full-width non-truncated action buttons.
- **AMD OpenCL Broadphase Safety Budget (`nedo_hybrid/broadphase_budget.py`, `runner.py`, `tests/test_v070_fixes.py`)**:
  - Added adaptive query-radius budgeting for dense multi-cage resident OpenCL solves integrated cleanly with `v0.7.0`'s normalization modes and frame-boundary checkpoints.
- **Third-Party Attribution (`nedo_hybrid/live_assets/NOTICE`, `THIRD_PARTY_NOTICES.md`)**:
  - Vendors minimal Apache-2.0 `tinyNeDO v2` assets from [`wrong-nebula/tinyNeDO`](https://github.com/wrong-nebula/tinyNeDO) pinned at commit `4add69b0a58375a8cace0a77036ca5d99e071dfa` alongside upstream [`zhojyu/nedo`](https://github.com/zhojyu/nedo), [`newton-physics/newton`](https://github.com/newton-physics/newton), our Apache-2.0 `relative_damping.wgsl`, and optional external `wgpu-py` (`BSD-2-Clause`).

### Changed
- **Purple Soft-Cage Overlay & Automatic Edit-Mode Suppression (`blender_nedo/express_tools.py`, `ui.py`, `i18n.py`)**:
  - Switched soft-body cage overlays permanently to **Purple** (distinct from Blender's Orange Edit-Mode selection highlight and Cyan proxy collider) and automatically suspend/restore helper overlays while editing the character body mesh.
- **Softness Presets, Slider Range & Upgraded Test Motions (`blender_nedo/properties.py`, `express_tools.py`)**:
  - Added `Very Soft (2 kPa)` preset (`SOFT_2KPA`), lowered `kPa` slider `soft_min` to `1.0 kPa`, and upgraded `BOUNCE`, `TWIST`, and `JOG` test motions to duration-aware integer cycles with quadratic amplitude scaling (`<= 1.5 g`) and `AUTO_CLAMPED` handles so softness differences read clearly during Live Preview and baking.
- **Wrapped Pre-Flight Warnings & Clean Layout (`blender_nedo/ui.py`)**:
  - Wrapped all Pre-Flight error and warning lines (`width=34`) so diagnostics never truncate with `...`, and placed the Live Preview panel directly underneath One-Click Prepare.

### Fixed
- **Zero-Crease Soft Cages Across Auto & Pure Manual Modes (`blender_nedo/soft_cage_builder.py`, `worker/live_preview_worker.py`)**:
  - Rebuilt mirror-pair L/R cage generation (`_detect_symmetric_lr_pair` + `mirror_source_cage`) achieving **`0.000 mm`** L/R symmetry on Bust and Glutes and eliminating cleavage gaps.
  - Reworked `_pinned_vertex_ids` to classify curved chest-wall backing vertices via local proxy outward normals (`pdot <= -0.15` & `ndot <= -0.15`), largest connected component, and rear-depth preference with zero front/lateral skin fallback (`outer_front_pin_count = 0`), pulling `pin_y_min` significantly deeper toward the chest wall across every mode (`MONOTONIC_REMESH` `-0.0623 -> -0.0470 m`, `FOOTPRINT_REMESH` `-0.0710 -> -0.0532 m`, `RADIAL_NORMAL` `-0.0965 -> -0.0807 m`, pure manual selection `-0.0507 -> -0.0394 / -0.0414 m`).
  - Replaced the flat Y-plane skin-weight cutoff in `build_soft_cage_from_weights` with a true 3D boundary Euclidean distance ramp (`12–22 mm`), `BVHTree.FromPolygons` point-to-pinned-surface clearance (`2–26 mm`, unconditional `<= 2 mm` zeroing), 1-ring monotone envelope (`max_env_step = 0.20`), and 8-pass constrained Laplacian smoothing (`max_skin_outside_mm = 0.0`, `max_1ring_weight_jump = 0.227–0.237`).
  - Added cosine-feathered boundary blending (`feather_rings=4`, configurable `0..16`) + 3-pass Jacobi smoothing and midline L/R splitting to pure manual selection (`build_soft_region_from_vertices`), added read-only `inspect_cage_geometry_diagnostics(...)`, and fixed `MockTetLiveSolver` near-pin shear overshoot under deep chest-wall pins.
- **Transient `recess_mode` State Isolation (`blender_nedo/operators.py`)**:
  - Restored `settings.recess_mode` inside `finally:` in `NEDO_OT_express_prepare` when `BUST_AUTO` temporarily uses `FOOTPRINT_REMESH`, preventing state leakage into subsequent `AUTO_ALL` builds.
- **Slot Focus After Auto-Build (`blender_nedo/soft_cage_builder.py`)**:
  - Focused `settings.soft_active_index` on the first Bust slot after `_CageBuildTransaction.commit()` instead of leaving selection on the last generated Glutes slot.

### Verification
- **RX 6650 XT D3D12 Physics Parity & Speed (`tests/test_live_preview_parity.py`, `scripts/spikes/`)**:
  - Against exact FP64 SNH implicit Euler reference (`dt=1/120`, `iters=10`, `lame_shift=True`): `UNIFORM` static sag diff `0.24%`, freq `1.12%`, rebound `0.26%`, dynamic RMS `0.101% L`; `ANATOMICAL_LAYERED` sag `0.10%`, freq `1.85%`, rebound `0.15%`, dynamic RMS `0.111% L` (`0` inversions, `0` NaNs). Standalone 1,024-vert / 4,550-tet 6:1 cage + 8 capsules steps at `P50 = 3.06 ms / P95 = 3.49 ms` on D3D12; Blender 5.4 `attributes["position"]` display overhead measures `P50 = 1.13 ms / P95 = 2.14 ms` on a 31,324-vert body.
- **RoastDuck D3D12 4.0 kPa Zero-Crease & Full Test Matrix**:
  - Pure manual selection: `static_sag = 24.95 mm`, `inverted_tets = 0`, `min_j = 0.5834`, smooth teardrop profile. `BUST_AUTO` (`FOOTPRINT_REMESH`): `static_sag = 23.80 mm`, BOUNCE peak `29.37 mm`, `inverted_tets = 0`, `min_j = 0.45`, `outer_front_pin_count = 0`, `0.000 mm` L/R symmetry.
  - Full CPU/GPU/AMD parity `pytest -W error`, all Blender 5.4 headless integration & live-preview lifecycle suites, 13/13 pure headless LLM API E2E calls, and `scripts/build_release.py --verify-archive dist/blender_nedo-0.8.0.zip` verified green.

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
