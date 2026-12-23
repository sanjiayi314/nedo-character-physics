# AI Agent & Headless Scripting Guide (`blender_nedo.api`)

`nedo-character-physics` (`v0.8.1`) exposes a **42-function**, deterministic, JSON-first Python API (`blender_nedo.api`) with **100% Human <-> LLM feature parity**. External AI agents (Claude, Codex, Gemini, Blender MCP servers, or CI scripts) can call `nedo.api.describe_capabilities()` to discover every supported function, inspect rigged characters, classify multi-part garments & build simulation proxies/followers, configure anatomical tissue layering and zero-crease soft cages (auto or manual vertices), run Live Preview, apply 1-click Pre-Flight repairs, and submit solves without touching GUI panels.

---

## 1. Importing the API (Works in Both Source & Installed Extension Modes)

```python
import bpy

# Installed Blender 4.2+ / 5.x extension:
try:
    import bl_ext.user_default.blender_nedo as nedo
except ImportError:
    import blender_nedo as nedo
```

Every `bpy.ops.nedo.*` operator and every `nedo.api.*` call automatically writes a structured JSON summary into `bpy.context.scene.nedo_settings.last_report_json`, readable via `nedo.api.get_last_report()`.

---

## 2. Core 5-Function Contract

### `nedo.api.inspect_scene()`
Inspects the active scene and returns ranked `candidate_bodies`, `candidate_clothes`, detected rig conventions (`UE4_STANDARD`, `RIGIFY`, `MMD`, `KKBP_KOIKATSU`, `VRM`, `MIXAMO`, `GENERIC_OR_BONELESS`), auto-detected soft vertex groups, proxy quality/scope, and cloth non-manifold edge counts.

```python
info = nedo.api.inspect_scene()
```

### `nedo.api.setup_character(...)` (One-Call End-to-End Prep)
Selects the character body and garments, builds the watertight proxy collider (respecting `collider_scope`, `collider_vgroup`, `collider_vert_indices`, or `collider_bounds`), optionally builds soft-body cages (`AUTO_ALL`, `BUST_AUTO`, `GLUTES_AUTO`, or `"NONE"` for cloth-only scenes), repairs non-manifold T-junction cloth seams (preserving Shape Keys), clears rest cloth penetrations, and runs pre-flight checks.

```python
report = nedo.api.setup_character(
    body_name="Showcase_Body",         # optional: auto-detects best humanoid if omitted
    cloth_names=["Showcase_Dress"],    # optional: preserves existing cloth_items if None
    soft_mode="AUTO_ALL",              # "AUTO_ALL" | "BUST_AUTO" | "GLUTES_AUTO" | "NONE" (cloth-only)
    young_kpa=5.5,                     # 1.0–100.0 kPa (4–8 kPa soft, 13.5 kPa firm)
    collider_scope="FULL_BODY",        # "FULL_BODY" | "TORSO_AND_ARMS" | "INCLUDE_VGROUP" | "EXCLUDE_VGROUP" | "HEIGHT_RANGE"
    collider_vgroup="",                # optional VG for INCLUDE_VGROUP / EXCLUDE_VGROUP
    collider_bounds=None,              # optional world-space AABB/sphere bounds at frame_start
    collider_vert_indices=None,        # optional explicit body vertex indices for collider scope
    collider_offset_mm=0.0,            # -5.0 to +10.0 mm level-set remeshed envelope tuning
    repair_non_manifold=True,
    clear_penetration=True,
    clearance_gap_mm=5.5,
)
assert report["ok"], report["preflight"]["errors"]
```

### `nedo.api.set_collider_range(...)` (Explicit Collider Range Control)
Restricts, excludes, or offsets the watertight proxy collider using presets, normalized height bounds, vertex groups, explicit vertex indices, or world-space 3D bounds:

```python
# Option A: Fast upper-body & arms collider (crops legs/head & fan-caps cleanly)
nedo.api.set_collider_range(scope="TORSO_AND_ARMS", offset_mm=0.5, rebuild=True)

# Option B: Normalized height range (0.0 = feet, 1.0 = crown)
nedo.api.set_collider_range(scope="HEIGHT_RANGE", z_min=0.40, z_max=0.88, rebuild=True)

# Option C: Exclude a region by world-space AABB or sphere (e.g., head/hair)
nedo.api.set_collider_range(
    scope="EXCLUDE_VGROUP",
    bounds={"min": [-0.3, -0.3, 1.48], "max": [0.3, 0.3, 1.90]},
    rebuild=True,
)

# Option D: Include strictly a list of vertex indices
nedo.api.set_collider_range(scope="INCLUDE_VGROUP", vert_indices=my_indices, rebuild=True)
```

### `nedo.api.build_soft_region(...)` (Auto, Boneless, Vertex Indices, or 3D Bounds)
Builds closed obtuse-dihedral soft cages + cumulative proxy recess even when the character has **no soft-tissue bones**:

```python
# Auto-detect Bust + Glutes cumulatively (falls back to geometric bust domes if boneless)
nedo.api.build_soft_region(mode="AUTO_ALL", young_kpa=5.5)

# Define any soft region via world-space sphere or box bounds (auto-splits L/R across X=0)
nedo.api.build_soft_region(
    mode="BOUNDS",
    bounds={"min": [-0.18, -0.22, 1.13], "max": [0.18, -0.04, 1.31]},
    region_name="BustCustom",
    auto_split_lr=True,
    young_kpa=5.5,
)
```

### `nedo.api.get_last_report()`
Returns the parsed JSON dictionary produced by the latest `nedo.api.*` or `bpy.ops.nedo.*` execution.

---

## 2b. Full 42-Function Human <-> LLM Parity (`v0.8.1`)

Call `nedo.api.describe_capabilities()` first to inspect all 42 exported functions, parameter contracts, presets, and current plugin version:

```python
caps = nedo.api.describe_capabilities()
print(caps["version"], len(caps["functions"]))  # "0.8.1", 42
```

Key additions alongside the core setup workflow:
- **Multi-Part Garments, Simulation Proxy & Followers (`v0.8.1`)**: `smart_detect_scene(assign_clothes=...)`, `build_cloth_sim_proxy(cloth_name, target_tris=4500)`, `bind_cloth_followers(proxy_or_cloth_name, follower_names=..., body_name=..., anti_poke_through_mm=1.5, anti_poke_group=..., local_smooth_iterations=0, trim_method="RING_PC2", soft_tie_names=..., soft_tie_anchors=...)`, `restore_cloth_sources()`.
- **Soft-Region Refinement & Diagnostics**: `refine_soft_region(...)`, `enter_manual_selection(...)`, `exit_manual_selection(...)`, `set_helper_visibility(...)`, `inspect_soft_cage_diagnostics(...)`, `configure_soft_item(...)` (supports `young_kpa`, `damping`, `tissue_preset`, `tissue_surface_softness`, `tissue_core_firmness`, `tissue_upper_support`, `gravity_scale`).
- **Pre-Flight, Solver & Environment**: `run_preflight(...)`, `fix_preflight_issue(...)`, `fix_all_preflight_issues(max_fixes=..., deep=True, allow_destructive=False)`, `soft_body_only(...)`, `configure_solver(...)`, `check_environment(...)` (secret-redacted JSON), `get_status()`.
- **Real-Time Live Preview**: `check_live_preview_env(...)`, `start_live_preview(...)`, `stop_live_preview(...)`, `reset_live_preview(...)`, `get_live_preview_status()`.
- **Garments, Motions & Export**: `inspect_cloth_suitability(...)`, `split_cloth_parts(...)`, `auto_pin_cloth(...)`, `apply_test_motion(...)`, `clear_test_motion(...)`, `setup_preview_camera(...)`, `render_preview_mp4(...)`, `export_baked_cache(...)`.

---

## 3. Useful Blender Operators (`bpy.ops.nedo.*`)

| Operator | Purpose |
| --- | --- |
| `bpy.ops.nedo.smart_detect_scene(assign_clothes=True)` | Auto-pick body/garments (role-classified) and populate `last_report_json` |
| `bpy.ops.nedo.build_cloth_sim_proxy(cloth_name=..., target_tris=4500)` | Build a single-layer simulation proxy preserving exact Pin identities/weights |
| `bpy.ops.nedo.bind_cloth_followers(...)` | Mount visual high-res garment, `RING_PC2` piping trims, and `SOFT_TIE_PC2` cords |
| `bpy.ops.nedo.restore_cloth_sources()` | Restore original source garments and remove owned visual follower bindings |
| `bpy.ops.nedo.toggle_body_edit_mode()` | Toggle Edit Mode on `body_object` for manual range picking |
| `bpy.ops.nedo.set_collider_from_selection(action='INCLUDE'\|'EXCLUDE'\|'RECESS'\|'CLEAR')` | Turn active Edit-Mode selection into watertight proxy scope |
| `bpy.ops.nedo.build_soft_from_selection()` | Turn active Edit-Mode selection into feathered soft cage(s) + recessed proxy |
| `bpy.ops.nedo.auto_build_soft_cages()` | One-click soft cage + proxy build for selected `auto_cage_region` |
| `bpy.ops.nedo.repair_cloth_manifold()` | Split T-junction non-manifold cloth edges while preserving Shape Keys |
| `bpy.ops.nedo.clear_cloth_penetration()` | Project rest-pose overlapping garment vertices cleanly outside clearance envelope |
| `bpy.ops.nedo.preflight_check()` | Verify scale, watertight proxy, cloth topology, and frame range |
| `bpy.ops.nedo.submit_solve()` | Dispatch solve via `GPUDOCK_DIRECT`, `LOCAL_SOLVE`, or `FOLDER_SYNC` |
