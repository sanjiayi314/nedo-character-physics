# SPDX-License-Identifier: Apache-2.0
"""Static upper-arm study with two independently stitched compression bands.

Run in a fresh local directory (no network or add-on installation required):

  blender -b --factory-startup --python-exit-code 1 -P scripts/double_ring_demo.py -- build study
  python scripts/double_ring_demo.py solve study --weights weights.pt
  python scripts/double_ring_demo.py check study
  blender -b --factory-startup --python-exit-code 1 -P scripts/double_ring_demo.py -- compare study

"solve" requires the real NeDO CUDA environment. Alternatively process all three
study/inbox jobs with the same worker and checkpoint directory. "compare" saves
a split-screen .blend with verified PC2 playback only after checks succeed.
The generated .blend sources are static. Submit the generated job bundles, as
the study also sets zero gravity and shares the fixed tetrahedral baseline.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nedo_hybrid.manifest import load_job_npz, save_job_npz, sha256_file, verify_manifest, write_manifest
from nedo_hybrid.pc2 import read_pc2

CASES = ("rigid", "coupled", "held")
FPS, END = 30, 120
# Zero-based animation samples. Blender starts at frame 1.
HOLD, RED, BLUE = 36, 54, 84
SEGMENTS, ROWS = 64, 5
RADIUS, WIDTH, SPACING = 0.0515, 0.017, 0.030
CONTACT = 0.0015
SEAM = 0.00025
FACTOR = 0.72
CAMERA_RIGHT = np.array([1, 1, 0]) / math.sqrt(2)


def band(index):
    """Unwelded open strip. Material u increases along the circumference."""
    height = (0.5 - index) * SPACING
    a = SEAM / RADIUS / 2
    theta = np.linspace(a, 2 * np.pi - a, SEGMENTS + 1) - np.pi / 4
    points = [(RADIUS * math.cos(t), RADIUS * math.sin(t), height + z)
              for t in theta for z in np.linspace(-WIDTH / 2, WIDTH / 2, ROWS)]
    faces = [(v, v + ROWS, v + ROWS + 1, v + 1)
             for v in range(SEGMENTS * ROWS) if (v + 1) % ROWS]
    return points, faces


def arm_geometry():
    """Return the matching surface, deformable section and two static end supports.

    Central rings are shared verbatim. Stagger angular samples to avoid long
    strips of co-planar tetrahedra. End caps lie outside the active skin mask.
    """
    n = 32
    middle = np.linspace(-0.090, 0.090, 19)
    levels = [-0.245, -0.180, -0.145, -0.120, -0.095, *middle, 0.095, 0.125, 0.155, 0.180, 0.194]
    radii = [0.030, 0.036, 0.033, 0.035, 0.038,
             *(0.047 - 0.0075 * (z / 0.09) ** 2 + 0.012 * z for z in middle),
             0.041, 0.046, 0.048, 0.038, 0.016]
    rings = []
    for i, (z, r) in enumerate(zip(levels, radii)):
        angles = (np.arange(n) + 0.5 * (i % 2)) * (2 * np.pi / n)
        rings.append([(r * 0.965 * math.cos(t), r * math.sin(t), z) for t in angles])

    def solid(start, stop):
        selected = rings[start:stop]
        xyz = [pt for ring in selected for pt in ring]
        faces = []
        for row in range(len(selected) - 1):
            for i in range(n):
                a, b = row * n + i, row * n + (i + 1) % n
                if (row + start) % 2:
                    faces.extend([(a, b, b + n), (a, b + n, a + n)])
                else:
                    faces.extend([(a, b, a + n), (b, b + n, a + n)])
        for k in (0, len(selected) - 1):
            c = len(xyz)
            xyz.append((0, 0, selected[k][0][2]))
            for i in range(n):
                a, b = k * n + i, k * n + (i + 1) % n
                faces.append((a, b, c) if k else (b, a, c))
        return xyz, faces

    arm = solid(0, len(levels))
    cage = solid(5, -5)
    lower, upper = solid(0, 5), solid(-5, len(levels))
    supports = (lower[0] + upper[0], lower[1] + (np.array(upper[1]) + len(lower[0])).tolist())
    return arm, cage, supports


def _mesh(name, geometry, color=None):
    import bpy

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(geometry[0], [], geometry[1])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if color is None:
        obj.hide_render = True
        obj.display_type = "WIRE"
        obj.hide_set(True)
        return obj
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1)
    if material.node_tree is None:
        material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = 0.55
    obj.data.materials.append(material)
    for face in mesh.polygons:
        face.use_smooth = True
    return obj


def _scene(compare=False):
    import bpy
    from mathutils import Vector

    if not bpy.app.background:
        raise RuntimeError("Run this study in Blender background mode with factory startup")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    import blender_nedo
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        blender_nedo.register()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = END + 1
    scene.render.fps = FPS
    scene.use_gravity = False
    scene.world = bpy.data.worlds.new("Slate")
    if scene.world.node_tree is None:
        scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.016, 0.027, 0.052, 1.0)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1440 if compare else 720
    scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    camera = bpy.data.cameras.new("Upper arm 45 degrees")
    camera.type = "ORTHO"
    camera.ortho_scale = 0.32 if compare else 0.20
    scene.camera = bpy.data.objects.new("Camera", camera)
    scene.collection.objects.link(scene.camera)
    scene.camera.location = (0.6, -0.6, 0.0)
    scene.camera.rotation_euler = (-scene.camera.location).to_track_quat("-Z", "Y").to_euler()
    # Parallel lights preserve identical shading across the two panels.
    for name, loc, power, color in (
        ("Key", (-0.1, -0.6, 0.45), 4.2, (1.0, 0.91, 0.82)),
        ("Fill", (0.5, 0.2, 0.12), 1.9, (0.76, 0.88, 1.0)),
        ("Rim", (-0.5, 0.3, 0.3), 5.0, (0.94, 0.96, 1.0)),
    ):
        lamp = bpy.data.lights.new(name, "SUN")
        lamp.energy, lamp.color, lamp.angle = power, color, 0.32
        lamp_obj = bpy.data.objects.new(name, lamp)
        scene.collection.objects.link(lamp_obj)
        lamp_obj.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    for area in bpy.context.screen.areas if bpy.context.screen else []:
        if area.type == "VIEW_3D":
            area.spaces.active.region_3d.view_perspective = "CAMERA"
            area.spaces.active.shading.color_type = "MATERIAL"
            area.spaces.active.overlay.show_overlays = False
    return scene


def _setup(scene, case):
    """Build an unanimated fixture. The only actuation is the cloth rest metric."""
    settings = scene.nedo_settings
    settings.cloth_items.clear()
    settings.soft_items.clear()
    settings.frame_start, settings.frame_end = 1, END + 1
    settings.body_contact_radius = settings.cloth_contact_radius = CONTACT
    settings.pre_roll_seconds = 0
    settings.fixed_baseline = True
    settings.substeps = 8
    settings.global_soft_damping = 8.0
    settings.global_friction = 0.45
    arm, cage, supports = arm_geometry()
    body = _mesh("Upper arm", arm, (0.56, 0.505, 0.44))
    settings.body_object = body
    settings.proxy_collider = _mesh("Supports", arm if case == "rigid" else supports)

    if case != "rigid":
        cage_obj = _mesh("Biceps cage", cage)
        pin = cage_obj.vertex_groups.new(name="Ends")
        pin.add([i for i, p in enumerate(cage[0]) if abs(p[2]) > 0.089], 1, "REPLACE")
        skin = body.vertex_groups.new(name="Biceps")
        skin.add([i for i, p in enumerate(arm[0]) if abs(p[2]) < 0.081], 1, "REPLACE")
        soft = settings.soft_items.add()
        soft.target_body_obj, soft.cage_obj = body, cage_obj
        soft.target_vgroup, soft.pin_vgroup = skin.name, pin.name
        soft.young_modulus_kpa = 2.5

    for k, (name, color, opens) in enumerate((
        ("Vermilion", (0.64, 0.021, 0.013), RED),
        ("Cobalt", (0.012, 0.11, 0.62), BLUE),
    )):
        obj = _mesh(name, band(k), color)
        # Darker woven selvage provides a high-contrast contour on the two free edges.
        trim = obj.data.materials[0].copy()
        trim.diffuse_color = (*(channel * 0.50 for channel in color), 1)
        trim.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = trim.diffuse_color
        obj.data.materials.append(trim)
        for face in obj.data.polygons:
            face.material_index = int(face.index % (ROWS - 1) in (0, ROWS - 2))
        u = obj.vertex_groups.new(name="Circumference")
        for i in range(SEGMENTS + 1):
            u.add(list(range(i * ROWS, (i + 1) * ROWS)), i / SEGMENTS, "REPLACE")
        a = obj.vertex_groups.new(name="Seam A")
        b = obj.vertex_groups.new(name="Seam B")
        a.add(list(range(ROWS)), 1, "REPLACE")
        b.add(list(range(SEGMENTS * ROWS, (SEGMENTS + 1) * ROWS)), 1, "REPLACE")
        cloth = settings.cloth_items.add()
        cloth.obj = obj
        cloth.preset = "SILK"
        cloth.stretch_scale = 25
        cloth.shrink_group = u.name
        cloth.shrink_ratio = FACTOR
        cloth.shrink_start_frame = 1
        cloth.shrink_end_frame = HOLD + 1
        cloth.seam_group_a, cloth.seam_group_b = a.name, b.name
        cloth.seam_open_frame = -1 if case == "held" else opens + 1
    scene.frame_set(1)
    return settings


def build(root):
    import bpy
    from blender_nedo.exporter import export_job_bundle, run_preflight_checks

    root.mkdir(exist_ok=False, parents=True)
    # Stage outside the watched inbox. Never expose the exporter's ready flag
    # until the study-specific gravity, baseline and job ID have been written.
    with tempfile.TemporaryDirectory(dir=root, prefix=".prepare-") as scratch:
        staged = Path(scratch)
        for case in CASES:
            scene = _scene()
            settings = _setup(scene, case)
            ok, errors, _ = run_preflight_checks(bpy.context, settings)
            if not ok:
                raise ValueError(f"Preflight failed for {case}: {errors}")
            _, bundle = export_job_bundle(bpy.context, settings, staged)
            verify_manifest(bundle)
            cfg, arrays = load_job_npz(bundle / "job.npz")
            cfg["job_id"] = case
            cfg["solver"].update(gravity=0.0, fixed_baseline=True, measure_cloth_gap=True)
            target = staged / "jobs" / case
            save_job_npz(target / "job.npz", arrays, cfg)
            write_manifest(target, ["job.npz"], case)
            (target / "ready.flag").write_text(case + "\n", encoding="utf-8")
            bpy.ops.wm.save_as_mainfile(filepath=str(root / f"{case}.blend"))
        verify_inputs(staged / "jobs")
        (staged / "jobs").rename(root / "inbox")
    return {"cases": list(CASES), "frames": END + 1, "root": str(root)}


def _manifest(folder, case, files):
    manifest = verify_manifest(folder)
    if manifest["job_id"] != case or not files <= {e["name"] for e in manifest["files"]}:
        raise ValueError(f"Wrong case or incomplete manifest in {folder}")


def verify_inputs(inbox):
    jobs = {}
    for case in CASES:
        folder = inbox / case
        _manifest(folder, case, {"job.npz"})
        cfg, data = load_job_npz(folder / "job.npz")
        jobs[case] = cfg, data
        solver = cfg["solver"]
        if (cfg["job_id"] != case or cfg["fps"] != FPS or cfg["frame_start"] != 1
                or cfg["num_frames"] != END + 1 or len(cfg["cloths"]) != 2
                or len(cfg["softs"]) != int(case != "rigid")
                or "soft_external_accel" in data or solver["gravity"] != 0
                or not solver["fixed_baseline"] or not solver["measure_cloth_gap"]):
            raise ValueError(f"Invalid study parameters in {case}")
        for key, array in data.items():
            if key.endswith("_frames") and not np.all(array == array[0]):
                raise ValueError(f"Unexpected kinematic drive in {case}/{key}")
        for k, c in enumerate(cfg["cloths"]):
            expected = None if case == "held" else (RED, BLUE)[k]
            if (not np.isclose(c["shrink_ratio"], FACTOR) or c["shrink_start_frame"] != 0
                    or c["shrink_end_frame"] != HOLD or c.get("seam_open_frame", -1) != expected
                    or sorted(c["seam_pairs"]) != [[i, SEGMENTS * ROWS + i] for i in range(ROWS)]
                    or data[f"cloth_{k}_pin_mask"].any()
                    or not np.allclose(data[f"cloth_{k}_u"], np.repeat(np.linspace(0, 1, SEGMENTS + 1), ROWS))):
                raise ValueError(f"Incorrect driver or seam for band {k} in {case}")

    reference, coupled = jobs["coupled"]
    for case in ("rigid", "held"):
        cfg, data = jobs[case]
        if cfg["solver"] != reference["solver"]:
            raise ValueError("Inconsistent solver settings")
        for first, other in zip(reference["cloths"], cfg["cloths"]):
            if {**first, "seam_open_frame": None} != {**other, "seam_open_frame": None}:
                raise ValueError("Inconsistent cloth settings")
        for key in coupled:
            if (case == "held" or key.startswith("cloth_")) and not np.array_equal(coupled[key], data[key]):
                raise ValueError(f"Inconsistent {key} in {case}")
    if not np.array_equal(jobs["rigid"][1]["body_frames"], coupled["soft_0_target_frames"]):
        raise ValueError("Initial upper-arm surfaces differ")
    if jobs["held"][0]["softs"] != reference["softs"]:
        raise ValueError("Hold control uses different tissue properties")
    return jobs


def _load_result(folder, case, cfg, *, experimental_cpu=False):
    required = {"cloth_0.pc2", "cloth_1.pc2", "metrics.json", "run_identity.json"}
    if case != "rigid":
        required.add("soft_0_body.pc2")
    _manifest(folder, case, required)
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    mode = "cpu_nedo_experimental" if experimental_cpu else "gpu_nedo"
    if (not (folder / "done.flag").is_file() or metrics["job_id"] != case
            or metrics["mode"] != mode or metrics.get("has_soft_external_accel")
            or metrics["num_frames"] != END + 1 or metrics["fps"] != FPS):
        raise ValueError(f"Study requires a complete, real NeDO solve for {case}")
    identity = json.loads((folder / "run_identity.json").read_text(encoding="utf-8"))
    if identity["input_sha256"] != sha256_file(folder.parent.parent / "inbox" / case / "job.npz"):
        raise ValueError(f"Stale output for {case}")
    if any(item["duplicate_verts_welded"] for item in metrics["cloth_sanitizer"]):
        raise ValueError(f"Seam vertices were merged in {case}")
    gap = metrics.get("min_intercloth_gap_bound_m", metrics["min_intercloth_y_gap_m"])
    proof_path = folder.parent.parent / "clearance" / f"{case}.json"
    if experimental_cpu and "min_intercloth_gap_bound_m" not in metrics and proof_path.is_file():
        proof = json.loads(proof_path.read_text(encoding="utf-8"))
        # Optional independent substep replay of an earlier CPU run. Bind the
        # proof to both output streams and their exact input, mesh and driver.
        intervals = proof.get("intervals", [])
        substeps = cfg["solver"]["substeps"]
        if (proof.get("case") != case or proof.get("all_frames_matched") is not True
                or proof.get("samples") != END * substeps
                or proof.get("method") != "triangle_aabb_velocity_envelope_and_exact_replay"
                or len(intervals) != END
                or any(row.get("frame") != frame or len(row.get("bounds_m", [])) != substeps
                       for frame, row in enumerate(intervals, 2))
                or any(not identity.get(k) or proof.get(k) != identity[k]
                       for k in ("input_sha256", "mesh_sha256", "driver_sha256",
                                 "implementation_sha256", "weights_sha256"))
                or any(proof["pc2_sha256"].get(n) != sha256_file(folder / n)
                       for n in ("cloth_0.pc2", "cloth_1.pc2"))):
            raise ValueError(f"Unmatched separation replay in {case}")
        bounds = [x for row in intervals for x in row["bounds_m"]]
        if not all(math.isfinite(x) for x in bounds) or min(bounds) != proof["min_gap_bound_m"]:
            raise ValueError(f"Inconsistent substep bounds in {case}")
        gap = min(bounds)
    if (metrics["intercloth_gap_samples"] != END * cfg["solver"]["substeps"]
            or gap is None or not math.isfinite(gap) or gap <= 2 * CONTACT):
        raise ValueError(f"Cannot exclude direct band contact at substeps in {case}")
    result = []
    for name, count in (("cloth_0.pc2", (SEGMENTS + 1) * ROWS),
                        ("cloth_1.pc2", (SEGMENTS + 1) * ROWS),
                        ("soft_0_body.pc2", len(arm_geometry()[0][0]))):
        if name not in required:
            continue
        header, points = read_pc2(folder / name)
        if (header["start_frame"] != 0 or header["sample_rate"] != 1
                or points.shape != (END + 1, count, 3)):
            raise ValueError(f"Unexpected cache dimensions or timing for {case}/{name}")
        result.append(points)
    return result, {**identity, "gap_bound_m": gap}


def _width_mm(points):
    return 1000 * np.ptp(points @ CAMERA_RIGHT, axis=1)


def _band_gap_mm(red, blue):
    """Return the minimum guaranteed separation of the recorded surfaces."""
    idx = np.array(band(0)[1])
    # A box around each quad encloses both possible Blender triangulations.
    low = math.inf
    for a, b in zip(red, blue):
        axial = max(a[:,2].min() - b[:,2].max(), b[:,2].min() - a[:,2].max())
        if axial > 2 * CONTACT:
            low = min(low, axial)
            continue
        fa, fb = a[idx], b[idx]
        sep = np.maximum(fa.min(1)[:,None] - fb.max(1), fb.min(1) - fa.max(1)[:,None])
        low = min(low, np.linalg.norm(np.maximum(sep, 0), axis=2).min())
    return float(low) * 1000


def measure(results):
    """Screen-space width is invariant to whole-band translation and vertex order."""
    stats = {}
    for case in CASES:
        red, blue = results[case][:2]
        gap = _band_gap_mm(red, blue)
        if gap <= 2000 * CONTACT:
            raise ValueError(f"Cannot exclude direct band contact at sampled frames in {case}")
        for band_index, (points, event) in enumerate(((red, RED), (blue, BLUE))):
            ends = np.linalg.norm(points[:, :ROWS] - points[:, -ROWS:], axis=2).mean(axis=1)
            closed_until = END + 1 if case == "held" else event
            if ends[:closed_until].max() > 2 * CONTACT:
                raise ValueError(f"Band {band_index} failed to stay closed in {case}")
            if case != "held" and ends[event:].max() <= 2 * CONTACT:
                raise ValueError(f"Band {band_index} failed to open in {case}")
        stats[case] = {"min_recorded_gap_bound_mm": gap}

    # The two zones bracket the initially unconstrained middle strip.
    # Sample the same material vertices over time, even after axial sliding.
    rest = np.asarray(arm_geometry()[0][0])
    tissue = results["coupled"][2]
    hold = slice(HOLD, RED)
    zones = {}
    for name, z in (("red", SPACING / 2), ("middle", 0.0), ("blue", -SPACING / 2)):
        ids = np.abs(rest[:, 2] - z) < 0.006
        widths = _width_mm(tissue[:, ids])
        zones[name] = float(widths[0] - widths[hold].mean())
    stats["arm_width_loss_mm"] = zones
    stats["remaining_displacement_mm"] = float(
        1000 * np.linalg.norm(tissue[-1] - tissue[0], axis=1).max()
    )

    soft_width = _width_mm(results["coupled"][1])
    held_width = _width_mm(results["held"][1])
    difference = soft_width - held_width
    response = difference[RED:BLUE] - difference[hold].mean()
    noise = max(np.ptp(soft_width[hold]), np.ptp(held_width[hold]), np.ptp(difference[hold]))
    peak = int(np.argmax(np.abs(response)))
    # Require a difference larger than hold noise and a pixel in the reference render.
    threshold = max(float(noise), 320 / 1440)
    stats.update(
        hold_fluctuation_mm=float(noise),
        peak_width_delta_mm=float(response[peak]),
        peak_blender_frame=RED + peak + 1,
        threshold_mm=threshold,
        passed=bool(abs(response[peak]) > threshold and min(zones["red"], zones["blue"]) > 0),
    )
    return stats


def check(root, *, experimental_cpu=False):
    jobs = verify_inputs(root / "inbox")
    results, identity = {}, {}
    for case in CASES:
        results[case], identity[case] = _load_result(
            root / "outbox" / case, case, jobs[case][0], experimental_cpu=experimental_cpu)
    for key in ("weights_sha256", "implementation_sha256"):
        if not identity["coupled"][key] or len({v[key] for v in identity.values()}) != 1:
            raise ValueError(f"Unmatched solver runs ({key})")
    if identity["coupled"]["mesh_sha256"] != identity["held"]["mesh_sha256"]:
        raise ValueError("Coupled and closed-control tetrahedral baselines differ")
    return {"mode": "cpu_nedo_experimental" if experimental_cpu else "gpu_nedo",
            "substep_gap_bound_mm": {k: 1000 * v["gap_bound_m"] for k, v in identity.items()},
            **measure(results)}


def compare(root):
    """Play two independent solves side by side using native cache modifiers."""
    import bpy
    from blender_nedo.importer import import_job_result

    path = root / "comparison.blend"
    if path.exists():
        raise FileExistsError(path)
    scene = _scene(compare=True)
    for case, shift in (("rigid", -0.08), ("coupled", 0.08)):
        settings = _setup(scene, case)
        settings.cache_dir = str(root / "playback")
        attached = import_job_result(bpy.context, settings, root / "outbox" / case)
        if len(attached) != 2 + len(settings.soft_items):
            raise RuntimeError(f"Incomplete PC2 import for {case}")
        for obj in [settings.body_object, *(c.obj for c in settings.cloth_items)]:
            obj.location = CAMERA_RIGHT * shift
            obj.name = f"{case} / {obj.name}"
    # Make this a playback-only scene so re-export cannot mix the two cases.
    scene.nedo_settings.cloth_items.clear()
    scene.nedo_settings.soft_items.clear()
    scene.nedo_settings.body_object = None
    scene.nedo_settings.proxy_collider = None
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    return str(path)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "solve", "check", "compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--experimental-cpu", action="store_true",
                        help="Use only genuine CPU reference runs in this study")
    parser.add_argument("--checkout", type=Path, help="Trusted upstream NeDO source for the CPU experiment")
    args = parser.parse_args(argv)
    if args.experimental_cpu and args.action == "solve" and not args.checkout:
        parser.error("The experimental CPU solve requires --checkout")
    root = args.directory.resolve()
    if args.action == "build":
        print(json.dumps(build(root)))
        return
    if args.action == "solve":
        if not args.weights or not args.weights.is_file():
            parser.error("solve requires --weights pointing to a local NeDO checkpoint")
        from nedo_hybrid.runner import run_job_dir
        verify_inputs(root / "inbox")
        for case in CASES:
            out = root / "outbox" / case
            if (out / "done.flag").exists():
                continue
            res = run_job_dir(root / "inbox" / case, out, weights_path=args.weights,
                              checkpoint_dir=root / "checkpoints",
                              experimental_cpu_checkout=args.checkout if args.experimental_cpu else None)
            if res["state"] != "done":
                raise RuntimeError(f"{case} solve stopped: {res['state']}")
    stats = check(root, experimental_cpu=args.experimental_cpu)
    print(json.dumps(stats, indent=2))
    if not stats["passed"]:
        raise RuntimeError("Verify compression in both bands and a visible response above the hold fluctuation")
    if args.action == "compare":
        print(compare(root))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])

