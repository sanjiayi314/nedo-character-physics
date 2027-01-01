"""Use synthetic solver samples to verify both real interchange formats on Blender."""
import struct
import sys
from pathlib import Path
import numpy as np
import bpy

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from blender_nedo import bake_exporter as bake, importer, register
register()
work = Path(sys.argv[sys.argv.index("--")+1]).resolve()
work.relative_to(root)  # this test never writes to user scenes or outside the checkout
work.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
obj = bpy.data.objects["Cube"]
settings = scene.nedo_settings
settings.body_object = obj
settings.frame_start, settings.frame_end = 1, 50  # stale settings must NOT change playback
k, s, e = 4, 10, 12
orig = np.array([v.co[:] for v in obj.data.vertices], dtype="<f4")
xs = np.array([orig+[.125*i,0,0] for i in range(e-s+1+k)], dtype="<f4")
raw = work/"full_solver.pc2"
raw.write_bytes(struct.pack("<12siiffi", b"POINTCACHE2\0", 1,len(orig),0.,1.,len(xs))+xs.tobytes())
def centroid(o):
    dg = bpy.context.evaluated_depsgraph_get()
    oo = o.evaluated_get(dg)
    return np.mean([tuple(oo.matrix_world @ v.co) for v in oo.data.vertices], axis=0)


for label, locked in (("unlocked", False), ("locked_amd", True)):
    case_work = work / label
    case_work.mkdir(parents=True, exist_ok=True)
    settings.frame_start, settings.frame_end = 1, 50  # stale settings must NOT change playback
    cropped = importer._prepare_playback(
        {"cloth_0.pc2": raw},
        {"cloth_0.pc2": importer.read_pc2_header(raw)},
        case_work,
        (k, s, e),
        locked=locked,
    )["cloth_0.pc2"]
    if locked:
        assert cropped.parent.name == "preroll_playback", cropped.parent.name
    else:
        assert cropped.parent.name.startswith("preroll_playback_"), cropped.parent.name
    importer.attach_pc2_mesh_cache(bpy.context, obj, cropped, frame_start=s)

    for fmt, ext in (("ALEMBIC", ".abc"), ("USD", ".usdc")):
        out = case_work / ("bake" + ext)
        receipt = bake.export_baked_cache(bpy.context, settings, out, export_format=fmt)
        assert receipt["frame_range"] == [s, e], (label, fmt, receipt["frame_range"])
        for bad_kwargs in ({"frame_start": s - 1}, {"frame_end": e + 1}):
            try:
                bake.export_baked_cache(
                    bpy.context, settings, case_work / ("bad" + ext), export_format=fmt, **bad_kwargs
                )
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for {label} {fmt} {bad_kwargs}")
        old = {o.as_pointer() for o in scene.objects}
        scene.frame_start, scene.frame_end = 1, 50
        if fmt == "ALEMBIC":
            bpy.ops.wm.alembic_import(filepath=str(out), as_background_job=False, set_frame_range=True)
        else:
            bpy.ops.wm.usd_import(filepath=str(out), set_frame_range=True)
        assert (scene.frame_start, scene.frame_end) == (s, e), (label, fmt, scene.frame_start, scene.frame_end)
        imported = [o for o in scene.objects if o.type == "MESH" and o.as_pointer() not in old]
        assert len(imported) == 1, [o.name for o in imported]
        errors = []
        for f in range(s, e + 1):
            scene.frame_set(f)
            bpy.context.view_layer.update()
            errors.append(float(np.max(np.abs(centroid(imported[0]) - xs[k + f - s].mean(axis=0)))))
        assert max(errors) < 2e-6, (label, fmt, errors)
        bpy.data.objects.remove(imported[0], do_unlink=True)
        print(
            "PREROLL_INTERCHANGE",
            label,
            fmt,
            "timeline",
            (s, e),
            "max centroid error m",
            max(errors),
            "bytes",
            out.stat().st_size,
        )
