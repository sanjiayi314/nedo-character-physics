# SPDX-License-Identifier: Apache-2.0
"""blender -b --factory-startup --python-exit-code 1 -P tests/test_blender_cloth_controls.py"""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

try:
    import bpy
except ImportError:
    import pytest
    pytest.importorskip("bpy")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import blender_nedo
from blender_nedo.exporter import export_job_bundle
from nedo_hybrid.manifest import load_job_npz, verify_manifest


def main():
    blender_nedo.register()
    try:
        scene = bpy.context.scene
        settings = scene.nedo_settings
        settings.proxy_collider = scene.objects["Cube"]
        settings.frame_start, settings.frame_end = 10, 16
        settings.ground_enabled, settings.ground_z, settings.ground_friction = True, .2, .3
        settings.stitch_stiffness = 1234.
        mesh = bpy.data.meshes.new("Split ring")
        theta = np.linspace(0., 2.*np.pi - .002, 9)
        mesh.from_pydata([(2. + .1*np.cos(t), .1*np.sin(t), z) for t in theta for z in (.5,.52)], [],
                         [(i,i+2,i+3,i+1) for i in range(0,16,2)])
        mesh.update()
        obj = bpy.data.objects.new("Ring", mesh)
        scene.collection.objects.link(obj)
        vg = obj.vertex_groups.new(name="U")
        for col in range(9):
            vg.add([2*col,2*col+1], col/8., "REPLACE")
        obj.vertex_groups.new(name="A").add([0,1], 1., "REPLACE")
        obj.vertex_groups.new(name="B").add([16,17], 1., "REPLACE")
        item = settings.cloth_items.add()
        item.obj, item.shrink_ratio, item.shrink_group = obj, .8, "U"
        item.shrink_start_frame, item.shrink_end_frame = 8, 12
        item.seam_group_a, item.seam_group_b, item.seam_open_frame = "A", "B", 15
        scene.frame_set(3)
        with TemporaryDirectory() as folder:
            job_id, path = export_job_bundle(bpy.context, settings, folder)
            assert verify_manifest(path)["job_id"] == job_id and (path / "ready.flag").exists()
            config, arrays = load_job_npz(path / "job.npz")
            cloth, solver = config["cloths"][0], config["solver"]
            assert cloth["shrink_start_frame"] == -2 and cloth["shrink_end_frame"] == 2
            assert cloth["seam_pairs"] == [[0,16],[1,17]] and cloth["seam_open_frame"] == 5
            assert solver["ground_enabled"] and solver["stitch_stiffness"] == 1234.
            np.testing.assert_allclose([solver["ground_z"], solver["ground_friction"]], [.2, .3])
            np.testing.assert_allclose(arrays["cloth_0_u"], np.repeat(np.linspace(0.,1.,9),2))
            np.testing.assert_allclose(arrays["cloth_0_rest"][:,1], np.tile([.5,.52],9))
            assert scene.frame_current == 3
            item.seam_group_b = "A"
            try:
                export_job_bundle(bpy.context, settings, folder)
            except ValueError as exc:
                assert "disjoint" in str(exc)
            else:
                raise AssertionError("Overlapping seam groups accepted")
            assert len(list(Path(folder).rglob("ready.flag"))) == 1
            assert scene.frame_current == 3
        print("Cloth controls Blender export passed")
    finally:
        blender_nedo.unregister()


if __name__ == "__main__":
    main()
