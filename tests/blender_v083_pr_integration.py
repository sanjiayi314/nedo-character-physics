"""Run inside factory-start Blender, entirely on synthetic in-memory meshes."""
import json
import sys
from contextlib import ExitStack, contextmanager
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import blender_nedo
from blender_nedo import api, gpudock_client, operators, soft_cage_builder


@contextmanager
def local_release_bridge(response=None):
    """Intercept service entry and independently forbid network/process escape."""
    release = Mock(return_value=response)
    with ExitStack() as stack:
        stack.enter_context(patch.object(gpudock_client, "release_gpudock_runtimes", release))
        stack.enter_context(patch.object(operators, "release_gpudock_runtimes", release, create=True))
        stack.enter_context(patch("subprocess.Popen", side_effect=AssertionError("unexpected child process")))
        stack.enter_context(patch("socket.socket.connect", side_effect=AssertionError("unexpected network")))
        yield release


class NativeIntegration(unittest.TestCase):
    def setUp(self):
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=.18)
        self.body = bpy.context.object
        self.body.name = "Body_Qa"
        self.s = bpy.context.scene.nedo_settings
        self.s.body_object = self.body
        self.s.skin_conform_items.clear()
        self.s.rigid_accessory_items.clear()
        self.s.cloth_items.clear()

    @staticmethod
    def cube(name, x, role=None):
        bpy.ops.mesh.primitive_cube_add(size=.008, location=(x, 0, 0))
        ob = bpy.context.object
        ob.name = name
        if role:
            ob["nedo_garment_role"] = role
        return ob

    def test_pr18_custom_painted_selection_and_express_rejection(self):
        self.s.auto_cage_region = "CUSTOM"
        self.s.auto_cage_vgroup_l = "PaintedLeft"
        self.s.auto_cage_vgroup_r = ""
        slot = self.s.cloth_items.add()
        slot.obj = self.cube("Jacket", .3)
        with self.assertRaisesRegex(RuntimeError, "PaintedLeft"):
            bpy.ops.nedo.express_prepare()
        self.assertEqual(self.s.auto_cage_region, "CUSTOM")
        self.assertIsNone(self.s.proxy_collider)
        group = self.body.vertex_groups.new(name="PaintedLeft")
        chosen = [v.index for v in self.body.data.vertices if v.co.x > .08]
        group.add(chosen, 1.0, "REPLACE")
        specs = soft_cage_builder.detect_anatomical_vgroups(
            self.body, self.s.auto_cage_region, custom_vg_l=self.s.auto_cage_vgroup_l)
        self.assertEqual([s.source_vgroups for s in specs], [["PaintedLeft"]])
        self.assertEqual(set(specs[0].seed_weights.nonzero()[0]), set(chosen))

    def test_pr22_26_detect_and_stage_without_binding(self):
        self.cube("QA_Chiffon", .3, "SKIN_CONFORM")
        self.cube("Gold_Ring", .35, "RIGID_ACCESSORY")
        self.cube("Sword_Ring", .4)
        self.cube("Hair_QA", .45)
        report = api.inspect_scene(context=bpy.context)
        def names(key):
            return {r["name"] for r in report[key]}
        self.assertIn("QA_Chiffon", names("skin_conform_candidates"))
        self.assertIn("Gold_Ring", names("rigid_accessory_candidates"))
        self.assertNotIn("Sword_Ring", names("rigid_accessory_candidates"))
        self.assertNotIn("Hair_QA", names("skin_conform_candidates"))
        for _ in range(2):
            self.s.last_report_json = json.dumps(report)
            self.assertEqual(bpy.ops.nedo.prefill_detected_followers(), {"FINISHED"})
        self.assertEqual([s.obj.name for s in self.s.skin_conform_items], ["QA_Chiffon"])
        self.assertEqual([s.obj.name for s in self.s.rigid_accessory_items], ["Gold_Ring"])
        self.assertFalse(self.s.cloth_items)
        for name in ("QA_Chiffon", "Gold_Ring"):
            self.assertFalse(bpy.data.objects[name].modifiers)
        self.s.is_running = True
        try:
            self.assertFalse(bpy.ops.nedo.prefill_detected_followers.poll())
            self.assertFalse(bpy.ops.nedo.skin_conform_remove.poll())
            self.assertFalse(bpy.ops.nedo.rigid_accessory_add.poll())
        finally:
            self.s.is_running = False

    def test_pr25_local_release_and_clear(self):
        s = self.s
        s.reuse_remote_runtime = "fixture-runtime"
        with local_release_bridge({"ok": False, "error": "offline failure"}) as release:
            with self.assertRaisesRegex(RuntimeError, "offline failure"):
                bpy.ops.nedo.release_gpudock()
            release.assert_called_once()
        self.assertEqual(s.reuse_remote_runtime, "fixture-runtime")
        with local_release_bridge({"ok": True, "message": "fixture release"}) as release:
            self.assertEqual(bpy.ops.nedo.release_gpudock(), {"FINISHED"})
            release.assert_called_once()
        self.assertEqual(s.reuse_remote_runtime, "")
        s.reuse_remote_runtime = "fixture-again"
        with local_release_bridge() as release:
            self.assertEqual(bpy.ops.nedo.clear_reuse_runtime(), {"FINISHED"})
            release.assert_not_called()
        self.assertEqual(s.reuse_remote_runtime, "")


if __name__ == "__main__":
    assert bpy.app.version[:2] == (5, 4), bpy.app.version
    blender_nedo.register()
    try:
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(NativeIntegration))
        if not result.wasSuccessful():
            raise RuntimeError("v0.8.3 native PR integration failed")
        print(f"V083_BLENDER_PASS {result.testsRun}/{result.testsRun}")
    finally:
        blender_nedo.unregister()
