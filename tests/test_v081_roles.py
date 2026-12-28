"""Run outside Blender: python -B tests/test_v081_roles.py."""
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "v081_garment_roles", Path(__file__).resolve().parents[1] / "blender_nedo" / "garment_roles.py",
)
roles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(roles)


def obj(name, weights=(), n=100):
    vertices = [NS(groups=[]) for _ in range(n)]
    for v, weight in zip(vertices, weights):
        v.groups = [NS(group=1, weight=weight), NS(group=2, weight=1.)]
    groups = {"Pin": NS(index=1)} if len(weights) else {}
    return NS(name=name, vertex_groups=groups, data=NS(vertices=vertices))


def classify(o, height=.515, boundary=0, **kw):
    return roles.classify_blender_garment(o, height_m=height, boundary_edges=boundary, **kw)


def solid(rx, ry, length, world_scale=1., sides=16, bend=0.):
    """Triangulated capped, optionally curved, elliptical tube along local Z."""
    verts, tris, stations = [], [], 12
    for z in range(stations):
        p = z / (stations-1)
        for i in range(sides):
            a = i * 2 * math.pi / sides
            verts.append(NS(co=(rx*math.cos(a) + bend*math.sin(math.pi*p),
                                ry*math.sin(a), length*p)))
    for z in range(stations-1):
        for i in range(sides):
            lo = z*sides+i
            nx = z*sides + (i+1) % sides
            tris.extend(((lo, nx, nx+sides), (lo, nx+sides, lo+sides)))
    for i in range(1, sides-1):
        off = (stations-1)*sides
        tris.extend(((0,i+1,i), (off,off+i,off+i+1)))
    mesh = NS(vertices=verts, loop_triangles=[NS(vertices=t) for t in tris],
              calc_loop_triangles=lambda: None)
    w = np.diag([world_scale, world_scale, world_scale, 1.])
    # Rotate the long axis away from the global vertical and translate far from origin.
    w[[0,2]] = w[[2,0]]
    w[:3,3] = (42.,-37.,22.)
    return NS(data=mesh, matrix_world=w)


class GarmentRolesTest(unittest.TestCase):
    def test_single_closed_clothing_never_rejected_for_topology_or_height(self):
        for name in ("Bandeau", "TubeTop", "SeamlessBodysuit", "Dress", "丝绸肚兜",
                     "LaceDress.001", "蕾丝连衣裙", "SilkPanel", "Mesh_001", "Spinning_Dress"):
            with self.subTest(name=name):
                r = classify(obj(name), height=.002, near_main_names=("irrelevant",),
                             tube_verified=True, no_drape_verified=True)
                self.assertEqual(r["garment_role"], roles.SIM_CLOTH)
        self.assertIsNone(roles.garment_name_head("spinning_v2"))

    def test_twelve_part_names_and_boundary(self):
        rows = [classify(obj("Qipao_Front_Bodice_And_Apron", [.9]*53, 10043),
                         boundary=478, candidate_count=12)]
        for name in ("Qipao_Mandarin_Collar","Qipao_Thigh_Cuff_L","Qipao_Thigh_Cuff_R",
                     "Qipao_Gold_Aglets","Qipao_Back_Eyelets","Qipao_Frog_Buttons"):
            rows.append(classify(obj(name), height=.022, candidate_count=12))
        for name in ("Qipao_Back_Bow","Qipao_Back_Cords","Qipao_Keyhole_Gold_Piping",
                     "Qipao_Collar_Gold_Piping","Qipao_Perimeter_Gold_Piping"):
            rows.append(classify(obj(name), height=.097, candidate_count=12))
        parts = roles.partition_garments(rows)
        self.assertEqual(len(parts["classified_garments"]),12)
        self.assertEqual(parts["sim_names"],["Qipao_Front_Bodice_And_Apron"])
        self.assertEqual(len(parts["follower_candidates"]),5)
        self.assertEqual(sum(r["garment_role"] == roles.RIGID_ACCESSORY for r in rows),6)
        self.assertEqual(rows[0]["diagnostics"]["effective_pinned"],53)
        self.assertEqual(rows[0]["diagnostics"]["pin_fraction"],53/10043)
        self.assertEqual(roles.garment_name_head("旗袍立领上滚边_L.001"),"trim")
        self.assertEqual(roles.garment_name_head("QipaoLoopEyelets"),"rigid")

    def test_pin_predicate_same_as_exporter(self):
        for n, expected in ((94, roles.RIGID_ACCESSORY), (95, roles.FIXED_KINEMATIC),
                            (100, roles.FIXED_KINEMATIC)):
            r = classify(obj("Qipao_Mandarin_Collar", [.00001]*n + [0.]*(100-n)), height=.022)
            self.assertEqual(r["garment_role"],expected)
        self.assertEqual(classify(obj("Bodice", [0.]*100))["garment_role"],roles.SIM_CLOTH)
        self.assertEqual(classify(obj("Bodice", [1.]*100),pin_vgroup="NotPin")["garment_role"],
                         roles.SIM_CLOTH)

    def test_dirty_and_unknown_stay_distinct(self):
        good = classify(obj("Qipao_Bodice"), self_intersections=3)
        followers = [classify(obj(n), self_intersections=1, near_main_names=("Qipao_Bodice",))
                     for n in ("Gold_Piping","Back_Cords")]
        clean = classify(obj("Qipao_Bow"), self_intersections=0)
        unknown = classify(obj("Qipao_Ribbon"))
        fixed = classify(obj("Qipao_Buttons", [1.]*100), self_intersections=1)
        report = roles.partition_garments([good, *followers, clean, unknown, fixed])
        self.assertEqual(report["sim_names"],["Qipao_Bodice"])
        self.assertEqual(report["follower_candidates"],[clean, unknown])
        self.assertEqual(report["follow_review_candidates"],followers)
        self.assertTrue(all(f["nominal_role"] == roles.FOLLOWER_TRIM for f in followers))
        self.assertTrue(all(f["garment_role"] == roles.EXCLUDED_DIRTY for f in followers))
        self.assertIn("rest_self_intersection",good["role_reasons"])
        self.assertEqual(fixed["garment_role"],roles.FIXED_KINEMATIC)
        self.assertIsNone(unknown["diagnostics"]["self_intersections"])
        json.dumps(report, allow_nan=False)

    def test_admission_context_and_ambiguous_target(self):
        for name in ("Character_Hair","My_Laptop_Prop","Hero_Body","Mesh_001","Tears"):
            self.assertIsNone(classify(obj(name),legacy_candidate=False))
        self.assertEqual(classify(obj("KeyholePiping"),legacy_candidate=False)["garment_role"],
                         roles.FOLLOWER_TRIM)
        extra = dict(candidate_count=3, near_main_names=("A","B"),tube_verified=True)
        tube = classify(obj("Mesh016"),legacy_candidate=False,**extra)
        self.assertEqual(tube["garment_role"],roles.FOLLOWER_TRIM)
        self.assertIsNone(tube["suggested_target"])
        self.assertIsNone(classify(obj("Mesh016"),legacy_candidate=False,boundary=12,**extra))
        self.assertEqual(classify(obj("Dress"),**extra)["garment_role"],roles.SIM_CLOTH)
        self.assertEqual(classify(obj("Mesh005"),height=.03,candidate_count=2,
                                  near_main_names=("Dress",),no_drape_verified=True)["garment_role"],
                         roles.RIGID_ACCESSORY)

    def test_cross_sections_not_just_a_thin_bounding_box(self):
        for bend in (0., .009):
            self.assertEqual(roles.garment_shape_evidence(solid(.002,.002,.12,bend=bend)),(True,False))
        self.assertEqual(roles.garment_shape_evidence(solid(2.,2.,120.,world_scale=.5),
                                                       unit_scale_m=.002),(True,False))
        self.assertFalse(roles.garment_shape_evidence(solid(.009,.0003,.12))[0])  # closed silk
        self.assertFalse(roles.garment_shape_evidence(solid(.10,.10,.52))[0])    # closed dress
        self.assertEqual(roles.garment_shape_evidence(solid(.004,.005,.009)),(False,True))

    def test_authored_secondary_role_helper_and_invalid_role_review(self):
        for role in (roles.SKIN_CONFORM, roles.RIGID_ACCESSORY, roles.FOLLOWER_TRIM):
            o = obj("Part")
            o.get = lambda key, default=None, _r=role: _r if key == "nedo_garment_role" else default
            self.assertEqual(roles.authored_secondary_role(o), role)
            res = classify(o, legacy_candidate=False)
            self.assertEqual(res["nominal_role"], role)
            self.assertEqual(res["garment_role"], role)

        for non_secondary in (roles.SIM_CLOTH, roles.FIXED_KINEMATIC, roles.EXCLUDED_DIRTY, "BOGUS_ROLE", None):
            o = obj("Part")
            o.get = lambda key, default=None, _r=non_secondary: _r if key == "nedo_garment_role" else default
            self.assertIsNone(roles.authored_secondary_role(o))

        bad_dress = obj("Silk_Dress")
        bad_dress.get = lambda key, default=None: "BOGUS_ROLE" if key == "nedo_garment_role" else default
        res = classify(bad_dress, legacy_candidate=True)
        self.assertEqual(res["garment_role"], roles.SIM_CLOTH)
        self.assertIn("invalid_authored_role_ignored_for_review", res["role_reasons"])


if __name__ == "__main__":
    unittest.main()
