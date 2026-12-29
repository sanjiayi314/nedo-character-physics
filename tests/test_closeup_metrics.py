import json
import numpy as np
import pytest
from nedo_hybrid.closeup_metrics import (
    evaluate_closeup_metrics, select_material_cohorts, triangle_tet_penetration)


def sample():
    r = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],
                  [1,0,.3],[1,0,.2],[1,0,.4]]) * .01
    p = np.stack([r.copy() for _ in range(5)])
    p[1,4,0] -= .002
    p[1,5,0] += .001
    p[1,6,0] += .0005
    p[2,4,0] -= .001
    p[2,5,0] += .003
    p[2,6,0] += .004
    p[3,4,0] -= .0005
    p[4,4,0] -= .0001
    return dict(rest_positions_m=r, positions_m=p, tet_indices=[[0,1,2,3]],
                pin_indices=[0], pin_targets_m=r[[0]], band_indices=[4],
                lower_shoulder_indices=[5], upper_shoulder_indices=[6],
                radial_unit_vectors=np.tile([1.,0,0], (7,1)),
                load_frame_indices=[1,2], release_frame_indices=[3,4],
                sample_source="actual fixture")


def test_simultaneous_and_signed_mm():
    m = evaluate_closeup_metrics(**sample())
    assert m["peak_indent_mm"] == pytest.approx(2.)
    assert m["lower_bulge_mm"] == pytest.approx(1.)
    assert m["upper_bulge_mm"] == pytest.approx(.5)
    assert m["lower_shoulder_bulge"]["peak_mm"] == pytest.approx(3.)
    assert m["upper_shoulder_bulge"]["peak_mm"] == pytest.approx(4.)
    assert m["rebound_mm"] == pytest.approx(1.9)
    assert m["release_rebound"]["percent"] == pytest.approx(95.)
    assert m["post_release_residual_mm"] == pytest.approx(.1)
    assert m["final_release_step_mm"]["max"] == pytest.approx(.4)
    assert m["max_pin_drift_mm"] == 0.
    assert m["inverted_tets"] == 0
    assert m["cloth_tet_intersections"] is None
    assert m["sampled_only"] and not m["swept_verified"]
    json.dumps(m, allow_nan=False)


def test_material_cohorts_use_rest_surface_axis_and_no_mutation():
    r = np.array([[1.,0,3],[1,0,2],[1,0,4],[0,0,3],[.9,0,3],
                  [1,0,3]])*.01
    axis = np.array([0.,0,2]); axis.flags.writeable=False
    c = select_material_cohorts(rest_positions_m=r, surface_indices=[0,1,2,3,5],
                                pin_indices=[5], axis_origin_m=[0,0,0],
                                axis_direction=axis, band_center_m=.03,
                                band_width_m=.01, shoulder_width_m=.01)
    assert c["band_indices"].tolist() == [0]
    assert c["lower_shoulder_indices"].tolist() == [1]
    assert c["upper_shoulder_indices"].tolist() == [2]
    assert np.array_equal(axis, [0,0,2])


def test_penetration_including_contained_crossing_tangent_and_outside():
    r = sample()["rest_positions_m"]
    # fully contained, triangle crossing tet even with every vertex outside,
    # coplanar face touch, outside
    cloth = np.array([[.1,.1,.1],[.2,.1,.1],[.1,.2,.1],
                      [-1,-1,.2],[3,-1,.2],[-1,3,.2],
                      [.1,.1,0],[.2,.1,0],[.1,.2,0],
                      [2,2,2],[3,2,2],[2,3,2]])*.01
    out = triangle_tet_penetration(r, [[0,1,2,3]], cloth, np.arange(12).reshape(4,3))
    assert {k:v for k,v in out.items() if k!="solid_intrusion"} == {"pair_count":2, "triangle_count":2,"tet_count":1,
                   "triangle_ids":[0,1],"tet_ids":[0]}
    assert out["solid_intrusion"]["triangle_count"] == 2
    assert out["solid_intrusion"]["shared_face_pairs"] == 0
    s = sample()
    s.update(cloth_positions_m=np.repeat(cloth[None],5,axis=0),
             cloth_triangles=np.arange(12).reshape(4,3))
    a = evaluate_closeup_metrics(**s)
    assert a["cloth_tet_intersections"] == 10
    assert a["cloth_tet_penetration"]["valid_frames"] == 5


def test_inversion_pin_nan_and_inf_fail_closed():
    s = sample()
    p = s["positions_m"]
    p[1,3,2] *= -1
    p[2,3,2] = 0
    p[3,0,0] = np.nan
    p[4,5,0] = np.inf
    a = evaluate_closeup_metrics(**s)
    assert a["inverted_tets"] == 1
    assert a["inversions"]["total_degenerate"] == 1
    assert a["inversions"]["total_nonfinite"] == 1
    assert a["nan_count"] == a["infinity_count"] == 1
    assert a["max_pin_drift_mm"] is None
    assert a["post_release_residual_mm"] is None
    json.dumps(a, allow_nan=False)


@pytest.mark.parametrize("change", [
    {"tet_indices":[[0,1,2,9]]}, {"tet_indices":[[0,1,3,2]]},
    {"band_indices":[0]}, {"band_indices":[]},
    {"lower_shoulder_indices":[4]}, {"release_frame_indices":[2,4]},
    {"load_frame_indices":[2,1]}, {"pin_indices":[0,0]},
    {"radial_unit_vectors":np.zeros((7,3))}, {"cloth_triangles":[[0,1,2]]},
])
def test_bad_input(change):
    s = sample()
    s.update(change)
    with pytest.raises(ValueError):
        evaluate_closeup_metrics(**s)


def test_no_pins_legal():
    s = sample()
    s.update(pin_indices=[],pin_targets_m=[])
    assert evaluate_closeup_metrics(**s)["max_pin_drift_mm"] == 0


def test_shared_interior_face_counts_one_cloth_triangle_not_two_tet_punctures():
    r=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]])*.01
    t=np.array([[0,1,2,3],[0,2,1,4]])
    # Triangle in shared face, triangle overlapping only common edge, triangle
    # lying exactly on outer boundary face.
    c=np.array([[.1,.1,0],[.3,.1,0],[.1,.3,0],
                [0,0,0],[.5,0,0],[.5,-1,0],
                [.1,0,.1],[.3,0,.1],[.1,0,.3]])*.01
    a=triangle_tet_penetration(r,t,c,np.arange(9).reshape(3,3))
    assert a["pair_count"]==0
    z=a["solid_intrusion"]
    assert z["triangle_count"]==1 and z["contact_record_count"]==1
    assert z["shared_face_pairs"]==1
    assert z["shared_face_hits"]==[{"triangle_id":0,"face_vertex_ids":[0,1,2],"neighbor_tet_ids":[0,1]}]


def test_shared_face_crossing_counts_unique_cloth_triangle():
    r=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]])*.01
    c=np.array([[.1,.1,.1],[.3,.1,-.1],[.1,.3,0]])*.01
    a=triangle_tet_penetration(r,[[0,1,2,3],[0,2,1,4]],c,[[0,1,2]])
    assert a["pair_count"]==2
    assert a["solid_intrusion"]["triangle_count"]==1
    assert a["solid_intrusion"]["shared_face_pairs"]==0


def test_nonmanifold_tet_face_ownership_fails():
    r=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1],[.2,.2,2]])*.01
    c=np.array([[.1,.1,0],[.2,.1,0],[.1,.2,0]])*.01
    with pytest.raises(ValueError,match="nonmanifold"):
        triangle_tet_penetration(r,[[0,1,2,3],[0,2,1,4],[0,1,2,5]],c,[[0,1,2]])

def test_volume_audit_uses_signed_volume_weights_and_actual_peak_indent_frame():
    s = sample()
    rest = s["rest_positions_m"]
    second = 2. * rest[:4] + .1  # eight times the first tet's rest volume
    s["rest_positions_m"] = np.concatenate([rest, second])
    s["radial_unit_vectors"] = np.tile([1., 0., 0.], (len(s["rest_positions_m"]), 1))
    p = np.concatenate([s["positions_m"], np.broadcast_to(second, (5,4,3)).copy()], axis=1)
    p[1,3,2] *= .5
    p[2,10,2] -= .015  # greatest whole-object volume loss is NOT the peak-indent frame
    s.update(positions_m=p, tet_indices=[[0,1,2,3], [7,8,9,10]])
    assert "volume_audit" not in evaluate_closeup_metrics(**s)
    result = evaluate_closeup_metrics(**s, include_volume_audit=True)
    a = result["volume_audit"]
    assert a["complete"] and a["peak_frame"] == result["joint_peak"]["frame"] == 1
    assert a["rest_signed_volume_m3"] == pytest.approx(9.e-6 / 6.)
    assert a["peak_indent_volume_pct_rest"] == pytest.approx(100.*8.5/9.)
    assert a["per_frame"][2]["volume_pct_rest"] < a["peak_indent_volume_pct_rest"]
    assert a["final_release_volume_pct_rest"] == pytest.approx(100.)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("z", [0., -.01, float("nan")])
def test_volume_audit_invalid_tet_cannot_certify_volume_at_peak(z):
    s = sample()
    s["positions_m"][1,3,2] = z
    result = evaluate_closeup_metrics(**s, include_volume_audit=True)
    a = result["volume_audit"]
    assert not a["complete"] and a["peak_indent_volume_pct_rest"] is None
    assert not a["per_frame"][1]["valid"]
    json.dumps(result, allow_nan=False)


def test_volume_audit_requires_explicit_bool():
    with pytest.raises(ValueError, match="boolean"):
        evaluate_closeup_metrics(**sample(), include_volume_audit="false")
