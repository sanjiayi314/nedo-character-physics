"""Pure bind skeleton tests for the actual live capsule anatomy adapter."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "capsule_anatomy_unit", Path(__file__).resolve().parents[1] / "blender_nedo" / "capsule_anatomy.py"
)
anatomy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(anatomy)


def bone(name, head, tail, parent=None, deform=True):
    return SimpleNamespace(
        name=name, head_local=head, tail_local=tail, parent=parent, use_deform=deform
    )


@pytest.mark.parametrize("hip,thigh,knee", [
    ("pelvis", "thigh_l", "calf_l"),
    ("hips", "mixamorig:LeftUpLeg", "mixamorig:LeftLeg"),
    ("DEF-spine", "DEF-thigh.L", "DEF-shin.L"),
    ("cf_j_hips", "cf_j_thigh00_L", "cf_j_leg01_L"),
    ("\u4e0b\u534a\u8eab", "\u5de6\u8db3", "\u5de6\u3072\u3056"),
    ("pelvis", "j_bip_l_upperleg", "j_bip_l_lowerleg"),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_known_rigs_joint_priority(hip, thigh, knee, reverse):
    hips = bone(hip, (0,0,.85), (0,0,.93))
    femur = bone(thigh, (.11,0,.85), (.11,0,.93 if reverse else .45), hips)
    # A twist/helper sitting at a misleading head must be excluded.
    helper = bone(thigh+"_twist", (.11,0,.95), (.11,0,.99), femur)
    tibia = bone(knee, (.12,0,.45), (.12,0,.05), helper)
    bones = [helper, tibia, femur, hips]
    model = anatomy.CapsuleAnatomy(bones)
    assert model.bone("thigh_l") is femur
    picked, displacement = model.axis("thigh_l", femur)
    assert picked is tibia
    np.testing.assert_allclose(displacement, (.01,0,-.4))


def test_ambiguous_other_side_ik_no_knee_reversed_tail_falls_down():
    femur = bone("thigh_l", (.13,0,1), (.13,0,1.12))
    hip_helper = bone("hip_helper", (0,0,1), (0,0,1.3))
    opposite_knee = bone("calf_r",(-.13,0,.6),(-.13,0,.1))
    fake_knee = bone("knee_l_ik",(.13,0,.6),(.13,0,.1))
    model = anatomy.CapsuleAnatomy([opposite_knee, hip_helper, fake_knee, femur])
    assert model.bone("pelvis") is None
    end, offset = model.axis("thigh_l", femur)
    assert end is None
    np.testing.assert_allclose(offset, (0,0,-.12))


def test_rotated_bind_frame_uses_torso_up_not_global_z_for_fallback():
    pelvis = bone("pelvis", (0,0,0), (0,0,1))
    head = bone("head", (0,1,0), (0,1.2,0))
    femur = bone("thigh_r", (-.1,0,0), (-.1,.1,0), pelvis)
    model = anatomy.CapsuleAnatomy([pelvis,head,femur])
    end, offset = model.axis("thigh_r", femur)
    assert end is None
    np.testing.assert_allclose(offset, (0,-.1,0))


def test_arm_and_torso_follow_named_joints_and_honor_flexed_bind_arm():
    hip = bone("mixamorig:Hips",(0,0,.7),(0,0,.8))
    spine = bone("mixamorig:Spine",(0,0,.8),(0,0,.9),hip)
    spine1 = bone("mixamorig:Spine1",(0,0,.9),(0,0,1),spine)
    chest = bone("mixamorig:Spine2",(0,0,1),(0,0,1.1),spine1)
    neck = bone("mixamorig:Neck",(0,0,1.1),(0,0,1.2),chest)
    arm = bone("mixamorig:RightArm",(-.16,0,1),(-.08,0,1),chest)
    elbow = bone("mixamorig:RightForeArm",(-.4,0,.95),(-.3,0,1),arm)
    hand = bone("mixamorig:RightHand",(-.3,.24,1),(-.3,.4,1),elbow)
    model = anatomy.CapsuleAnatomy([hip, spine, spine1, chest, neck, arm, elbow, hand])
    for role, start, target in (("pelvis",hip,spine), ("spine_01",spine,spine1),
                                ("spine_02",spine1,chest), ("spine_03",chest,neck),
                                ("upperarm_r",arm,elbow), ("lowerarm_r",elbow,hand)):
        assert model.bone(role) is start
        end, displacement = model.axis(role,start)
        assert end is target
        np.testing.assert_allclose(displacement, np.asarray(target.head_local)-start.head_local)

def test_adaptive_radius_handles_narrow_knee_with_conservative_bound():
    # At the knee the axis is deep enough for just ~12 mm radius. Preserve
    # the larger, useful mid-thigh rather than make the entire capsule thin.
    distances = np.r_[np.linspace(.055,.070,101),
                      np.linspace(.070,.016,100)]
    fit = anatomy.fit_interior_segment(distances, .0005, .067)
    assert fit is not None
    i, j, r = fit
    assert j < len(distances)-1 and r > .015
    assert j-i >= .70*(len(distances)-1)
    assert np.min(distances[i:j+1]) - .00025 - r >= .004


def test_adaptive_radius_fail_closed_on_exterior_or_insufficient_interior():
    distances = np.r_[np.full(10, .07), np.full(90, -np.inf)]
    assert anatomy.fit_interior_segment(distances, .0005, .05) is None
    assert anatomy.fit_interior_segment(np.full(100,.01),.0005,.05) is None


def test_adaptive_radius_keeps_full_length_on_regular_thigh():
    values = np.full(201, .075)
    i,j,r = anatomy.fit_interior_segment(values,.0005,.066)
    assert (i,j,r) == (0,200,.066)


def test_adaptive_radius_prioritizes_anatomical_span_and_obstructed_local_fallback():
    # A true thigh narrows toward the knee, so preserve >70% of the span
    # before choosing a larger proximal radius on a shorter interval.
    d = np.linspace(.06,.018,801)
    i,j,r = anatomy.fit_interior_segment(d,.0005,.06,preferred_length=.28)
    assert (j-i)*.0005 >= .28 and r > .015
    # A preexisting soft cage occupies the middle. Do not certify it or
    # drop a usable proximal segment simply because preferred span fails.
    blocked = d.copy()
    blocked[150:730] = .0025
    i,j,r = anatomy.fit_interior_segment(blocked,.0005,.06,preferred_length=.28)
    assert j < 150 and (j-i)*.0005 >= .04 and r >= .015
    assert np.min(blocked[i:j+1]) - .00025 - r >= .004


def test_rigify_spine_slots_do_not_consume_pelvis_or_skip_a_joint():
    names = ("DEF-spine","DEF-spine.001","DEF-spine.002","DEF-spine.003","DEF-spine.004")
    roles = ("pelvis","spine_01","spine_02","spine_03","neck")
    chain = []
    for i, name in enumerate(names):
        chain.append(bone(name,(0,0,.7+.1*i),(0,0,.8+.1*i),
                          chain[-1] if chain else None))
    model = anatomy.CapsuleAnatomy(reversed(chain))
    for role, actual, target in zip(roles,chain,chain[1:]):
        assert model.bone(role) is actual
        assert model.axis(role, actual)[0] is target


def test_shin_joint_selection_follows_ankle_not_display_tail():
    thigh = bone("thigh_r",(-.12,0,.9),(-.12,0,.5))
    shin = bone("calf_r",(-.12,0,.5),(-.12,0,.65),thigh)
    foot = bone("foot_r",(-.12,0,.1),(-.12,.1,.1),shin)
    model = anatomy.CapsuleAnatomy([thigh,shin,foot])
    assert model.axis("shin_r",shin)[0] is foot
