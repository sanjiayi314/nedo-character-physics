"""Offline checks for hidden proxy topology, conservative shell selection and pin identity."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location("nedo_proxy_preprocess",Path(__file__).parents[1]/"blender_nedo"/"proxy_preprocess.py")
pp=importlib.util.module_from_spec(spec);spec.loader.exec_module(pp)

def sheets(alt=False):
    base=np.array([[0,0,0],[.01,0,0],[.01,.01,0],[0,.01,0]],float)
    return (np.vstack([base+[0,0,.0006],base]),
            np.array([[0,1,2],[0,2,3]]+([[4,7,5],[5,7,6]] if alt else [[4,6,5],[4,7,6]])))

@pytest.mark.parametrize("alt",[False,True])
def test_two_shells_match_native_outer_star_even_with_reverse_diagonal(alt):
    x,t=sheets(alt); orig=(x.tobytes(),t.tobytes());w=np.array([.375,0,0,0,0,0,0,0])
    src,part,fids,rec=pp.clean_surface(x,t,w,set(),strip=True,sanitize=True,merge_m=1e-4)
    assert np.array_equal(src[part],t[:2])
    assert np.array_equal(fids,[0,1]) and rec['stripped_faces']==2
    assert orig==(x.tobytes(),t.tobytes())

def test_duplicate_vertex_zero_area_duplicate_face_and_winding_cleaned():
    x,t=sheets();x=np.vstack([x[:4],x[2]])
    inp=np.array([[0,1,2],[0,3,4],[0,3,4],[2,4,1]])
    src,ct,ids,rec=pp.clean_surface(x,inp,np.zeros(5),set(),strip=False,sanitize=True,merge_m=1e-4)
    assert np.array_equal(src[ct],t[:2])
    assert rec['welded_vertices']==rec['duplicate_faces']==rec['degenerate_faces']==rec['flipped_faces']==1

def test_dual_pinned_sheets_and_nonmanifold_junction_fail_closed():
    x,t=sheets();w=np.zeros(len(x));w[[0,4]]=.75
    with pytest.raises(ValueError,match="Both"): pp.clean_surface(x,t,w,set(),strip=True,sanitize=True,merge_m=0.)
    x=np.vstack([x[:4],[.005,.005,.005]])
    with pytest.raises(ValueError,match="manifold"):pp.clean_surface(x,np.array([[0,1,2],[1,0,3],[0,1,4]]),np.zeros(5),set(),strip=False,sanitize=True,merge_m=0)

def test_body_witness_selects_outer_shell_or_refuses_ambiguity():
    x,t=sheets(True);w=np.zeros(len(x));kw=dict(strip=True,sanitize=True,merge_m=0.)
    src,ct,_,_=pp.clean_surface(x,t,w,set(),body_dist=lambda idx:x[idx,2],**kw)
    assert np.array_equal(src[ct],t[:2])
    with pytest.raises(ValueError,match="outer sheet"):pp.clean_surface(x,t,w,set(),body_dist=lambda idx:np.zeros(len(idx)),**kw)


def test_unlocked_only_bounded_multi_target_projection_and_pin_ring(monkeypatch):
    # Two independent finite-geometry gates are exercised by the real Blender fixture.
    def sample(v,f):
        axis=int(f); normal=np.eye(3)[axis]
        return lambda row:(row[axis]-v,normal,abs(row[axis]-v),False)
    monkeypatch.setattr(pp,"_signed_tree",sample)
    x=np.array([[.004,0,.006],[.010,0,-.0005],[.010,.010,-.0005],[.004,.010,.006]])
    t=np.array([[0,1,2],[0,2,3]])
    y,r=pp.project_clearance(x,t,[True,False,False,True],[('Body',0.,2),('Soft',.001,2)],.0025)
    assert r['before_min_mm']==pytest.approx(-1.5) and r['after_min_mm']>=2.5
    assert r['pushed_vertices']==2 and np.array_equal(y[[0,3]],x[[0,3]])
    with pytest.raises(ValueError,match="protected"):pp.project_clearance(x,t,[True,True,False,False],[('Body',0.,2)],.0025)


def test_combined_dirty_export_duplicate_corner_face_and_two_layers():
    x,t=sheets();x=np.vstack((x,x[6]));t[3,1]=7;t[3,2]=8
    t=np.vstack([t,t[3],[5,6,8]]);w=np.zeros(len(x));w[0]=.4
    ids,ct,_,rec=pp.clean_surface(x,t,w,set(),strip=True,sanitize=True,merge_m=.0001)
    assert np.array_equal(ids[ct],t[:2])
    assert rec["stripped_faces"]==2 and rec["welded_vertices"]==1
    assert rec["duplicate_faces"]==rec["degenerate_faces"]==1

def test_bowtie_vertex_link_rejects_without_dropping_either_panel():
    x=np.array([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]])
    with pytest.raises(ValueError,match="vertex fan"):
        pp.clean_surface(x,np.array([[0,1,2],[0,3,4]]),np.zeros(5),set(),strip=False,sanitize=True,merge_m=0)
