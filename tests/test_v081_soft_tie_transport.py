"""Independent CPU regressions for opt-in anchored tube transport."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
p=Path(__file__).resolve().parents[1]/"blender_nedo/soft_tie_transport.py"
sp=importlib.util.spec_from_file_location("_soft_tie_test",p)
st=importlib.util.module_from_spec(sp);sp.loader.exec_module(st)


def _tube(n=61,k=10):
    a=np.arange(k)*2.*np.pi/k
    s=np.linspace(0,1,n)
    center=np.column_stack((.2*s,np.zeros(n),.015*np.sin(np.pi*s)))
    pts=center[:,None]+np.stack((np.zeros(k),.0009*np.cos(a),.0009*np.sin(a)),axis=1)
    ring=np.arange(n*k).reshape(n,k);X=pts.reshape(-1,3)
    return X,ring,st.paths_setup(center,[np.arange(n)],1.)


def test_rigid_authored_motion_keeps_complete_cap_and_cross_sections():
    X,r,g=_tube();a=.53
    R=np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1.]])
    shift=np.array([.2,-.1,.05]);raw=X@R+shift;C=raw[r].mean(1)
    out=st.solve(X,r,g,raw,np.zeros_like(C),{0:(C[0],R),len(r)-1:(C[-1],R)})
    np.testing.assert_allclose(out,raw,atol=1.e-12)


def test_soft_displacement_applied_in_middle_but_not_to_welded_caps():
    X,r,g=_tube();C=X[r].mean(1)
    D=np.tile([0.,.005,0.],(len(r),1));D[::2,1]+=.002
    anchor={0:(C[0],np.eye(3)),len(r)-1:(C[-1],np.eye(3))}
    Y=st.solve(X,r,g,X,D,anchor);cy=Y[r].mean(1)
    np.testing.assert_allclose(Y[r[[0,-1]]],X[r[[0,-1]]],atol=1.e-12)
    assert cy[len(r)//2,1] > .004
    # High-frequency alternation does not become a zigzag along a tight string.
    assert np.max(np.abs(np.diff(cy[15:-15,1],n=2)))<.00015
    dx=X[r][:,:,None,:]-X[r][:,None,:,:]
    dy=Y[r][:,:,None,:]-Y[r][:,None,:,:]
    np.testing.assert_allclose(np.linalg.norm(dy,axis=-1),np.linalg.norm(dx,axis=-1),atol=1.e-12)


def test_disconnected_paths_supported_but_cycles_are_not_anchored_cords():
    inv=np.arange(7); ed=np.array([[0,1],[1,2],[3,4],[4,5],[5,6]])
    assert [len(p) for p in st.section_paths(inv,ed)]==[3,4]
    with pytest.raises(ValueError):
        st.section_paths(np.arange(3),np.array([[0,1],[1,2],[2,0]]))


def test_skin_constraint_cannot_drag_a_verified_anchor():
    X,r,g=_tube();C=X[r].mean(1)
    def blocked(y,c):
        d=np.zeros_like(c);d[0,1]=.001;return d
    with pytest.raises(ValueError,match="hard tie endpoint"):
        st.solve(X,r,g,X,np.zeros_like(C),{0:(C[0],np.eye(3))},skin_push=blocked)


def test_material_eyelet_centroid_follows_independent_proper_motion():
    X=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]],float)
    R=np.array([[0,1,0],[-1,0,0],[0,0,1]],float);t=np.array([.1,.2,.3]);off=np.array([.001,.0,.0])
    a=st.anchor_pose([(None,X,None)],{0:(.001,0,np.arange(4),None,off)},[X@R+t]);c,rot=a[0]
    np.testing.assert_allclose(c,t+off@R,atol=1e-12);np.testing.assert_allclose(rot,R,atol=1e-12)


def test_uneven_three_section_tube_has_no_middle_samples():
    x, rings, _ = _tube(n=3)
    x[rings[1], 0] = .008
    centers = x[rings].mean(1)
    geo = st.paths_setup(centers, [np.arange(3)], 1.)
    ids, s, _ = geo[0]
    mid = ids[(s > .25*s[-1]) & (s < .75*s[-1])]
    assert not len(mid)
    with np.errstate(all="raise"):
        row = st._mid_metrics(x, x, rings, mid, np.zeros_like(centers), 1.)
    assert row["mid_sections"] == 0
    assert len(row) == 5 and all(v == 0 for v in row.values())


def test_surface_wrap_preserves_rigid_caps_and_smooth_lead_in():
    x, rings, geo = _tube(n=101)
    centers = x[rings].mean(1)
    anchors = {j: (centers[j], np.eye(3)) for j in (0, len(centers)-1)}

    def plane(points):
        return np.broadcast_to([0., 1., 0.], points.shape), points[:, 1] + .006

    y = st.solve(x, rings, geo, x, np.tile([0., .005, 0.], (len(rings), 1)),
                 anchors, proximity=plane)
    caps = rings[[0, -1]]
    np.testing.assert_allclose(y[caps], x[caps], atol=1.e-12)
    p = y[rings].mean(1)
    assert np.max(plane(p[30:-30])[1]) < .0025
    assert np.min(plane(y)[1]) > 0.
    assert st._rough_turn(p, geo[0][1]).max() < 1.
    assert .99 < st._arcs(p)[-1] / geo[0][1][-1] < 1.01
    # Inactive soft fields keep the author's original offset.
    stationary = st.solve(x, rings, geo, x, np.zeros_like(centers), anchors, proximity=plane)
    np.testing.assert_allclose(stationary, x, atol=1.e-12)


def test_local_wrap_does_not_slide_a_distant_crossing_or_a_free_tail():
    x, rings, geo = _tube(n=101)
    centers = x[rings].mean(1)
    anchors = {j: (centers[j], np.eye(3)) for j in (0, len(centers)-1)}
    motion = np.zeros_like(centers)
    motion[:10, 1] = .008

    def plane(points):
        return np.broadcast_to([0., 1., 0.], points.shape), points[:, 1] + .005

    raw = st.solve(x, rings, geo, x, motion, anchors)
    y = st.solve(x, rings, geo, x, motion, anchors, proximity=plane)
    assert np.max((y - raw)[rings[12:25], 1]) < -.001
    np.testing.assert_allclose(y[rings[60:]], raw[rings[60:]], atol=1.e-12)
    loose = st.solve(x, rings, geo, x, motion, anchors, proximity=plane,
                     rest_gap=np.full(len(rings), .035))
    np.testing.assert_allclose(loose, raw, atol=1.e-12)
