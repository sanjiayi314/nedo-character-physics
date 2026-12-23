# SPDX-License-Identifier: Apache-2.0
"""Surface order, signed area and cache blend invariants on a folded patch."""
from types import SimpleNamespace

import numpy as np
import pytest

from nedo_hybrid.skin_transfer import SkinPatch


def _fixture():
    x = np.array([[0., .2, 0.], [1., .24, .1], [.1, .6, .1],
                  [1., .55, .15], [0., 0., 0.], [1., 0., 0.]])
    faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 0], [0, 5, 1]])
    w = np.array([.4, .6, 1., 1.])
    axis = np.array([0., 1., 0.])
    return x, faces, w, axis


def test_folded_patch_preserves_order_area_motion_and_rotation():
    x, f, w, axis = _fixture()
    patch = SkinPatch(f, w, x, axis)
    d = np.array([[.2, .1, -.1], [-.3, -.4, -.1], [.2, .4, -.2], [-.1, -.5, -.2]])
    result = patch.transfer(x, d)
    assert np.all(result[:, 2] < -.01)
    y = x.copy()
    y[:len(w)] += result
    edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    i, j = edges.T
    assert np.all(((x[j] - x[i]) @ axis) * ((y[j] - y[i]) @ axis) >= 0)

    def normal(p):
        a, b, c = p[f].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    assert np.all((normal(x) * normal(y)).sum(axis=1) > 0)
    rot = np.array([[.8, .6, 0.], [-.6, .8, 0.], [0., 0., 1.]])
    np.testing.assert_allclose(patch.transfer(x @ rot + 3., d @ rot), result @ rot, atol=1.e-9)
    np.testing.assert_array_equal(patch.transfer(x, d), result)
    np.testing.assert_array_equal(patch.transfer(x, 0. * d), 0. * d)
    with pytest.raises(ValueError):
        SkinPatch(f + 1, w, x, axis)


def test_native_target_blends_once_and_preserves_legacy_jobs():
    from nedo_hybrid.runner import _skin_target

    x, f, w, axis = _fixture()
    tet = SimpleNamespace(skin_tets=np.tile(np.arange(4), (4, 1)), skin_weights=np.eye(4))
    samples = x[None, :4].astype(np.float32)
    simulated = samples + np.array([.15, -.23, -.3], dtype=np.float32)
    soft = SimpleNamespace(index=0, tet_result=tet, target_frames=samples, target_weights=w)
    np.testing.assert_array_equal(_skin_target(soft, simulated, {}), simulated)
    arrays = dict(soft_0_skin_triangles=f, soft_0_skin_rim=x[None, 4:], soft_0_skin_axis=axis)
    pc2 = _skin_target(soft, simulated, arrays)
    expected = SkinPatch(f, w, x, axis).transfer(x, (simulated - samples)[0] * w[:, None])
    np.testing.assert_allclose((pc2 - samples)[0] * w[:, None], expected, atol=1.e-7)


def test_short_transverse_edges_resist_axial_stretch_next_to_fixed_rim():
    # An unevenly sampled strip moves away from its fixed root. Its two
    # closely spaced rows should stay together even under positive strain.
    x = np.array([[u, v, 0.] for v in (.01, .011, 1., .0) for u in (0., 1.)])
    f = np.array([[6, 7, 0], [0, 7, 1], [0, 1, 2], [2, 1, 3],
                  [2, 3, 4], [4, 3, 5]])
    w = np.ones(6)
    axis = np.array([0., 1., 0.])
    d = np.repeat(np.array([0., .2, .4]), 2)[:, None] * axis
    q = SkinPatch(f, w, x, axis).transfer(x, d)
    assert np.all(q[4:, 1] > .05)
    i, j = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).T
    q = np.vstack([q, np.zeros((2, 3))])
    assert np.all(np.abs((q[j] - q[i]) @ axis) <= .55 * np.linalg.norm(x[j] - x[i], axis=1) + 1e-8)


def test_steep_attachment_transition_is_smooth_and_corotates_in_3d():
    x = np.array([[u, v, .15*v**2] for v in (1., 2., 3., 4., 5., 6., 0.) for u in (0., 1.)])
    f = np.array([tri for j, k in zip((12, 0, 2, 4, 6, 8), range(0, 12, 2))
                  for tri in ([j, j+1, k], [k, j+1, k+1])])
    w = np.repeat([.2, .6, 1., 1., 1., 1.], 2)
    patch = SkinPatch(f, w, x, [0., 1., 0.])
    d = w[:, None] * [.2, .6, -.9]
    q = patch.transfer(x, d)
    # No step between constrained and free rows, no flattening at the tip.
    z = q.reshape(-1, 2, 3)[:, :, 2]
    assert np.max(np.abs(np.diff(z, n=2, axis=0))) < .14
    assert np.all(z[-1] < -.89)
    rot, _ = np.linalg.qr(np.random.default_rng(293).normal(size=(3, 3)))
    np.testing.assert_allclose(patch.transfer(x @ rot + 3., d @ rot), q @ rot, atol=1.e-10)
    np.testing.assert_array_equal(patch.transfer(x, d*0.), d*0.)
