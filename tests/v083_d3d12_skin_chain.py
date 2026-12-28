"""Native opt-in test of a hot-updated D3D12 cage and CPU display SkinPatch.

Not collected by generic pytest: this is a named-hardware acceptance gate and
must fail (never skip or fall back) without the RX 6650 XT / D3D12 adapter.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nedo_hybrid.live_protocol import LivePreviewClient, build_prepared_live_model, probe_worker_env
from nedo_hybrid.skin_transfer import SkinPatch
from test_live_preview_parity import _build_grid_dome_cage


def run():
    info = probe_worker_env(sys.executable, backend="auto")
    assert (info["ok"] and info["assets_ok"] and info["backend"] == "d3d12"
            and info["vendor_id"] == 0x1002 and "6650 XT" in info["adapter"]), info
    cage = _build_grid_dome_cage(tissue_preset="ANATOMICAL_LAYERED")
    model = build_prepared_live_model([cage], physics_dt=1/120, substeps_per_frame=2, iterations=8)
    # Single surface sample at each boundary vertex. One-hot tet embedding leaves the
    # received displacement unchanged up to the actual display transfer invocation.
    faces = np.sort(cage.tets[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis=1)
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    exterior = unique[counts == 1]
    ids = np.unique(exterior)
    local_to_global = np.r_[ids[~cage.pin_mask[ids]], ids[cage.pin_mask[ids]]]
    active = int(np.count_nonzero(~cage.pin_mask[ids]))
    inverse = np.full(len(cage.vertices), -1)
    inverse[local_to_global] = np.arange(len(local_to_global))
    rest = cage.vertices[local_to_global].astype(np.float64)
    patch = SkinPatch(inverse[exterior], np.ones(active), rest, [0., 0., 1.])
    max_disp = 0.
    changed = 0.
    min_j = 1.
    revisions = []
    with LivePreviewClient(model, backend="auto") as client:
        assert client.init_info["backend"] == "d3d12", client.init_info
        pins = model.rest_pin_positions()
        for step in range(1, 25):
            if step == 8:
                axis = list(np.asarray(cage.tissue_up_axis) * 3)
                revisions.append(client.update_params({"tissue_up_axis": axis, "soft_damping": 7.},
                                                      cage_index=0, wait_ack=True))
            if step == 16:
                revisions.append(client.update_params({"soft_damping": 6.}, cage_index=0, wait_ack=True))
            seq = client.send_pose(pins, frame_index=step, sim_time=step / 60., dt_frame=1/60)
            frame = client.wait_for_frame(min_seq=seq)
            assert frame.seq == seq and frame.frame == step and frame.param_rev == len(revisions)
            assert frame.inverted_tets == frame.recoveries_total == 0 and frame.min_j > 0
            assert np.isfinite(frame.cage_positions).all()
            np.testing.assert_allclose(frame.cage_positions[cage.pin_mask], pins, atol=1e-7, rtol=0)
            delta = (frame.cage_positions - frame.kin_cage_positions)[local_to_global][:active]
            display = patch.transfer(rest, delta)
            assert display.shape == delta.shape and np.isfinite(display).all()
            max_disp = max(max_disp, float(np.linalg.norm(display, axis=1).max()))
            changed = max(changed, float(np.linalg.norm(display - delta, axis=1).max()))
            min_j = min(min_j, frame.min_j)
    assert revisions == [1, 2] and max_disp > 1e-4 and changed > 1e-7
    print(json.dumps(dict(adapter=info["adapter"], backend=info["backend"], accepted_frames=24,
                          active=active, rim=len(ids)-active, revisions=revisions, inverted=0, recoveries=0,
                          minJ=min_j, display_max_mm=max_disp * 1000., filter_delta_max_mm=changed * 1000.)))


if __name__ == "__main__":
    run()
