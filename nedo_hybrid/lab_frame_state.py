# SPDX-License-Identifier: Apache-2.0
"""Optional, pickle-free acceptance state. No changes to solver state."""
from pathlib import Path
import os
import zipfile
import io
import numpy as np

STATE_KEYS=('positions','velocity','previous_velocity','last_gradient','last_update','log_scale',
            'perm','frame','state_frame','iteration',
            'history_present','previous_velocity_present')

def save(outbox, state, perm, frame):
    target=Path(outbox)/'frame_states'/f'f{frame:05d}.npz'
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        raise FileExistsError(f'Would replace state proof {target}')
    history=state.history
    def numpy(value):
        if value is None:return np.empty(0,dtype='<f4')
        a=value.detach().cpu().contiguous().numpy()
        if a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
            raise FloatingPointError('Invalid captured solver state')
        return a
    values=(numpy(state.positions),numpy(state.velocity),numpy(state.previous_velocity),
            numpy(history.last_gradient) if history is not None else numpy(None),
            numpy(history.last_update) if history is not None else numpy(None),
            numpy(history.log_scale) if history is not None else numpy(None),
            numpy(perm),np.asarray(frame,dtype='<i8'),np.asarray(state.frame,dtype='<i8'),
            np.asarray(state.iteration,dtype='<i8'),np.asarray(history is not None,dtype='?'),
            np.asarray(state.previous_velocity is not None,dtype='?'))
    work=target.with_suffix('.tmp')
    # np.savez writes variable timestamps on some supported NumPy versions.
    # Write the PKZip members with explicit metadata so repeat digests are useful.
    with work.open('xb') as h, zipfile.ZipFile(h,mode='w',compression=zipfile.ZIP_STORED) as z:
        for k,v in zip(STATE_KEYS,values,strict=True):
            s=io.BytesIO()
            np.lib.format.write_array(s,v,allow_pickle=False)
            z.writestr(zipfile.ZipInfo(k+'.npy'),s.getvalue())
    os.replace(work,target)
    return 'frame_states/'+target.name

