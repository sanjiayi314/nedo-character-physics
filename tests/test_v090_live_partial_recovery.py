# SPDX-License-Identifier: Apache-2.0
"""CPU recovery-contract tests for the production live GPU worker.

The actual runtime module is imported normally. No diagnostic artifact, native
GPU, or machine-local fixture is required. The existing v0.7.0 fixture remains
unchanged; its original three parameterized cases run separately.
"""
import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from nedo_hybrid.live_protocol import validate_cage_state
from worker import live_preview_worker as mod


@pytest.fixture
def two_cages():
    # Tests is not required to be a Python package.
    path=Path(__file__).with_name("test_v070_fixes.py")
    spec=importlib.util.spec_from_file_location("_v070_partial_recovery_fixture",path)
    fixture_module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture_module)
    return fixture_module._two_cages()


def _case(model):
    old=model.rest_positions.copy()
    split=model.cage_vert_slices[1][0]
    grad=np.ones((model.num_verts,4),np.float32)
    x=old.copy()
    x[:split,1]*=.8
    x[split+2]=np.nan
    return old,split,grad,x


def _solver(model,old):
    solver=mod.TinyNedoGpuSolver.__new__(mod.TinyNedoGpuSolver)
    solver.model=model
    solver._np=np
    solver._validate_cage_state=validate_cage_state
    solver.last_safe_pos=old.copy()
    solver.last_safe_pins=model.rest_pin_positions()
    solver.recoveries_total=0
    solver.warnings=[]
    solver.p_count=model.num_pins
    solver._upload_state=MagicMock()
    solver.queue=MagicMock()
    solver.log_scale_buf="scale"
    solver.last_grad_buf="history_gradient"
    solver.last_update_buf="history_update"
    return solver


def _resident_reads(s,model,grad=None,update=None):
    scale=np.array([-9.,-9.,-9.,0.,-9.,-9.,-9.,0.],np.float32)
    grad=np.zeros((model.num_verts,4),np.float32) if grad is None else grad
    update=np.zeros((model.num_verts,4),np.float32) if update is None else update
    reads={"scale":scale.tobytes(),"history_gradient":grad.tobytes(),"history_update":update.tobytes()}
    s.queue.read_buffer.side_effect=lambda name:reads[name]


def test_partial_recovery_requires_discrete_geometric_proof(two_cages):
    m=two_cages
    old,split,grad,x=_case(m)
    got=mod._live_gpu_partial_recovery(old,x,grad,old,m,np)
    assert got is not None and got[2]==[1] and got[3]>.079
    np.testing.assert_array_equal(got[0][:split],x[:split])
    np.testing.assert_array_equal(got[0][split:],old[split:])
    # Endpoints separated, but swept healthy cage crosses the failed cage.
    x[:split]=old[:split];x[:split,0]+=.2
    assert mod._live_gpu_partial_recovery(old,x,grad,old,m,np) is None
    # Endpoint overlap cannot establish query-radius separation.
    x[:split]=old[:split];x[:split,0]+=.09
    assert mod._live_gpu_partial_recovery(old,x,grad,old,m,np) is None
    # Positive endpoints, straight-line reflection in two axes collapses inside.
    x[:split]=old[:split];x[:split,0]*=-1;x[:split,1]*=-1
    assert mod._live_gpu_partial_recovery(old,x,grad,old,m,np) is None
    # Existing positive subfloor cell must not worsen.
    earlier=old.copy();earlier[:split,1]*=.14
    x[:split]=earlier[:split];x[:split,1]*=.9
    assert mod._live_gpu_partial_recovery(earlier,x,grad,earlier,m,np) is None


@pytest.mark.parametrize("proof_invalid,external_clear",[(True,True),(False,False)])
def test_native_context_rejects_partial_on_global_or_external_fault(two_cages,proof_invalid,external_clear):
    m=two_cages
    old,_,grad,x=_case(m)
    s=_solver(m,old)
    result=s._postprocess_readback(x,grad,m.rest_pin_positions(),old,0,proof_invalid,external_clear)
    np.testing.assert_array_equal(result[0],old)
    assert not s.queue.read_buffer.called
    assert len(s._upload_state.call_args.args)==2


@pytest.mark.parametrize("bad_scale",[
    np.full(8,np.nan,np.float32),
    np.array([-12.,-9.,-9.,0.,-9.,-9.,-9.,0.],np.float32),
    np.array([-9.,-9.,-9.,1.,-9.,-9.,-9.,0.],np.float32),
    np.zeros(4,np.float32),
])
def test_native_context_rejects_unqualified_resident_scale(two_cages,bad_scale):
    m=two_cages;old,_,grad,x=_case(m);s=_solver(m,old)
    s.queue.read_buffer.return_value=bad_scale.tobytes()
    result=s._postprocess_readback(x,grad,m.rest_pin_positions(),old,0,False,True)
    np.testing.assert_array_equal(result[0],old)
    s.queue.read_buffer.assert_called_once_with("scale")
    assert len(s._upload_state.call_args.args)==2


def test_native_context_preserves_healthy_slice_on_proved_local_fault(two_cages):
    m=two_cages;old,split,grad,x=_case(m);s=_solver(m,old)
    # Failed-cage history is discarded; kept real history must be finite.
    history=np.zeros((m.num_verts,4),np.float32)
    history[split:]=np.nan
    _resident_reads(s,m,grad=history,update=history)
    result=s._postprocess_readback(x,grad,m.rest_pin_positions(),old,0,False,True)
    assert result[3]==pytest.approx(.8)
    np.testing.assert_array_equal(result[0][:split],x[:split])
    np.testing.assert_array_equal(result[0][split:],old[split:])
    np.testing.assert_array_equal(result[2],result[0][m.pin_indices])
    assert s._upload_state.call_args.args[2]==[1]
    assert not s._orientation_diag["continuous_proof"]
    assert s._orientation_diag["discrete_recovery_bernstein"]
    assert s._orientation_diag["kept_history_verified"] is True
    assert [c.args[0] for c in s.queue.read_buffer.call_args_list]==["scale","history_gradient","history_update"]


def test_healthy_native_frame_does_not_read_shared_scale(two_cages):
    m=two_cages;old,split,grad,x=_case(m);s=_solver(m,old)
    x[split:]=old[split:]
    result=s._postprocess_readback(x,grad,m.rest_pin_positions(),old,0,False,True)
    np.testing.assert_array_equal(result[0],x)
    assert not s.queue.read_buffer.called and not s._upload_state.called


@pytest.mark.parametrize("bad_kind",["gradient_nan","update_nan","wrong_length","read_failure"])
def test_native_context_rejects_unknown_kept_optimizer_history(two_cages,bad_kind):
    m=two_cages;old,split,grad,x=_case(m);s=_solver(m,old)
    history_grad=np.zeros((m.num_verts,4),np.float32)
    history_update=history_grad.copy()
    if bad_kind=="gradient_nan":history_grad[0,0]=np.nan
    elif bad_kind=="update_nan":history_update[split-1,3]=np.nan
    elif bad_kind=="wrong_length":history_update=history_update[:-1]
    _resident_reads(s,m,grad=history_grad,update=history_update)
    if bad_kind=="read_failure":
        original=s.queue.read_buffer.side_effect
        def fail_read(name):
            if name=="history_update":raise RuntimeError("unavailable")
            return original(name)
        s.queue.read_buffer.side_effect=fail_read
    result=s._postprocess_readback(x,grad,m.rest_pin_positions(),old,0,False,True)
    np.testing.assert_array_equal(result[0],old)
    assert s._orientation_diag["kept_history_verified"] is False
    assert len(s._upload_state.call_args.args)==2
