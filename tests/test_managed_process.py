# SPDX-License-Identifier: Apache-2.0
"""Exercise only local Python fixture children; no uv, network or package install."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time

import pytest

_path = Path(__file__).resolve().parents[1] / "blender_nedo" / "runtime_process.py"
_spec = importlib.util.spec_from_file_location("owned_installer_process", _path)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def launch(code, tmp, *, stop=None, timeout=12, log=None):
    return m.run_owned(
        [sys.executable, "-I", "-B", "-c", code], cwd=tmp,
        env=dict(os.environ, TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp)),
        cancel=stop or threading.Event(), timeout=timeout,
        on_output=(lambda line: None) if log is None else log.append,
    )


def test_read_capped_tail_and_whole_lines(tmp_path):
    log = []
    tail = launch("print('k'*100000);print('last complete line')", tmp_path, log=log)
    assert log == ["[oversize output omitted]", "last complete line"]
    assert len(tail.encode("utf-8")) <= 65536
    assert tail.rstrip().endswith("last complete line")


def test_nonzero_without_echoing_parameters_or_output(tmp_path):
    with pytest.raises(RuntimeError, match="exited with code 14") as exc:
        launch("print('fake-secret-value');raise SystemExit(14)", tmp_path)
    assert "fake-secret-value" not in str(exc.value)


def test_pre_cancel_and_list_only(tmp_path):
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError):
        launch("from pathlib import Path;Path('ran').touch()", tmp_path, stop=stop)
    assert not (tmp_path / "ran").exists()
    with pytest.raises(ValueError):
        m.run_owned("command", cwd=tmp_path, env={}, timeout=1, cancel=stop, on_output=print)


def test_timeout(tmp_path):
    with pytest.raises(RuntimeError, match="timed out"):
        launch("import time;time.sleep(10)", tmp_path, timeout=0.16)


@pytest.mark.parametrize("end", ["cancel", "normal"])
def test_own_descendants_are_gone_but_unrelated_work_survives(tmp_path, end):
    stop = threading.Event()
    kid = "from pathlib import Path;import time;Path('started').touch();time.sleep(1.5);Path('escaped').touch()"
    parent = ("import subprocess,sys,time;from pathlib import Path;"
              f"p=subprocess.Popen([sys.executable,'-I','-B','-c',{kid!r}],shell=False);"
              "\nwhile not Path('started').exists():time.sleep(.01)\n" +
              ("time.sleep(10)" if end == "cancel" else "print('accepted')"))
    # This separate owned fixture must NOT be terminated by closing the other job.
    unrelated = "from pathlib import Path;import time;time.sleep(1.8);Path('other_finished').touch()"
    with ThreadPoolExecutor(max_workers=2) as pool:
        other = pool.submit(launch, unrelated, tmp_path)
        result = pool.submit(launch, parent, tmp_path, stop=stop)
        until = time.monotonic() + 7
        while not (tmp_path / "started").exists() and time.monotonic() < until and not result.done():
            time.sleep(0.02)
        assert (tmp_path / "started").exists()
        if end == "cancel":
            stop.set()
            with pytest.raises(InterruptedError):
                result.result(6)
        else:
            assert "accepted" in result.result(6)
        other.result(6)
    assert (tmp_path / "other_finished").exists()
    assert not (tmp_path / "escaped").exists()
