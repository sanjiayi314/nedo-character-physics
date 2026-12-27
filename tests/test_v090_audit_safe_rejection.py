# SPDX-License-Identifier: Apache-2.0
"""Public audit receipt must fail closed on unsafe NPZ before geometry or hashing."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

path=Path(__file__).resolve().parents[1]/"blender_nedo"/"deep_preflight.py"
spec=importlib.util.spec_from_file_location("_v090_audit_safe_rejection",path)
dp=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=dp
spec.loader.exec_module(dp)


@pytest.mark.parametrize("manifest", [False,True])
def test_corrupt_archive_structured_no_recovery_or_payload_hash(tmp_path,monkeypatch,manifest):
    job=tmp_path/"job.npz";job.write_bytes(b"bad archive")
    if manifest:
        (tmp_path/"manifest.json").write_text(json.dumps({"files":[{"name":"job.npz","size":len(b"bad archive")+1,"sha256":"0"*64}]}))
    def forbidden(*a,**k):
        raise AssertionError("must not hash payload after unsafe loader rejected")
    monkeypatch.setattr(hashlib,"file_digest",forbidden)
    result=dp.audit_exported_job_bundle(tmp_path)
    assert result["passed"] is False and any("safe loader" in e for e in result["errors"])
    assert result["metrics"]["job_load"]=={"passed":False,"geometry_checks_run":False}
    assert any("manifest content hashes not checked" in w for w in result["warnings"])
    if manifest:
        assert any("manifest size mismatch: job.npz" in e for e in result["errors"])
    else:
        assert any("manifest.json is missing" in w for w in result["warnings"])
    with pytest.raises(ValueError):
        dp._load_job(tmp_path)


def test_rejected_npz_bounded_oversize_manifest(tmp_path,monkeypatch):
    (tmp_path/"job.npz").write_bytes(b"bad archive")
    (tmp_path/"manifest.json").write_bytes(b" "*(dp.DEFAULT_MAX_META_JSON_BYTES+1))
    def forbidden(*a,**k):
        raise AssertionError("no content hash after rejection")
    monkeypatch.setattr(hashlib,"file_digest",forbidden)
    result=dp.audit_exported_job_bundle(tmp_path)
    assert result["passed"] is False
    assert any("safe loader" in e for e in result["errors"])
    assert any("manifest exceeds bounded JSON size" in e for e in result["errors"])
    assert result["metrics"]["job_load"]["geometry_checks_run"] is False
