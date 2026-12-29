# SPDX-License-Identifier: Apache-2.0
"""Same-user, profile-local AMD completion attestations. Never starts a process.

The project file stores only a locator. The trust root is a per-Blender-profile
HMAC key protected with Windows user-scope DPAPI, never an outbox or Scene
property. This is not protection from executable code running as this user.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import stat
import struct
import sys
from array import array
from dataclasses import dataclass
from pathlib import Path

from . import amd_opencl_client as native

SCHEMA = "nedo-opencl-local-completion-v2"
SCENE_KEY = "_nedo_amd_verified_completion"
STORE_NAME = "nedo_amd_completed_v1"
HEX = re.compile(r"[a-f0-9]{64}\Z")
JOB = re.compile(r"[a-f0-9]{32}\Z")
LEAF = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}\Z")
PC2 = re.compile(r"(?:cloth_[0-9]+|soft_[0-9]+_body)\.pc2\Z")
MAX_JSON = 4 << 20
MAX_ARTIFACTS = 4096
REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def use_verified_rebind(execution_mode, selected_device, *, verified_request=False):
    """Ordinary Import follows active AMD mode; explicit recovery authenticates old evidence."""
    return bool(verified_request or (execution_mode == "LOCAL_SOLVE" and selected_device == native.DEVICE))


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _hex(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def _json(raw):
    def unique(pairs):
        d = {}
        for k, v in pairs:
            _need(k not in d, "Duplicate field in AMD completion evidence.")
            d[k] = v
        return d

    def bad(_):
        raise ValueError("Nonfinite value in AMD completion evidence.")

    result = json.loads(raw, object_pairs_hook=unique, parse_constant=bad)
    _need(type(result) is dict, "Expected an AMD completion object.")
    return result


def _canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _small(path, limit=MAX_JSON):
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    _need(0 < len(raw) <= limit, "AMD completion evidence is missing or too large.")
    return raw


def _dir(path, *, allow_missing=False):
    p = Path(path)
    error = "AMD completion evidence must use its original local directory (no links or mapped shares)."
    _need(p.is_absolute() and not str(p).startswith(("\\\\", "//")) and
          all(part != ".." and not part.endswith((".", " ")) and ":" not in part for part in p.parts[1:]), error)
    if sys.platform == "win32":
        _need(re.fullmatch(r"[A-Za-z]:", p.drive) is not None, error)
        from ctypes import wintypes as W
        drive_type = C.WinDLL("kernel32.dll", winmode=0x800).GetDriveTypeW
        drive_type.argtypes, drive_type.restype = [W.LPCWSTR], W.UINT
        _need(drive_type(p.anchor) in {2, 3, 5, 6}, error)   # local volume, not a mapped/remote drive
    # Start at the root. resolve() before checking each ancestor could contact an
    # external share through a junction even if the final destination is refused.
    for ancestor in (*reversed(p.parents), p):
        try:
            s = ancestor.lstat()
        except FileNotFoundError:
            if allow_missing:
                break
            raise
        _need(stat.S_ISDIR(s.st_mode) and not getattr(s, "st_file_attributes", 0) & REPARSE, error)
    return p


def lock_cache_root(settings, outbox):
    """Freeze the current local path before the watched child starts; create nothing."""
    from .importer import _local_cache_candidate
    return _dir(_local_cache_candidate(settings, outbox), allow_missing=True)


def _file(root, name):
    _need(type(name) is str and LEAF.fullmatch(name) and not name.endswith((".", " ")),
          "Unsafe name in AMD completion evidence.")
    p = root / name
    s = p.lstat()
    _need(stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and not getattr(s, "st_file_attributes", 0) & REPARSE,
          "AMD completion evidence file was redirected or multiply linked.")
    return p


def _manifest(root, job_id, expected=None):
    p = _file(_dir(root), "manifest.json")
    raw = _small(p)
    digest = hashlib.sha256(raw).hexdigest()
    _need(expected is None or hmac.compare_digest(digest, expected),
          "AMD completion manifest changed since the verified live job.")
    m = _json(raw)
    rows = m.get("files")
    _need(m.get("job_id") == job_id and type(m.get("version")) is int and m["version"] == 1
          and type(rows) is list and 0 < len(rows) <= MAX_ARTIFACTS,
          "Incorrect AMD completion job manifest.")
    entries = {}
    folded = set()
    for row in rows:
        _need(type(row) is dict and type(row.get("name")) is str, "Invalid AMD manifest member.")
        leaf = row["name"]
        _need(leaf.casefold() not in folded and _hex(row.get("sha256")) and
              type(row.get("size")) is int and row["size"] >= 0, "Ambiguous AMD manifest member.")
        f = _file(root, leaf)
        _need(f.stat().st_size == row["size"] and hmac.compare_digest(_sha(f), row["sha256"]),
              "AMD completion artifact changed: " + leaf)
        folded.add(leaf.casefold())
        entries[leaf] = row
    return digest, m, entries


def _job_config(path, expected_sha256=None):
    from .safe_npz import open_job_npz_raw, uint8_npy_payload
    with open_job_npz_raw(path, MAX_JSON) as archive:
        if expected_sha256 is not None:
            archive.verify_digest(expected_sha256)
        raw = archive.read_member_bytes("config_json", MAX_JSON)
    return _json(uint8_npy_payload(raw))


def _array_digest(collection, name, fmt, count):
    a = array(fmt, [0]) * count
    collection.foreach_get(name, a)
    _need(a.itemsize == 4, "Unexpected ordered mesh vertex ABI.")
    if sys.byteorder != "little":
        a.byteswap()
    return hashlib.sha256(a.tobytes()).hexdigest()


def _mesh_snapshot(o, groups):
    m = o.data
    v, e, p, l = m.vertices, m.edges, m.polygons, m.loops
    lengths = [len(x) for x in (v, e, p, l)]
    data = [
        _array_digest(v, "co", "f", 3 * len(v)),
        _array_digest(e, "vertices", "i", 2 * len(e)),
        _array_digest(p, "loop_start", "i", len(p)),
        _array_digest(p, "loop_total", "i", len(p)),
        _array_digest(l, "vertex_index", "i", len(l)),
    ]
    group_hashes = {}
    for name in sorted(groups):
        g = o.vertex_groups.get(name)
        _need(g is not None, "A submitted AMD vertex group is missing.")
        w = array("f", [0]) * len(v)
        for vert in v:
            for x in vert.groups:
                if x.group == g.index:
                    w[vert.index] = x.weight
                    break
        if sys.byteorder != "little":
            w.byteswap()
        group_hashes[name] = hashlib.sha256(w.tobytes()).hexdigest()
    return {"mesh": str(m.name), "vertices": lengths[0], "topology_sha256": hashlib.sha256(_canonical([lengths, data])).hexdigest(),
            "groups": group_hashes, "modifier_stack": [
                [str(k.name), str(k.type), bool(k.show_viewport), bool(k.show_render)]
                for k in o.modifiers if not (k.type == "MESH_CACHE" and k.name.startswith("NeDO_"))
            ]}


def scene_targets(scene, settings):
    """Hash order/rest topology and target masks; never trust same size alone."""
    objects = {}
    cloths, softs = [], []

    def use(o, *names):
        _need(o is not None and o.type == "MESH" and scene.objects.get(o.name) == o, "Submitted AMD mesh is absent from this scene.")
        name = str(o.name)
        ob, groups = objects.setdefault(name, (o, set()))
        _need(ob == o, "Ambiguous AMD scene object mapping.")
        groups.update(g for g in names if g)
        return name

    for c in settings.cloth_items:
        pin = str(c.pin_vgroup or "")
        cloths.append({"object": use(c.obj, pin), "pin": pin})
    for s in settings.soft_items:
        pin, vg = str(s.pin_vgroup or ""), str(s.target_vgroup or "")
        softs.append({"cage": use(s.cage_obj, pin), "target": use(s.target_body_obj, vg), "pin": pin, "group": vg})
    _need(objects, "No submitted physical cache targets.")
    fps, fps_base = int(scene.render.fps), float(scene.render.fps_base)
    _need(fps > 0 and math.isfinite(fps_base) and fps_base > 0, "Invalid AMD scene clock.")
    from .preroll import count
    k = count(getattr(settings, "preroll_frames", 0))
    return {**({"preroll_frames": k} if k else {}),
            "scene": str(scene.name), "clock": [int(settings.frame_start), int(settings.frame_end),
                                              int(scene.frame_start), int(scene.frame_end), fps, fps_base],
            "cloths": cloths, "softs": softs, "objects": {name: _mesh_snapshot(o, groups) for name, (o, groups) in objects.items()}}


def _assert_config(cfg, snapshot, job_id):
    a, b, _, _, fps, base = snapshot["clock"]
    cs, ss, objs = snapshot["cloths"], snapshot["softs"], snapshot["objects"]
    from .preroll import timeline
    k = snapshot.get("preroll_frames", 0)
    _need(timeline(cfg) == ((k, a, b) if k else None), "AMD pre-roll timeline changed since submission.")
    _need(cfg.get("job_id") == job_id and cfg.get("schema_version") == 1 and
          (cfg.get("frame_start"), cfg.get("frame_end"), cfg.get("num_frames"), cfg.get("fps")) == (a-k, b, b-a+1+k, fps/base)
          and len(cfg["cloths"]) == len(cs) and len(cfg["softs"]) == len(ss),
          "Original AMD export clock or target slots do not match the scene.")
    for i, (orig, c) in enumerate(zip(cs, cfg["cloths"], strict=True)):
        name = orig["object"]
        _need((c.get("index"), c.get("name"), c.get("pin_vgroup"), c.get("num_vertices"), c.get("output_pc2"))
              == (i, name, orig["pin"], objs[name]["vertices"], f"cloth_{i}.pc2"), "Original AMD cloth indices changed.")
    for i, (orig, s) in enumerate(zip(ss, cfg["softs"], strict=True)):
        cage, target = orig["cage"], orig["target"]
        _need((s.get("index"), s.get("cage_name"), s.get("target_body_name"), s.get("pin_vgroup"), s.get("target_vgroup"),
              s.get("num_cage_vertices"), s.get("num_target_vertices"), s.get("output_pc2")) ==
              (i, cage, target, orig["pin"], orig["group"], objs[cage]["vertices"], objs[target]["vertices"], f"soft_{i}_body.pc2"),
              "Original AMD cage/target indices changed.")


def capture_submission(scene_snapshot, inbox):
    _dir(inbox)
    job_id = inbox.name
    _need(JOB.fullmatch(job_id) is not None and inbox.parent.name == "inbox", "Wrong original AMD job path.")
    m_sha, _, files = _manifest(inbox, job_id)
    _need("job.npz" in files and _small(_file(inbox, "ready.flag"), 128).decode("ascii").strip() == job_id,
          "AMD submission was not committed.")
    _assert_config(_job_config(_file(inbox, "job.npz"), files["job.npz"]["sha256"]), scene_snapshot, job_id)
    return {"scene": scene_snapshot, "inbox_manifest_sha256": m_sha, "input_sha256": files["job.npz"]["sha256"]}


def scene_claim(scene, job_id):
    """Draw-safe locator only. It does not prove a valid ticket or access the filesystem."""
    raw = scene.get(SCENE_KEY) if hasattr(scene, "get") else None
    if type(raw) is str and len(raw) == 97 and type(job_id) is str and JOB.fullmatch(job_id):
        a, sep, b = raw.partition(":")
        if sep and a == job_id and _hex(b):
            return b
    return None


def _dpapi(raw, protect):
    _need(sys.platform == "win32", "AMD rebind requires this Windows user profile.")
    from ctypes import wintypes as W

    class Blob(C.Structure):
        _fields_ = (("size", W.DWORD), ("data", C.POINTER(C.c_ubyte)))

    crypt = C.WinDLL("crypt32.dll", winmode=0x800, use_last_error=True)
    kernel = C.WinDLL("kernel32.dll", winmode=0x800, use_last_error=True)
    f = crypt.CryptProtectData if protect else crypt.CryptUnprotectData
    f.argtypes = [C.POINTER(Blob), C.c_void_p, C.POINTER(Blob), C.c_void_p, C.c_void_p, W.DWORD, C.POINTER(Blob)]
    f.restype = W.BOOL
    kernel.LocalFree.argtypes = [W.HLOCAL]
    kernel.LocalFree.restype = W.HLOCAL

    def blob(b):
        buf = (C.c_ubyte * len(b)).from_buffer_copy(b)
        return buf, Blob(len(b), C.cast(buf, C.POINTER(C.c_ubyte)))

    buf, src = blob(raw)
    salt, entropy = blob(b"NeDO Blender AMD completed local result v1")
    dst = Blob()
    if not f(C.byref(src), None, C.byref(entropy), None, None, 1, C.byref(dst)):
        raise ValueError("Windows could not authenticate the AMD rebind credential for this profile.")
    try:
        return C.string_at(dst.data, dst.size)
    finally:
        kernel.LocalFree(C.cast(dst.data, W.HLOCAL))


def _store(create):
    import bpy
    config = bpy.utils.user_resource("CONFIG", create=create)
    _need(type(config) is str and config, "The local Blender user profile is unavailable.")
    root = _dir(Path(config)) / STORE_NAME
    if create:
        root.mkdir(mode=0o700, exist_ok=True)
    return _dir(root)


def _write_once(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _key(root, create):
    p = root / "profile.key.dpapi"
    if create and not os.path.lexists(p):
        try:
            _write_once(p, _dpapi(secrets.token_bytes(32), True))
        except FileExistsError:
            pass
    secret = _dpapi(_small(_file(root, p.name), 4096), False)
    _need(len(secret) == 32, "Invalid local AMD completion key.")
    return secret


def _write_ticket(ticket, payload):
    root = _store(True)
    raw = _canonical(payload)
    _need(len(raw) < MAX_JSON // 2, "AMD result uses too many targets for a local rebind credential.")
    mac = hmac.new(_key(root, True), raw, hashlib.sha256).hexdigest()
    _write_once(root / (ticket + ".json"), _canonical({"payload": payload, "hmac_sha256": mac}))


def _load_ticket(ticket):
    _need(_hex(ticket), "No verified AMD completion is recorded in this scene.")
    root = _store(False)
    data = _json(_small(_file(root, ticket + ".json")))
    _need(set(data) == {"payload", "hmac_sha256"} and type(data["payload"]) is dict and _hex(data["hmac_sha256"]),
          "Invalid local AMD completion credential.")
    payload = data["payload"]
    mac = hmac.new(_key(root, False), _canonical(payload), hashlib.sha256).hexdigest()
    _need(hmac.compare_digest(mac, data["hmac_sha256"]) and payload.get("ticket") == ticket and payload.get("schema") == SCHEMA,
          "The local AMD completion credential was changed or does not belong to this profile.")
    return payload


def _result(job, outbox, pending, manifest_sha):
    _need(outbox.name == job.job_id and outbox.parent.name == "outbox" and
          job.inbox.parent.name == "inbox" and job.inbox.parent.parent == outbox.parent.parent,
          "Verified AMD inbox and outbox are not the original job pair.")
    _need(not os.path.lexists(_dir(job.inbox) / "cancel.flag"), "The original AMD job was cancelled.")
    inp, _, in_files = _manifest(job.inbox, job.job_id, pending["inbox_manifest_sha256"])
    _need(pending["input_sha256"] == in_files["job.npz"]["sha256"] and
          _small(_file(job.inbox, "ready.flag"), 128).decode("ascii").strip() == job.job_id,
          "Original submitted AMD input changed.")
    cfg = _job_config(_file(job.inbox, "job.npz"), in_files["job.npz"]["sha256"])
    _assert_config(cfg, pending["scene"], job.job_id)
    result_sha, manifest, files = _manifest(outbox, job.job_id, manifest_sha)
    _need({native.RECEIPT_FILENAME, "run_identity.json", "metrics.json"} <= files.keys(),
          "AMD result lacks committed physical run identity.")
    # Control files are not covered by the worker's manifest. Reject redirects
    # and bound the reads before handing them to shared terminal verification.
    marker = _small(_file(outbox, "done.flag"), 128)
    status = _small(_file(outbox, "status.json"), native._MAX_RECEIPT_BYTES)
    receipt = _json(_small(_file(outbox, native.RECEIPT_FILENAME), native._MAX_RECEIPT_BYTES))
    _need(native.verified_opencl_terminal(outbox, job) and native.verified_opencl_manifest(manifest, outbox, job),
          "AMD completion no longer verifies the original worker receipt, device or nonce.")
    identity = _json(_small(_file(outbox, "run_identity.json")))
    metrics = _json(_small(_file(outbox, "metrics.json")))
    _need(identity.get("input_sha256") == pending["input_sha256"] and identity.get("solver") == cfg["solver"] and
          identity.get("mode") == "amd_opencl_native" and metrics.get("job_id") == job.job_id and
          metrics.get("frame_start") == cfg["frame_start"] and metrics.get("num_frames") == cfg["num_frames"],
          "AMD output does not belong to the same physical input or time map.")
    from .preroll import timeline
    _need(timeline(metrics) == timeline(cfg), "AMD output pre-roll timeline differs from submitted input.")
    if cfg["solver"].get("soft_pinch_recovery", False):
        from .importer import validate_pinch_recovery
        _need(validate_pinch_recovery(metrics.get("pinch_recovery_receipt"), metrics) is not None,
              "AMD result lacks the requested pinch recovery receipt.")
    if job.normalization_mode is not None:
        _need(cfg["solver"].get("normalization_mode") == job.normalization_mode and all(
            x.get("normalization_mode_requested") == x.get("normalization_mode") == job.normalization_mode
            for x in (identity, metrics)), "AMD result normalization differs from the submitted mode.")
    _need(native.verified_worker_payload(receipt, job, complete=True), "AMD dispatch evidence changed.")
    seals = {"outbox_manifest_sha256": result_sha, "inbox_manifest_sha256": inp,
             "receipt_sha256": files[native.RECEIPT_FILENAME]["sha256"], "run_identity_sha256": files["run_identity.json"]["sha256"],
             "status_sha256": hashlib.sha256(status).hexdigest(), "done_sha256": hashlib.sha256(marker).hexdigest()}
    return cfg, files, metrics, receipt, seals


def _expected_targets(snapshot, metrics, files):
    # Match the actual ordinary importer's cache naming, shared-target and group rules.
    cloths, softs = snapshot["cloths"], snapshot["softs"]
    comb = metrics.get("combined_soft_targets", {})
    _need(type(comb) is dict, "Invalid AMD shared cache mapping.")
    grouped, targets, by_name = {}, set(), {}
    for i, s in enumerate(softs):
        by_name.setdefault(s["target"], []).append(i)
    for key, ids in comb.items():
        _need(type(key) is str and type(ids) is list and ids and all(type(i) is int and 0 <= i < len(softs) for i in ids)
              and key == str(ids[0]) and ids == by_name[softs[ids[0]]["target"]] and not targets.intersection(ids),
              "Invalid AMD composite cache indices.")
        grouped[ids[0]] = ids
        targets.update(ids)

    expected = [(c["object"], f"cloth_{i}.pc2", "", "NeDO_Cloth_Cache", False, 0) for i, c in enumerate(cloths)]
    slots = {}
    for i, s in enumerate(softs):
        if i in targets and i not in grouped:
            continue
        name = s["target"]
        slot = slots.get(name, 0)
        slots[name] = slot + 1
        mod = "NeDO_SoftBody_Cache" if slot == 0 else f"NeDO_SoftBody_{i}_Cache"
        expected.append((name, f"soft_{i}_body.pc2", "" if i in grouped else s["group"], mod, True, slot))
    pc2s = {f for f in files if f.lower().endswith(".pc2")}
    _need(len({(x[0], x[3]) for x in expected}) == len(expected) and pc2s == {x[1] for x in expected},
          "AMD rebind requires the complete original conventional PC2 target set.")
    return expected


def validate_live_completion(job, outbox, pending, manifest_sha):
    """Seal input/result/target identity before the live importer may copy or bind."""
    _dir(pending["cache_root"], allow_missing=True)
    cfg, files, metrics, _, _ = _result(job, outbox, pending, manifest_sha)
    for name, leaf, *_ in _expected_targets(pending["scene"], metrics, files):
        _cache_abi(_file(outbox, leaf), pending["scene"]["objects"][name]["vertices"], cfg["num_frames"])


def _cache_playback(mod):
    factor = float(mod.factor)
    _need(math.isfinite(factor) and 0 <= factor <= 1, "Invalid original AMD cache influence.")
    return {"factor": factor, "invert_group": bool(getattr(mod, "invert_vertex_group", False)),
            "show_viewport": bool(mod.show_viewport), "show_render": bool(mod.show_render)}


def _cache_abi(path, points, nframes):
    from .importer import read_pc2_header
    header = read_pc2_header(path)
    _need(PC2.fullmatch(path.name) and
          (header["num_points"], header["num_samples"], header["start_frame"], header["sample_rate"]) ==
          (points, nframes, 0., 1.), "Original AMD PC2 indices or timeline changed: " + path.name)


def _playback_location(cache, cfg):
    from .preroll import timeline
    schedule = timeline(cfg)
    return ((cache / "preroll_playback", schedule[1]) if schedule else (cache, cfg["frame_start"]))


def _cache_bytes(cache, rows, files, nframes, schedule=None):
    _dir(cache)
    for row in rows:
        f = _file(cache, row["leaf"])
        entry = files[row["leaf"]]
        _cache_abi(f, row["points"], nframes)
        _need(f.stat().st_size == entry["size"] and _sha(f) == entry["sha256"],
              "Original local AMD PC2 bytes changed: " + f.name)
        if schedule:
            k, start, end = schedule
            derived = _file(_dir(cache / "preroll_playback"), row["leaf"])
            _cache_abi(derived, row["points"], end-start+1)
            # Recompute the digest of the exact canonical cropped derivative
            # from the manifest-attested original without using untrusted paths.
            header = struct.Struct("<12siiffi")
            digest = hashlib.sha256()
            with f.open("rb") as src:
                magic, ver, points, first, rate, count = header.unpack(src.read(header.size))
                digest.update(header.pack(magic, ver, points, first, rate, count-k))
                src.seek(header.size+12*points*k)
                for chunk in iter(lambda: src.read(1024*1024), b""):
                    digest.update(chunk)
            _need(hmac.compare_digest(digest.hexdigest(), _sha(derived)),
                  "Original AMD pre-roll playback derivative changed: " + derived.name)


def record_completion(context, settings, job, outbox, manifest_sha, pending, *, child_exit):
    """Called only by the successful live watcher, after its verified ordinary attachment."""
    _need(type(child_exit) is int and child_exit == 0 and pending is not None and
          settings.active_job_id == job.job_id and scene_targets(context.scene, settings) == pending["scene"],
          "No unchanged submitted AMD scene/worker completion can be recorded.")
    cfg, files, metrics, _, seals = _result(job, outbox, pending, manifest_sha)
    from .preroll import timeline
    cache = _dir(Path(pending["cache_root"]) / job.job_id)
    playback, first = _playback_location(cache, cfg)
    rows = []
    for name, leaf, group, modname, soft, slot in _expected_targets(pending["scene"], metrics, files):
        ob = context.scene.objects.get(name)
        mod = ob.modifiers.get(modname)
        _need(mod is not None and mod.type == "MESH_CACHE" and Path(mod.filepath) == _file(_dir(playback), leaf) and
              mod.cache_format == "PC2" and mod.vertex_group == group and
              float(mod.frame_start) == first and float(mod.frame_scale) == 1.,
              "The live importer did not bind the exact original AMD PC2.")
        index = next(k for k, m in enumerate(ob.modifiers) if m == mod)
        rows.append({"object": name, "leaf": leaf, "group": group, "modifier": modname,
                     "soft": soft, "slot": slot, "points": len(ob.data.vertices), "index": index,
                     "playback": _cache_playback(mod)})
    _cache_bytes(cache, rows, files, cfg["num_frames"], timeline(cfg))
    ticket = secrets.token_hex(32)
    payload = {"schema": SCHEMA, "ticket": ticket, "verified_live_exit": child_exit, "job_id": job.job_id,
               "challenge": job.nonce, "config_sha256": job.config_sha256, "code_manifest_sha256": job.code_manifest_sha256,
               "normalization_mode": job.normalization_mode,
               "work": str(outbox.parent.parent), "cache": str(cache), "submission": pending, "seals": seals, "rows": rows}
    _write_ticket(ticket, payload)
    context.scene[SCENE_KEY] = job.job_id + ":" + ticket


@dataclass(frozen=True)
class VerifiedRebind:
    job_id: str
    cache: Path
    rows: tuple[dict, ...]
    frame_start: int
    backend: str
    mode: str | None
    pinch_recovery_receipt: dict | None = None


def authenticate_rebind(context, settings):
    ticket = scene_claim(context.scene, settings.active_job_id)
    _need(ticket and not settings.is_running, "No completed, verified AMD job is recorded for this scene. Submit a new AMD solve first.")
    payload = _load_ticket(ticket)
    jid = settings.active_job_id
    _need(payload.get("job_id") == jid and type(payload.get("verified_live_exit")) is int and payload["verified_live_exit"] == 0
          and scene_targets(context.scene, settings) == payload["submission"]["scene"],
          "This AMD completion belongs to a different scene, index order, topology, vertex group or clock.")
    # No job-provided paths or manual job_dir are read before profile authentication.
    base = _dir(payload["work"])
    job = native.OpenCLJob(jid, payload["challenge"], payload["config_sha256"], payload["code_manifest_sha256"],
                           base / "inbox" / jid, payload["normalization_mode"])
    cfg, files, metrics, receipt, seals = _result(job, base / "outbox" / jid, payload["submission"],
                                                 payload["seals"]["outbox_manifest_sha256"])
    _need(seals == payload["seals"], "AMD completion evidence no longer matches the original live commit.")
    cache = _dir(payload["cache"])
    _need(cache == Path(payload["submission"]["cache_root"]) / jid, "Wrong original AMD local cache.")
    rows = payload["rows"]
    expected = _expected_targets(payload["submission"]["scene"], metrics, files)
    _need([(r["object"], r["leaf"], r["group"], r["modifier"], r["soft"], r["slot"]) for r in rows] == expected,
          "The recorded AMD attachment plan no longer matches the committed targets.")
    from .preroll import timeline
    _cache_bytes(cache, rows, files, cfg["num_frames"], timeline(cfg))
    playback, first = _playback_location(cache, cfg)
    from .importer import validate_pinch_recovery
    recovery = validate_pinch_recovery(metrics.get("pinch_recovery_receipt"), metrics)
    return VerifiedRebind(jid, _dir(playback), tuple(rows), int(first), native.BACKEND,
                          receipt.get("normalization_mode"), recovery)

