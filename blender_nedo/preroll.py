# SPDX-License-Identifier: Apache-2.0
"""Opt-in dance lead-in. All frame indices in a job count accepted solver samples."""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import struct


def count(value):
    if type(value) is not int or not 0 <= value <= 30:
        raise ValueError("preroll_frames must be an integer in 0..30.")
    return value


def mark_timeline(config, k):
    """Shift events already converted against the original timeline (including cropped ramps)."""
    if not count(k):
        return
    s, e = config["frame_start"], config["frame_end"]
    config.update(frame_start=s-k, preroll_frames=k,
                  job_meta={"preroll_frames": k, "original_frame_start": s, "original_frame_end": e})
    for entries, keys in ((config["cloths"], ("seam_open_frame", "pin_release_frame",
                                              "shrink_start_frame", "shrink_end_frame")),
                          (config["cross_stitches"], ("break_frame",)),
                          ([config["solver"]], ("post_release_frame",))):
        for entry in entries:
            for key in keys:
                if entry.get(key) is not None:
                    entry[key] += k


def timeline(record):
    if not isinstance(record, dict):
        raise ValueError("Expected JSON object for pre-roll metadata.")
    m = record.get("job_meta", {})
    if "preroll_frames" not in record and not (isinstance(m, dict) and "preroll_frames" in m):
        return None
    k = count(record.get("preroll_frames"))
    if not k or not isinstance(m, dict) or type(m.get("preroll_frames")) is not int or m["preroll_frames"] != k:
        raise ValueError("Inconsistent pre-roll metadata.")
    s, e = m.get("original_frame_start"), m.get("original_frame_end")
    if (type(s) is not int or type(e) is not int or e < s or
            type(record.get("frame_start")) is not int or record["frame_start"] != s-k or
            ("frame_end" in record and (type(record["frame_end"]) is not int or record["frame_end"] != e))):
        raise ValueError("Invalid original range in pre-roll metadata.")
    if "num_frames" in record and (type(record["num_frames"]) is not int or record["num_frames"] != e-s+1+k):
        raise ValueError("Invalid sample count in pre-roll metadata.")
    return k, s, e


def crop_pc2(src, dst, schedule):
    """Stream an immutable verified PC2 into a NEW original-timeline derivative."""
    k, s, e = schedule
    header = struct.Struct("<12siiffi")
    with Path(src).open("rb") as inp:
        raw = inp.read(header.size)
        magic, ver, n, start, rate, t = header.unpack(raw)
        if (magic != b"POINTCACHE2\x00" or ver != 1 or n < 1 or start != 0 or rate != 1 or
                t != e-s+1+k or Path(src).stat().st_size != header.size+12*n*t):
            raise ValueError("Verified PC2 dimensions/timing disagree with pre-roll metadata.")
        inp.seek(header.size + 12*n*k)
        with Path(dst).open("xb") as out:
            out.write(header.pack(magic, ver, n, 0., 1., t-k))
            shutil.copyfileobj(inp, out, 1024*1024)


class PoseRamp:
    """Blend evaluated local bone transforms toward the identity in bone-local space.

    Blender performs hierarchy composition and armature skinning at each sample; this
    is not vertex lerp. The action remains on its authored first frame. Constraints
    and their identity target exist only during export and never enter the .blend.
    """
    def __init__(self, context):
        self.context = context
        self.target = None
        self.constraints = []

    def open(self, objects):
        import bpy
        # Include indirect armature, surface/mesh-deform and bone-parent dependencies.
        rigs, visited, todo = [], set(), list(objects)
        while todo:
            obj = todo.pop()
            if obj is None or obj.as_pointer() in visited:
                continue
            visited.add(obj.as_pointer())
            if obj.type == "ARMATURE" and obj.data.pose_position == "POSE":
                rigs.append(obj)
            todo.append(obj.parent)
            for mod in obj.modifiers:
                if mod.type in ("SURFACE_DEFORM", "ARMATURE", "MESH_DEFORM"):
                    todo.append(getattr(mod, "object", None) or getattr(mod, "target", None))
        if not rigs:
            return  # static/no-skeleton scene: a genuine stationary gravity settle
        self.target = bpy.data.objects.new("_NeDO_TemporaryBindReference", None)
        self.context.scene.collection.objects.link(self.target)
        for rig in rigs:
            for bone in rig.pose.bones:
                constraint = bone.constraints.new("COPY_TRANSFORMS")
                self.constraints.append((bone, constraint))
                constraint.name = "_NeDO_TemporaryBindSpace"
                constraint.target = self.target
                constraint.owner_space = "LOCAL"
                constraint.target_space = "WORLD"
                constraint.influence = 1.0
        self.context.view_layer.update()
        # IK/locked/linked rigs must not silently start from a false bind pose.
        if __package__:
            from .exporter import scene_scale_length
            scale = scene_scale_length(self.context.scene)
        else:
            raw_scale = getattr(getattr(self.context.scene, "unit_settings", None), "scale_length", 1.0)
            scale = float(raw_scale)
            if not math.isfinite(scale) or scale <= 0.0:
                raise ValueError(f"Invalid scene unit scale: {raw_scale!r}.")
        dg = self.context.evaluated_depsgraph_get()
        for rig in rigs:
            for bone in rig.evaluated_get(dg).pose.bones:
                rest = bone.bone.matrix_local
                rot_err = max(abs(bone.matrix[i][j] - rest[i][j]) for i in range(4) for j in range(3))
                pos_err = max(abs(bone.matrix[i][3] - rest[i][3]) * scale for i in range(3))
                row_err = abs(bone.matrix[3][3] - rest[3][3])
                if max(rot_err, pos_err, row_err) > 2e-5:
                    raise ValueError(f"Cannot establish true pre-roll bind pose: {rig.name}/{bone.name}")

    def set_sample(self, t, k):
        weight = 0.5 * (1.0 + math.cos(math.pi*t/k))
        for _, constraint in self.constraints:
            constraint.influence = weight
        self.context.view_layer.update()

    def close(self):
        import bpy
        for bone, constraint in reversed(self.constraints):
            bone.constraints.remove(constraint)
        self.constraints.clear()
        if self.target is not None:
            bpy.data.objects.remove(self.target, do_unlink=True)
            self.target = None
        self.context.view_layer.update()
