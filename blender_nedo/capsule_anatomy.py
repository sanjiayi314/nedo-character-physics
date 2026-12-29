# SPDX-License-Identifier: Apache-2.0
"""Resolve anatomical capsule axes from bind joints, not display bone tails.

The deliberately explicit aliases below cover common deform skeletons; they do
not match substrings such as hip helpers, twist bones, or IK targets. Functions
accept Blender-like bone records, allowing the selection math to be tested
outside Blender. Rest-space direction checks never reject a legitimate animated
kick or overhead arm motion.
"""
from __future__ import annotations

import numpy as np

# Existing 10 live collision slots and radius bounds, unchanged.
CAPSULE_SPECS = (
    ("pelvis", .070, .140),
    ("spine_01", .065, .130),
    ("spine_02", .068, .135),
    ("spine_03", .070, .140),
    ("upperarm_l", .030, .065),
    ("upperarm_r", .030, .065),
    ("lowerarm_l", .025, .055),
    ("lowerarm_r", .025, .055),
    ("thigh_l", .045, .095),
    ("thigh_r", .045, .095),
)

_ALIASES = {
    "pelvis": ("pelvis", "hips", "hip", "def-spine", "cf_j_hips", "j_bip_c_hips", "\u4e0b\u534a\u8eab"),
    "spine_01": ("spine_01", "spine1", "spine.001", "def-spine.001", "cf_j_spine01", "j_bip_c_spine", "mixamorig:spine", "spine"),
    "spine_02": ("spine_02", "spine2", "spine.002", "def-spine.002", "cf_j_spine02", "j_bip_c_chest", "mixamorig:spine1", "\u4e0a\u534a\u8eab"),
    "spine_03": ("spine_03", "spine3", "spine.003", "def-spine.003", "cf_j_spine03", "j_bip_c_upperchest", "upperchest", "upper_chest", "chest", "mixamorig:spine2", "\u4e0a\u534a\u8eab2"),
    "neck": ("neck", "neck_01", "def-spine.004", "cf_j_neck", "j_bip_c_neck", "\u9996"),
    "head": ("head", "def-spine.006", "cf_j_head", "j_bip_c_head", "\u982d"),
}

for side, word, kanji in (("l", "left", "\u5de6"), ("r", "right", "\u53f3")):
    _ALIASES.update({
        f"upperarm_{side}": (
            f"upperarm_{side}", f"upper_arm.{side}", f"{word}arm", f"j_bip_{side}_upperarm", f"cf_j_armup_{side}", f"{kanji}\u8155",
        ),
        f"lowerarm_{side}": (
            f"lowerarm_{side}", f"forearm.{side}", f"{word}forearm", f"j_bip_{side}_lowerarm", f"cf_j_armlow01_{side}", f"{kanji}\u3072\u3058",
        ),
        f"hand_{side}": (
            f"hand_{side}", f"hand.{side}", f"{word}hand", f"j_bip_{side}_hand", f"cf_j_hand_{side}", f"{kanji}\u624b\u9996",
        ),
        f"thigh_{side}": (
            f"thigh_{side}", f"thigh.{side}", f"{word}upleg", f"{word}upperleg", f"j_bip_{side}_upperleg", f"cf_j_thigh00_{side}", f"{kanji}\u8db3",
        ),
        f"shin_{side}": (
            f"calf_{side}", f"shin.{side}", f"knee_{side}", f"lowerleg_{side}", f"{word}leg", f"{word}lowerleg", f"j_bip_{side}_lowerleg", f"cf_j_leg01_{side}", f"{kanji}\u3072\u3056", f"{kanji}\u819d",
        ),
        f"foot_{side}": (
            f"foot_{side}", f"foot.{side}", f"ankle_{side}", f"{word}foot", f"j_bip_{side}_foot", f"cf_j_foot_{side}", f"{kanji}\u8db3\u9996",
        ),
    })


def _key(name: str) -> str:
    return "".join(c for c in name.casefold() if c.isalnum())


def _name_keys(name: str) -> tuple[str, ...]:
    """Exact, then deform/namespace aliases; never arbitrary substring hits."""
    full = _key(name)
    suffix = _key(name.rsplit(":", 1)[-1])
    keys = [full, suffix]
    for key in tuple(keys):
        for prefix in ("def", "mixamorig", "bip001", "bip01", "bip"):
            if key.startswith(prefix):
                keys.append(key[len(prefix):])
    return tuple(dict.fromkeys(keys))


_ROLE_BY_KEY = {_key(alias): role for role, aliases in _ALIASES.items() for alias in aliases}


def _role(bone) -> str | None:
    name = str(bone.name)
    keys = _name_keys(name)
    # Full matches rank before aliases with stripped namespace. In particular,
    # mixamorig:Spine1 and legacy Spine1 are different torso joint levels.
    for key in keys:
        if key in _ROLE_BY_KEY:
            return _ROLE_BY_KEY[key]
    return None


def _point(bone, attr: str) -> np.ndarray:
    return np.asarray(tuple(getattr(bone, attr)), np.float64)


def _head(bone) -> np.ndarray:
    return _point(bone, "head_local")


def _depth(ancestor, descendant) -> int:
    parent = getattr(descendant, "parent", None)
    seen = set()
    distance = 1
    while parent is not None and parent.name not in seen:
        if parent.name == ancestor.name:
            return distance
        seen.add(parent.name)
        parent = getattr(parent, "parent", None)
        distance += 1
    return 1_000_000


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if np.isfinite(n) and n > 1e-8 else None


class CapsuleAnatomy:
    """Classify bind skeleton once and select each capsule's anatomical end."""

    def __init__(self, rest_bones):
        self.by_role: dict[str, list] = {}
        for bone in rest_bones:
            role = _role(bone)
            if role is None:
                continue
            self.by_role.setdefault(role, []).append(bone)
        for bones in self.by_role.values():
            # Prefer deform bones when the rig has both control and deform
            # representations. Otherwise deterministic lexical ordering.
            bones.sort(key=lambda b: (not b.name.casefold().startswith("def-"),
                                      not getattr(b, "use_deform", True), b.name.casefold(), b.name))

        hips = self.bone("pelvis")
        self.up = np.array([0., 0., 1.])
        if hips is not None:
            for role in ("head", "neck", "spine_03", "spine_02", "spine_01"):
                upper = self.bone(role)
                if upper is not None:
                    direction = _unit(_head(upper) - _head(hips))
                    if direction is not None:
                        self.up = direction
                        break

    def bone(self, role: str):
        candidates = self.by_role.get(role, ())
        return candidates[0] if candidates else None

    def axis(self, role: str, bone):
        """Return (end joint bone or None, bind-space fallback offset).

        Named joints are validated in the bind pose only. The fallback uses
        a reasonable display length but refuses a backwards limb/torso axis.
        """
        side = role[-1]
        next_roles = {
            "pelvis": ("spine_01", "spine_02"),
            "spine_01": ("spine_02",),
            "spine_02": ("spine_03",),
            "spine_03": ("neck",),
            f"upperarm_{side}": (f"lowerarm_{side}",),
            f"lowerarm_{side}": (f"hand_{side}",),
            f"thigh_{side}": (f"shin_{side}",),
            f"shin_{side}": (f"foot_{side}",),
        }.get(role, ())

        start = _head(bone)
        tail = _point(bone, "tail_local") - start
        tail_len = float(np.linalg.norm(tail))
        expected = None
        if role.startswith(("thigh_", "shin_")):
            expected = -self.up
        elif role.startswith("spine_") or role == "pelvis":
            expected = self.up
        elif role.startswith("upperarm_"):
            torso = self.bone("spine_03") or self.bone("spine_02") or self.bone("pelvis")
            if torso is not None:
                expected = _unit(start - _head(torso))
        elif role.startswith("lowerarm_"):
            upper_arm = self.bone(f"upperarm_{side}")
            if upper_arm is not None:
                expected = _unit(start - _head(upper_arm))

        for next_role in next_roles:
            ranked = []
            for end in self.by_role.get(next_role, ()):
                delta = _head(end) - start
                direction = _unit(delta)
                if direction is None:
                    continue
                # A descendant is strong anatomical evidence even for an
                # unusual flexed bind arm. Disconnected names require a sane
                # orientation and a plausible length compared to bone scale.
                depth = _depth(bone, end)
                if expected is not None and np.dot(direction, expected) <= 0.02:
                    if depth == 1_000_000 or role.startswith(("thigh_", "shin_")):
                        continue
                length = float(np.linalg.norm(delta))
                if depth == 1_000_000 and tail_len > 1e-8 and length > 8.0 * tail_len:
                    continue
                ranked.append((depth, length, end.name.casefold(), end.name, end, delta))
            if ranked:
                chosen = min(ranked, key=lambda item: item[:4])
                return chosen[-2], chosen[-1]

        # No trustworthy knee: reverse/sideways display tails must never
        # place a thigh capsule in the pelvis. Work in the bind frame, then
        # transform this offset through the evaluated bone in the caller.
        direction = _unit(tail)
        if expected is not None and direction is not None and np.dot(direction, expected) <= .02:
            tail = expected * tail_len
        return None, tail


def fit_interior_segment(distances, step: float, preferred_radius: float,
                         *, min_radius: float = .015, clearance: float = .004,
                         preferred_length: float | None = None):
    """Choose a useful inner segment from equally-spaced exact distance samples.

    Distance to a closed surface or set of points is 1-Lipschitz. Subtract
    half the sample spacing and a floating-point margin before certification.
    Samples outside the body are marked -inf by the caller. The requested
    anatomical span gets first priority, then the largest safe radius. If
    cages obstruct that span, use a shorter safe capsule, not a false
    clearance certificate or a needle-sized radius.
    """
    values = np.asarray(distances, np.float64) - step * .5 - clearance - 2e-6
    if len(values) < 2 or not np.isfinite(step) or step <= 0:
        return None
    length = step * (len(values) - 1)
    min_edges = max(1, int(np.ceil(min(.04, length * .15) / step)))
    preferred_edges = int(np.ceil((length * .7 if preferred_length is None else
                                   preferred_length) / step))
    if not np.isfinite(preferred_radius) or preferred_radius < min_radius:
        return None
    best = None
    for radius in np.unique(np.r_[np.arange(min_radius, preferred_radius, .001),
                                     preferred_radius]):
        good = values >= radius
        edges = np.diff(np.r_[False, good, False].astype(np.int8))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            count = int(stop - start - 1)
            if count < min_edges:
                continue
            # Prioritize a broad anatomical span. When impossible, maximize
            # the volume proxy of a local safe segment without relaxing any
            # clearance requirement.
            score = (1, radius, count, -int(start)) if count >= preferred_edges else (
                0, count * radius * radius, count, -int(start)
            )
            if best is None or score > best[0]:
                best = (score, int(start), int(stop - 1), float(radius))
    return None if best is None else best[1:]
