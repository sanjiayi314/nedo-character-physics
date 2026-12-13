# SPDX-License-Identifier: Apache-2.0
"""Quarter-speed comparison of the right edge of the blue band from two real solves.

blender -b study/comparison.blend --python-exit-code 1 -P scripts/render_double_ring_detail.py -- --experimental-cpu

The camera tracks nothing. Both panels use the same fixed 8 mm field of view.
The width readout measures the entire projected band, not just this edge.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_double_ring as render

demo = render.demo
W, H = render.WIDTH, render.HEIGHT
START, LAST, REPEAT = 40, 84, 4
FIELD_MM = 8.0
ACCENT = (0.31, 0.92, 0.97)


def geometry(scene, root, case, edge_x):
    """Reuse the exact original topology and modifier settings in comparison.blend."""
    objects, playback = [], []
    for name, filename in render.OBJECTS:
        source = scene.objects[f"coupled / {name}"]
        obj = source.copy()
        if obj.animation_data or obj.data.shape_keys or len(obj.modifiers) != 1:
            raise ValueError(f"Unexpected source animation on {source.name}")
        path = root / "outbox" / case / filename
        cache = obj.modifiers[0]
        if cache.type != "MESH_CACHE" or cache.cache_format != "PC2":
            raise ValueError(f"Missing PC2 on {source.name}")
        cache.filepath = str(path)
        objects.append(obj)
        playback.append(demo.read_pc2(path)[1])
    side = render.panel(case, objects)
    side.camera.data.ortho_scale = FIELD_MM * 0.001 * render.PANEL[1] / render.PANEL[0]
    side.camera.location += Vector(demo.CAMERA_RIGHT * edge_x) + Vector((0, 0, -0.007))
    bpy.context.window.scene = side
    for f in range(START, LAST + 1):
        side.frame_set(f)
        graph = bpy.context.evaluated_depsgraph_get()
        for obj, coords in zip(objects, playback):
            actual = np.empty_like(coords[f - 1])
            obj.evaluated_get(graph).data.vertices.foreach_get("co", actual.ravel())
            if not np.allclose(actual, coords[f - 1], rtol=0, atol=1e-5):
                raise ValueError(f"{case} F{f} differs from verified PC2 on {obj.name}")
    side.frame_set(1)
    return side, playback[2]


def compose(source, root):
    edit = render.new_scene("Blue band detail", (W, H))
    strips = edit.sequence_editor_create().strips
    font_path = Path("C:/Windows/Fonts/msyhbd.ttc")
    font = bpy.data.fonts.load(str(font_path)) if font_path.exists() else None

    def label(content, channel, x, y, size, f=None, rgb=(0.95, 0.97, 1.0)):
        text = strips.new_effect(content, "TEXT", channel, f or 1, length=1 if f else LAST)
        if font:
            text.font = font
        text.text, text.font_size = content, size
        text.location = (x / W, y / H)
        text.color = (*rgb, 1.0)
        text.blend_type = "ALPHA_OVER"

    strips.new_effect("Slate", "COLOR", 1, 1, length=LAST).color = (0.045, 0.073, 0.118)
    held_blue = demo.read_pc2(root / "outbox" / "held" / "cloth_1.pc2")[1]
    edge_x = float(np.median((held_blue[demo.HOLD:demo.RED] @ demo.CAMERA_RIGHT).max(axis=1))) + 0.001
    widths = []
    for i, case in enumerate(("held", "coupled")):
        side, blue = geometry(source, root, case, edge_x)
        widths.append(demo._width_mm(blue))
        strip = strips.new_scene(case, side, 2 + i, 1)
        strip.scene_input = "CAMERA"
        strip.blend_type = "ALPHA_OVER"
        strip.transform.offset_x = (2 * i - 1) * W / 4
        x = W * (1 + 2 * i) / 4
        title = ("双环持续闭合", "红环于 F55 解开") if font else ("BOTH HELD", "RED RELEASE AT F55")
        label(title[i], 4 + i, x, H - 39, 32)
        # Indicate 1 mm at the true orthographic scale in the clear right margin.
        bar = strips.new_effect("1 mm scale", "COLOR", 6 + i, 1, length=LAST)
        bar.width, bar.height = round(render.PANEL[0] / FIELD_MM), 4
        bar.transform.offset_x, bar.transform.offset_y = x + 256 - W / 2, 132 - H / 2
        bar.blend_type = "ALPHA_OVER"
        bar.color = ACCENT
        label("1 mm", 8 + i, x + 256, 160, 22, rgb=ACCENT)
    label("蓝环右缘  /  20× 特写" if font else "BLUE EDGE  /  20x", 10, 182, 40, 24)
    for frame in range(START, LAST + 1):
        delta = widths[1][frame - 1] - widths[0][frame - 1]
        caption = "蓝环投影全宽差（右 − 左）" if font else "FULL WIDTH   R - L    "
        label(f"{caption}{delta:+.3f} mm", 11, W / 2, 40, 29, frame, ACCENT)
        speed = "1/4 速" if font else "0.25x"
        label(f"F{frame}    /    {speed}", 12, W - 141, 40, 25, frame)
    edit.frame_start, edit.frame_end = START, LAST
    return edit


def encode(stills, dest):
    # Repeat decoded stills in the timeline. Never interpolate solver geometry or pixels.
    edit = render.new_scene("Quarter speed", (W, H))
    bpy.context.window.scene = edit
    strips = edit.sequence_editor_create().strips
    for index, png in enumerate(stills):
        item = strips.new_image(png.stem, str(png), 1, index * REPEAT + 1)
        item.right_handle = (index + 1) * REPEAT + 1
    edit.frame_end = len(stills) * REPEAT
    edit.render.image_settings.media_type = "VIDEO"
    edit.render.image_settings.file_format = "FFMPEG"
    codec = edit.render.ffmpeg
    codec.format, codec.codec = "MPEG4", "H264"
    codec.constant_rate_factor = "PERC_LOSSLESS"
    codec.ffmpeg_preset = "GOOD"
    codec.audio_codec = "NONE"
    edit.render.filepath = str(dest)
    bpy.ops.render.render(animation=True)
    movie = bpy.data.movieclips.load(str(dest))
    if movie.frame_duration != edit.frame_end or tuple(movie.size) != (W, H):
        raise ValueError(f"Invalid dimensions or duration: {tuple(movie.size)}, {movie.frame_duration}")
    bpy.data.movieclips.remove(movie)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experimental-cpu", action="store_true")
    args = parser.parse_args(argv)
    path = Path(bpy.data.filepath)
    if not bpy.app.background or path.name != "comparison.blend":
        parser.error("Use a verified comparison.blend in background mode")
    root = path.parent
    target = root / "double-ring-detail.mp4"
    if target.exists():
        raise FileExistsError(target)
    stats = demo.check(root, experimental_cpu=args.experimental_cpu)
    if not stats["passed"]:
        raise ValueError("Double-ring study did not pass acceptance")
    edit = compose(bpy.context.scene, root)
    bpy.context.window.scene = edit
    with tempfile.TemporaryDirectory(dir=root, prefix=".detail-") as tmp:
        scratch = Path(tmp)
        edit.render.image_settings.file_format = "PNG"
        edit.render.image_settings.compression = 10
        edit.render.filepath = str(scratch / "detail-####")
        bpy.ops.render.render(animation=True)
        frames = [scratch / f"detail-{f:04d}.png" for f in range(START, LAST + 1)]
        encode(frames, scratch / target.name)
        (scratch / target.name).rename(target)
    print(f"Rendered {target}", flush=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

