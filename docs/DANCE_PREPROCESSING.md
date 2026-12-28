# Dance preparation / 舞服离线预处理

**Defaults are unchanged.** Existing jobs use zero synthetic frames and do not strip, move, or exempt cloth automatically. Choose the dance settings on purpose; do not enable them globally to silence a failed preflight.

| Setting | What it changes | What it does not change |
|---|---|---|
| `preroll_frames` (0–30) | Adds a bind-to-first-pose cosine transition. The dance shortcut recommends 15. | The artist's action and original output frame range. This is separate from the old `pre_roll_seconds` fixed-pose settling phase. |
| `strip_inner_shell`, `sanitize_topology`, `merge_distance_m`, `target_tris` | Builds a hidden single-layer proxy from identifiable thin double layers, cleans it, and reduces it within the pin constraints. | The original render mesh, pin weights, and native pin one-ring. If these constraints conflict with the triangle budget or a layer is ambiguous, inspect the receipt rather than deleting pins. |
| `auto_clearance_mm` | Explicitly projects the **hidden proxy** away from the body and the registered soft cages. Check the measured minimum clearance after projection, not only the displacement. | A rigid pin in the wrong place, an unregistered collision surface, or the shape of the authored render garment. |
| `initial_overlap_exemption` | Records precisely identified, already overlapping same-cloth triangles, in deterministic order and within a hard cap. | New intersections, garment–body or garment–cage contacts, or a blanket exception for a whole frill. A separated pair must not receive a fresh exemption. |

**Recommended workflow.** Set the original animation start/end frames and register the body, collider meshes, cloth and pin groups. Select the dance shortcut, prepare each problematic cloth proxy, then run **Deep Preflight** before exporting. Keep the original verified solver output; the importer derives a visible cache without the first K samples. A shot starting at frame 10 with K=4 must display accepted solver sample 4 at Blender frame 10 (samples are zero-based). Alembic/USD use the original visible range.

**舞服工作流。** 在原始动画帧段上注册身体、碰撞体、各片布料以及硬钉。先用舞蹈快捷项设置 15 帧预热，再为确有问题的衣片启用薄壳抽层、拓扑清洗和隐藏代理净空（例如 2.5 mm）。回执区分实际推离量与最终净空；若原生 Pin 一环本身穿入人体，不应靠移动 Pin 或修改高模来“通过”。自然叠层只在确认后开启静息豁免；它不是关闭自碰撞的开关。请用深度预检核验本次实际几何，再导出并烘焙。

**Backend boundary.** New-frame cropping does not impersonate a verified native AMD cache. A job requiring a cropped native AMD receipt or nonempty authored-contact exemptions must use a supported offline solver instead. Jobs with the new features disabled keep their original backend behavior. Hardware claims and Blender/CPU evidence belong to the tested candidate, not to simulated or untested backends.
