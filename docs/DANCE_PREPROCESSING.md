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

**Native caches and authored contacts.** The AMD worker keeps and verifies the full solver PC2. Blender derives a trimmed display cache and verifies it against the sealed input and full cache on rebind. Native and CPU DAT audit the actual accepted motion of the authored face pairs. Only an owned, motionless contact with bit-identical six-point pin targets and a device-proven zero contact force can be removed from the native broad-phase catalogue before projection. Free/moving folds keep their force candidates and use a proposal-local DAT proof. A retired pair is never exempt again. A witness that cannot prove safe motion stops the job. Do not edit the cache or discard its original manifest.

## Long-dance baking / 长舞蹈烘焙

The controls are available in the dance panel and through `blender_nedo.api.configure_solver`:

- **Pair capacity** (`broadphase_pair_capacity`): the existing default is 524,288 pairs for each catalogue (VT and EE). For a denser costume, try 1,048,576; the maximum request is 2,097,152. Preflight counts candidates, but does not reserve VRAM. The qualified AMD worker checks physical memory, reported free memory, per-allocation and total budgets. If it cannot fit the complete catalogue it fails the job, never truncating candidates to get a result.
- **Component filter** (`broadphase_component_filter`, default off): uses current connected-component bounds, grown by the same safety margin as the normal broad phase. Parts moving back together immediately become eligible again; no collision mask is implied by a part name or island ID. This optimization is for the CPU reference and native AMD solver, not a new CUDA acceleration claim.
- **Local pinch recovery** (`soft_pinch_recovery`, default off): intended for a small patch squeezed between opposing moving body surfaces. An accepted recovery keeps DAT active, bounds the local soft push and damps only the affected vertices. It does not turn all clothing collisions into springs. Severe, ambiguous or widespread compression, unsafe deformation, and nonfinite values are not a reason to keep the cache. Outputs report actual recovered Blender frame numbers, substeps, reduced pair counts and worst residual depth in mm (`pinch_recovery_receipt`; also in `get_status()`). Review those frames, especially for closeups.

默认不开启软恢复或部件筛选。旧容量不够时先看预检的 VT/EE 实际计数；申请更大容量不是显存保证。如果只发生短暂、局部夹布，可显式开启软恢复；完成后按回执列出的帧号检查残余穿透。大面积冲突或数值失稳不会降级成“成功”。衣物在动作中分开后重新接触，仍接受防穿检测。

**Recovery limits.** The tested moving-slab policy applies to a small set of free cloth vertices; it is not a general treatment for intersections of arbitrary moving meshes. The local predictor correction and actual residual are each capped at 0.25 mm, and local accepted travel at 1 mm per substep. Recovery cannot be chained indefinitely. Checkpoint/resume is rejected while a recovery or active overlap ledger is required; start these optional jobs afresh rather than relying on an incomplete ledger.
