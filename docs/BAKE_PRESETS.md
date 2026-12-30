# Offline bake presets and close-up measurements

Selecting a preset changes settings. It does not modify the render mesh, construct a proxy, install a solver, start a bake, or certify a shot. Opening an existing scene does not select or apply a new preset.

- **STANDARD** restores the managed settings to their ordinary defaults. For a custom shot, retain the apply receipt to restore the previous values instead.
- **LONG_DANCE** enables 15 virtual transition frames, initial-overlap auditing, bounded local pinch recovery, and a larger broadphase budget. It requests single-layer cleanup and clearance when a hidden cloth simulation proxy is next explicitly built. Recovery is recorded, not invisible; review recovered frames before delivering a close-up.
- **CLOSEUP_HIGH_PRECISION** uses 8 substeps, 90 optimizer iterations per substep, Poisson ratio 0.47, and strict contact handling without soft pinch recovery. It also selects the bulk penalty described below (250,000 Pa) in its nodal scope (`closeup_volume_mode="NODAL"`), and rigid body contact at cloth edge midpoints and centroids (`body_contact_surface_samples`). On supported, gravity-light limb sleeves a lower `global_poisson` (e.g. 0.35–0.42) can increase adjacent bulge, but lower values can invert tetrahedra under gravity on cantilevered bust cages (in recorded RX 6650 XT bakes, 0.25 stopped during pre-roll and 0.42 at frame 22 while 0.47 completed all 64 frames with `min_j` rising from 0.071 to 0.182). The offline production solver requires at least **30 optimizer iterations per substep** with DAT; the preset does not bypass this validation or use draft mode. A high tensile modulus, nonconstant circumferential material coordinate, and a real split seam must be authored on the band. No preset fabricates pressure by moving free skin vertices.

Both the Simple and Pro panels call the same preset transaction as the scripting API. Save its returned receipt before changing other settings:

```python
from blender_nedo import api  # source checkout; use your extension namespace when installed
receipt = api.apply_bake_preset("LONG_DANCE")
if receipt["ok"]:
    print(receipt["changes"])
# Restore only if the receipt still matches this scene and its controlled fields.
# api.restore_bake_preset(receipt)
```

## Conserving volume in a close-up

`closeup_volume_bulk_pa` is an **additional bulk modulus** in pascals, not a prescribed target, push, velocity, or geometric offset. It is zero for existing jobs, STANDARD and LONG_DANCE. To turn it off without reauthoring an outfit, explicitly configure the offline solver with `closeup_volume_bulk_pa=0`. No additional volume force is evaluated on that path.

The optional material energy for each closed soft body is `K * (V - V0)^2 / (2 * V0)`. Its gradient is evaluated at the current candidate *before* the existing contact/pin constraints; it never edits an accepted position or measures a shoulder to decide where to push. Each soft cage must have an oriented, closed and face-connected tetrahedralization. Independent cages do not exchange this pressure. This is a **mean volume constraint**, not exact per-tetrahedron incompressibility. `closeup_volume_mode="NODAL"` applies the same penalty to the dual volume of each soft vertex (averaged nodal pressure), so displaced tissue stays near the band; `"CAGE"` is the default for existing jobs. Contact can still compress one region while another expands. Check the actual geometry, the visible surface binding, and the tet Jacobians before qualifying a particular shot. In particular a cloth-only job has no volume to conserve; use the ordinary settings or explicitly turn the bulk term off.

Pass `include_volume_audit=True` to `api.measure_closeup` to report the signed volume sum as a percentage of rest at the peak **median** indentation frame, along with a per-frame history. The ratio weights each tet by its actual rest volume. It is not the mean of the tet Jacobians. An inverted, degenerate or nonfinite sampled tet invalidates the volume ratio for that frame. Report the adjacent shoulders at the same frame, not their best individual frames. This measurement does not inspect intermediate substeps or prove that an arbitrary clothing setup will produce bilateral bulging.

## Close-up proxy gate

When the bulk penalty or cloth face contact is on, deep pre-flight also measures rigid render skin (no soft-cage weight) within 15 mm of a garment vertex against the rigid proxy. Skin more than 2 mm outside the proxy is an error: the cloth would rest inside the visible body. Use a finer `proxy_voxel_size`, or keep the proxy recess away from areas that no soft cage drives.

## Reading the evidence

Measure accepted soft-body and cloth trajectories on the same sample times, in metres and in the same coordinate frame as the rest configuration. For a moving character, first remove the common rigid motion of the fixture from all coordinates. A loading interval must precede release. Keep the same material vertices in the band and in each neighboring free shoulder throughout; select them on the rest surface, excluding pins. A different position in each frame is not the same piece of material. Use the target trajectory, not the initial rest pose, when testing animated pins.

Indentation is positive **inward**; each shoulder bulge is positive **outward**. Inspect the same-frame series, not just three maxima from potentially different frames. Compare the released tissue with the same rest reference, and inspect late frame-to-frame displacement: passing briefly through rest is not evidence of settling. The sampled triangle/tetrahedron test checks penetration into the tetrahedral interior, including triangles contained wholly inside. The supplementary solid-union result also counts positive-area overlap on an internal face shared by two tetrahedra without treating the two owners as independent punctures. Both tests distinguish intrusion from mere external boundary or edge touch; zero sampled intersections is not proof of no continuous intersection between samples. Missing or invalid trajectories do not establish a zero error, device parity, a good bake or a release pass.
