# Offline bake presets and close-up measurements

Selecting a preset changes settings. It does not modify the render mesh, construct a proxy, install a solver, start a bake, or certify a shot. Opening an existing scene does not select or apply a new preset.

- **STANDARD** restores the managed settings to their ordinary defaults. For a custom shot, retain the apply receipt to restore the previous values instead.
- **LONG_DANCE** enables 15 virtual transition frames, initial-overlap auditing, bounded local pinch recovery, and a larger broadphase budget. It requests single-layer cleanup and clearance when a hidden cloth simulation proxy is next explicitly built. Recovery is recorded, not invisible; review recovered frames before delivering a close-up.
- **CLOSEUP_HIGH_PRECISION** uses extra substeps, near-incompressible tissue (Poisson ratio 0.47), and strict contact handling without soft pinch recovery. The offline production solver requires at least **30 optimizer iterations per substep** with DAT; the preset does not bypass this validation or use draft mode. A high tensile modulus, nonconstant circumferential material coordinate, and a real split seam must be authored on the band. No preset fabricates pressure by moving free skin vertices.

Both the Simple and Pro panels call the same preset transaction as the scripting API. Save its returned receipt before changing other settings:

```python
from blender_nedo import api  # source checkout; use your extension namespace when installed
receipt = api.apply_bake_preset("LONG_DANCE")
if receipt["ok"]:
    print(receipt["changes"])
# Restore only if the receipt still matches this scene and its controlled fields.
# api.restore_bake_preset(receipt)
```

## Reading the evidence

Measure accepted soft-body and cloth trajectories on the same sample times, in metres and in the same coordinate frame as the rest configuration. For a moving character, first remove the common rigid motion of the fixture from all coordinates. A loading interval must precede release. Keep the same material vertices in the band and in each neighboring free shoulder throughout; select them on the rest surface, excluding pins. A different position in each frame is not the same piece of material. Use the target trajectory, not the initial rest pose, when testing animated pins.

Indentation is positive **inward**; each shoulder bulge is positive **outward**. Inspect the same-frame series, not just three maxima from potentially different frames. Compare the released tissue with the same rest reference, and inspect late frame-to-frame displacement: passing briefly through rest is not evidence of settling. The sampled triangle/tetrahedron test checks penetration into the tetrahedral interior, including triangles contained wholly inside. The supplementary solid-union result also counts positive-area overlap on an internal face shared by two tetrahedra without treating the two owners as independent punctures. Both tests distinguish intrusion from mere external boundary or edge touch; zero sampled intersections is not proof of no continuous intersection between samples. Missing or invalid trajectories do not establish a zero error, device parity, a good bake or a release pass.
