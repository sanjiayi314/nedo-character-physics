// SPDX-License-Identifier: Apache-2.0
// Per-cage rigid-frame relative damping & gravity-scale compensation (WGSL).
//
// Runs once per substep immediately after `physics_grad.wgsl:prepare_step`
// (with `sim.damping = 0.0`), matching `nedo_hybrid/relative_damping.py` and
// `nedo_hybrid/soft_gravity.py` across 1..32 batched soft-body cages.

struct CageRelDamp {
    center_alpha: vec4<f32>,  // xyz = rigid anchor center, w = alpha = -expm1(-gamma * dt)
    u_vel_gcomp: vec4<f32>,   // xyz = rigid translation vel, w = (sim_g - cage_g) * dt^2
    omega_pad: vec4<f32>,     // xyz = rigid angular vel, w = 0.0
};

struct RelDampSet {
    num_verts: u32,
    num_cages: u32,
    dt: f32,
    _pad0: u32,
    cages: array<CageRelDamp, 32>,
};

@group(0) @binding(0) var<uniform> rd: RelDampSet;
@group(0) @binding(1) var<storage, read> vert_cage: array<u32>;
@group(0) @binding(2) var<storage, read> pos_curr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vel_curr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> inertial: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> pred_disp: array<vec4<f32>>;

@compute @workgroup_size(64)
fn apply_relative_damping(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= rd.num_verts || rd.num_cages == 0u) { return; }
    let v = vel_curr[i];
    if (v.w > 0.5) { return; }

    let max_c = min(rd.num_cages, 32u) - 1u;
    let c_idx = min(vert_cage[i], max_c);
    let cage = rd.cages[c_idx];
    let alpha = cage.center_alpha.w;
    let g_comp = cage.u_vel_gcomp.w;
    if (alpha <= 0.0 && g_comp == 0.0) { return; }

    let p = pos_curr[i];
    var v_damped = v.xyz;
    if (alpha > 0.0) {
        let v_ref = cage.u_vel_gcomp.xyz + cross(cage.omega_pad.xyz, p.xyz - cage.center_alpha.xyz);
        v_damped = v.xyz + alpha * (v_ref - v.xyz);
    }
    var y_new = p.xyz + rd.dt * v_damped;
    // Exact per-cage gravity_scale compensation matching SoftGravityCompensationEnergy:
    //   (m / dt^2) * (x - (y + (sim_g - cage_g) * dt^2 * e_y)) + m * sim_g * e_y
    //   == (m / dt^2) * (x - y) + m * cage_g * e_y
    y_new.y += g_comp;
    let delta = y_new - inertial[i].xyz;
    inertial[i] = vec4<f32>(y_new, p.w);
    // Warm-start the nonlinear solve in the moving frame. Keep the true
    // ballistic inertia target above so relative motion still costs energy.
    let frame_step = rd.dt * (cage.u_vel_gcomp.xyz + cross(cage.omega_pad.xyz, p.xyz - cage.center_alpha.xyz));
    let guess = mix(pred_disp[i].xyz + delta, frame_step, select(0.0, 0.85, alpha > 0.0));
    pred_disp[i] = vec4<f32>(guess, pred_disp[i].w);
}
