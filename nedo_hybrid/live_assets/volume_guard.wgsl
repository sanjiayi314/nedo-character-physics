// SPDX-License-Identifier: Apache-2.0
// Unilateral volume constraint on the predicted deformation. Gather by
// vertex in a separate dispatch so adjacent tets never race on positions.
@group(0) @binding(0) var<storage, read> cells: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> materials: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> current: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> positions: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> changes: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> offsets: array<u32>;
@group(0) @binding(6) var<storage, read> corners: array<u32>;

@compute @workgroup_size(64)
fn project_volume(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&cells)) { return; }
    let cell = cells[i];
    let x = positions[cell.x].xyz;
    let a = positions[cell.y].xyz - x;
    let b = positions[cell.z].xyz - x;
    let c = positions[cell.w].xyz - x;
    let g1 = cross(b, c);
    let deficit = 6.0 * materials[i].x * 0.45 - dot(a, g1);
    if (deficit <= 0.0) {
        for (var k = 0u; k < 4u; k++) { changes[4u*i+k] = vec4<f32>(0.0); }
        return;
    }
    let g2 = cross(c, a);
    let g3 = cross(a, b);
    let gradient = array<vec3<f32>, 4>(-g1-g2-g3, g1, g2, g3);
    var weighted: array<vec3<f32>, 4>;
    var denom = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let v = cell[k];
        let w = (1.0 - positions[v].w) / current[v].w;
        weighted[k] = gradient[k] * w;
        denom += dot(weighted[k], gradient[k]);
    }
    for (var k = 0u; k < 4u; k++) {
        changes[4u*i+k] = vec4<f32>(weighted[k] * (deficit / max(denom, 1e-24)), 1.0);
    }
}

@compute @workgroup_size(64)
fn gather_volume(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&positions) || positions[i].w > 0.5) { return; }
    var correction = vec4<f32>(0.0);
    for (var j = offsets[i]; j < offsets[i+1u]; j++) {
        correction += changes[corners[j]];
    }
    if (correction.w > 0.0) {
        let cur = positions[i];
        positions[i] = vec4<f32>(cur.xyz + correction.xyz / correction.w, cur.w);
    }
}

// Explicit trial scratch; no candidate publication here.
@group(0) @binding(7) var<storage,read_write> volume_proposal: array<vec4<f32>>;
@compute @workgroup_size(64)
fn gather_volume_proposal(@builtin(global_invocation_id) gid:vec3<u32>) {
    let i=gid.x;
    if(i>=arrayLength(&volume_proposal)){return;}
    volume_proposal[i]=vec4<f32>(0.0);
    if(positions[i].w>0.5){return;}
    var correction=vec4<f32>(0.0);
    for(var j=offsets[i];j<offsets[i+1u];j++){correction+=changes[corners[j]];}
    if(correction.w>0.0){volume_proposal[i]=vec4<f32>(correction.xyz/correction.w,0.0);}
}
