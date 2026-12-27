// ============================================================================
// Zero-Readback Planar-DAT (VT + EE) + Sphere/Box/Capsule SDF + Kinematic Pins
//
// Lock-free IEEE-754 atomicMin on non-negative t in [0, 1] truncates every
// candidate displacement against BOTH Vertex-Triangle (VT) and Edge-Edge (EE)
// separating planes before applying and feeding ACTUAL displacement into NeDO.
// Every entry point strictly uses <= 8 storage buffers/stage.
// ============================================================================

struct DatParams {
    num_verts: u32,
    num_faces: u32,
    dt: f32,
    gamma: f32,
    safe_radius: f32,
    sphere_r: f32,
    floor_y: f32,
    num_capsules: u32,
    sphere_pos: vec4<f32>,
    box_pos: vec4<f32>,    // xyz = center, w = active (>0.5)
    box_half: vec4<f32>,   // xyz = half extents, w = 0
    box_rot0: vec4<f32>,   // xyz = local X axis
    box_rot1: vec4<f32>,   // xyz = local Y axis
    box_rot2: vec4<f32>,   // xyz = local Z axis
};

struct Capsule {
    p0_r: vec4<f32>,
    p1_pad: vec4<f32>,
    vel: vec4<f32>,
};

struct CapsuleSet {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    caps: array<Capsule, 32>,
};

@group(0) @binding(0) var<uniform> dat: DatParams;
@group(0) @binding(1) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> vt_pairs: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> pair_counts: array<u32>; // [0]=vt, [1]=ee
@group(0) @binding(4) var<storage, read> edges: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> ee_pairs: array<vec2<u32>>;
@group(0) @binding(6) var<uniform> cap_set: CapsuleSet;

@group(1) @binding(0) var<storage, read_write> pos_curr: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> vel_curr: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> candidate: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> update_in: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read> raw_grad: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> last_grad: array<vec4<f32>>;
@group(1) @binding(6) var<storage, read_write> last_update: array<vec4<f32>>;
@group(1) @binding(7) var<storage, read_write> log_scale: array<vec4<f32>>;
@group(1) @binding(8) var<storage, read_write> frac_u32: array<atomic<u32>>;

struct QueryVertex { pos: vec3<f32>, blocked: u32 };
@group(1) @binding(9) var<storage, read> snapshot: array<QueryVertex>;

fn plane_truncation_t(v: vec3<f32>, dv: vec3<f32>, n: vec3<f32>, d: vec3<f32>, gamma: f32, eps: f32) -> f32 {
    let s0 = dot(n, v - d) - eps;
    let s1 = s0 + dot(n, dv);
    if (s0 < 0.0) {
        return select(0.0, 1.0, s1 >= s0);
    }
    if (s1 >= 0.0) { return 1.0; }
    return clamp((s0 / max(s0 - s1, 1.0e-20)) * gamma, 0.0, 1.0);
}

fn clip_vertex(v_idx: u32, p: vec3<f32>, dp: vec3<f32>, n: vec3<f32>, plane: vec3<f32>, eps: f32) {
    let t = plane_truncation_t(p, dp, n, plane, dat.gamma, eps);
    if (t < 1.0) {
        atomicMin(&frac_u32[v_idx], bitcast<u32>(t));
    }
}

fn tri_closest_pt(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let ab = b - a; let ac = c - a; let ap = p - a;
    let d1 = dot(ab, ap); let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return a; }
    let bp = p - b;
    let d3 = dot(ab, bp); let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return b; }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { return a + (d1 / (d1 - d3)) * ab; }
    let cp = p - c;
    let d5 = dot(ab, cp); let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return c; }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { return a + (d2 / (d2 - d6)) * ac; }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b);
    }
    let denom = 1.0 / max(va + vb + vc, 1.0e-12);
    return a + (vb * denom) * ab + (vc * denom) * ac;
}

fn seg_seg_st(p1: vec3<f32>, q1: vec3<f32>, p2: vec3<f32>, q2: vec3<f32>) -> vec2<f32> {
    let d1 = q1 - p1; let d2 = q2 - p2; let r = p1 - p2;
    let a = dot(d1, d1); let e = dot(d2, d2); let f = dot(d2, r);
    var s = 0.0; var t = 0.0;
    if (a <= 1.0e-12 && e <= 1.0e-12) { return vec2<f32>(0.0, 0.0); }
    if (a <= 1.0e-12) { t = clamp(f / e, 0.0, 1.0); }
    else {
        let c = dot(d1, r);
        if (e <= 1.0e-12) { s = clamp(-c / a, 0.0, 1.0); }
        else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            if (denom > 1.0e-12) { s = clamp((b * f - c * e) / denom, 0.0, 1.0); }
            t = (b * s + f) / e;
            if (t < 0.0) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
            else if (t > 1.0) { t = 1.0; s = clamp((b - c) / a, 0.0, 1.0); }
        }
    }
    return vec2<f32>(s, t);
}

fn project_sdf(p_in: vec3<f32>) -> vec3<f32> {
    var prop = p_in;
    prop.y = max(prop.y, dat.floor_y);
    if (dat.sphere_r > 0.0) {
        let rel = prop - dat.sphere_pos.xyz;
        let d = max(length(rel), 1.0e-6);
        if (d < dat.sphere_r) {
            prop = dat.sphere_pos.xyz + rel * (dat.sphere_r / d);
        }
    }
    if (dat.box_pos.w > 0.5) {
        let rel = prop - dat.box_pos.xyz;
        let lp = vec3<f32>(dot(rel, dat.box_rot0.xyz), dot(rel, dat.box_rot1.xyz), dot(rel, dat.box_rot2.xyz));
        let q = abs(lp) - dat.box_half.xyz;
        if (q.x < 0.0 && q.y < 0.0 && q.z < 0.0) {
            let sgn = vec3<f32>(
                select(-1.0, 1.0, lp.x >= 0.0),
                select(-1.0, 1.0, lp.y >= 0.0),
                select(-1.0, 1.0, lp.z >= 0.0)
            );
            var push_l = vec3<f32>(0.0);
            if (q.x >= q.y && q.x >= q.z) { push_l.x = -q.x * sgn.x; }
            else if (q.y >= q.z) { push_l.y = -q.y * sgn.y; }
            else { push_l.z = -q.z * sgn.z; }
            prop += push_l.x * dat.box_rot0.xyz + push_l.y * dat.box_rot1.xyz + push_l.z * dat.box_rot2.xyz;
        }
    }
    let ncap = min(dat.num_capsules, 32u);
    for (var ci: u32 = 0u; ci < ncap; ci++) {
        let cap = cap_set.caps[ci];
        let r = cap.p0_r.w;
        if (r > 0.0) {
            let ab = cap.p1_pad.xyz - cap.p0_r.xyz;
            let ab2 = dot(ab, ab);
            let t = select(0.0, clamp(dot(prop - cap.p0_r.xyz, ab) / ab2, 0.0, 1.0), ab2 > 1.0e-10);
            let q = cap.p0_r.xyz + t * ab;
            let rel = prop - q;
            let d = max(length(rel), 1.0e-6);
            if (d < r) {
                prop = q + rel * (r / d);
            }
        }
    }
    return prop;
}

// Adapted from NeDO collision/separators.py and collision/dat.py (Apache-2.0).
// Copyright (c) 2025-2026 The Newton Developers. WGSL adaptation for tinyNeDO.
// Verify the support gap of each axis in both orientations. Represent a
// vertex as a zero-length edge and an edge as a triangle with a repeated end.
struct Separator {
    normal: vec3<f32>,
    gap: f32,
    support: vec3<f32>,
};

fn certify(best: Separator, axis: vec3<f32>, a: vec3<f32>, b: vec3<f32>,
           c: vec3<f32>, d: vec3<f32>, e: vec3<f32>) -> Separator {
    let len = length(axis);
    if (len <= 1.0e-9) { return best; }
    let n = axis / len;
    let pa = dot(n, a - c);
    let pb = dot(n, b - c);
    let pd = dot(n, d - c);
    let pe = dot(n, e - c);
    let gap = min(pa, pb) - max(0.0, max(pd, pe));
    if (gap > best.gap) {
        let peak = select(d, e, pe > pd);
        return Separator(n, gap, select(c, peak, max(pd, pe) > 0.0));
    }
    let reverse = min(0.0, min(pd, pe)) - max(pa, pb);
    if (reverse > best.gap) {
        let low = select(d, e, pe < pd);
        return Separator(-n, reverse, select(c, low, min(pd, pe) < 0.0));
    }
    return best;
}

fn pair_eps(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> f32 {
    let scale = max(max(abs(a), abs(b)), max(abs(c), abs(d)));
    return max(1.0e-6, 4.7683716e-7 * max(scale.x, max(scale.y, scale.z)));
}

fn division_plane(s: Separator, pos: f32, neg: f32, eps: f32) -> vec3<f32> {
    var ratio = 0.5;
    if (s.gap >= 2.0 * eps && pos + neg > 0.0) {
        let lo = max(0.05, eps / s.gap);
        ratio = clamp(neg / (pos + neg), lo, 1.0 - lo);
    }
    return s.support + (ratio * s.gap) * s.normal;
}

fn segment_delta(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    return p - a - ab * clamp(dot(p - a, ab) / max(dot(ab, ab), 1.0e-18), 0.0, 1.0);
}

// Project the proposal BEFORE computing separators. A correction applied
// afterwards could move a vertex through the plane it just respected.
@compute @workgroup_size(64)
fn dat_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dat.num_verts) { return; }
    let p = candidate[i];
    // Keep the original substep speed limit on the proposal so a vertex
    // at that limit can still slide tangentially during optimization.
    let origin = pos_curr[i].xyz;
    let offset = (p.xyz - origin) + update_in[i].xyz;
    let len = length(offset);
    if (len > dat.safe_radius && dat.safe_radius > 0.0) {
        update_in[i] = vec4<f32>(offset * (dat.safe_radius / len) - (p.xyz - origin), update_in[i].w);
    }
    if (p.w < 0.5) {
        let proposed = p.xyz + update_in[i].xyz;
        let projected = project_sdf(proposed);
        if (any(projected != proposed)) {
            update_in[i] = vec4<f32>(projected - p.xyz, update_in[i].w);
        }
    }
    atomicStore(&frac_u32[i], select(bitcast<u32>(1.0), 0u, snapshot[i].blocked != 0u));
}

@compute @workgroup_size(64)
fn dat_vt_truncate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pair_counts[0]) { return; }
    let pair = vt_pairs[gid.x];
    let v = pair.x;
    let f = faces[pair.y];
    let p = candidate[v].xyz;
    let a = candidate[f.x].xyz;
    let b = candidate[f.y].xyz;
    let c = candidate[f.z].xyz;
    let eps = pair_eps(p, a, b, c);
    var s = certify(Separator(), p - tri_closest_pt(a, b, c, p), p, p, a, b, c);
    if (s.gap < 2.0 * eps) {
        let face = cross(b - a, c - a);
        s = certify(s, face, p, p, a, b, c);
        s = certify(s, segment_delta(p, a, b), p, p, a, b, c);
        s = certify(s, segment_delta(p, b, c), p, p, a, b, c);
        s = certify(s, segment_delta(p, c, a), p, p, a, b, c);
    }
    if (s.gap <= 0.0) { return; }
    let n = s.normal;
    let dv = update_in[v].xyz;
    let da = update_in[f.x].xyz;
    let db = update_in[f.y].xyz;
    let dc = update_in[f.z].xyz;
    let pos = max(-dot(n, dv), 0.0);
    let neg = max(0.0, max(dot(n, da), max(dot(n, db), dot(n, dc))));
    let plane = division_plane(s, pos, neg, eps);
    clip_vertex(v, p, dv, n, plane, eps);
    clip_vertex(f.x, a, da, -n, plane, eps);
    clip_vertex(f.y, b, db, -n, plane, eps);
    clip_vertex(f.z, c, dc, -n, plane, eps);
}

@compute @workgroup_size(64)
fn dat_ee_truncate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pair_counts[1]) { return; }
    let pair = ee_pairs[gid.x];
    let ea = edges[pair.x];
    let eb = edges[pair.y];
    let a = candidate[ea.x].xyz;
    let b = candidate[ea.y].xyz;
    let c = candidate[eb.x].xyz;
    let d = candidate[eb.y].xyz;
    let st = seg_seg_st(a, b, c, d);
    let axis = mix(a, b, st.x) - mix(c, d, st.y);
    let eps = pair_eps(a, b, c, d);
    var s = certify(Separator(), axis, a, b, c, d, d);
    if (s.gap < 2.0 * eps) {
        s = certify(s, cross(b - a, d - c), a, b, c, d, d);
        s = certify(s, segment_delta(a, c, d), a, b, c, d, d);
        s = certify(s, segment_delta(b, c, d), a, b, c, d, d);
        s = certify(s, segment_delta(c, a, b), a, b, c, d, d);
        s = certify(s, segment_delta(d, a, b), a, b, c, d, d);
    }
    if (s.gap <= 0.0) { return; }
    let n = s.normal;
    let da = update_in[ea.x].xyz;
    let db = update_in[ea.y].xyz;
    let dc = update_in[eb.x].xyz;
    let dd = update_in[eb.y].xyz;
    let pos = max(0.0, max(-dot(n, da), -dot(n, db)));
    let neg = max(0.0, max(dot(n, dc), dot(n, dd)));
    let plane = division_plane(s, pos, neg, eps);
    clip_vertex(ea.x, a, da, n, plane, eps);
    clip_vertex(ea.y, b, db, n, plane, eps);
    clip_vertex(eb.x, c, dc, -n, plane, eps);
    clip_vertex(eb.y, d, dd, -n, plane, eps);
}

// Intersect the clipped ray with the query sphere. Radially projecting its
// endpoint instead would change direction and invalidate the separators.
fn motion_budget(offset: vec3<f32>, delta: vec3<f32>) -> f32 {
    let radius = dat.safe_radius;
    let a = dot(delta, delta);
    if (radius <= 0.0 || length(offset + delta) <= radius || a == 0.0) {
        return 1.0;
    }
    let b = dot(offset, delta);
    let c = dot(offset, offset) - radius * radius;
    let disc = sqrt(max(0.0, b * b - a * c));
    var t = (disc - b) / a;
    if (b >= 0.0) { t = -c / max(b + disc, 1.0e-30); }
    return clamp(t, 0.0, 1.0);
}

fn accepted_position(i: u32, p: vec3<f32>) -> vec3<f32> {
    let delta = update_in[i].xyz * bitcast<f32>(atomicLoad(&frac_u32[i]));
    return p + delta * motion_budget(p - snapshot[i].pos, delta);
}

@compute @workgroup_size(64)
fn dat_apply_pred(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dat.num_verts) { return; }
    let cur = candidate[i];
    candidate[i] = vec4<f32>(accepted_position(i, cur.xyz), cur.w);
}

@compute @workgroup_size(64)
fn dat_apply_and_accept(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dat.num_verts) { return; }
    let cur = candidate[i];
    let prop = accepted_position(i, cur.xyz);
    candidate[i] = vec4<f32>(prop, cur.w);
    last_grad[i] = raw_grad[i];
    last_update[i] = vec4<f32>(prop - cur.xyz, 0.0);
}

// 3b. Copy next log_scale -> current log_scale (1 storage buffer)
@compute @workgroup_size(1)
fn dat_commit_scale() {
    log_scale[0] = log_scale[1];
}

// 4. Finish substep: commit velocity (including kinematic bone velocity) & position
@compute @workgroup_size(64)
fn finish_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dat.num_verts) { return; }
    let prev = pos_curr[i];
    let next = candidate[i];
    let v_new = (next.xyz - prev.xyz) / dat.dt;
    pos_curr[i] = vec4<f32>(next.xyz, prev.w);
    vel_curr[i] = vec4<f32>(v_new, vel_curr[i].w);
}

// One immutable clipped proposal per trial. Sticky error words survive all trials
// in the frame; alpha alone resets at the start of each trial.
@group(2) @binding(0) var<storage,read> orientation_cells: array<vec4<u32>>;
@group(2) @binding(1) var<storage,read> orientation_materials: array<vec4<f32>>;
@group(2) @binding(2) var<storage,read_write> orientation_status: array<atomic<u32>>;
fn orient_finite(a:vec3<f32>)->bool {return all(abs(a)<=vec3<f32>(8.0));}
@compute @workgroup_size(1)
fn orientation_reset(){atomicStore(&orientation_status[0],bitcast<u32>(1.0));}
@compute @workgroup_size(64)
fn dat_freeze_trial(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if(i>=dat.num_verts){return;}
 let p=candidate[i].xyz;let q=snapshot[i].pos;
 let f=bitcast<f32>(atomicLoad(&frac_u32[i]));
 let raw=update_in[i].xyz;
 if(!(orient_finite(p)&&orient_finite(q)&&orient_finite(raw)&&f>=0.0&&f<=1.0)){
   atomicStore(&orientation_status[1],1u);update_in[i]=vec4<f32>(0.0);return;
 }
 let dv=raw*f;
 let clipped=dv*motion_budget(p-q,dv);
 if(!orient_finite(clipped)){atomicStore(&orientation_status[1],1u);update_in[i]=vec4<f32>(0.0);return;}
 update_in[i]=vec4<f32>(clipped,update_in[i].w);
}
fn orient_det(a:vec3<f32>,b:vec3<f32>,c:vec3<f32>)->f32{return dot(a,cross(b,c));}
fn orient_prefix(c:vec4<f32>,t:f32,threshold:f32)->bool{
 // Bernstein control bounds on the complete [0,t] determinant cubic.
 let x=c.y*t;let y=c.z*t*t;let z=c.w*t*t*t;
 let b=vec4<f32>(c.x,c.x+x/3.0,c.x+2.0*x/3.0+y/3.0,c.x+x+y+z);
 return all(b>=vec4<f32>(threshold));
}
const LIVE_ORIENTATION_FLOOR:f32=0.18;
struct OrientationTrial {
 coeff:vec4<f32>,
 err:f32,
 rest:f32,
 well_formed:bool,
 valid:bool,
};
fn orientation_trial(i:u32,quantized:bool,alpha:f32)->OrientationTrial{
 let ids=orientation_cells[i];
 if(i>=arrayLength(&orientation_materials)||any(ids>=vec4<u32>(arrayLength(&candidate)))||
    any(ids>=vec4<u32>(arrayLength(&update_in)))||
    ids.x==ids.y||ids.x==ids.z||ids.x==ids.w||ids.y==ids.z||ids.y==ids.w||ids.z==ids.w){
   return OrientationTrial(vec4<f32>(0.0),0.0,0.0,false,false);
 }
 let p=candidate[ids.x].xyz;
 let a=candidate[ids.y].xyz-p;let b=candidate[ids.z].xyz-p;let c=candidate[ids.w].xyz-p;
 var dp=update_in[ids.x].xyz;
 var dy=update_in[ids.y].xyz;
 var dz=update_in[ids.z].xyz;
 var dw=update_in[ids.w].xyz;
 if(quantized){
   dp=(p+alpha*dp)-p;
   let py=candidate[ids.y].xyz;let pz=candidate[ids.z].xyz;let pw=candidate[ids.w].xyz;
   dy=(py+alpha*dy)-py;dz=(pz+alpha*dz)-pz;dw=(pw+alpha*dw)-pw;
 }
 let da=dy-dp;let db=dz-dp;let dc=dw-dp;
 let rest=6.0*orientation_materials[i].x;
 if(!(orient_finite(p)&&orient_finite(a)&&orient_finite(b)&&orient_finite(c)&&
      orient_finite(dp)&&orient_finite(da)&&orient_finite(db)&&orient_finite(dc)&&rest>0.0&&rest<512.0)){
   return OrientationTrial(vec4<f32>(0.0),0.0,rest,false,false);
 }
 let coeff=vec4<f32>(orient_det(a,b,c),
   orient_det(da,b,c)+orient_det(a,db,c)+orient_det(a,b,dc),
   orient_det(da,db,c)+orient_det(da,b,dc)+orient_det(a,db,dc),
   orient_det(da,db,dc));
 let scale=max(max(length(a)+length(da),length(b)+length(db)),length(c)+length(dc));
 let extent=length(p)+scale+length(dp)+1.0e-8;
 let err=0.0001220703125*max(scale*scale*extent,1.0e-30);
 let well_formed=all(abs(coeff)<=vec4<f32>(512.0))&&err>0.0&&err<=512.0;
 let valid=well_formed&&coeff.x>2.0*err;
 return OrientationTrial(coeff,err,rest,well_formed,valid);
}
fn orient_monotone(c:vec4<f32>,t:f32,err:f32)->bool{
 let x=2.0*c.z*t;let y=3.0*c.w*t*t;
 return all(vec3<f32>(c.y,c.y+x*0.5,c.y+x+y)>=vec3<f32>(4.0*err));
}
fn orientation_allowed(tr:OrientationTrial,t:f32,recovery:bool)->bool{
 let threshold=LIVE_ORIENTATION_FLOOR*tr.rest+tr.err;
 if(tr.coeff.x>=threshold){return orient_prefix(tr.coeff,t,threshold);}
 return recovery&&orient_monotone(tr.coeff,t,tr.err);
}
fn orientation_scaled_allowed(tr:OrientationTrial,recovery:bool)->bool{
 if(!tr.valid){return false;}
 var allowed=orientation_allowed(tr,1.0,recovery);
 if(tr.coeff.x<LIVE_ORIENTATION_FLOOR*tr.rest+tr.err){
   allowed=allowed&&(tr.coeff.y+tr.coeff.z+tr.coeff.w>=4.0*tr.err);
 }
 return allowed;
}
fn orientation_note_limit(i:u32,uncertain:bool){
 atomicAdd(&orientation_status[3],1u);
 atomicMin(&orientation_status[6],i);
 if(uncertain){atomicAdd(&orientation_status[7],1u);}
}
fn orientation_reduce_trial(i:u32,recovery:bool){
 if(i>=arrayLength(&orientation_cells)){return;}
 // The actual current geometry must be assessed WITHOUT any unaccepted
 // displacement scale. A large finite proposal cannot poison valid current J.
 let current_trial=orientation_trial(i,true,0.0);
 if(!current_trial.well_formed||current_trial.coeff.x< -2.0*current_trial.err){
   atomicStore(&orientation_status[2],1u);return;
 }
 if(!current_trial.valid){
   atomicMin(&orientation_status[0],0u);orientation_note_limit(i,true);return;
 }
 let full=orientation_trial(i,true,1.0);
 if(orientation_scaled_allowed(full,recovery)){return;}
 var lo=0.0;var hi=1.0;
 for(var k=0u;k<18u;k++){
  let mid=0.5*(lo+hi);
  let scaled=orientation_trial(i,true,mid);
  if(orientation_scaled_allowed(scaled,recovery)){lo=mid;}else{hi=mid;}
 }
 // Retreat from a numerically tight bracket; the final global-alpha pass
 // must still prove this exact quantized endpoint, including every tet.
 atomicMin(&orientation_status[0],bitcast<u32>(max(0.0,lo-0.000244140625)));
 orientation_note_limit(i,!full.valid);
}
@compute @workgroup_size(64)
fn orientation_reduce(@builtin(global_invocation_id) gid:vec3<u32>){orientation_reduce_trial(gid.x,false);}
@compute @workgroup_size(64)
fn orientation_reduce_recovery(@builtin(global_invocation_id) gid:vec3<u32>){orientation_reduce_trial(gid.x,true);}
fn orientation_verify_trial(i:u32,recovery:bool){
 if(i>=arrayLength(&orientation_cells)){return;}
 let alpha=bitcast<f32>(atomicLoad(&orientation_status[0]));
 if(alpha==0.0){return;}
 let tr=orientation_trial(i,true,alpha);
 // Initial-state validity was classified separately at alpha=0 above.
 // Quantized trial uncertainty holds THIS proposal, not the whole frame.
 if(!orientation_scaled_allowed(tr,recovery)){
   atomicMin(&orientation_status[0],0u);orientation_note_limit(i,!tr.valid);
 }
}
@compute @workgroup_size(64)
fn orientation_verify(@builtin(global_invocation_id) gid:vec3<u32>){orientation_verify_trial(gid.x,false);}
@compute @workgroup_size(64)
fn orientation_verify_recovery(@builtin(global_invocation_id) gid:vec3<u32>){orientation_verify_trial(gid.x,true);}
fn proven_alpha()->f32{
 if(atomicLoad(&orientation_status[1])!=0u||atomicLoad(&orientation_status[2])!=0u){return 0.0;}
 return bitcast<f32>(atomicLoad(&orientation_status[0]));
}
@compute @workgroup_size(1)
fn orientation_record_actual(){
 let alpha=proven_alpha();
 atomicMin(&orientation_status[4],bitcast<u32>(alpha));
 if(alpha==0.0){atomicAdd(&orientation_status[5],1u);}
}
@compute @workgroup_size(64)
fn dat_apply_pred_proven(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if(i>=dat.num_verts){return;}
 if(atomicLoad(&orientation_status[1])!=0u||atomicLoad(&orientation_status[2])!=0u){return;}
 let cur=candidate[i];candidate[i]=vec4<f32>(cur.xyz+proven_alpha()*update_in[i].xyz,cur.w);
}
@compute @workgroup_size(64)
fn dat_apply_and_accept_proven(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if(i>=dat.num_verts){return;}
 if(atomicLoad(&orientation_status[1])!=0u||atomicLoad(&orientation_status[2])!=0u||proven_alpha()==0.0){return;}
 let cur=candidate[i];let next=cur.xyz+proven_alpha()*update_in[i].xyz;
 candidate[i]=vec4<f32>(next,cur.w);last_grad[i]=raw_grad[i];last_update[i]=vec4<f32>(next-cur.xyz,0.0);
}
@compute @workgroup_size(1)
fn dat_commit_scale_proven(){
 if(atomicLoad(&orientation_status[1])==0u&&atomicLoad(&orientation_status[2])==0u&&proven_alpha()>0.0){log_scale[0]=log_scale[1];}
}
