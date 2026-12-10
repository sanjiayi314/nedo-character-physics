import * as THREE from 'three';

const TARGET_SUB_DT = 1.0 / 480.0;
const MIN_SUBSTEPS = 4;
const MAX_SUBSTEPS = 10;
const MAX_DT = 1.0 / 45.0;
const MAX_STEP_DISP = 0.014;
const MAX_STEP_SQ = MAX_STEP_DISP * MAX_STEP_DISP;
const MAX_NODE_SPEED = 4.2;
const NODE_RADIUS = 0.011;
const DRAG_SIGMA = 0.048;
const MAX_DRAG_PULL = 0.068;
const STERNUM_MARGIN = 0.0020;
const RIBCAGE_BACK_MARGIN = 0.004;
const MAX_BIND_DIST = 0.015;
const TISSUE_DENSITY = 920.0;
const NEAR_BODY_K = 6;
const CONTACT_PREV_SYNC = 0.90;

const COLOR_IDLE = new THREE.Color(0xd8b26e);
const COLOR_ARM_CONTACT = new THREE.Color(0xff9d3b);
const COLOR_MUTUAL_CONTACT = new THREE.Color(0xff749c);

// Calibrated to realistic 2.8-5.5 Hz underdamped soft-tissue modes with spine-relative damping
// + Rayleigh internal edge-velocity damping (kills high-freq mesh shiver while keeping whole-bust inertia lively!)
const PRESETS = {
  SOFT_4KPA: { id: 'SOFT_4KPA', kpa: 4.0, edgeCompliance: 7.40e-3, volCompliance: 1.5e-6, relDamping: 1.35, edgeVelDamp: 0.14, gravityScale: 0.82 },
  MEDIUM_8KPA: { id: 'MEDIUM_8KPA', kpa: 8.0, edgeCompliance: 4.60e-3, volCompliance: 1.0e-6, relDamping: 1.85, edgeVelDamp: 0.16, gravityScale: 0.72 },
  FIRM_13KPA: { id: 'FIRM_13KPA', kpa: 13.5, edgeCompliance: 2.75e-3, volCompliance: 7.0e-7, relDamping: 2.35, edgeVelDamp: 0.18, gravityScale: 0.62 },
  FIRM_15KPA: { id: 'FIRM_15KPA', kpa: 15.0, edgeCompliance: 1.55e-3, volCompliance: 4.5e-7, relDamping: 2.95, edgeVelDamp: 0.20, gravityScale: 0.50 },
};

const KPA_ANCHORS = [
  { kpa: 1.0, edgeCompliance: 1.05e-2, volCompliance: 2.0e-6, relDamping: 1.05, edgeVelDamp: 0.12, gravityScale: 0.90 },
  PRESETS.SOFT_4KPA,
  PRESETS.MEDIUM_8KPA,
  PRESETS.FIRM_13KPA,
  PRESETS.FIRM_15KPA,
  { kpa: 30.0, edgeCompliance: 6.00e-4, volCompliance: 2.5e-7, relDamping: 3.80, edgeVelDamp: 0.24, gravityScale: 0.32 },
];

function interpolateTetParamsForKpa(rawKpa) {
  const kpa = clamp(Number(rawKpa) || 13.5, 1.0, 30.0);
  let lo = KPA_ANCHORS[0];
  let hi = KPA_ANCHORS[KPA_ANCHORS.length - 1];
  for (let i = 0; i < KPA_ANCHORS.length - 1; i++) {
    if (kpa >= KPA_ANCHORS[i].kpa && kpa <= KPA_ANCHORS[i + 1].kpa) {
      lo = KPA_ANCHORS[i];
      hi = KPA_ANCHORS[i + 1];
      break;
    }
  }
  const span = Math.max(1e-6, hi.kpa - lo.kpa);
  const t = clamp((kpa - lo.kpa) / span, 0.0, 1.0);
  const lerp = (a, b) => a + (b - a) * t;
  return {
    id: `CUSTOM_${kpa.toFixed(1)}KPA`,
    kpa,
    edgeCompliance: Math.exp(lerp(Math.log(lo.edgeCompliance), Math.log(hi.edgeCompliance))),
    volCompliance: Math.exp(lerp(Math.log(lo.volCompliance), Math.log(hi.volCompliance))),
    relDamping: lerp(lo.relDamping, hi.relDamping),
    edgeVelDamp: lerp(lo.edgeVelDamp, hi.edgeVelDamp),
    gravityScale: lerp(lo.gravityScale, hi.gravityScale),
  };
}

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const smoothstep = (e0, e1, x) => {
  const t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
};

function addClamped(pos, i3, dx, dy, dz) {
  const mSq = dx * dx + dy * dy + dz * dz;
  if (mSq > MAX_STEP_SQ) {
    const s = MAX_STEP_DISP / Math.sqrt(mSq);
    dx *= s; dy *= s; dz *= s;
  }
  pos[i3] += dx; pos[i3 + 1] += dy; pos[i3 + 2] += dz;
}

function buildTetSpatialData(restWorld, tets, tetCount) {
  const invM = new Float32Array(tetCount * 9);
  const aabb = new Float32Array(tetCount * 6);
  for (let t = 0; t < tetCount; t++) {
    const t4 = t * 4, b6 = t * 6, o = t * 9;
    const i0 = tets[t4] * 3, i1 = tets[t4 + 1] * 3, i2 = tets[t4 + 2] * 3, i3 = tets[t4 + 3] * 3;
    const x0 = restWorld[i0], y0 = restWorld[i0 + 1], z0 = restWorld[i0 + 2];
    const x1 = restWorld[i1], y1 = restWorld[i1 + 1], z1 = restWorld[i1 + 2];
    const x2 = restWorld[i2], y2 = restWorld[i2 + 1], z2 = restWorld[i2 + 2];
    const x3 = restWorld[i3], y3 = restWorld[i3 + 1], z3 = restWorld[i3 + 2];
    aabb[b6] = Math.min(x0, x1, x2, x3); aabb[b6 + 1] = Math.max(x0, x1, x2, x3);
    aabb[b6 + 2] = Math.min(y0, y1, y2, y3); aabb[b6 + 3] = Math.max(y0, y1, y2, y3);
    aabb[b6 + 4] = Math.min(z0, z1, z2, z3); aabb[b6 + 5] = Math.max(z0, z1, z2, z3);

    const a00 = x1 - x0, a01 = x2 - x0, a02 = x3 - x0;
    const a10 = y1 - y0, a11 = y2 - y0, a12 = y3 - y0;
    const a20 = z1 - z0, a21 = z2 - z0, a22 = z3 - z0;
    const c00 = a11 * a22 - a12 * a21, c01 = a12 * a20 - a10 * a22, c02 = a10 * a21 - a11 * a20;
    const det = a00 * c00 + a01 * c01 + a02 * c02;
    if (Math.abs(det) > 1e-14) {
      const id = 1.0 / det;
      invM[o] = c00 * id; invM[o + 1] = (a02 * a21 - a01 * a22) * id; invM[o + 2] = (a01 * a12 - a02 * a11) * id;
      invM[o + 3] = c01 * id; invM[o + 4] = (a00 * a22 - a02 * a20) * id; invM[o + 5] = (a02 * a10 - a00 * a12) * id;
      invM[o + 6] = c02 * id; invM[o + 7] = (a01 * a20 - a00 * a21) * id; invM[o + 8] = (a00 * a11 - a01 * a10) * id;
    }
  }
  return { invM, aabb };
}

function findTetBarycentric(cage, px, py, pz, maxDist, out) {
  const { restWorld, tets, tetCount, tetInvM, tetAabb } = cage;
  const eps = 1e-4;
  let bestDistSq = maxDist * maxDist, bestT = -1, bb0 = 0, bb1 = 0, bb2 = 0, bb3 = 0;

  for (let t = 0; t < tetCount; t++) {
    const b6 = t * 6;
    if (
      px < tetAabb[b6] - maxDist || px > tetAabb[b6 + 1] + maxDist ||
      py < tetAabb[b6 + 2] - maxDist || py > tetAabb[b6 + 3] + maxDist ||
      pz < tetAabb[b6 + 4] - maxDist || pz > tetAabb[b6 + 5] + maxDist
    ) continue;

    const t4 = t * 4, o = t * 9;
    const i0 = tets[t4] * 3, i1 = tets[t4 + 1] * 3, i2 = tets[t4 + 2] * 3, i3 = tets[t4 + 3] * 3;
    const dx = px - restWorld[i0], dy = py - restWorld[i0 + 1], dz = pz - restWorld[i0 + 2];
    const b1 = tetInvM[o] * dx + tetInvM[o + 1] * dy + tetInvM[o + 2] * dz;
    const b2 = tetInvM[o + 3] * dx + tetInvM[o + 4] * dy + tetInvM[o + 5] * dz;
    const b3 = tetInvM[o + 6] * dx + tetInvM[o + 7] * dy + tetInvM[o + 8] * dz;
    const b0 = 1.0 - b1 - b2 - b3;

    const c0 = b0 > 0 ? b0 : 0, c1 = b1 > 0 ? b1 : 0, c2 = b2 > 0 ? b2 : 0, c3 = b3 > 0 ? b3 : 0;
    const sum = c0 + c1 + c2 + c3;
    if (sum <= 1e-8) continue;
    const invS = 1.0 / sum;
    const n0 = c0 * invS, n1 = c1 * invS, n2 = c2 * invS, n3 = c3 * invS;

    if (b0 >= -eps && b1 >= -eps && b2 >= -eps && b3 >= -eps) {
      out.tetIdx = t; out.b0 = n0; out.b1 = n1; out.b2 = n2; out.b3 = n3; out.dist = 0.0;
      return true;
    }
    const qx = n0 * restWorld[i0] + n1 * restWorld[i1] + n2 * restWorld[i2] + n3 * restWorld[i3];
    const qy = n0 * restWorld[i0 + 1] + n1 * restWorld[i1 + 1] + n2 * restWorld[i2 + 1] + n3 * restWorld[i3 + 1];
    const qz = n0 * restWorld[i0 + 2] + n1 * restWorld[i1 + 2] + n2 * restWorld[i2 + 2] + n3 * restWorld[i3 + 2];
    const dSq = (px - qx) * (px - qx) + (py - qy) * (py - qy) + (pz - qz) * (pz - qz);
    if (dSq < bestDistSq) { bestDistSq = dSq; bestT = t; bb0 = n0; bb1 = n1; bb2 = n2; bb3 = n3; }
  }
  if (bestT < 0) return false;
  out.tetIdx = bestT; out.b0 = bb0; out.b1 = bb1; out.b2 = bb2; out.b3 = bb3; out.dist = Math.sqrt(bestDistSq);
  return true;
}

function buildUniqueSurfaceEdges(tris) {
  const seen = new Set(), out = [];
  for (let i = 0; i < tris.length; i += 3) {
    const a = tris[i], b = tris[i + 1], c = tris[i + 2];
    for (let k = 0; k < 3; k++) {
      const p = k === 0 ? a : (k === 1 ? b : c);
      const q = k === 0 ? b : (k === 1 ? c : a);
      const u = p < q ? p : q, v = p < q ? q : p, key = (u << 16) | v;
      if (!seen.has(key)) { seen.add(key); out.push(u, v); }
    }
  }
  return new Uint16Array(out);
}

export class VolumetricTetSoftBody {
  constructor(rootObject, rigMeta, softTets, spineBone, spineRestWorldMat) {
    if (!softTets?.left || !softTets?.right) {
      throw new Error('VolumetricTetSoftBody requires softTets with left and right cages');
    }
    this._root = rootObject || null;
    this._rigMeta = rigMeta || {};
    this._spineBone = spineBone || null;
    this._sternumX = Number.isFinite(softTets.sternumX) ? softTets.sternumX : 0.0;
    // Two-way live bodice cloth -> soft-body feedback state (smoothly low-pass filtered)
    this._clothActive = false;
    this._clothReactionL = new THREE.Vector3();
    this._clothReactionR = new THREE.Vector3();
    this._clothCoupledVerts = 0;
    this._preset = PRESETS.FIRM_13KPA;
    this._gravityEnabled = true;
    this._lastSdt = TARGET_SUB_DT;

    if (this._root) this._root.updateMatrixWorld(true);
    this._spineRestWorldMat = new THREE.Matrix4();
    if (spineRestWorldMat?.isMatrix4) this._spineRestWorldMat.copy(spineRestWorldMat);
    else if (this._spineBone) this._spineRestWorldMat.copy(this._spineBone.matrixWorld);
    this._invSpineRestWorldMat = this._spineRestWorldMat.clone().invert();

    // Scratch math objects (zero allocations inside step/evaluate)
    this._prevP = new THREE.Vector3(); this._prevQ = new THREE.Quaternion(); this._prevS = new THREE.Vector3(1, 1, 1);
    this._currP = new THREE.Vector3(); this._currQ = new THREE.Quaternion(); this._currS = new THREE.Vector3(1, 1, 1);
    this._subP = new THREE.Vector3(); this._subQ = new THREE.Quaternion(); this._subS = new THREE.Vector3(1, 1, 1);
    this._subSpineMat = new THREE.Matrix4(); this._prevSubSpineMat = new THREE.Matrix4();
    this._subDeltaMat = new THREE.Matrix4(); this._subInvDeltaMat = new THREE.Matrix4();
    this._spineDeltaMat = new THREE.Matrix4(); this._spineInvMat = new THREE.Matrix4(); this._invSpineDeltaMat = new THREE.Matrix4();
    this._qSpineDelta = new THREE.Quaternion(); this._invQSpineDelta = new THREE.Quaternion();
    this._qTmp = new THREE.Quaternion(); this._mRot = new THREE.Matrix4();
    this._tmpP = new THREE.Vector3(); this._tmpS = new THREE.Vector3();
    this._lastDragSeq = null; this._lastDragSide = null;
    this._dragGrabWorld = new THREE.Vector3(); this._dragPull = new THREE.Vector3();
    // Substep capsule interpolation buffers (prevents 1-frame step impulses on arm<->bust contact)
    this._maxCaps = 16;
    this._prevCapBuf = new Float32Array(this._maxCaps * 7);
    this._currCapBuf = new Float32Array(this._maxCaps * 7);
    this._subCapList = Array.from({ length: this._maxCaps }, () => ({ ax: 0, ay: 0, az: 0, bx: 0, by: 0, bz: 0, radius: 0 }));
    this._hasPrevCaps = false;
    this._prevCapCount = 0;

    this.left = this._buildCage(softTets.left, 'left');
    this.right = this._buildCage(softTets.right, 'right');
    this._cages = [this.left, this.right];
    this._tetCountTotal = this.left.tetCount + this.right.tetCount;
    this._buildMedialPairs();

    this._bodyBindings = [];
    this._totalBodyBustVerts = 0;
    this._bodyRestWorldPos = new Float32Array(0);
    this._liveBodyWorldPos = new Float32Array(0);
    this._liveBodyWorldNorm = new Float32Array(0);
    if (this._root) this._bindBodyMeshes(this._root, this._rigMeta);

    this.debugGroup = this._buildDebugGroup();
    this._telemetry = {
      bustContactL: false, bustContactR: false, bustMutualContact: false, bustDispMm: 0.0,
      tetCount: this._tetCountTotal,
      leftCenterWorld: new THREE.Vector3(...this.left.centerRest),
      rightCenterWorld: new THREE.Vector3(...this.right.centerRest),
      leftRadius: this.left.radius, rightRadius: this.right.radius,
    };

    this._spineRestWorldMat.decompose(this._prevP, this._prevQ, this._prevS);
    this._hasPrevSpine = true;
  }

  _buildCage(raw, side) {
    const restWorld = new Float32Array(raw.nodes), nodeCount = Math.floor(restWorld.length / 3);
    const restInSpine = new Float32Array(nodeCount * 3), pinMask = new Uint8Array(raw.pinMask);
    const edges = new Uint16Array(raw.edges), restLengths = new Float32Array(raw.restLengths);
    const tets = new Uint16Array(raw.tets), restVolumes = new Float32Array(raw.restVolumes);
    const surfaceNodes = new Uint16Array(raw.surfaceNodes), medialNodes = new Uint16Array(raw.medialNodes);
    const surfaceTriangles = new Uint16Array(raw.surfaceTriangles);
    const ribcageZ = Number.isFinite(raw.ribcageZ) ? raw.ribcageZ : 0.0915;
    const centerRest = new Float32Array(raw.centerRest || [side === 'left' ? 0.0788 : -0.0788, 1.2944, 0.1433]);
    const radius = Number.isFinite(raw.radius) ? raw.radius : 0.068;

    const im = this._invSpineRestWorldMat.elements;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity, maxAbsX = 0;
    for (let i = 0; i < nodeCount; i++) {
      const i3 = i * 3, x = restWorld[i3], y = restWorld[i3 + 1], z = restWorld[i3 + 2];
      restInSpine[i3] = im[0] * x + im[4] * y + im[8] * z + im[12];
      restInSpine[i3 + 1] = im[1] * x + im[5] * y + im[9] * z + im[13];
      restInSpine[i3 + 2] = im[2] * x + im[6] * y + im[10] * z + im[14];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      if (Math.abs(x) > maxAbsX) maxAbsX = Math.abs(x);
    }

    const tetCount = restVolumes.length, mass = new Float32Array(nodeCount);
    for (let t = 0; t < tetCount; t++) {
      const qm = Math.max(1e-8, restVolumes[t]) * TISSUE_DENSITY * 0.25, t4 = t * 4;
      mass[tets[t4]] += qm; mass[tets[t4 + 1]] += qm; mass[tets[t4 + 2]] += qm; mass[tets[t4 + 3]] += qm;
    }
    let avgM = 0, freeCount = 0;
    for (let i = 0; i < nodeCount; i++) if (!pinMask[i]) { avgM += mass[i]; freeCount++; }
    avgM = freeCount > 0 ? avgM / freeCount : 0.025;

    const invMass = new Float32Array(nodeCount), freeIdx = [], pinIdx = [], frontIdx = [];
    for (let i = 0; i < nodeCount; i++) {
      if (pinMask[i]) { invMass[i] = 0.0; pinIdx.push(i); }
      else { invMass[i] = 1.0 / clamp(mass[i], avgM * 0.45, avgM * 2.2); freeIdx.push(i); }
    }
    for (let s = 0; s < surfaceNodes.length; s++) {
      const idx = surfaceNodes[s];
      if (!pinMask[idx] && restWorld[idx * 3 + 2] > ribcageZ + 0.020) frontIdx.push(idx);
    }

    // Smooth distance-from-ribcage-pin-layer weights so soft impulses swing the front dome organically
    // with zero shear shock or tetrahedral inversion near the pinned chest wall
    const impulseWeights = new Float32Array(nodeCount);
    const zSpan = Math.max(0.025, maxZ - ribcageZ);
    const pinCount = pinIdx.length;
    const minPinDist = new Float32Array(nodeCount);
    let maxPinDist = 0.0;
    for (let k = 0; k < freeIdx.length; k++) {
      const i = freeIdx[k];
      const i3 = i * 3;
      const fx = restWorld[i3], fy = restWorld[i3 + 1], fz = restWorld[i3 + 2];
      let bestSq = Infinity;
      for (let p = 0; p < pinCount; p++) {
        const p3 = pinIdx[p] * 3;
        const dx = fx - restWorld[p3], dy = fy - restWorld[p3 + 1], dz = fz - restWorld[p3 + 2];
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq < bestSq) bestSq = dSq;
      }
      const d = Number.isFinite(bestSq) ? Math.sqrt(bestSq) : Math.max(0.0, fz - ribcageZ);
      minPinDist[i] = d;
      if (d > maxPinDist) maxPinDist = d;
    }
    const distScale = Math.max(0.025, maxPinDist * 0.88);
    for (let k = 0; k < freeIdx.length; k++) {
      const i = freeIdx[k];
      const zNorm = clamp((restWorld[i * 3 + 2] - ribcageZ) / zSpan, 0.0, 1.0);
      const wZ = smoothstep(0.0, 0.92, zNorm);
      const wD = smoothstep(0.0, distScale, minPinDist[i]);
      impulseWeights[i] = 0.12 * wZ + 0.88 * Math.sqrt(wZ * wD);
    }

    const { invM: tetInvM, aabb: tetAabb } = buildTetSpatialData(restWorld, tets, tetCount);
    const cage = {
      side, nodeCount, tetCount, edgeCount: restLengths.length,
      pos: new Float32Array(restWorld), prevPos: new Float32Array(restWorld), vel: new Float32Array(nodeCount * 3),
      restWorld, restInSpine, pinMask, invMass, impulseWeights,
      freeNodes: new Uint16Array(freeIdx), pinnedNodes: new Uint16Array(pinIdx),
      edges, restLengths, tets, restVolumes, surfaceNodes, medialNodes, surfaceTriangles,
      frontSurfaceNodes: new Uint16Array(frontIdx), surfaceEdges: buildUniqueSurfaceEdges(surfaceTriangles),
      ribcageZ, centerRest, radius, minX, maxX, minY, maxY, minZ, maxZ, maxAbsX,
      tetInvM, tetAabb, dragWeights: new Float32Array(nodeCount), dragAnchorLocal: new Float32Array(nodeCount * 3),
      centerTet: -1, centerBary: new Float32Array(4), debugLine: null,
    };
    const hit = { tetIdx: -1, b0: 0, b1: 0, b2: 0, b3: 0, dist: 0 };
    if (findTetBarycentric(cage, centerRest[0], centerRest[1], centerRest[2], 0.05, hit)) {
      cage.centerTet = hit.tetIdx; cage.centerBary.set([hit.b0, hit.b1, hit.b2, hit.b3]);
    }
    return cage;
  }

  _buildMedialPairs() {
    const mL = this.left.medialNodes, mR = this.right.medialNodes;
    const rL = this.left.restWorld, rR = this.right.restWorld, pL = this.left.pinMask, pR = this.right.pinMask;
    const listL = [], listR = [], listTgt = [];
    for (let a = 0; a < mL.length; a++) {
      const iL = mL[a], lx = rL[iL * 3], ly = rL[iL * 3 + 1], lz = rL[iL * 3 + 2];
      for (let b = 0; b < mR.length; b++) {
        const iR = mR[b];
        if (pL[iL] && pR[iR]) continue;
        const d0 = Math.hypot(lx - rR[iR * 3], ly - rR[iR * 3 + 1], lz - rR[iR * 3 + 2]);
        if (d0 < 0.045) { listL.push(iL); listR.push(iR); listTgt.push(Math.min(0.022, d0 * 0.96)); }
      }
    }
    this._medialPairCount = listL.length;
    this._medialPairL = new Uint16Array(listL);
    this._medialPairR = new Uint16Array(listR);
    this._medialTargetDist = new Float32Array(listTgt);
  }

  _queryTetPoint(wx, wy, wz, isExternal, hit) {
    const isLeft = wx >= this._sternumX, cage = isLeft ? this.left : this.right;
    const zMin = isExternal ? cage.ribcageZ : (cage.ribcageZ - 0.004);
    if (
      wz <= zMin || wx < cage.minX - MAX_BIND_DIST || wx > cage.maxX + MAX_BIND_DIST ||
      wy < cage.minY - MAX_BIND_DIST || wy > cage.maxY + MAX_BIND_DIST || wz > cage.maxZ + MAX_BIND_DIST
    ) return 0.0;
    if (!findTetBarycentric(cage, wx, wy, wz, MAX_BIND_DIST, hit)) return 0.0;
    const wZ = smoothstep(cage.ribcageZ, cage.ribcageZ + 0.030, wz);
    const wNear = smoothstep(0.0, 0.012, Math.max(0.0, MAX_BIND_DIST - hit.dist));
    const wY = smoothstep(0.0, 0.025, wy - cage.minY) * smoothstep(0.0, 0.032, cage.maxY - wy);
    const wX = smoothstep(0.0, 0.014, cage.maxAbsX - Math.abs(wx)) *
      (isExternal ? 1.0 : smoothstep(0.0005, 0.0050, Math.abs(wx - this._sternumX)));
    hit.sideIdx = isLeft ? 0 : 1;
    return wZ * wNear * wY * wX;
  }

  _bindBodyMeshes(rootObject, rigMeta) {
    const bodyName = rigMeta?.mesh_names?.body || 'Body', meshes = [];
    rootObject.traverse((obj) => {
      if (!obj?.isMesh || !obj.geometry?.attributes?.position) return;
      const nm = obj.name || '';
      if (nm === bodyName || nm.startsWith(bodyName) || nm.startsWith('Body')) meshes.push(obj);
    });

    const hit = { tetIdx: -1, b0: 0, b1: 0, b2: 0, b3: 0, dist: 0, sideIdx: 0 };
    const tmpP = new THREE.Vector3(), tmpQ = new THREE.Quaternion(), tmpS = new THREE.Vector3();
    const allRestWorld = [];
    let globalOffset = 0;

    for (let mi = 0; mi < meshes.length; mi++) {
      const mesh = meshes[mi], geo = mesh.geometry, posAttr = geo.attributes.position;
      if (!geo.attributes.normal) geo.computeVertexNormals();
      const normAttr = geo.attributes.normal;
      posAttr.setUsage(THREE.DynamicDrawUsage); normAttr.setUsage(THREE.DynamicDrawUsage);
      mesh.updateMatrixWorld(true);
      mesh.matrixWorld.decompose(tmpP, tmpQ, tmpS);
      const scaleAvg = (Math.abs(tmpS.x) + Math.abs(tmpS.y) + Math.abs(tmpS.z)) / 3.0;
      const invScale = scaleAvg > 1e-6 ? 1.0 / scaleAvg : 1.0;
      const bodyRestQuat = tmpQ.clone(), invBodyRestQuat = tmpQ.clone().invert(), mw = mesh.matrixWorld.elements;
      const restBindPos = new Float32Array(posAttr.array), restBindNorm = new Float32Array(normAttr.array);
      const vertCount = posAttr.count, activeFlag = new Uint8Array(vertCount);
      const idxList = [], sideList = [], tetList = [], baryList = [], weightList = [], restWorldList = [];

      for (let v = 0; v < vertCount; v++) {
        const v3 = v * 3, bx = restBindPos[v3], by = restBindPos[v3 + 1], bz = restBindPos[v3 + 2];
        const wx = mw[0] * bx + mw[4] * by + mw[8] * bz + mw[12];
        const wy = mw[1] * bx + mw[5] * by + mw[9] * bz + mw[13];
        const wz = mw[2] * bx + mw[6] * by + mw[10] * bz + mw[14];
        const wSoft = this._queryTetPoint(wx, wy, wz, false, hit);
        if (wSoft <= 1e-4) continue;
        activeFlag[v] = 1;
        idxList.push(v); sideList.push(hit.sideIdx); tetList.push(hit.tetIdx);
        baryList.push(hit.b0, hit.b1, hit.b2, hit.b3); weightList.push(wSoft);
        restWorldList.push(wx, wy, wz); allRestWorld.push(wx, wy, wz);
      }
      if (idxList.length === 0) continue;

      const indexArr = geo.index ? geo.index.array : null;
      const triTotal = indexArr ? Math.floor(indexArr.length / 3) : Math.floor(vertCount / 3);
      const ring1Flag = new Uint8Array(activeFlag);
      for (let t = 0; t < triTotal; t++) {
        const t3 = t * 3, a = indexArr ? indexArr[t3] : t3, b = indexArr ? indexArr[t3 + 1] : t3 + 1, c = indexArr ? indexArr[t3 + 2] : t3 + 2;
        if (activeFlag[a] || activeFlag[b] || activeFlag[c]) { ring1Flag[a] = 1; ring1Flag[b] = 1; ring1Flag[c] = 1; }
      }

      const ring1Verts = [], vertToNormSlot = new Int32Array(vertCount).fill(-1), posKeyToSlot = new Map();
      let normSlots = 0;
      for (let v = 0; v < vertCount; v++) {
        if (!ring1Flag[v]) continue;
        ring1Verts.push(v);
        const v3 = v * 3;
        const key = `${Math.round(restBindPos[v3] * 1e4)},${Math.round(restBindPos[v3 + 1] * 1e4)},${Math.round(restBindPos[v3 + 2] * 1e4)}`;
        let slot = posKeyToSlot.get(key);
        if (slot === undefined) { slot = normSlots++; posKeyToSlot.set(key, slot); }
        vertToNormSlot[v] = slot;
      }

      const adjTris = [];
      for (let t = 0; t < triTotal; t++) {
        const t3 = t * 3, a = indexArr ? indexArr[t3] : t3, b = indexArr ? indexArr[t3 + 1] : t3 + 1, c = indexArr ? indexArr[t3 + 2] : t3 + 2;
        if (ring1Flag[a] || ring1Flag[b] || ring1Flag[c]) adjTris.push(a, b, c);
      }
      this._bodyBindings.push({
        mesh, posAttr, normAttr, restBindPos, restBindNorm, bodyRestQuat, invBodyRestQuat,
        invBodyWorldScale: invScale, globalOffset, count: idxList.length,
        indices: new Uint32Array(idxList), side: new Uint8Array(sideList), tetIdx: new Uint16Array(tetList),
        bary: new Float32Array(baryList), weights: new Float32Array(weightList), restWorld: new Float32Array(restWorldList),
        ring1Verts: new Uint32Array(ring1Verts), ring1NormSlots: Int32Array.from(ring1Verts, (v) => vertToNormSlot[v]),
        vertToNormSlot, adjTris: new Uint32Array(adjTris), normAccum: new Float32Array(normSlots * 3),
      });
      globalOffset += idxList.length;
    }

    this._totalBodyBustVerts = globalOffset;
    this._bodyRestWorldPos = new Float32Array(allRestWorld);
    this._liveBodyWorldPos = new Float32Array(allRestWorld);
    this._liveBodyWorldNorm = new Float32Array(globalOffset * 3);
    for (let bi = 0; bi < this._bodyBindings.length; bi++) {
      const b = this._bodyBindings[bi];
      for (let k = 0; k < b.count; k++) {
        const v3 = b.indices[k] * 3, g3 = (b.globalOffset + k) * 3;
        tmpP.set(b.restBindNorm[v3], b.restBindNorm[v3 + 1], b.restBindNorm[v3 + 2]).applyQuaternion(b.bodyRestQuat).normalize();
        this._liveBodyWorldNorm[g3] = tmpP.x; this._liveBodyWorldNorm[g3 + 1] = tmpP.y; this._liveBodyWorldNorm[g3 + 2] = tmpP.z;
      }
    }
  }

  _buildDebugGroup() {
    const group = new THREE.Group();
    group.name = 'VolumetricTetDebug';
    group.visible = false;
    for (let c = 0; c < 2; c++) {
      const cage = this._cages[c];
      const attr = new THREE.BufferAttribute(new Float32Array((cage.surfaceEdges.length >> 1) * 6), 3);
      attr.setUsage(THREE.DynamicDrawUsage);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', attr);
      const lines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: COLOR_IDLE.getHex(), transparent: true, opacity: 0.72 }));
      lines.name = `TetCage_${cage.side}`; lines.frustumCulled = false;
      cage.debugLine = lines;
      group.add(lines);
    }
    this._syncDebugWireframes(false, false, false);
    return group;
  }

  setPreset(presetId) { this._preset = PRESETS[presetId] || PRESETS.FIRM_13KPA; }
  setYoungModulusKpa(kpa) { this._preset = interpolateTetParamsForKpa(kpa); }
  setGravity(enabled) { this._gravityEnabled = Boolean(enabled); }

  setClothCouplingFeedback(active, reactL, reactR, coupledVerts = 0) {
    this._clothActive = Boolean(active);
    this._clothCoupledVerts = Math.max(0, Math.round(Number(coupledVerts) || 0));
    const blend = 0.28;
    if (this._clothActive && reactL && reactR) {
      this._clothReactionL.lerp(reactL, blend);
      this._clothReactionR.lerp(reactR, blend);
    } else {
      this._clothReactionL.multiplyScalar(0.65);
      this._clothReactionR.multiplyScalar(0.65);
    }
  }

  applyGlobalImpulse(vec3) {
    if (!vec3) return;
    let ix = Number(vec3.x), iy = Number(vec3.y), iz = Number(vec3.z);
    if (!Number.isFinite(ix) || !Number.isFinite(iy) || !Number.isFinite(iz)) return;
    const lenSq = ix * ix + iy * iy + iz * iz;
    if (lenSq > 9.0) { const s = 3.0 / Math.sqrt(lenSq); ix *= s; iy *= s; iz *= s; }
    for (let c = 0; c < 2; c++) {
      const { vel, freeNodes } = this._cages[c];
      for (let k = 0; k < freeNodes.length; k++) {
        const i3 = freeNodes[k] * 3;
        vel[i3] += ix; vel[i3 + 1] += iy; vel[i3 + 2] += iz;
      }
    }
  }

  /**
   * Injects a smooth XPBD velocity impulse ONLY into free (non-pinned) soft-body bust tetrahedra
   * by shifting prevPos opposite to v * dt (and keeping vel synchronized for the next substep),
   * weighted smoothly by distance from the ribcage pin layer so the front dome swings & slides
   * organically against hanging cloth with zero instability or tet inversion.
   */
  applySoftImpulse(vx, vy, vz, { asymmetric = false, rightImpulse = null } = {}) {
    const ix = Number(vx), iy = Number(vy), iz = Number(vz);
    if (!Number.isFinite(ix) || !Number.isFinite(iy) || !Number.isFinite(iz)) return false;

    const dtNom = this._lastSdt > 1e-5 ? this._lastSdt : TARGET_SUB_DT;
    const maxKick = 3.4;
    const clampKick = (x, y, z) => {
      const lSq = x * x + y * y + z * z;
      if (lSq > maxKick * maxKick) {
        const sc = maxKick / Math.sqrt(lSq);
        return [x * sc, y * sc, z * sc];
      }
      return [x, y, z];
    };

    const [lx0, ly0, lz0] = clampKick(ix, iy, iz);
    let rx0 = lx0, ry0 = ly0, rz0 = lz0;
    if (asymmetric) {
      if (
        Array.isArray(rightImpulse) &&
        rightImpulse.length === 3 &&
        Number.isFinite(rightImpulse[0]) &&
        Number.isFinite(rightImpulse[1]) &&
        Number.isFinite(rightImpulse[2])
      ) {
        [rx0, ry0, rz0] = clampKick(rightImpulse[0], rightImpulse[1], rightImpulse[2]);
      } else {
        // Left breast receives (vx, vy, vz) upward-outward; right breast receives lateral-inward counter-pulse
        const inSign = ix !== 0 ? Math.sign(ix) : 1.0;
        const inMag = Math.max(Math.abs(ix) * 1.18, Math.abs(iy) * 0.92);
        [rx0, ry0, rz0] = clampKick(inSign * inMag, -iy * 0.24, iz * 0.62);
      }
    }

    const q = this._qSpineDelta && Number.isFinite(this._qSpineDelta.w) ? this._qSpineDelta : null;
    for (let c = 0; c < 2; c++) {
      const { pos, prevPos, vel, freeNodes, impulseWeights } = this._cages[c];
      this._tmpP.set(c === 0 ? lx0 : rx0, c === 0 ? ly0 : ry0, c === 0 ? lz0 : rz0);
      if (q) this._tmpP.applyQuaternion(q);
      const wx = this._tmpP.x, wy = this._tmpP.y, wz = this._tmpP.z;

      for (let k = 0; k < freeNodes.length; k++) {
        const idx = freeNodes[k];
        const w = impulseWeights ? impulseWeights[idx] : 1.0;
        if (w <= 1e-4) continue;
        const i3 = idx * 3;
        const dvx = wx * w, dvy = wy * w, dvz = wz * w;
        // Shift prevPos opposite to v * dt in XPBD and synchronize vel for immediate substep-1 integration
        prevPos[i3] -= dvx * dtNom;
        prevPos[i3 + 1] -= dvy * dtNom;
        prevPos[i3 + 2] -= dvz * dtNom;
        let nvx = vel[i3] + dvx, nvy = vel[i3 + 1] + dvy, nvz = vel[i3 + 2] + dvz;
        const spSq = nvx * nvx + nvy * nvy + nvz * nvz;
        if (spSq > MAX_NODE_SPEED * MAX_NODE_SPEED) {
          const sc = MAX_NODE_SPEED / Math.sqrt(spSq);
          nvx *= sc; nvy *= sc; nvz *= sc;
          prevPos[i3] = pos[i3] - nvx * dtNom;
          prevPos[i3 + 1] = pos[i3 + 1] - nvy * dtNom;
          prevPos[i3 + 2] = pos[i3 + 2] - nvz * dtNom;
        }
        vel[i3] = nvx; vel[i3 + 1] = nvy; vel[i3 + 2] = nvz;
      }
    }
    return true;
  }

  reset(spineWorldMat) {
    const mat = spineWorldMat?.isMatrix4 ? spineWorldMat : (this._spineBone ? this._spineBone.matrixWorld : this._spineRestWorldMat);
    const m = mat.elements;
    mat.decompose(this._prevP, this._prevQ, this._prevS);
    this._hasPrevSpine = true;
    this._spineDeltaMat.multiplyMatrices(mat, this._invSpineRestWorldMat);
    this._invSpineDeltaMat.copy(this._spineDeltaMat).invert();
    this._lastDragSeq = this._lastDragSide = null;
    this._hasPrevCaps = false; this._prevCapCount = 0;

    for (let c = 0; c < 2; c++) {
      const { restInSpine, pos, prevPos, vel, nodeCount } = this._cages[c];
      for (let i = 0; i < nodeCount; i++) {
        const i3 = i * 3, lx = restInSpine[i3], ly = restInSpine[i3 + 1], lz = restInSpine[i3 + 2];
        pos[i3] = prevPos[i3] = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
        pos[i3 + 1] = prevPos[i3 + 1] = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
        pos[i3 + 2] = prevPos[i3 + 2] = m[2] * lx + m[6] * ly + m[10] * lz + m[14];
      }
      vel.fill(0);
    }
    for (let bi = 0; bi < this._bodyBindings.length; bi++) {
      const b = this._bodyBindings[bi];
      b.posAttr.array.set(b.restBindPos); b.normAttr.array.set(b.restBindNorm);
      b.posAttr.needsUpdate = b.normAttr.needsUpdate = true;
    }
    this._telemetry.bustContactL = this._telemetry.bustContactR = this._telemetry.bustMutualContact = false;
    this._telemetry.bustDispMm = 0.0;
    this._updateLiveCenters();
    if (this.debugGroup.visible) this._syncDebugWireframes(false, false, false);
  }

  _prepareDrag(bustDrag) {
    if (!bustDrag?.target || (bustDrag.side !== 'left' && bustDrag.side !== 'right')) {
      this._lastDragSeq = this._lastDragSide = null;
      return null;
    }
    const tx = bustDrag.target.x, ty = bustDrag.target.y, tz = bustDrag.target.z;
    if (!Number.isFinite(tx) || !Number.isFinite(ty) || !Number.isFinite(tz)) return null;
    const cage = bustDrag.side === 'left' ? this.left : this.right;
    const seq = bustDrag.dragSeq !== undefined ? bustDrag.dragSeq : 0;

    if (seq !== this._lastDragSeq || bustDrag.side !== this._lastDragSide) {
      this._lastDragSeq = seq; this._lastDragSide = bustDrag.side;
      const g = bustDrag.grabWorld;
      if (g && Number.isFinite(g.x) && Number.isFinite(g.y) && Number.isFinite(g.z)) this._dragGrabWorld.copy(g);
      else this._dragGrabWorld.copy(bustDrag.side === 'left' ? this._telemetry.leftCenterWorld : this._telemetry.rightCenterWorld);

      const gx = this._dragGrabWorld.x, gy = this._dragGrabWorld.y, gz = this._dragGrabWorld.z;
      const invTwoSigmaSq = 1.0 / (2.0 * DRAG_SIGMA * DRAG_SIGMA), im = this._invSpineDeltaMat.elements;
      const { pos, pinMask, dragWeights, dragAnchorLocal, nodeCount } = cage;
      for (let i = 0; i < nodeCount; i++) {
        if (pinMask[i]) { dragWeights[i] = 0.0; continue; }
        const i3 = i * 3, px = pos[i3], py = pos[i3 + 1], pz = pos[i3 + 2];
        const w = Math.exp(-((px - gx) * (px - gx) + (py - gy) * (py - gy) + (pz - gz) * (pz - gz)) * invTwoSigmaSq);
        dragWeights[i] = w > 0.01 ? w : 0.0;
        dragAnchorLocal[i3] = im[0] * px + im[4] * py + im[8] * pz + im[12];
        dragAnchorLocal[i3 + 1] = im[1] * px + im[5] * py + im[9] * pz + im[13];
        dragAnchorLocal[i3 + 2] = im[2] * px + im[6] * py + im[10] * pz + im[14];
      }
    }
    let dx = tx - this._dragGrabWorld.x, dy = ty - this._dragGrabWorld.y, dz = tz - this._dragGrabWorld.z;
    const lenSq = dx * dx + dy * dy + dz * dz;
    if (lenSq > MAX_DRAG_PULL * MAX_DRAG_PULL) { const s = MAX_DRAG_PULL / Math.sqrt(lenSq); dx *= s; dy *= s; dz *= s; }
    this._dragPull.set(dx, dy, dz);
    return cage;
  }

  step(dt, spineWorldMat, armCapsules, bustDrag) {
    if (!Number.isFinite(dt) || dt <= 0.0) return this._telemetry;
    const clampedDt = dt > MAX_DT ? MAX_DT : dt;
    const substeps = clamp(Math.round(clampedDt / TARGET_SUB_DT), MIN_SUBSTEPS, MAX_SUBSTEPS);
    const sdt = clampedDt / substeps, invSdt = 1.0 / sdt, sdtSq = sdt * sdt;
    this._lastSdt = sdt;
    const currSpineMat = spineWorldMat?.isMatrix4 ? spineWorldMat : (this._spineBone ? this._spineBone.matrixWorld : this._spineRestWorldMat);
    if (!this._hasPrevSpine) { currSpineMat.decompose(this._prevP, this._prevQ, this._prevS); this._hasPrevSpine = true; }
    currSpineMat.decompose(this._currP, this._currQ, this._currS);

    this._spineDeltaMat.multiplyMatrices(currSpineMat, this._invSpineRestWorldMat);
    this._spineInvMat.copy(currSpineMat).invert();
    this._invSpineDeltaMat.copy(this._spineDeltaMat).invert();
    this._spineDeltaMat.decompose(this._tmpP, this._qSpineDelta, this._tmpS);
    this._invQSpineDelta.copy(this._qSpineDelta).invert();

    const dragCage = this._prepareDrag(bustDrag), preset = this._preset;
    // Two-way cloth containment: fitted live bodice visibly supports ~34% of gravity sag,
    // cradles bust gently inward, and adds mild fabric surface friction damping!
    const clothSupport = this._clothActive ? 1.0 : 0.0;
    const gravY = this._gravityEnabled ? -9.81 * preset.gravityScale * (1.0 - 0.34 * clothSupport) : 0.0;
    const relDampMul = Math.exp(-(preset.relDamping + 0.40 * clothSupport) * sdt);
    const edgeVelDamp = preset.edgeVelDamp;
    const edgeAlpha = preset.edgeCompliance / sdtSq, volAlphaBase = (36.0 * preset.volCompliance) / sdtSq;
    const capCount = Array.isArray(armCapsules) ? Math.min(armCapsules.length, this._maxCaps) : 0;
    const prevCaps = this._prevCapBuf, currCaps = this._currCapBuf, subCaps = this._subCapList;
    for (let ci = 0; ci < capCount; ci++) {
      const cap = armCapsules[ci], o = ci * 7;
      currCaps[o] = cap?.ax ?? cap?.a?.x ?? 0; currCaps[o + 1] = cap?.ay ?? cap?.a?.y ?? 0; currCaps[o + 2] = cap?.az ?? cap?.a?.z ?? 0;
      currCaps[o + 3] = cap?.bx ?? cap?.b?.x ?? 0; currCaps[o + 4] = cap?.by ?? cap?.b?.y ?? 0; currCaps[o + 5] = cap?.bz ?? cap?.b?.z ?? 0;
      currCaps[o + 6] = cap?.radius ?? (cap?.rA !== undefined ? 0.5 * (cap.rA + (cap.rB ?? cap.rA)) : 0);
    }
    if (!this._hasPrevCaps || this._prevCapCount !== capCount) {
      prevCaps.set(currCaps);
      this._hasPrevCaps = true;
      this._prevCapCount = capCount;
    }
    let contactL = false, contactR = false, mutualContact = false;

    this._prevSubSpineMat.compose(this._prevP, this._prevQ, this._prevS);

    for (let s = 1; s <= substeps; s++) {
      const a = s / substeps, rev = (s & 1) === 0;
      this._subP.lerpVectors(this._prevP, this._currP, a);
      this._subQ.slerpQuaternions(this._prevQ, this._currQ, a);
      this._subS.lerpVectors(this._prevS, this._currS, a);
      this._subSpineMat.compose(this._subP, this._subQ, this._subS);
      this._subDeltaMat.multiplyMatrices(this._subSpineMat, this._invSpineRestWorldMat);
      this._subInvDeltaMat.copy(this._subDeltaMat).invert();
      const sm = this._subSpineMat.elements, psm = this._prevSubSpineMat.elements;
      const dm = this._subDeltaMat.elements, idm = this._subInvDeltaMat.elements;

      // 1. Predict free nodes with spine-relative viscoelastic damping (preserves pure inertial swing!)
      //    + two-way bodice cloth reaction & containment acceleration (Newton 3rd law)
      for (let c = 0; c < 2; c++) {
        const { pos, prevPos, vel, restInSpine, freeNodes, pinnedNodes } = this._cages[c];
        const react = c === 0 ? this._clothReactionL : this._clothReactionR;
        // Gentle medial cradling (-X for left bust at +X, +X for right bust at -X) when live bodice wraps chest
        const sideSign = c === 0 ? -1.0 : 1.0;
        const clothAx = clothSupport * (sideSign * 1.15 + clamp(react.x, -4.0, 4.0));
        const clothAy = clothSupport * (1.25 + clamp(react.y, -4.0, 4.0));
        const clothAz = clothSupport * (-0.85 + clamp(react.z, -4.0, 4.0));
        for (let k = 0; k < freeNodes.length; k++) {
          const i3 = freeNodes[k] * 3;
          const lx = restInSpine[i3], ly = restInSpine[i3 + 1], lz = restInSpine[i3 + 2];
          // Local rigid spine velocity at this node's rest attachment point
          const ax = ((sm[0] - psm[0]) * lx + (sm[4] - psm[4]) * ly + (sm[8] - psm[8]) * lz + (sm[12] - psm[12])) * invSdt;
          const ay = ((sm[1] - psm[1]) * lx + (sm[5] - psm[5]) * ly + (sm[9] - psm[9]) * lz + (sm[13] - psm[13])) * invSdt;
          const az = ((sm[2] - psm[2]) * lx + (sm[6] - psm[6]) * ly + (sm[10] - psm[10]) * lz + (sm[14] - psm[14])) * invSdt;
          prevPos[i3] = pos[i3]; prevPos[i3 + 1] = pos[i3 + 1]; prevPos[i3 + 2] = pos[i3 + 2];
          vel[i3] = ax + (vel[i3] - ax) * relDampMul + clothAx * sdt;
          vel[i3 + 1] = ay + (vel[i3 + 1] - ay) * relDampMul + (gravY + clothAy) * sdt;
          vel[i3 + 2] = az + (vel[i3 + 2] - az) * relDampMul + clothAz * sdt;
          pos[i3] += vel[i3] * sdt; pos[i3 + 1] += vel[i3 + 1] * sdt; pos[i3 + 2] += vel[i3 + 2] * sdt;
        }
        for (let k = 0; k < pinnedNodes.length; k++) {
          const i3 = pinnedNodes[k] * 3, lx = restInSpine[i3], ly = restInSpine[i3 + 1], lz = restInSpine[i3 + 2];
          const px = pos[i3], py = pos[i3 + 1], pz = pos[i3 + 2];
          prevPos[i3] = px; prevPos[i3 + 1] = py; prevPos[i3 + 2] = pz;
          const nx = sm[0] * lx + sm[4] * ly + sm[8] * lz + sm[12];
          const ny = sm[1] * lx + sm[5] * ly + sm[9] * lz + sm[13];
          const nz = sm[2] * lx + sm[6] * ly + sm[10] * lz + sm[14];
          pos[i3] = nx; pos[i3 + 1] = ny; pos[i3 + 2] = nz;
          vel[i3] = (nx - px) * invSdt; vel[i3 + 1] = (ny - py) * invSdt; vel[i3 + 2] = (nz - pz) * invSdt;
        }
      }

      // 2. Localized Gaussian drag
      if (dragCage) {
        const { pos, freeNodes, dragWeights, dragAnchorLocal } = dragCage;
        const px = this._dragPull.x, py = this._dragPull.y, pz = this._dragPull.z;
        for (let k = 0; k < freeNodes.length; k++) {
          const i = freeNodes[k], w = dragWeights[i];
          if (w <= 0.0) continue;
          const i3 = i * 3, ax = dragAnchorLocal[i3], ay = dragAnchorLocal[i3 + 1], az = dragAnchorLocal[i3 + 2], b = w * 0.24;
          addClamped(pos, i3, (dm[0] * ax + dm[4] * ay + dm[8] * az + dm[12] + px - pos[i3]) * b, (dm[1] * ax + dm[5] * ay + dm[9] * az + dm[13] + py - pos[i3 + 1]) * b, (dm[2] * ax + dm[6] * ay + dm[10] * az + dm[14] + pz - pos[i3 + 2]) * b);
        }
      }

      // 3 & 4. XPBD edges + hydrostatic volume conservation; 5. Ribcage backing wall (zero-bounce contact)
      for (let c = 0; c < 2; c++) {
        const cage = this._cages[c];
        this._solveEdges(cage, edgeAlpha, rev);
        this._solveVolumes(cage, volAlphaBase, rev);
        const { pos, prevPos, freeNodes, ribcageZ } = cage, zFloor = ribcageZ - RIBCAGE_BACK_MARGIN;
        for (let k = 0; k < freeNodes.length; k++) {
          const i3 = freeNodes[k] * 3;
          const lz = idm[2] * pos[i3] + idm[6] * pos[i3 + 1] + idm[10] * pos[i3 + 2] + idm[14];
          if (lz < zFloor) {
            const dz = zFloor - lz, pdx = dm[8] * dz, pdy = dm[9] * dz, pdz = dm[10] * dz;
            pos[i3] += pdx; pos[i3 + 1] += pdy; pos[i3 + 2] += pdz;
            prevPos[i3] += pdx * CONTACT_PREV_SYNC; prevPos[i3 + 1] += pdy * CONTACT_PREV_SYNC; prevPos[i3 + 2] += pdz * CONTACT_PREV_SYNC;
          }
        }
      }

      // 6. Arm/hand capsule collision (smoothly interpolated across substeps!) & 7. Sternum midline + L<->R mutual collision
      if (capCount > 0) {
        const invA = 1.0 - a;
        for (let ci = 0; ci < capCount; ci++) {
          const o = ci * 7, sc = subCaps[ci];
          sc.ax = prevCaps[o] * invA + currCaps[o] * a;
          sc.ay = prevCaps[o + 1] * invA + currCaps[o + 1] * a;
          sc.az = prevCaps[o + 2] * invA + currCaps[o + 2] * a;
          sc.bx = prevCaps[o + 3] * invA + currCaps[o + 3] * a;
          sc.by = prevCaps[o + 4] * invA + currCaps[o + 4] * a;
          sc.bz = prevCaps[o + 5] * invA + currCaps[o + 5] * a;
          sc.radius = prevCaps[o + 6] * invA + currCaps[o + 6] * a;
        }
        if (this._solveCapsules(this.left, subCaps, capCount, dm)) contactL = true;
        if (this._solveCapsules(this.right, subCaps, capCount, dm)) contactR = true;
      }
      if (this._solveMutualAndSternum(dm, idm)) mutualContact = true;

      // 8. Update velocities, guard NaNs, & apply Rayleigh internal edge-velocity damping (kills micro-shiver!)
      for (let c = 0; c < 2; c++) {
        const cage = this._cages[c];
        const { pos, prevPos, vel, restWorld, freeNodes } = cage;
        for (let k = 0; k < freeNodes.length; k++) {
          const i3 = freeNodes[k] * 3, px = pos[i3], py = pos[i3 + 1], pz = pos[i3 + 2];
          if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) {
            const rx = restWorld[i3], ry = restWorld[i3 + 1], rz = restWorld[i3 + 2];
            pos[i3] = dm[0] * rx + dm[4] * ry + dm[8] * rz + dm[12];
            pos[i3 + 1] = dm[1] * rx + dm[5] * ry + dm[9] * rz + dm[13];
            pos[i3 + 2] = dm[2] * rx + dm[6] * ry + dm[10] * rz + dm[14];
            vel[i3] = vel[i3 + 1] = vel[i3 + 2] = 0;
            continue;
          }
          let vx = (px - prevPos[i3]) * invSdt, vy = (py - prevPos[i3 + 1]) * invSdt, vz = (pz - prevPos[i3 + 2]) * invSdt;
          const spSq = vx * vx + vy * vy + vz * vz;
          if (spSq > MAX_NODE_SPEED * MAX_NODE_SPEED) { const sc = MAX_NODE_SPEED / Math.sqrt(spSq); vx *= sc; vy *= sc; vz *= sc; }
          vel[i3] = vx; vel[i3 + 1] = vy; vel[i3 + 2] = vz;
        }
        this._dampEdgeVelocities(cage, edgeVelDamp);
      }

      this._prevSubSpineMat.copy(this._subSpineMat);
    }

    this._prevP.copy(this._currP); this._prevQ.copy(this._currQ); this._prevS.copy(this._currS);
    if (capCount > 0) prevCaps.set(currCaps);
    this._updateBodyMeshes();
    if (this.debugGroup.visible) this._syncDebugWireframes(contactL, contactR, mutualContact);
    this._updateLiveCenters();

    this._telemetry.bustContactL = contactL;
    this._telemetry.bustContactR = contactR;
    this._telemetry.bustMutualContact = mutualContact;
    this._telemetry.bustDispMm = this._computeFrontDispMm();
    return this._telemetry;
  }

  _solveEdges(cage, edgeAlpha, reverse) {
    const { pos, invMass, edges, restLengths, edgeCount } = cage;
    const start = reverse ? edgeCount - 1 : 0, end = reverse ? -1 : edgeCount, step = reverse ? -1 : 1;
    for (let e = start; e !== end; e += step) {
      const a = edges[e * 2], b = edges[e * 2 + 1], wA = invMass[a], wB = invMass[b], wSum = wA + wB;
      if (wSum <= 0.0) continue;
      const a3 = a * 3, b3 = b * 3, dx = pos[b3] - pos[a3], dy = pos[b3 + 1] - pos[a3 + 1], dz = pos[b3 + 2] - pos[a3 + 2];
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (len <= 1e-8) continue;
      const corr = -(len - restLengths[e]) / ((wSum + edgeAlpha) * len);
      if (wA > 0.0) { let s = -wA * corr; if (Math.abs(s) * len > MAX_STEP_DISP) s *= MAX_STEP_DISP / (Math.abs(s) * len); pos[a3] += dx * s; pos[a3 + 1] += dy * s; pos[a3 + 2] += dz * s; }
      if (wB > 0.0) { let s = wB * corr; if (Math.abs(s) * len > MAX_STEP_DISP) s *= MAX_STEP_DISP / (Math.abs(s) * len); pos[b3] += dx * s; pos[b3 + 1] += dy * s; pos[b3 + 2] += dz * s; }
    }
  }

  _solveVolumes(cage, volAlphaBase, reverse) {
    const { pos, invMass, tets, restVolumes, tetCount } = cage;
    const start = reverse ? tetCount - 1 : 0, end = reverse ? -1 : tetCount, step = reverse ? -1 : 1;
    for (let t = start; t !== end; t += step) {
      const t4 = t * 4, n0 = tets[t4], n1 = tets[t4 + 1], n2 = tets[t4 + 2], n3 = tets[t4 + 3];
      const w0 = invMass[n0], w1 = invMass[n1], w2 = invMass[n2], w3 = invMass[n3];
      if (w0 + w1 + w2 + w3 <= 0.0) continue;
      const i0 = n0 * 3, i1 = n1 * 3, i2 = n2 * 3, i3 = n3 * 3;
      const p0x = pos[i0], p0y = pos[i0 + 1], p0z = pos[i0 + 2];
      const e1x = pos[i1] - p0x, e1y = pos[i1 + 1] - p0y, e1z = pos[i1 + 2] - p0z;
      const e2x = pos[i2] - p0x, e2y = pos[i2 + 1] - p0y, e2z = pos[i2 + 2] - p0z;
      const e3x = pos[i3] - p0x, e3y = pos[i3 + 1] - p0y, e3z = pos[i3 + 2] - p0z;
      const g3x = e1y * e2z - e1z * e2y, g3y = e1z * e2x - e1x * e2z, g3z = e1x * e2y - e1y * e2x;
      const g2x = e3y * e1z - e3z * e1y, g2y = e3z * e1x - e3x * e1z, g2z = e3x * e1y - e3y * e1x;
      const g1x = e2y * e3z - e2z * e3y, g1y = e2z * e3x - e2x * e3z, g1z = e2x * e3y - e2y * e3x;
      const g0x = -(g1x + g2x + g3x), g0y = -(g1y + g2y + g3y), g0z = -(g1z + g2z + g3z);
      const restVol = restVolumes[t];
      const denom = w0 * (g0x * g0x + g0y * g0y + g0z * g0z) + w1 * (g1x * g1x + g1y * g1y + g1z * g1z) +
        w2 * (g2x * g2x + g2y * g2y + g2z * g2z) + w3 * (g3x * g3x + g3y * g3y + g3z * g3z) + restVol * volAlphaBase;
      if (denom <= 1e-14) continue;
      const lam = -(g3x * e3x + g3y * e3y + g3z * e3z - 6.0 * restVol) / denom;
      if (w0 > 0.0) addClamped(pos, i0, w0 * lam * g0x, w0 * lam * g0y, w0 * lam * g0z);
      if (w1 > 0.0) addClamped(pos, i1, w1 * lam * g1x, w1 * lam * g1y, w1 * lam * g1z);
      if (w2 > 0.0) addClamped(pos, i2, w2 * lam * g2x, w2 * lam * g2y, w2 * lam * g2z);
      if (w3 > 0.0) addClamped(pos, i3, w3 * lam * g3x, w3 * lam * g3y, w3 * lam * g3z);
    }
  }

  _dampEdgeVelocities(cage, dampFactor) {
    if (dampFactor <= 0.0) return;
    const { pos, vel, invMass, edges, edgeCount } = cage;
    for (let e = 0; e < edgeCount; e++) {
      const a = edges[e * 2], b = edges[e * 2 + 1], wA = invMass[a], wB = invMass[b], wSum = wA + wB;
      if (wSum <= 0.0) continue;
      const a3 = a * 3, b3 = b * 3;
      const dx = pos[b3] - pos[a3], dy = pos[b3 + 1] - pos[a3 + 1], dz = pos[b3 + 2] - pos[a3 + 2];
      const lenSq = dx * dx + dy * dy + dz * dz;
      if (lenSq <= 1e-12) continue;
      const rvx = vel[b3] - vel[a3], rvy = vel[b3 + 1] - vel[a3 + 1], rvz = vel[b3 + 2] - vel[a3 + 2];
      const scale = ((rvx * dx + rvy * dy + rvz * dz) / lenSq) * (dampFactor / wSum);
      const jx = dx * scale, jy = dy * scale, jz = dz * scale;
      if (wA > 0.0) { vel[a3] += jx * wA; vel[a3 + 1] += jy * wA; vel[a3 + 2] += jz * wA; }
      if (wB > 0.0) { vel[b3] -= jx * wB; vel[b3 + 1] -= jy * wB; vel[b3 + 2] -= jz * wB; }
    }
  }

  _solveCapsules(cage, armCapsules, capCount, dm) {
    const { pos, prevPos, freeNodes } = cage;
    let contacted = false;
    for (let ci = 0; ci < capCount; ci++) {
      const cap = armCapsules[ci];
      if (!cap) continue;
      const ax = cap.ax ?? cap.a?.x, ay = cap.ay ?? cap.a?.y, az = cap.az ?? cap.a?.z;
      const bx = cap.bx ?? cap.b?.x, by = cap.by ?? cap.b?.y, bz = cap.bz ?? cap.b?.z;
      const radius = cap.radius ?? (cap.rA !== undefined ? 0.5 * (cap.rA + (cap.rB ?? cap.rA)) : 0);
      if (!Number.isFinite(ax) || !Number.isFinite(ay) || !Number.isFinite(az) || !Number.isFinite(bx) || !Number.isFinite(by) || !Number.isFinite(bz) || !Number.isFinite(radius) || radius <= 0.0) continue;
      const abx = bx - ax, aby = by - ay, abz = bz - az, lenSq = abx * abx + aby * aby + abz * abz;
      const invLenSq = lenSq > 1e-10 ? 1.0 / lenSq : 0.0, minDist = radius + NODE_RADIUS, minDistSq = minDist * minDist;

      for (let k = 0; k < freeNodes.length; k++) {
        const i3 = freeNodes[k] * 3, px = pos[i3], py = pos[i3 + 1], pz = pos[i3 + 2];
        const t = invLenSq > 0.0 ? clamp(((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) * invLenSq, 0.0, 1.0) : 0.0;
        const dx = px - (ax + abx * t), dy = py - (ay + aby * t), dz = pz - (az + abz * t), dSq = dx * dx + dy * dy + dz * dz;
        if (dSq >= minDistSq) continue;
        contacted = true;
        const d = Math.sqrt(dSq), pen = minDist - d;
        const nx = d > 1e-6 ? dx / d : dm[8], ny = d > 1e-6 ? dy / d : dm[9], nz = d > 1e-6 ? dz / d : dm[10];
        // Smooth compliant capsule push (8 substeps -> 98.7% total separation, zero 1-frame pinball spikes!)
        const effPen = Math.min(pen * 0.42, 0.0045);
        const pdx = nx * effPen, pdy = ny * effPen, pdz = nz * effPen;
        const npx = px + pdx, npy = py + pdy, npz = pz + pdz;
        // Advance prevPos along normal depenetration so contact never injects fake kickback chatter
        const pvx = prevPos[i3] + pdx * CONTACT_PREV_SYNC;
        const pvy = prevPos[i3 + 1] + pdy * CONTACT_PREV_SYNC;
        const pvz = prevPos[i3 + 2] + pdz * CONTACT_PREV_SYNC;
        const sx = npx - pvx, sy = npy - pvy, sz = npz - pvz, sn = sx * nx + sy * ny + sz * nz;
        pos[i3] = npx - (sx - sn * nx) * 0.28; pos[i3 + 1] = npy - (sy - sn * ny) * 0.28; pos[i3 + 2] = npz - (sz - sn * nz) * 0.28;
        prevPos[i3] = pvx; prevPos[i3 + 1] = pvy; prevPos[i3 + 2] = pvz;
      }
    }
    return contacted;
  }

  _solveMutualAndSternum(dm, idm) {
    let mutual = false;
    for (let c = 0; c < 2; c++) {
      const { pos, prevPos, freeNodes } = this._cages[c], sign = c === 0 ? 1 : -1;
      const limX = this._sternumX + sign * STERNUM_MARGIN;
      for (let k = 0; k < freeNodes.length; k++) {
        const i3 = freeNodes[k] * 3;
        const lx = idm[0] * pos[i3] + idm[4] * pos[i3 + 1] + idm[8] * pos[i3 + 2] + idm[12];
        const pen = sign * (limX - lx);
        if (pen > 0.0) {
          const push = sign * pen, pdx = dm[0] * push, pdy = dm[1] * push, pdz = dm[2] * push;
          pos[i3] += pdx; pos[i3 + 1] += pdy; pos[i3 + 2] += pdz;
          prevPos[i3] += pdx * CONTACT_PREV_SYNC; prevPos[i3 + 1] += pdy * CONTACT_PREV_SYNC; prevPos[i3 + 2] += pdz * CONTACT_PREV_SYNC;
          if (pen > 0.0003) mutual = true;
        }
      }
    }
    const lPos = this.left.pos, rPos = this.right.pos, lPrev = this.left.prevPos, rPrev = this.right.prevPos;
    const lInvM = this.left.invMass, rInvM = this.right.invMass;
    const pL = this._medialPairL, pR = this._medialPairR, tgt = this._medialTargetDist;
    for (let k = 0; k < this._medialPairCount; k++) {
      const iL = pL[k], iR = pR[k], wL = lInvM[iL], wR = rInvM[iR], wSum = wL + wR;
      if (wSum <= 0.0) continue;
      const l3 = iL * 3, r3 = iR * 3, td = tgt[k];
      const dx = lPos[l3] - rPos[r3], dy = lPos[l3 + 1] - rPos[r3 + 1], dz = lPos[l3 + 2] - rPos[r3 + 2];
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq >= td * td) continue;
      mutual = true;
      const d = Math.sqrt(dSq), pen = td - d, invW = 1.0 / wSum;
      const nx = d > 1e-6 ? dx / d : dm[0], ny = d > 1e-6 ? dy / d : dm[1], nz = d > 1e-6 ? dz / d : dm[2];
      if (wL > 0.0) {
        const s = pen * wL * invW, pdx = nx * s, pdy = ny * s, pdz = nz * s;
        lPos[l3] += pdx; lPos[l3 + 1] += pdy; lPos[l3 + 2] += pdz;
        lPrev[l3] += pdx * CONTACT_PREV_SYNC; lPrev[l3 + 1] += pdy * CONTACT_PREV_SYNC; lPrev[l3 + 2] += pdz * CONTACT_PREV_SYNC;
      }
      if (wR > 0.0) {
        const s = pen * wR * invW, pdx = nx * s, pdy = ny * s, pdz = nz * s;
        rPos[r3] -= pdx; rPos[r3 + 1] -= pdy; rPos[r3 + 2] -= pdz;
        rPrev[r3] -= pdx * CONTACT_PREV_SYNC; rPrev[r3 + 1] -= pdy * CONTACT_PREV_SYNC; rPrev[r3 + 2] -= pdz * CONTACT_PREV_SYNC;
      }
    }
    return mutual;
  }

  _updateBodyMeshes() {
    if (this._bodyBindings.length === 0) return;
    const dm = this._spineDeltaMat.elements, cages = this._cages;
    const liveWPos = this._liveBodyWorldPos, liveWNorm = this._liveBodyWorldNorm;

    for (let bi = 0; bi < this._bodyBindings.length; bi++) {
      const b = this._bodyBindings[bi], posArr = b.posAttr.array, normArr = b.normAttr.array;
      const { restBindPos, restWorld, indices, side, tetIdx, bary, weights, count, globalOffset, invBodyWorldScale, ring1Verts, ring1NormSlots, vertToNormSlot, adjTris, normAccum } = b;

      this._qTmp.copy(b.invBodyRestQuat).multiply(this._invQSpineDelta);
      const rm = this._mRot.makeRotationFromQuaternion(this._qTmp).elements;
      const r00 = rm[0] * invBodyWorldScale, r01 = rm[4] * invBodyWorldScale, r02 = rm[8] * invBodyWorldScale;
      const r10 = rm[1] * invBodyWorldScale, r11 = rm[5] * invBodyWorldScale, r12 = rm[9] * invBodyWorldScale;
      const r20 = rm[2] * invBodyWorldScale, r21 = rm[6] * invBodyWorldScale, r22 = rm[10] * invBodyWorldScale;

      for (let k = 0; k < count; k++) {
        const cage = cages[side[k]], cPos = cage.pos, t4 = tetIdx[k] * 4, k4 = k * 4, k3 = k * 3;
        const i0 = cage.tets[t4] * 3, i1 = cage.tets[t4 + 1] * 3, i2 = cage.tets[t4 + 2] * 3, i3 = cage.tets[t4 + 3] * 3;
        const b0 = bary[k4], b1 = bary[k4 + 1], b2 = bary[k4 + 2], b3 = bary[k4 + 3];
        const rx = restWorld[k3], ry = restWorld[k3 + 1], rz = restWorld[k3 + 2];
        const rigX = dm[0] * rx + dm[4] * ry + dm[8] * rz + dm[12];
        const rigY = dm[1] * rx + dm[5] * ry + dm[9] * rz + dm[13];
        const rigZ = dm[2] * rx + dm[6] * ry + dm[10] * rz + dm[14];
        const w = weights[k];
        const dwx = (b0 * cPos[i0] + b1 * cPos[i1] + b2 * cPos[i2] + b3 * cPos[i3] - rigX) * w;
        const dwy = (b0 * cPos[i0 + 1] + b1 * cPos[i1 + 1] + b2 * cPos[i2 + 1] + b3 * cPos[i3 + 1] - rigY) * w;
        const dwz = (b0 * cPos[i0 + 2] + b1 * cPos[i1 + 2] + b2 * cPos[i2 + 2] + b3 * cPos[i3 + 2] - rigZ) * w;

        const g3 = (globalOffset + k) * 3, v3 = indices[k] * 3;
        liveWPos[g3] = rigX + dwx; liveWPos[g3 + 1] = rigY + dwy; liveWPos[g3 + 2] = rigZ + dwz;
        posArr[v3] = restBindPos[v3] + r00 * dwx + r01 * dwy + r02 * dwz;
        posArr[v3 + 1] = restBindPos[v3 + 1] + r10 * dwx + r11 * dwy + r12 * dwz;
        posArr[v3 + 2] = restBindPos[v3 + 2] + r20 * dwx + r21 * dwy + r22 * dwz;
      }

      normAccum.fill(0);
      for (let t = 0; t < adjTris.length; t += 3) {
        const va = adjTris[t], vb = adjTris[t + 1], vc = adjTris[t + 2], a3 = va * 3, b3 = vb * 3, c3 = vc * 3;
        const e1x = posArr[b3] - posArr[a3], e1y = posArr[b3 + 1] - posArr[a3 + 1], e1z = posArr[b3 + 2] - posArr[a3 + 2];
        const e2x = posArr[c3] - posArr[a3], e2y = posArr[c3 + 1] - posArr[a3 + 1], e2z = posArr[c3 + 2] - posArr[a3 + 2];
        const fnx = e1y * e2z - e1z * e2y, fny = e1z * e2x - e1x * e2z, fnz = e1x * e2y - e1y * e2x;
        const sa = vertToNormSlot[va], sb = vertToNormSlot[vb], sc = vertToNormSlot[vc];
        if (sa >= 0) { const s3 = sa * 3; normAccum[s3] += fnx; normAccum[s3 + 1] += fny; normAccum[s3 + 2] += fnz; }
        if (sb >= 0) { const s3 = sb * 3; normAccum[s3] += fnx; normAccum[s3 + 1] += fny; normAccum[s3 + 2] += fnz; }
        if (sc >= 0) { const s3 = sc * 3; normAccum[s3] += fnx; normAccum[s3 + 1] += fny; normAccum[s3 + 2] += fnz; }
      }
      for (let i = 0; i < ring1Verts.length; i++) {
        const s3 = ring1NormSlots[i] * 3, nx = normAccum[s3], ny = normAccum[s3 + 1], nz = normAccum[s3 + 2];
        const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-8) { const il = 1.0 / len, v3 = ring1Verts[i] * 3; normArr[v3] = nx * il; normArr[v3 + 1] = ny * il; normArr[v3 + 2] = nz * il; }
      }

      this._qTmp.copy(this._qSpineDelta).multiply(b.bodyRestQuat);
      const wm = this._mRot.makeRotationFromQuaternion(this._qTmp).elements;
      for (let k = 0; k < count; k++) {
        const v3 = indices[k] * 3, nx = normArr[v3], ny = normArr[v3 + 1], nz = normArr[v3 + 2], g3 = (globalOffset + k) * 3;
        liveWNorm[g3] = wm[0] * nx + wm[4] * ny + wm[8] * nz;
        liveWNorm[g3 + 1] = wm[1] * nx + wm[5] * ny + wm[9] * nz;
        liveWNorm[g3 + 2] = wm[2] * nx + wm[6] * ny + wm[10] * nz;
      }
      b.posAttr.needsUpdate = b.normAttr.needsUpdate = true;
    }
  }

  _syncDebugWireframes(contactL, contactR, mutualContact) {
    for (let c = 0; c < 2; c++) {
      const cage = this._cages[c], line = cage.debugLine;
      if (!line) continue;
      const arr = line.geometry.attributes.position.array, se = cage.surfaceEdges, pos = cage.pos;
      for (let e = 0, o = 0; e < se.length; e += 2) {
        const a3 = se[e] * 3, b3 = se[e + 1] * 3;
        arr[o++] = pos[a3]; arr[o++] = pos[a3 + 1]; arr[o++] = pos[a3 + 2];
        arr[o++] = pos[b3]; arr[o++] = pos[b3 + 1]; arr[o++] = pos[b3 + 2];
      }
      line.geometry.attributes.position.needsUpdate = true;
      line.material.color.copy(mutualContact ? COLOR_MUTUAL_CONTACT : ((c === 0 ? contactL : contactR) ? COLOR_ARM_CONTACT : COLOR_IDLE));
    }
  }

  _updateLiveCenters() {
    const dm = this._spineDeltaMat.elements;
    for (let c = 0; c < 2; c++) {
      const cage = this._cages[c], out = c === 0 ? this._telemetry.leftCenterWorld : this._telemetry.rightCenterWorld;
      if (cage.centerTet >= 0) {
        const t4 = cage.centerTet * 4, cb = cage.centerBary, p = cage.pos;
        const i0 = cage.tets[t4] * 3, i1 = cage.tets[t4 + 1] * 3, i2 = cage.tets[t4 + 2] * 3, i3 = cage.tets[t4 + 3] * 3;
        out.set(cb[0] * p[i0] + cb[1] * p[i1] + cb[2] * p[i2] + cb[3] * p[i3], cb[0] * p[i0 + 1] + cb[1] * p[i1 + 1] + cb[2] * p[i2 + 1] + cb[3] * p[i3 + 1], cb[0] * p[i0 + 2] + cb[1] * p[i1 + 2] + cb[2] * p[i2 + 2] + cb[3] * p[i3 + 2]);
      } else {
        const cr = cage.centerRest;
        out.set(dm[0] * cr[0] + dm[4] * cr[1] + dm[8] * cr[2] + dm[12], dm[1] * cr[0] + dm[5] * cr[1] + dm[9] * cr[2] + dm[13], dm[2] * cr[0] + dm[6] * cr[1] + dm[10] * cr[2] + dm[14]);
      }
    }
  }

  _computeFrontDispMm() {
    const dm = this._spineDeltaMat.elements;
    let maxSq = 0.0;
    for (let c = 0; c < 2; c++) {
      const { pos, restWorld, frontSurfaceNodes } = this._cages[c];
      for (let k = 0; k < frontSurfaceNodes.length; k++) {
        const i3 = frontSurfaceNodes[k] * 3, rx = restWorld[i3], ry = restWorld[i3 + 1], rz = restWorld[i3 + 2];
        const dx = pos[i3] - (dm[0] * rx + dm[4] * ry + dm[8] * rz + dm[12]);
        const dy = pos[i3 + 1] - (dm[1] * rx + dm[5] * ry + dm[9] * rz + dm[13]);
        const dz = pos[i3 + 2] - (dm[2] * rx + dm[6] * ry + dm[10] * rz + dm[14]);
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq > maxSq) maxSq = dSq;
      }
    }
    return Math.sqrt(maxSq) * 1000.0;
  }

  bindExternalMeshPoints(restWorldPositionsFloat32) {
    const vertCount = restWorldPositionsFloat32 ? Math.floor(restWorldPositionsFloat32.length / 3) : 0;
    const hit = { tetIdx: -1, b0: 0, b1: 0, b2: 0, b3: 0, dist: 0, sideIdx: 0 };
    const idxList = [], sideList = [], tetList = [], baryList = [], weightList = [], outDirList = [], restWorldList = [], nearBodyList = [];
    const bodyPos = this._bodyRestWorldPos, bodyCount = this._totalBodyBustVerts;
    const topIdx = new Int32Array(NEAR_BODY_K), topDistSq = new Float32Array(NEAR_BODY_K);

    for (let v = 0; v < vertCount; v++) {
      const v3 = v * 3, wx = restWorldPositionsFloat32[v3], wy = restWorldPositionsFloat32[v3 + 1], wz = restWorldPositionsFloat32[v3 + 2];
      const w = this._queryTetPoint(wx, wy, wz, true, hit);
      if (w <= 1e-4) continue;
      const cage = this._cages[hit.sideIdx];
      let ox = wx - cage.centerRest[0], oy = wy - cage.centerRest[1], oz = Math.max(0.015, wz - cage.centerRest[2] + 0.02);
      const invOLen = 1.0 / (Math.sqrt(ox * ox + oy * oy + oz * oz) || 1.0);
      idxList.push(v); sideList.push(hit.sideIdx); tetList.push(hit.tetIdx);
      baryList.push(hit.b0, hit.b1, hit.b2, hit.b3); weightList.push(w);
      outDirList.push(ox * invOLen, oy * invOLen, oz * invOLen); restWorldList.push(wx, wy, wz);

      topIdx.fill(-1); topDistSq.fill(Infinity);
      for (let bi = 0; bi < bodyCount; bi++) {
        const b3 = bi * 3;
        const dSq = (wx - bodyPos[b3]) * (wx - bodyPos[b3]) + (wy - bodyPos[b3 + 1]) * (wy - bodyPos[b3 + 1]) + (wz - bodyPos[b3 + 2]) * (wz - bodyPos[b3 + 2]);
        if (dSq >= topDistSq[NEAR_BODY_K - 1]) continue;
        let slot = NEAR_BODY_K - 1;
        while (slot > 0 && dSq < topDistSq[slot - 1]) { topDistSq[slot] = topDistSq[slot - 1]; topIdx[slot] = topIdx[slot - 1]; slot--; }
        topDistSq[slot] = dSq; topIdx[slot] = bi;
      }
      for (let k = 0; k < NEAR_BODY_K; k++) nearBodyList.push(topIdx[k]);
    }
    return {
      count: idxList.length, indices: new Uint32Array(idxList), side: new Uint8Array(sideList),
      tetIdx: new Uint16Array(tetList), bary: new Float32Array(baryList), weights: new Float32Array(weightList),
      restOutwardLocal: new Float32Array(outDirList), restWorld: new Float32Array(restWorldList),
      nearBodyIdx: new Int32Array(nearBodyList),
    };
  }

  evaluateExternalDeformAndClearance(binding, liveSkinnedPosFloat32, outPosFloat32, clearanceM = 0.0042) {
    if (!liveSkinnedPosFloat32 || !outPosFloat32) return;
    if (outPosFloat32 !== liveSkinnedPosFloat32) outPosFloat32.set(liveSkinnedPosFloat32);
    if (!binding?.count) return;

    const dm = this._spineDeltaMat.elements, cages = this._cages;
    const { count, indices, side, tetIdx, bary, weights, restWorld, nearBodyIdx } = binding;
    const liveBPos = this._liveBodyWorldPos, liveBNorm = this._liveBodyWorldNorm;
    const hasBody = this._totalBodyBustVerts > 0 && nearBodyIdx && nearBodyIdx.length >= count * NEAR_BODY_K;
    const clearSq = clearanceM * clearanceM, tangRadSq = 0.0045 * 0.0045;

    for (let k = 0; k < count; k++) {
      const cage = cages[side[k]], cPos = cage.pos, t4 = tetIdx[k] * 4, k4 = k * 4, k3 = k * 3;
      const i0 = cage.tets[t4] * 3, i1 = cage.tets[t4 + 1] * 3, i2 = cage.tets[t4 + 2] * 3, i3 = cage.tets[t4 + 3] * 3;
      const b0 = bary[k4], b1 = bary[k4 + 1], b2 = bary[k4 + 2], b3 = bary[k4 + 3];
      const rx = restWorld[k3], ry = restWorld[k3 + 1], rz = restWorld[k3 + 2];
      const rigX = dm[0] * rx + dm[4] * ry + dm[8] * rz + dm[12];
      const rigY = dm[1] * rx + dm[5] * ry + dm[9] * rz + dm[13];
      const rigZ = dm[2] * rx + dm[6] * ry + dm[10] * rz + dm[14];
      const w = weights[k], v3 = indices[k] * 3;
      let px = liveSkinnedPosFloat32[v3] + (b0 * cPos[i0] + b1 * cPos[i1] + b2 * cPos[i2] + b3 * cPos[i3] - rigX) * w;
      let py = liveSkinnedPosFloat32[v3 + 1] + (b0 * cPos[i0 + 1] + b1 * cPos[i1 + 1] + b2 * cPos[i2 + 1] + b3 * cPos[i3 + 1] - rigY) * w;
      let pz = liveSkinnedPosFloat32[v3 + 2] + (b0 * cPos[i0 + 2] + b1 * cPos[i1 + 2] + b2 * cPos[i2 + 2] + b3 * cPos[i3 + 2] - rigZ) * w;

      if (hasBody && clearanceM > 0.0) {
        // C1-smooth inverse-distance weighted surface plane across K nearest body verts (eliminates discrete normal popping!)
        const base = k * NEAR_BODY_K;
        let wSum = 0.0, spx = 0.0, spy = 0.0, spz = 0.0, snx = 0.0, sny = 0.0, snz = 0.0;
        let closestBi = -1, closestDistSq = Infinity;
        for (let n = 0; n < NEAR_BODY_K; n++) {
          const bi = nearBodyIdx[base + n];
          if (bi < 0) break;
          const b3 = bi * 3, bx = liveBPos[b3], by = liveBPos[b3 + 1], bz = liveBPos[b3 + 2];
          const dx = px - bx, dy = py - by, dz = pz - bz, dSq = dx * dx + dy * dy + dz * dz;
          if (dSq < closestDistSq) { closestDistSq = dSq; closestBi = bi; }
          if (dSq < 0.025 * 0.025) {
            const wN = 1.0 / (dSq + 1.6e-5);
            wSum += wN;
            spx += bx * wN; spy += by * wN; spz += bz * wN;
            snx += liveBNorm[b3] * wN; sny += liveBNorm[b3 + 1] * wN; snz += liveBNorm[b3 + 2] * wN;
          }
        }
        if (wSum > 0.0) {
          const invW = 1.0 / wSum;
          spx *= invW; spy *= invW; spz *= invW;
          const nLen = Math.sqrt(snx * snx + sny * sny + snz * snz);
          if (nLen > 1e-6) {
            const invN = 1.0 / nLen;
            snx *= invN; sny *= invN; snz *= invN;
            const nDist = (px - spx) * snx + (py - spy) * sny + (pz - spz) * snz;
            if (nDist < clearanceM && nDist > -0.03) {
              const push = clearanceM - nDist;
              px += snx * push; py += sny * push; pz += snz * push;
            }
          }
        }
        if (closestBi >= 0 && closestDistSq < 0.022 * 0.022) {
          const b3 = closestBi * 3, nx = liveBNorm[b3], ny = liveBNorm[b3 + 1], nz = liveBNorm[b3 + 2];
          const nDist = (px - liveBPos[b3]) * nx + (py - liveBPos[b3 + 1]) * ny + (pz - liveBPos[b3 + 2]) * nz;
          if (nDist < clearanceM - 0.0002 && nDist > -0.03) {
            const push = clearanceM - nDist;
            px += nx * push; py += ny * push; pz += nz * push;
          }
        }
      }
      outPosFloat32[v3] = px; outPosFloat32[v3 + 1] = py; outPosFloat32[v3 + 2] = pz;
    }
  }

  dispose() {
    if (this.debugGroup) {
      if (this.debugGroup.parent) this.debugGroup.parent.remove(this.debugGroup);
      for (let c = 0; c < 2; c++) {
        const line = this._cages[c]?.debugLine;
        if (line) { line.geometry?.dispose(); line.material?.dispose(); this._cages[c].debugLine = null; }
      }
    }
    this._bodyBindings.length = 0;
  }
}
