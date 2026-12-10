import * as THREE from 'three';
import { VolumetricTetSoftBody } from './soft_tet_xpbd.js';

const SOFT_PRESETS = {
  SOFT_4KPA: {
    id: 'SOFT_4KPA',
    stiffness: 118.0,
    damping: 5.0,
    gravitySag: 0.011,
    maxDisp: 0.048,
    squishGain: 1.18,
    wallStiffnessMul: 2.0,
  },
  MEDIUM_8KPA: {
    id: 'MEDIUM_8KPA',
    stiffness: 190.0,
    damping: 7.6,
    gravitySag: 0.008,
    maxDisp: 0.040,
    squishGain: 1.0,
    wallStiffnessMul: 2.2,
  },
  FIRM_13KPA: {
    id: 'FIRM_13KPA',
    stiffness: 285.0,
    damping: 10.6,
    gravitySag: 0.0055,
    maxDisp: 0.034,
    squishGain: 0.88,
    wallStiffnessMul: 2.4,
  },
  FIRM_15KPA: {
    id: 'FIRM_15KPA',
    kpa: 15.0,
    stiffness: 365.0,
    damping: 13.2,
    gravitySag: 0.004,
    maxDisp: 0.028,
    squishGain: 0.76,
    wallStiffnessMul: 2.6,
  },
};

const SOFT_KPA_ANCHORS = [
  { kpa: 1.0, stiffness: 82.0, damping: 3.8, gravitySag: 0.013, maxDisp: 0.052, squishGain: 1.26, wallStiffnessMul: 1.9 },
  { kpa: 4.0, ...SOFT_PRESETS.SOFT_4KPA },
  { kpa: 8.0, ...SOFT_PRESETS.MEDIUM_8KPA },
  { kpa: 13.5, ...SOFT_PRESETS.FIRM_13KPA },
  SOFT_PRESETS.FIRM_15KPA,
  { kpa: 30.0, stiffness: 520.0, damping: 17.5, gravitySag: 0.0024, maxDisp: 0.020, squishGain: 0.62, wallStiffnessMul: 2.9 },
];

function interpolateSoftParamsForKpa(rawKpa) {
  const kpa = clamp(Number(rawKpa) || 13.5, 1.0, 30.0);
  let lo = SOFT_KPA_ANCHORS[0];
  let hi = SOFT_KPA_ANCHORS[SOFT_KPA_ANCHORS.length - 1];
  for (let i = 0; i < SOFT_KPA_ANCHORS.length - 1; i++) {
    if (kpa >= SOFT_KPA_ANCHORS[i].kpa && kpa <= SOFT_KPA_ANCHORS[i + 1].kpa) {
      lo = SOFT_KPA_ANCHORS[i];
      hi = SOFT_KPA_ANCHORS[i + 1];
      break;
    }
  }
  const t = clamp((kpa - lo.kpa) / Math.max(1e-6, hi.kpa - lo.kpa), 0.0, 1.0);
  const lerp = (a, b) => a + (b - a) * t;
  return {
    id: `CUSTOM_${kpa.toFixed(1)}KPA`,
    kpa,
    stiffness: lerp(lo.stiffness, hi.stiffness),
    damping: lerp(lo.damping, hi.damping),
    gravitySag: lerp(lo.gravitySag, hi.gravitySag),
    maxDisp: lerp(lo.maxDisp, hi.maxDisp),
    squishGain: lerp(lo.squishGain, hi.squishGain),
    wallStiffnessMul: lerp(lo.wallStiffnessMul, hi.wallStiffnessMul),
  };
}

const COLOR_BUST_IDLE = 0x38e8ff;
const COLOR_BUST_CONTACT = 0xff9d3b;
const COLOR_CAPSULE_ARM = 0x5eead4;
const COLOR_CAPSULE_BODY = 0x7c93b5;

const _UP = new THREE.Vector3(0, 1, 0);
const _AXIS_X = new THREE.Vector3(1, 0, 0);
const _AXIS_Z = new THREE.Vector3(0, 0, 1);

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function isFiniteVec3(v) {
  return Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z);
}

function normalizeKey(name) {
  return String(name || '').toLowerCase().replace(/[^a-z0-9]/g, '');
}

/**
 * Closest point on segment AB to point P, returning interpolation parameter t in [0, 1].
 */
function closestPointOnSegment(px, py, pz, ax, ay, az, bx, by, bz, outVec) {
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const lenSq = abx * abx + aby * aby + abz * abz;
  let t = 0.0;
  if (lenSq > 1e-10) {
    t = clamp(((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / lenSq, 0.0, 1.0);
  }
  outVec.set(ax + abx * t, ay + aby * t, az + abz * t);
  return t;
}

/**
 * Real-time coupled 60 fps physics simulator:
 * 1) 3D inertial soft-body bust oscillators with live arm<->bust capsule collision & volume-preserving squish
 * 2) Unskinned CPU-skinned bodice + XPBD/Verlet flowing skirt cloth simulation (zero double-skinning)
 * 3) Toggleable wireframe debug collider visualization
 */
export class CoupledPhysicsSim {
  constructor(rootObject, rigMeta = {}, scene = null, softTets = null) {
    if (!rootObject) {
      throw new Error('CoupledPhysicsSim requires a valid rootObject');
    }
    this.root = rootObject;
    this.rigMeta = rigMeta || {};
    this.scene = scene || null;

    this._preset = SOFT_PRESETS.FIRM_13KPA;
    this._clothEnabled = true;
    this._dressVisible = true;
    this._gravityEnabled = true;
    this._showColliders = false;
    this._frameCount = 0;
    this._softImpulseCycle = 0;
    this._softImpulseLateralSign = 1;

    // Pre-allocated scratch math objects (zero GC churn inside update)
    this._v0 = new THREE.Vector3();
    this._v1 = new THREE.Vector3();
    this._v2 = new THREE.Vector3();
    this._v3 = new THREE.Vector3();
    this._v4 = new THREE.Vector3();
    this._v5 = new THREE.Vector3();
    this._v6 = new THREE.Vector3();
    this._v7 = new THREE.Vector3();
    this._v8 = new THREE.Vector3();
    this._v9 = new THREE.Vector3();
    this._q0 = new THREE.Quaternion();
    this._q1 = new THREE.Quaternion();
    this._qParent = new THREE.Quaternion();
    this._qInvParent = new THREE.Quaternion();
    this._qCurWorld = new THREE.Quaternion();
    this._qDesiredWorld = new THREE.Quaternion();
    this._m0 = new THREE.Matrix4();
    this._m1 = new THREE.Matrix4();
    this._invRootMat = new THREE.Matrix4();
    this._rootIsIdentity = true;

    // Facing / anatomical world axes
    const fw = Array.isArray(this.rigMeta.facing_world) && this.rigMeta.facing_world.length === 3
      ? new THREE.Vector3(this.rigMeta.facing_world[0], this.rigMeta.facing_world[1], this.rigMeta.facing_world[2])
      : new THREE.Vector3(0, 0, 1);
    this.facingWorld = (fw.lengthSq() > 1e-6 && isFiniteVec3(fw)) ? fw.normalize() : new THREE.Vector3(0, 0, 1);
    this.upWorld = new THREE.Vector3(0, 1, 0);
    this.leftWorld = new THREE.Vector3().crossVectors(this.upWorld, this.facingWorld).normalize();
    if (this.leftWorld.lengthSq() < 1e-6) this.leftWorld.set(1, 0, 0);

    this.root.updateMatrixWorld(true);
    this._boneMaps = this._collectBones(this.root);
    this.bones = this._resolveBones(this.rigMeta.bones || {});

    this._initCapsules();
    this._initBustSoftBodies();

    this._spineBone = (softTets?.anchorBone ? this._findBone(softTets.anchorBone) : null)
      || this.bones.chestAnchor
      || this.bones.pelvis
      || this.root;
    if (this._spineBone) {
      this._spineBone.updateWorldMatrix(true, false);
    }
    this._spineRestWorldMat = this._spineBone
      ? this._spineBone.matrixWorld.clone()
      : new THREE.Matrix4();

    this._tetSoft = null;
    this._tetCount = 0;
    this._dressTetBinding = null;
    this._bodyGridDimX = 16;
    this._bodyGridDimY = 12;
    this._bodyGridDimZ = 10;
    this._bodyGridHead = null;
    this._bodyGridNext = null;
    this._bodyGridMinX = 0;
    this._bodyGridMaxX = 0;
    this._bodyGridMinY = 0;
    this._bodyGridMaxY = 0;
    this._bodyGridMinZ = 0;
    this._bodyGridMaxZ = 0;
    this._bodyGridInvX = 1;
    this._bodyGridInvY = 1;
    this._bodyGridInvZ = 1;
    this._bodyGridReady = false;
    this._tetArmCapsules = this._armCapsules.map((cap) => {
      const idLower = cap.id.toLowerCase();
      return {
        ax: cap.a.x,
        ay: cap.a.y,
        az: cap.a.z,
        bx: cap.b.x,
        by: cap.b.y,
        bz: cap.b.z,
        radius: 0.5 * (cap.rA + cap.rB),
        isUpper: idLower.includes('upper'),
        isHand: idLower.includes('hand'),
      };
    });
    this._syncTetArmCapsules();

    if (softTets && typeof softTets === 'object' && softTets.left && softTets.right) {
      this._tetSoft = new VolumetricTetSoftBody(
        this.root,
        this.rigMeta,
        softTets,
        this._spineBone,
        this._spineRestWorldMat
      );
      const tTel = this._tetSoft._telemetry;
      this._tetCount = Number.isFinite(tTel?.tetCount)
        ? tTel.tetCount
        : ((this._tetSoft.left?.tetCount || 0) + (this._tetSoft.right?.tetCount || 0));
      const bCount = this._tetSoft._totalBodyBustVerts || 0;
      if (bCount > 0) {
        this._bodyGridHead = new Int32Array(this._bodyGridDimX * this._bodyGridDimY * this._bodyGridDimZ);
        this._bodyGridNext = new Int32Array(bCount);
        this._rebuildBodyBustGrid();
      }
      this._lockBustBonesToRest();
      this._syncBustStateFromTet(tTel);
    }

    this._initClothSystem();
    this._initColliderVisuals();

    // Reusable telemetry return object
    this._result = {
      bustContactL: false,
      bustContactR: false,
      bustMutualContact: false,
      bustDispMm: 0,
      clothCouplingActive: false,
      clothCoupledVerts: 0,
      clothVerts: this._totalClothVerts,
      tetCount: this._tetCount,
      colliderGroup: this.colliderGroup,
    };
    this._clothReactAccumL = new THREE.Vector3();
    this._clothReactAccumR = new THREE.Vector3();
    this._clothCoupledCount = 0;

    this._syncDressVisibility();
  }

  _collectBones(root) {
    const exact = new Map();
    const lower = new Map();
    const norm = new Map();
    root.traverse((obj) => {
      if (obj && (obj.isBone || obj.type === 'Bone')) {
        if (!exact.has(obj.name)) exact.set(obj.name, obj);
        const lc = obj.name.toLowerCase();
        if (!lower.has(lc)) lower.set(lc, obj);
        const nk = normalizeKey(obj.name);
        if (!norm.has(nk)) norm.set(nk, obj);
      }
    });
    return { exact, lower, norm };
  }

  _findBone(primaryName, fallbacks = []) {
    const { exact, lower, norm } = this._boneMaps;
    const list = primaryName ? [primaryName, ...fallbacks] : fallbacks;
    for (let i = 0; i < list.length; i++) {
      const name = list[i];
      if (!name) continue;
      if (exact.has(name)) return exact.get(name);
      const lc = name.toLowerCase();
      if (lower.has(lc)) return lower.get(lc);
      const nk = normalizeKey(name);
      if (norm.has(nk)) return norm.get(nk);
    }
    return null;
  }

  _resolveBones(bm) {
    const pelvis = this._findBone(bm.pelvis, ['pelvis', 'hips', 'hip']);
    const spineArr = Array.isArray(bm.spine) && bm.spine.length > 0
      ? bm.spine
      : ['spine_01', 'spine_02', 'spine_03'];
    const spine = [];
    for (let i = 0; i < spineArr.length; i++) {
      const b = this._findBone(spineArr[i]);
      if (b && !spine.includes(b)) spine.push(b);
    }
    const chestAnchor = spine.length > 0 ? spine[spine.length - 1] : pelvis;
    const la = bm.leftArm || {};
    const ra = bm.rightArm || {};
    const ll = bm.leftLeg || {};
    const rl = bm.rightLeg || {};

    return {
      pelvis,
      spine,
      chestAnchor,
      upperarm_l: this._findBone(la.upper, ['upperarm_l', 'upper_arm_l', 'LeftArm']),
      lowerarm_l: this._findBone(la.lower, ['lowerarm_l', 'forearm_l', 'LeftForeArm']),
      hand_l: this._findBone(la.hand, ['hand_l', 'LeftHand']),
      upperarm_r: this._findBone(ra.upper, ['upperarm_r', 'upper_arm_r', 'RightArm']),
      lowerarm_r: this._findBone(ra.lower, ['lowerarm_r', 'forearm_r', 'RightForeArm']),
      hand_r: this._findBone(ra.hand, ['hand_r', 'RightHand']),
      thigh_l: this._findBone(ll.upper, ['thigh_l', 'upperleg_l', 'LeftUpLeg']),
      calf_l: this._findBone(ll.lower, ['calf_l', 'shin_l', 'LeftLeg']),
      foot_l: this._findBone(ll.foot, ['foot_l', 'LeftFoot']),
      thigh_r: this._findBone(rl.upper, ['thigh_r', 'upperleg_r', 'RightUpLeg']),
      calf_r: this._findBone(rl.lower, ['calf_r', 'shin_r', 'RightLeg']),
      foot_r: this._findBone(rl.foot, ['foot_r', 'RightFoot']),
      bustL: this._findBone(bm.bustL, ['breast_l', 'breast.l', 'boob_l']),
      bustR: this._findBone(bm.bustR, ['breast_r', 'breast.r', 'boob_r']),
    };
  }

  _initCapsules() {
    this._capsules = [];
    const metaCaps = Array.isArray(this.rigMeta.body_capsules) ? this.rigMeta.body_capsules : [];
    const metaRadiusById = new Map();
    for (let i = 0; i < metaCaps.length; i++) {
      const c = metaCaps[i];
      if (c && c.id && Number.isFinite(c.radius)) {
        metaRadiusById.set(String(c.id).toLowerCase(), clamp(c.radius, 0.02, 0.22));
      }
    }

    const pickRadius = (id, fallback) => {
      const lc = id.toLowerCase();
      if (metaRadiusById.has(lc)) return metaRadiusById.get(lc);
      return fallback;
    };

    const addCapsule = (id, boneA, boneB, rA, rB, isArm, isClothCollider, extendEnd = 0) => {
      if (!boneA || !boneB) return;
      const aPos = boneA.getWorldPosition(new THREE.Vector3());
      const bPos = boneB.getWorldPosition(new THREE.Vector3());
      const restLen = Math.max(0.02, aPos.distanceTo(bPos) + extendEnd);
      this._capsules.push({
        id,
        boneA,
        boneB,
        rA,
        rB,
        restLen,
        extendEnd,
        isArm,
        isClothCollider,
        a: aPos,
        b: bPos,
        debugMesh: null,
      });
    };

    const b = this.bones;
    const torsoR = pickRadius('torso', 0.115);
    const armUpLR = pickRadius('arm_upper_l', 0.044);
    const armLoLR = pickRadius('arm_lower_l', 0.036);
    const armUpRR = pickRadius('arm_upper_r', 0.044);
    const armLoRR = pickRadius('arm_lower_r', 0.036);
    const thighLR = pickRadius('thigh_l', 0.080);
    const thighRR = pickRadius('thigh_r', 0.080);
    const calfLR = pickRadius('calf_l', 0.052);
    const calfRR = pickRadius('calf_r', 0.052);

    const hasHandL = metaRadiusById.has('hand_l');
    const hasHandR = metaRadiusById.has('hand_r');

    // Torso & Pelvis
    addCapsule('torso', b.pelvis, b.chestAnchor, torsoR * 1.05, torsoR * 0.96, false, true, 0);

    // Arms (collide with BOTH bust and flowing skirt!)
    addCapsule('arm_upper_l', b.upperarm_l, b.lowerarm_l, armUpLR * 1.05, armUpLR * 0.92, true, false, 0);
    addCapsule('arm_lower_l', b.lowerarm_l, b.hand_l, armLoLR * 1.05, armLoLR * 0.85, true, true, hasHandL ? 0 : 0.065);
    addCapsule('arm_upper_r', b.upperarm_r, b.lowerarm_r, armUpRR * 1.05, armUpRR * 0.92, true, false, 0);
    addCapsule('arm_lower_r', b.lowerarm_r, b.hand_r, armLoRR * 1.05, armLoRR * 0.85, true, true, hasHandR ? 0 : 0.065);

    // Legs (tapered capsules keep skirt hugging naturally around thighs & calves without clipping)
    addCapsule('thigh_l', b.thigh_l, b.calf_l, thighLR * 1.08, thighLR * 0.72, false, true, 0);
    addCapsule('calf_l', b.calf_l, b.foot_l, calfLR * 1.05, calfLR * 0.68, false, true, 0);
    addCapsule('thigh_r', b.thigh_r, b.calf_r, thighRR * 1.08, thighRR * 0.72, false, true, 0);
    addCapsule('calf_r', b.calf_r, b.foot_r, calfRR * 1.05, calfRR * 0.68, false, true, 0);

    // Any extra custom capsules declared in rigMeta.body_capsules not already added
    const existingIds = new Set(this._capsules.map((c) => c.id.toLowerCase()));
    for (let i = 0; i < metaCaps.length; i++) {
      const c = metaCaps[i];
      if (!c || !c.id || existingIds.has(String(c.id).toLowerCase())) continue;
      const ba = this._findBone(c.boneA);
      const bb = this._findBone(c.boneB);
      if (ba && bb && ba !== bb) {
        const idLower = String(c.id).toLowerCase();
        const isArm = idLower.includes('arm') || idLower.includes('hand') || idLower.includes('wrist');
        const r = clamp(Number.isFinite(c.radius) ? c.radius : 0.05, 0.02, 0.20);
        addCapsule(c.id, ba, bb, r, r, isArm, true, 0);
      }
    }

    this._armCapsules = this._capsules.filter((c) => c.isArm);
    this._clothCapsules = this._capsules.filter((c) => c.isClothCollider);
    this._updateCapsules();
  }

  _updateCapsules() {
    for (let i = 0; i < this._capsules.length; i++) {
      const cap = this._capsules[i];
      cap.boneA.getWorldPosition(cap.a);
      cap.boneB.getWorldPosition(cap.b);
      if (cap.extendEnd > 0) {
        this._v0.subVectors(cap.b, cap.a);
        const lenSq = this._v0.lengthSq();
        if (lenSq > 1e-8) {
          this._v0.multiplyScalar(cap.extendEnd / Math.sqrt(lenSq));
          cap.b.add(this._v0);
        }
      }
    }
    this._syncTetArmCapsules();
  }

  _syncTetArmCapsules() {
    if (!this._tetArmCapsules) return;
    const n = Math.min(this._armCapsules.length, this._tetArmCapsules.length);
    for (let i = 0; i < n; i++) {
      const src = this._armCapsules[i];
      const dst = this._tetArmCapsules[i];
      let ax = src.a.x;
      let ay = src.a.y;
      let az = src.a.z;
      let bx = src.b.x;
      let by = src.b.y;
      let bz = src.b.z;
      const avgR = 0.5 * (src.rA + src.rB);
      if (dst.isUpper) {
        // Trim proximal armpit/shoulder end (t=0..0.50) and compensate for VolumetricTetSoftBody NODE_RADIUS
        // so normal hanging/bouncing arms never falsely graze the outer-back tet cage corner.
        ax += (bx - ax) * 0.50;
        ay += (by - ay) * 0.50;
        az += (bz - az) * 0.50;
        dst.radius = Math.max(0.015, avgR - 0.010);
      } else if (dst.isHand) {
        // Use palm core (t=0..0.45) rather than rigid un-posed fingertips so crossed hands compress naturally
        // without spearing deep into the opposite breast core; compensate for 11 mm NODE_RADIUS.
        bx = ax + (bx - ax) * 0.45;
        by = ay + (by - ay) * 0.45;
        bz = az + (bz - az) * 0.45;
        dst.radius = Math.max(0.015, avgR - 0.008);
      } else {
        // Forearm: compensate for VolumetricTetSoftBody's 11 mm NODE_RADIUS so contact matches true arm surface.
        dst.radius = Math.max(0.015, avgR - 0.008);
      }
      dst.ax = ax;
      dst.ay = ay;
      dst.az = az;
      dst.bx = bx;
      dst.by = by;
      dst.bz = bz;
    }
  }

  _parseMetaVec3(arr) {
    if (Array.isArray(arr) && arr.length === 3 &&
        Number.isFinite(arr[0]) && Number.isFinite(arr[1]) && Number.isFinite(arr[2])) {
      return new THREE.Vector3(arr[0], arr[1], arr[2]);
    }
    return null;
  }

  _initBustSoftBodies() {
    const chestAnchor = this.bones.chestAnchor || this.bones.pelvis || this.root;
    this._chestAnchor = chestAnchor;
    this._chestRestWorldQuat = chestAnchor.getWorldQuaternion(new THREE.Quaternion());
    const invChestMat = this._m0.copy(chestAnchor.matrixWorld).invert();
    const chestPos = chestAnchor.getWorldPosition(new THREE.Vector3());

    const bustMeta = this.rigMeta.bust || {};

    const createBustState = (side, bone, sideSign, metaEntry) => {
      const radius = clamp(Number.isFinite(metaEntry?.radius) ? metaEntry.radius : 0.068, 0.035, 0.14);
      const fallbackWorld = chestPos.clone()
        .addScaledVector(this.leftWorld, sideSign * 0.075)
        .addScaledVector(this.facingWorld, 0.115)
        .addScaledVector(this.upWorld, 0.02);

      const centerWorld = this._parseMetaVec3(metaEntry?.center_world)
        || (bone ? bone.getWorldPosition(new THREE.Vector3()).addScaledVector(this.facingWorld, 0.04) : fallbackWorld);

      const restCenterInChest = centerWorld.clone().applyMatrix4(invChestMat);

      let restPos = new THREE.Vector3();
      let restQuat = new THREE.Quaternion();
      let restScale = new THREE.Vector3(1, 1, 1);
      let localFwdSq = new THREE.Vector3(0, 0, 1);
      const restLeverWorld = this.facingWorld.clone().multiplyScalar(Math.max(0.05, radius * 1.35));

      if (bone) {
        restPos.copy(bone.position);
        restQuat.copy(bone.quaternion);
        restScale.copy(bone.scale);
        const boneWorld = bone.getWorldPosition(new THREE.Vector3());
        const lever = centerWorld.clone().sub(boneWorld);
        if (lever.lengthSq() > 0.0004) {
          restLeverWorld.copy(lever);
        }
        // Project world chest-forward direction into bone rest local frame for axis-agnostic squish
        const invRestWQ = bone.getWorldQuaternion(new THREE.Quaternion()).invert();
        const lf = this.facingWorld.clone().applyQuaternion(invRestWQ).normalize();
        localFwdSq.set(lf.x * lf.x, lf.y * lf.y, lf.z * lf.z);
      }

      return {
        side,
        sideSign,
        bone,
        radius,
        restCenterInChest,
        restLeverWorld,
        restPos,
        restQuat,
        restScale,
        localFwdSq,
        anchorWorld: centerWorld.clone(),
        prevAnchorWorld: centerWorld.clone(),
        anchorVel: new THREE.Vector3(),
        prevAnchorVel: new THREE.Vector3(),
        disp: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        liveCenter: centerWorld.clone(),
        squish: 0,
        contact: false,
        contactDepth: 0,
        debugSphere: null,
        debugWire: null,
      };
    };

    this._bustL = createBustState('left', this.bones.bustL, 1, bustMeta.left);
    this._bustR = createBustState('right', this.bones.bustR, -1, bustMeta.right);
    this._busts = [this._bustL, this._bustR];
  }

  _lockBustBonesToRest() {
    for (let i = 0; i < this._busts.length; i++) {
      const bs = this._busts[i];
      const bone = bs.bone;
      if (!bone) continue;
      bone.position.copy(bs.restPos);
      bone.quaternion.copy(bs.restQuat);
      bone.scale.copy(bs.restScale);
      bone.updateMatrixWorld(true);
    }
  }

  _syncBustStateFromTet(tetState) {
    if (!tetState) return;
    if (tetState.leftCenterWorld) {
      this._bustL.liveCenter.copy(tetState.leftCenterWorld);
    }
    if (tetState.rightCenterWorld) {
      this._bustR.liveCenter.copy(tetState.rightCenterWorld);
    }
    if (Number.isFinite(tetState.leftRadius)) {
      this._bustL.radius = tetState.leftRadius;
    }
    if (Number.isFinite(tetState.rightRadius)) {
      this._bustR.radius = tetState.rightRadius;
    }
    this._bustL.contact = Boolean(tetState.bustContactL);
    this._bustR.contact = Boolean(tetState.bustContactR);
  }

  _safeSetFromUnitVectors(outQuat, vFrom, vTo, fallbackAxis) {
    const dot = clamp(vFrom.dot(vTo), -1.0, 1.0);
    if (dot > 0.999999) {
      outQuat.identity();
      return outQuat;
    }
    if (dot < -0.999999) {
      this._v9.crossVectors(vFrom, fallbackAxis || _AXIS_X);
      if (this._v9.lengthSq() < 1e-6) this._v9.crossVectors(vFrom, _AXIS_Z);
      if (this._v9.lengthSq() < 1e-6) this._v9.copy(_UP);
      else this._v9.normalize();
      outQuat.setFromAxisAngle(this._v9, Math.PI);
      return outQuat;
    }
    outQuat.setFromUnitVectors(vFrom, vTo).normalize();
    return outQuat;
  }

  _clampQuatAngle(q, maxRad) {
    if (q.w < 0) {
      q.x = -q.x;
      q.y = -q.y;
      q.z = -q.z;
      q.w = -q.w;
    }
    const half = Math.acos(clamp(q.w, -1.0, 1.0));
    const angle = half * 2.0;
    if (angle > maxRad && angle > 1e-6) {
      const s = Math.sin(half);
      if (s > 1e-6) {
        this._v9.set(q.x / s, q.y / s, q.z / s).normalize();
        q.setFromAxisAngle(this._v9, maxRad);
      } else {
        q.identity();
      }
    }
    return q;
  }

  _stepBustPhysics(dt, rigState) {
    const preset = this._preset;
    const chestAnchor = this._chestAnchor;
    if (!chestAnchor) return;

    // Live chest world axes (handles leaning/twisting accurately)
    chestAnchor.getWorldQuaternion(this._q0);
    this._q1.copy(this._chestRestWorldQuat).invert();
    this._q0.multiply(this._q1).normalize(); // net chest world delta rotation

    const chestFwd = this._v6.copy(this.facingWorld).applyQuaternion(this._q0).normalize();
    const chestLeft = this._v7.copy(this.leftWorld).applyQuaternion(this._q0).normalize();
    const chestUp = this._v8.copy(this.upWorld).applyQuaternion(this._q0).normalize();

    const substeps = 4;
    const subDt = dt / substeps;
    const invDt = 1.0 / dt;
    const bustDrag = rigState && rigState.bustDrag ? rigState.bustDrag : null;

    // Gravity effective acceleration scaled so equilibrium rest sag matches preset.gravitySag
    const gravAccY = this._gravityEnabled ? -(preset.gravitySag * preset.stiffness) : 0.0;

    for (let bi = 0; bi < this._busts.length; bi++) {
      const bs = this._busts[bi];

      // 1. Update anchor world position from live spine_03 matrixWorld
      bs.anchorWorld.copy(bs.restCenterInChest).applyMatrix4(chestAnchor.matrixWorld);

      if (this._frameCount === 0) {
        bs.prevAnchorWorld.copy(bs.anchorWorld);
        bs.anchorVel.set(0, 0, 0);
        bs.prevAnchorVel.set(0, 0, 0);
      }

      // Raw velocity & acceleration of the breast attachment point (captures BOTH linear & angular chest motion!)
      this._v0.subVectors(bs.anchorWorld, bs.prevAnchorWorld).multiplyScalar(invDt);
      const rawSpeedSq = this._v0.lengthSq();
      if (rawSpeedSq > 36.0) {
        this._v0.multiplyScalar(6.0 / Math.sqrt(rawSpeedSq));
      }
      // Smooth velocity slightly to prevent single-frame pointer spikes
      bs.prevAnchorVel.copy(bs.anchorVel);
      bs.anchorVel.lerp(this._v0, 0.55);

      const inertiaAcc = this._v1.subVectors(bs.anchorVel, bs.prevAnchorVel).multiplyScalar(-0.74 * invDt);
      const accSq = inertiaAcc.lengthSq();
      if (accSq > 3025.0) {
        inertiaAcc.multiplyScalar(55.0 / Math.sqrt(accSq));
      }
      bs.prevAnchorWorld.copy(bs.anchorWorld);

      // Check if user is directly dragging this breast
      const isDragged = Boolean(bustDrag && bustDrag.side === bs.side && bustDrag.target && isFiniteVec3(bustDrag.target));
      if (isDragged) {
        this._v2.subVectors(bustDrag.target, bs.anchorWorld);
        const maxPull = 0.065;
        if (this._v2.lengthSq() > maxPull * maxPull) {
          this._v2.setLength(maxPull);
        }
      }

      let contacted = false;
      let maxPen = 0.0;

      // 2. Substepped spring-damper + arm<->bust capsule collision
      for (let s = 0; s < substeps; s++) {
        // Elastic restoring force with firmer ribcage backing (-chestFwd)
        const fwdComp = bs.disp.dot(chestFwd);
        const kBase = preset.stiffness;
        let fx = -kBase * bs.disp.x;
        let fy = -kBase * bs.disp.y + gravAccY;
        let fz = -kBase * bs.disp.z;

        if (fwdComp < 0.0) {
          const extraWall = -kBase * (preset.wallStiffnessMul - 1.0) * fwdComp;
          fx += chestFwd.x * extraWall;
          fy += chestFwd.y * extraWall;
          fz += chestFwd.z * extraWall;
        }

        // Inertial coupling + viscous damping
        fx += inertiaAcc.x - preset.damping * bs.vel.x;
        fy += inertiaAcc.y - preset.damping * bs.vel.y;
        fz += inertiaAcc.z - preset.damping * bs.vel.z;

        // Direct interactive mouse pull spring
        if (isDragged) {
          const kPull = 540.0;
          const cPull = 20.0;
          fx += kPull * (this._v2.x - bs.disp.x) - cPull * bs.vel.x;
          fy += kPull * (this._v2.y - bs.disp.y) - cPull * bs.vel.y;
          fz += kPull * (this._v2.z - bs.disp.z) - cPull * bs.vel.z;
        }

        bs.vel.x += fx * subDt;
        bs.vel.y += fy * subDt;
        bs.vel.z += fz * subDt;

        // Clamp velocity for rock-solid numerical hygiene
        const vSq = bs.vel.lengthSq();
        if (vSq > 25.0) {
          bs.vel.multiplyScalar(5.0 / Math.sqrt(vSq));
        }

        bs.disp.x += bs.vel.x * subDt;
        bs.disp.y += bs.vel.y * subDt;
        bs.disp.z += bs.vel.z * subDt;

        // Live sphere center
        bs.liveCenter.copy(bs.anchorWorld).add(bs.disp);

        // 3. Arm <-> Bust physical capsule collision!
        for (let ci = 0; ci < this._armCapsules.length; ci++) {
          const cap = this._armCapsules[ci];
          const t = closestPointOnSegment(
            bs.liveCenter.x, bs.liveCenter.y, bs.liveCenter.z,
            cap.a.x, cap.a.y, cap.a.z,
            cap.b.x, cap.b.y, cap.b.z,
            this._v3
          );
          const capR = cap.rA + (cap.rB - cap.rA) * t;
          const minDist = bs.radius + capR + 0.003;

          this._v4.subVectors(bs.liveCenter, this._v3);
          const distSq = this._v4.lengthSq();

          if (distSq < minDist * minDist) {
            contacted = true;
            const dist = Math.sqrt(distSq);
            const pen = minDist - dist;
            if (pen > maxPen) maxPen = pen;

            // Outward push normal from arm capsule toward bust
            if (dist > 1e-5) {
              this._v4.multiplyScalar(1.0 / dist);
            } else {
              this._v4.copy(chestLeft).multiplyScalar(bs.sideSign).addScaledVector(chestUp, 0.35).normalize();
            }

            // If arm pushes straight back into ribcage, deflect excess laterally/vertically (anatomical squish!)
            const inwardPush = -this._v4.dot(chestFwd);
            const curFwdDisp = bs.disp.dot(chestFwd);
            if (inwardPush > 0.35 && curFwdDisp < -0.022) {
              // Remove excessive backward component and redirect outward/vertical along tissue plane
              this._v4.addScaledVector(chestFwd, inwardPush * 0.65);
              this._v4.addScaledVector(chestLeft, bs.sideSign * 0.25);
              if (this._v4.lengthSq() > 1e-6) {
                this._v4.normalize();
              } else {
                this._v4.copy(chestLeft).multiplyScalar(bs.sideSign);
              }
            }

            // Positional projection out of the arm capsule
            const push = pen * 0.94;
            bs.disp.addScaledVector(this._v4, push);
            bs.liveCenter.copy(bs.anchorWorld).add(bs.disp);

            // Normal impulse + tangential soft-tissue friction
            const vn = bs.vel.dot(this._v4);
            if (vn < 0.0) {
              bs.vel.addScaledVector(this._v4, -vn * 1.12);
            }
            // Tangential drag
            this._v5.copy(bs.vel).addScaledVector(this._v4, -bs.vel.dot(this._v4));
            bs.vel.addScaledVector(this._v5, -Math.min(0.6, 11.0 * subDt));
          }
        }

        // Enforce soft anatomical bounds (allow slightly more lateral give under active arm collision / drag)
        const maxBound = (contacted || isDragged) ? Math.max(preset.maxDisp + 0.018, 0.056) : preset.maxDisp;
        const dSq = bs.disp.lengthSq();
        if (dSq > maxBound * maxBound) {
          bs.disp.multiplyScalar(maxBound / Math.sqrt(dSq));
        }
        // Prevent penetrating behind the ribcage plane
        const fwdAfter = bs.disp.dot(chestFwd);
        const maxInward = -0.032;
        if (fwdAfter < maxInward) {
          bs.disp.addScaledVector(chestFwd, maxInward - fwdAfter);
        }

        if (!isFiniteVec3(bs.disp) || !isFiniteVec3(bs.vel)) {
          bs.disp.set(0, 0, 0);
          bs.vel.set(0, 0, 0);
        }
      }

      bs.contact = contacted;
      bs.contactDepth = maxPen;
      bs.liveCenter.copy(bs.anchorWorld).add(bs.disp);

      // Volume-preserving squish factor (fast attack on contact, smooth elastic recovery)
      const targetSquish = contacted
        ? clamp((maxPen / (bs.radius * 0.52)) * preset.squishGain, 0.0, 1.0)
        : 0.0;
      const squishRate = targetSquish > bs.squish ? 24.0 : 12.0;
      bs.squish += (targetSquish - bs.squish) * Math.min(1.0, squishRate * dt);

      // 4. Write exact local position, rotation, and volume-preserving scale onto breast bone!
      this._applyBustBoneTransform(bs, this._q0);
    }
  }

  _applyBustBoneTransform(bs, chestDeltaWorldQuat) {
    const bone = bs.bone;
    if (!bone) return;

    // 1. Local Position (exact world-delta -> parent local conversion, safe for any armature scale)
    if (bone.parent) {
      bone.parent.updateMatrixWorld(false);
      this._v0.copy(bs.restPos).applyMatrix4(bone.parent.matrixWorld);
      this._v0.addScaledVector(bs.disp, 0.82);
      this._m0.copy(bone.parent.matrixWorld).invert();
      bone.position.copy(this._v0).applyMatrix4(this._m0);
      bone.parent.getWorldQuaternion(this._qParent);
    } else {
      bone.position.copy(bs.restPos).addScaledVector(bs.disp, 0.82);
      this._qParent.identity();
    }

    // 2. Cantilevered pendulum tilt rotation around actual root-to-center lever arm
    this._v1.copy(bs.restLeverWorld).applyQuaternion(chestDeltaWorldQuat);
    this._v2.copy(this._v1).addScaledVector(bs.disp, 0.92);
    if (this._v1.lengthSq() > 1e-8 && this._v2.lengthSq() > 1e-8) {
      this._v1.normalize();
      this._v2.normalize();
      this._safeSetFromUnitVectors(this._q0, this._v1, this._v2, _UP);
      this._clampQuatAngle(this._q0, 0.46);

      this._qCurWorld.copy(this._qParent).multiply(bs.restQuat);
      this._qDesiredWorld.copy(this._q0).multiply(this._qCurWorld);
      this._qInvParent.copy(this._qParent).invert();
      bone.quaternion.copy(this._qInvParent).multiply(this._qDesiredWorld).normalize();
    } else {
      bone.quaternion.copy(bs.restQuat);
    }

    // 3. Volume-preserving lateral squish along the bone's true forward compression axis
    const sq = bs.squish;
    const ax = bs.localFwdSq.x;
    const ay = bs.localFwdSq.y;
    const az = bs.localFwdSq.z;
    const sx = clamp(1.0 + sq * (0.32 * (1.0 - ax) - 0.25 * ax), 0.78, 1.25);
    const sy = clamp(1.0 + sq * (0.32 * (1.0 - ay) - 0.25 * ay), 0.78, 1.25);
    const sz = clamp(1.0 + sq * (0.32 * (1.0 - az) - 0.25 * az), 0.78, 1.25);
    bone.scale.set(bs.restScale.x * sx, bs.restScale.y * sy, bs.restScale.z * sz);

    if (!isFiniteVec3(bone.position) || !Number.isFinite(bone.quaternion.w)) {
      bone.position.copy(bs.restPos);
      bone.quaternion.copy(bs.restQuat);
      bone.scale.copy(bs.restScale);
    }

    bone.updateMatrixWorld(true);
  }

  // ===========================================================================
  // Real-Time Interactive Skirt Cloth Simulation (CPU-Skinned Bodice + XPBD)
  // ===========================================================================

  _findDressMeshes() {
    const targetName = this.rigMeta.mesh_names?.dress || 'Dress';
    const targetLower = targetName.toLowerCase();
    let exactObj = null;
    let fuzzyObj = null;

    this.root.traverse((obj) => {
      if (!obj || obj.name === 'Dress_ClothSim') return;
      const nl = (obj.name || '').toLowerCase();
      if (nl === targetLower) {
        exactObj = obj;
      } else if (!fuzzyObj && nl.includes('dress') && (obj.isMesh || obj.isSkinnedMesh)) {
        fuzzyObj = obj;
      }
    });

    const chosen = exactObj || fuzzyObj;
    if (!chosen) return [];

    const meshes = [];
    if (chosen.isMesh || chosen.isSkinnedMesh) {
      meshes.push(chosen);
    } else {
      chosen.traverse((child) => {
        if (child && (child.isMesh || child.isSkinnedMesh)) {
          meshes.push(child);
        }
      });
    }
    return meshes;
  }

  _clearDressVertexColors(material) {
    if (!material) return;
    const mats = Array.isArray(material) ? material : [material];
    for (let i = 0; i < mats.length; i++) {
      const m = mats[i];
      if (m && m.vertexColors) {
        m.vertexColors = false;
        m.needsUpdate = true;
      }
    }
  }

  _initClothSystem() {
    this._clothParts = [];
    this._totalClothVerts = 0;
    this._clothRoot = null;

    const dressMeshes = this._findDressMeshes();
    if (dressMeshes.length === 0) return;

    // Disable vertexColors on Dress materials so COLOR_0 pin-weight encoding never tints the skirt cyan
    for (let i = 0; i < dressMeshes.length; i++) {
      this._clearDressVertexColors(dressMeshes[i].material);
    }

    const part = this._buildUnifiedClothMesh(dressMeshes);
    if (part) {
      this._clothParts.push(part);
      this._totalClothVerts = part.numParticles;
      this._clothRoot = part.clothMesh;
    }
  }

  /**
   * Builds ONE unified unskinned THREE.Mesh named 'Dress_ClothSim' from 1 or more Dress primitives
   * (e.g. outer Dress_1 + inner lining Dress_2).
   * - Welds coincident positions across UV seams AND double-sided outer/inner lining (zero seam splits / poke-through).
   * - Accumulates smooth normals per-primitive so inverted inner-lining faces never cancel outer normals.
   * - Shares exact material references with source Dress meshes so Outfit color/roughness switches apply seamlessly.
   */
  _buildUnifiedClothMesh(srcMeshes) {
    const validSrcs = [];
    let totalRenderVerts = 0;
    let totalIndices = 0;
    let anyHasUv = false;
    let anyHasUv1 = false;

    for (let m = 0; m < srcMeshes.length; m++) {
      const sm = srcMeshes[m];
      const g = sm.geometry;
      if (!g || !g.attributes.position) continue;
      sm.updateMatrixWorld(true);
      if (sm.isSkinnedMesh && sm.skeleton) {
        sm.skeleton.update();
      }
      const vc = g.attributes.position.count;
      const ic = g.index ? g.index.count : vc;
      totalRenderVerts += vc;
      totalIndices += ic;
      if (g.attributes.uv) anyHasUv = true;
      if (g.attributes.uv1) anyHasUv1 = true;
      validSrcs.push(sm);
    }
    if (validSrcs.length === 0 || totalRenderVerts === 0) return null;

    const mergedPos = new Float32Array(totalRenderVerts * 3);
    const mergedNorm = new Float32Array(totalRenderVerts * 3);
    const mergedUv = anyHasUv ? new Float32Array(totalRenderVerts * 2) : null;
    const mergedUv1 = anyHasUv1 ? new Float32Array(totalRenderVerts * 2) : null;
    const mergedIdx = new Uint32Array(totalIndices);

    const clothGeo = new THREE.BufferGeometry();
    const materials = [];

    const waistY = Number.isFinite(this.rigMeta.waist_y) ? this.rigMeta.waist_y : 0.96;
    const rampBand = 0.085;

    // Position spatial-hash weld (0.4 mm grid: merges UV seams & coincident outer/inner lining verts)
    const posCellMap = new Map();
    const renderToPhys = new Uint32Array(totalRenderVerts);
    const physRepSrc = [];
    const physRepLocalIdx = [];
    const physPinList = [];
    const physWorldX = [];
    const physWorldY = [];
    const physWorldZ = [];

    // Per-primitive normal spatial-hash weld (0.2 mm grid, isolated by primitive index!)
    const normCellMap = new Map();
    const renderToNorm = new Uint32Array(totalRenderVerts);
    let numNormNodes = 0;

    let vertOffset = 0;
    let idxOffset = 0;
    const tmp = new THREE.Vector3();

    for (let m = 0; m < validSrcs.length; m++) {
      const sm = validSrcs[m];
      const g = sm.geometry;
      const posAttr = g.attributes.position;
      const uvAttr = g.attributes.uv || null;
      const uv1Attr = g.attributes.uv1 || null;
      const colorAttr = g.attributes.color || null;
      const vc = posAttr.count;
      const isSkinned = Boolean(sm.isSkinnedMesh && sm.skeleton && g.attributes.skinIndex && g.attributes.skinWeight);
      const bindMat = isSkinned ? sm.bindMatrix : sm.matrixWorld;

      // Detect whether COLOR_0 carries valid pin-weight gradient on this primitive
      let hasValidColorPins = false;
      if (colorAttr && colorAttr.count === vc) {
        let minR = Infinity;
        let maxR = -Infinity;
        for (let i = 0; i < vc; i++) {
          const r = colorAttr.getX(i);
          if (r < minR) minR = r;
          if (r > maxR) maxR = r;
        }
        if (maxR - minR > 0.2) hasValidColorPins = true;
      }

      for (let i = 0; i < vc; i++) {
        const gIdx = vertOffset + i;
        tmp.fromBufferAttribute(posAttr, i).applyMatrix4(bindMat);
        const x = tmp.x;
        const y = tmp.y;
        const z = tmp.z;

        mergedPos[gIdx * 3] = x;
        mergedPos[gIdx * 3 + 1] = y;
        mergedPos[gIdx * 3 + 2] = z;

        if (mergedUv && uvAttr) {
          mergedUv[gIdx * 2] = uvAttr.getX(i);
          mergedUv[gIdx * 2 + 1] = uvAttr.getY(i);
        }
        if (mergedUv1 && uv1Attr) {
          mergedUv1[gIdx * 2] = uv1Attr.getX(i);
          mergedUv1[gIdx * 2 + 1] = uv1Attr.getY(i);
        }

        const pinW = hasValidColorPins
          ? clamp(colorAttr.getX(i), 0.0, 1.0)
          : clamp((y - (waistY - rampBand)) / rampBand, 0.0, 1.0);

        const posKey = `${Math.round(x * 2500)},${Math.round(y * 2500)},${Math.round(z * 2500)}`;
        let pid = posCellMap.get(posKey);
        if (pid === undefined) {
          pid = physRepLocalIdx.length;
          posCellMap.set(posKey, pid);
          physRepSrc.push(m);
          physRepLocalIdx.push(i);
          physPinList.push(pinW);
          physWorldX.push(x);
          physWorldY.push(y);
          physWorldZ.push(z);
        } else if (pinW > physPinList[pid]) {
          physPinList[pid] = pinW;
        }
        renderToPhys[gIdx] = pid;

        const normKey = `${m}:${Math.round(x * 5000)},${Math.round(y * 5000)},${Math.round(z * 5000)}`;
        let nid = normCellMap.get(normKey);
        if (nid === undefined) {
          nid = numNormNodes++;
          normCellMap.set(normKey, nid);
        }
        renderToNorm[gIdx] = nid;
      }

      const idxAttr = g.index;
      const ic = idxAttr ? idxAttr.count : vc;
      if (idxAttr) {
        for (let k = 0; k < ic; k++) {
          mergedIdx[idxOffset + k] = vertOffset + idxAttr.getX(k);
        }
      } else {
        for (let k = 0; k < ic; k++) {
          mergedIdx[idxOffset + k] = vertOffset + k;
        }
      }

      clothGeo.addGroup(idxOffset, ic, m);
      materials.push(Array.isArray(sm.material) ? sm.material[0] : sm.material);

      vertOffset += vc;
      idxOffset += ic;
    }

    clothGeo.setAttribute('position', new THREE.BufferAttribute(mergedPos, 3));
    clothGeo.setAttribute('normal', new THREE.BufferAttribute(mergedNorm, 3));
    if (mergedUv) clothGeo.setAttribute('uv', new THREE.BufferAttribute(mergedUv, 2));
    if (mergedUv1) clothGeo.setAttribute('uv1', new THREE.BufferAttribute(mergedUv1, 2));
    clothGeo.setIndex(new THREE.BufferAttribute(mergedIdx, 1));

    const clothMat = materials.length === 1 ? materials[0] : materials;
    const clothMesh = new THREE.Mesh(clothGeo, clothMat);
    clothMesh.name = 'Dress_ClothSim';
    clothMesh.castShadow = validSrcs[0].castShadow;
    clothMesh.receiveShadow = validSrcs[0].receiveShadow;
    clothMesh.frustumCulled = false;
    this.root.add(clothMesh);

    const numParticles = physRepLocalIdx.length;
    const pinWeights = new Float32Array(numParticles);
    const invMass = new Float32Array(numParticles);
    const pos = new Float32Array(numParticles * 3);
    const prevPos = new Float32Array(numParticles * 3);
    const skinnedPos = new Float32Array(numParticles * 3);
    const prevSkinnedPos = new Float32Array(numParticles * 3);
    const restBindPos = new Float32Array(numParticles * 3);
    const physSrcIdx = new Uint16Array(numParticles);
    const skinIdx = new Uint16Array(numParticles * 4);
    const skinWgt = new Float32Array(numParticles * 4);

    const freeIdxList = [];
    const pinnedIdxList = [];

    for (let p = 0; p < numParticles; p++) {
      const rx = physWorldX[p];
      const ry = physWorldY[p];
      const rz = physWorldZ[p];
      const p3 = p * 3;
      pos[p3] = rx; pos[p3 + 1] = ry; pos[p3 + 2] = rz;
      prevPos[p3] = rx; prevPos[p3 + 1] = ry; prevPos[p3 + 2] = rz;
      skinnedPos[p3] = rx; skinnedPos[p3 + 1] = ry; skinnedPos[p3 + 2] = rz;
      prevSkinnedPos[p3] = rx; prevSkinnedPos[p3 + 1] = ry; prevSkinnedPos[p3 + 2] = rz;
      restBindPos[p3] = rx; restBindPos[p3 + 1] = ry; restBindPos[p3 + 2] = rz;

      const pw = physPinList[p];
      pinWeights[p] = pw;
      if (pw >= 0.985) {
        invMass[p] = 0.0;
        pinnedIdxList.push(p);
      } else {
        invMass[p] = 1.0 - pw * 0.65;
        freeIdxList.push(p);
      }

      const srcM = physRepSrc[p];
      const localR = physRepLocalIdx[p];
      physSrcIdx[p] = srcM;
      const sm = validSrcs[srcM];
      const g = sm.geometry;
      if (sm.isSkinnedMesh && sm.skeleton && g.attributes.skinIndex && g.attributes.skinWeight) {
        const si = g.attributes.skinIndex;
        const sw = g.attributes.skinWeight;
        let w0 = sw.getX(localR);
        let w1 = sw.getY(localR);
        let w2 = sw.getZ(localR);
        let w3 = sw.getW(localR);
        const wSum = w0 + w1 + w2 + w3;
        if (wSum > 1e-6) {
          const invSum = 1.0 / wSum;
          w0 *= invSum; w1 *= invSum; w2 *= invSum; w3 *= invSum;
        } else {
          w0 = 1.0; w1 = 0; w2 = 0; w3 = 0;
        }
        const p4 = p * 4;
        skinIdx[p4] = si.getX(localR);
        skinIdx[p4 + 1] = si.getY(localR);
        skinIdx[p4 + 2] = si.getZ(localR);
        skinIdx[p4 + 3] = si.getW(localR);
        skinWgt[p4] = w0;
        skinWgt[p4 + 1] = w1;
        skinWgt[p4 + 2] = w2;
        skinWgt[p4 + 3] = w3;
      }
    }

    // Build welded triangle indices (for position lookup & per-primitive normals) + XPBD constraints
    const triCount = Math.floor(totalIndices / 3);
    const physTris = new Uint32Array(triCount * 3);
    const normTris = new Uint32Array(triCount * 3);
    const normNodes = new Float32Array(numNormNodes * 3);

    const edgeToOpp = new Map();
    const structPairs = [];
    const bendPairs = [];
    const bendSeen = new Set();

    const registerEdge = (a, b, opp) => {
      if (a === b) return;
      const lo = a < b ? a : b;
      const hi = a < b ? b : a;
      const key = lo * 65536 + hi;
      const prevOpp = edgeToOpp.get(key);
      if (prevOpp === undefined) {
        edgeToOpp.set(key, opp);
        if (invMass[lo] > 0 || invMass[hi] > 0) {
          structPairs.push(lo, hi);
        }
      } else if (prevOpp !== opp) {
        const blo = prevOpp < opp ? prevOpp : opp;
        const bhi = prevOpp < opp ? opp : prevOpp;
        if (invMass[blo] > 0 || invMass[bhi] > 0) {
          const bKey = blo * 65536 + bhi;
          if (!bendSeen.has(bKey)) {
            bendSeen.add(bKey);
            bendPairs.push(blo, bhi);
          }
        }
      }
    };

    for (let t = 0; t < triCount; t++) {
      const t3 = t * 3;
      const r0 = mergedIdx[t3];
      const r1 = mergedIdx[t3 + 1];
      const r2 = mergedIdx[t3 + 2];
      const p0 = renderToPhys[r0];
      const p1 = renderToPhys[r1];
      const p2 = renderToPhys[r2];
      physTris[t3] = p0;
      physTris[t3 + 1] = p1;
      physTris[t3 + 2] = p2;
      normTris[t3] = renderToNorm[r0];
      normTris[t3 + 1] = renderToNorm[r1];
      normTris[t3 + 2] = renderToNorm[r2];

      registerEdge(p0, p1, p2);
      registerEdge(p1, p2, p0);
      registerEdge(p2, p0, p1);
    }

    const packConstraints = (pairs) => {
      const count = pairs.length >> 1;
      const idxA = new Uint32Array(count);
      const idxB = new Uint32Array(count);
      const restLen = new Float32Array(count);
      let out = 0;
      for (let i = 0; i < count; i++) {
        const a = pairs[i * 2];
        const b = pairs[i * 2 + 1];
        const dx = pos[b * 3] - pos[a * 3];
        const dy = pos[b * 3 + 1] - pos[a * 3 + 1];
        const dz = pos[b * 3 + 2] - pos[a * 3 + 2];
        const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (len > 1e-5) {
          idxA[out] = a;
          idxB[out] = b;
          restLen[out] = len;
          out++;
        }
      }
      return {
        count: out,
        idxA: out === count ? idxA : idxA.subarray(0, out),
        idxB: out === count ? idxB : idxB.subarray(0, out),
        restLen: out === count ? restLen : restLen.subarray(0, out),
      };
    };

    const structCons = packConstraints(structPairs);
    const bendCons = packConstraints(bendPairs);

    // Collect unique skeletons once so skeleton.update() is called only once per skeleton per frame
    const uniqueSkeletons = [];
    const skelSet = new Set();
    for (let m = 0; m < validSrcs.length; m++) {
      const sk = validSrcs[m].skeleton;
      if (validSrcs[m].isSkinnedMesh && sk && !skelSet.has(sk)) {
        skelSet.add(sk);
        uniqueSkeletons.push(sk);
      }
    }

    const part = {
      srcMeshes: validSrcs,
      uniqueSkeletons,
      clothMesh,
      clothGeo,
      renderCount: totalRenderVerts,
      numParticles,
      numNormNodes,
      renderToPhys,
      renderToNorm,
      pinWeights,
      invMass,
      freeIndices: new Uint32Array(freeIdxList),
      pinnedIndices: new Uint32Array(pinnedIdxList),
      pos,
      prevPos,
      skinnedPos,
      prevSkinnedPos,
      normNodes,
      restBindPos,
      physSrcIdx,
      skinIdx,
      skinWgt,
      physTris,
      normTris,
      triCount,
      structCons,
      bendCons,
      tetBinding: null,
      tetBoundMask: null,
      needsSync: true,
    };

    this._evaluatePartSkinning(part);
    if (this._tetSoft) {
      part.tetBinding = this._tetSoft.bindExternalMeshPoints(part.skinnedPos);
      if (!this._dressTetBinding && part.tetBinding) {
        this._dressTetBinding = part.tetBinding;
      }
      if (part.tetBinding && part.tetBinding.count > 0) {
        const mask = new Uint8Array(numParticles);
        const bIdx = part.tetBinding.indices;
        for (let k = 0; k < bIdx.length; k++) mask[bIdx[k]] = 1;
        part.tetBoundMask = mask;
        this._tetSoft.evaluateExternalDeformAndClearance(
          part.tetBinding,
          part.skinnedPos,
          part.skinnedPos,
          0.0042
        );
      }
    }
    part.pos.set(part.skinnedPos);
    if (this._tetSoft && this._bodyGridReady) {
      this._enforceClothBustClearance(part, 0.0042);
      part.skinnedPos.set(part.pos);
    }
    part.prevPos.set(part.skinnedPos);
    part.prevSkinnedPos.set(part.skinnedPos);
    this._writePartGeometry(part);
    part.needsSync = false;

    return part;
  }

  _evaluatePartSkinning(part) {
    const {
      srcMeshes, uniqueSkeletons, numParticles, restBindPos, physSrcIdx, skinIdx, skinWgt, skinnedPos,
    } = part;

    for (let s = 0; s < uniqueSkeletons.length; s++) {
      uniqueSkeletons[s].update();
    }

    // Fast path: all primitives share one attached skeleton (standard glTF multi-primitive SkinnedMesh)
    const singleSkel = uniqueSkeletons.length === 1 && srcMeshes.every((m) => m.isSkinnedMesh && m.bindMode !== 'detached');
    if (singleSkel) {
      const bm = uniqueSkeletons[0].boneMatrices;
      for (let p = 0; p < numParticles; p++) {
        const p3 = p * 3;
        const p4 = p * 4;
        const vx = restBindPos[p3];
        const vy = restBindPos[p3 + 1];
        const vz = restBindPos[p3 + 2];

        let sx = 0.0;
        let sy = 0.0;
        let sz = 0.0;

        const w0 = skinWgt[p4];
        if (w0 > 0) {
          const o = skinIdx[p4] * 16;
          sx += (bm[o] * vx + bm[o + 4] * vy + bm[o + 8] * vz + bm[o + 12]) * w0;
          sy += (bm[o + 1] * vx + bm[o + 5] * vy + bm[o + 9] * vz + bm[o + 13]) * w0;
          sz += (bm[o + 2] * vx + bm[o + 6] * vy + bm[o + 10] * vz + bm[o + 14]) * w0;
        }
        const w1 = skinWgt[p4 + 1];
        if (w1 > 0) {
          const o = skinIdx[p4 + 1] * 16;
          sx += (bm[o] * vx + bm[o + 4] * vy + bm[o + 8] * vz + bm[o + 12]) * w1;
          sy += (bm[o + 1] * vx + bm[o + 5] * vy + bm[o + 9] * vz + bm[o + 13]) * w1;
          sz += (bm[o + 2] * vx + bm[o + 6] * vy + bm[o + 10] * vz + bm[o + 14]) * w1;
        }
        const w2 = skinWgt[p4 + 2];
        if (w2 > 0) {
          const o = skinIdx[p4 + 2] * 16;
          sx += (bm[o] * vx + bm[o + 4] * vy + bm[o + 8] * vz + bm[o + 12]) * w2;
          sy += (bm[o + 1] * vx + bm[o + 5] * vy + bm[o + 9] * vz + bm[o + 13]) * w2;
          sz += (bm[o + 2] * vx + bm[o + 6] * vy + bm[o + 10] * vz + bm[o + 14]) * w2;
        }
        const w3 = skinWgt[p4 + 3];
        if (w3 > 0) {
          const o = skinIdx[p4 + 3] * 16;
          sx += (bm[o] * vx + bm[o + 4] * vy + bm[o + 8] * vz + bm[o + 12]) * w3;
          sy += (bm[o + 1] * vx + bm[o + 5] * vy + bm[o + 9] * vz + bm[o + 13]) * w3;
          sz += (bm[o + 2] * vx + bm[o + 6] * vy + bm[o + 10] * vz + bm[o + 14]) * w3;
        }

        skinnedPos[p3] = sx;
        skinnedPos[p3 + 1] = sy;
        skinnedPos[p3 + 2] = sz;
      }
      return;
    }

    // General path (supports detached bindMode or unskinned static fallback)
    for (let p = 0; p < numParticles; p++) {
      const p3 = p * 3;
      const vx = restBindPos[p3];
      const vy = restBindPos[p3 + 1];
      const vz = restBindPos[p3 + 2];
      const sm = srcMeshes[physSrcIdx[p]];

      if (!sm.isSkinnedMesh || !sm.skeleton) {
        const me = sm.matrixWorld.elements;
        skinnedPos[p3] = me[0] * vx + me[4] * vy + me[8] * vz + me[12];
        skinnedPos[p3 + 1] = me[1] * vx + me[5] * vy + me[9] * vz + me[13];
        skinnedPos[p3 + 2] = me[2] * vx + me[6] * vy + me[10] * vz + me[14];
        continue;
      }

      const bm = sm.skeleton.boneMatrices;
      const p4 = p * 4;
      let sx = 0.0;
      let sy = 0.0;
      let sz = 0.0;
      for (let j = 0; j < 4; j++) {
        const w = skinWgt[p4 + j];
        if (w <= 0) continue;
        const o = skinIdx[p4 + j] * 16;
        sx += (bm[o] * vx + bm[o + 4] * vy + bm[o + 8] * vz + bm[o + 12]) * w;
        sy += (bm[o + 1] * vx + bm[o + 5] * vy + bm[o + 9] * vz + bm[o + 13]) * w;
        sz += (bm[o + 2] * vx + bm[o + 6] * vy + bm[o + 10] * vz + bm[o + 14]) * w;
      }

      if (sm.bindMode === 'detached') {
        this._m1.multiplyMatrices(sm.matrixWorld, sm.bindMatrixInverse);
        const pe = this._m1.elements;
        skinnedPos[p3] = pe[0] * sx + pe[4] * sy + pe[8] * sz + pe[12];
        skinnedPos[p3 + 1] = pe[1] * sx + pe[5] * sy + pe[9] * sz + pe[13];
        skinnedPos[p3 + 2] = pe[2] * sx + pe[6] * sy + pe[10] * sz + pe[14];
      } else {
        skinnedPos[p3] = sx;
        skinnedPos[p3 + 1] = sy;
        skinnedPos[p3 + 2] = sz;
      }
    }
  }

  _solveDistanceConstraints(pos, invMass, cons, alphaOverDtSq, reverse) {
    const { count, idxA, idxB, restLen } = cons;
    const start = reverse ? count - 1 : 0;
    const end = reverse ? -1 : count;
    const step = reverse ? -1 : 1;

    for (let i = start; i !== end; i += step) {
      const a = idxA[i];
      const b = idxB[i];
      const wa = invMass[a];
      const wb = invMass[b];
      const wSum = wa + wb;
      if (wSum <= 0) continue;

      const a3 = a * 3;
      const b3 = b * 3;
      const dx = pos[b3] - pos[a3];
      const dy = pos[b3 + 1] - pos[a3 + 1];
      const dz = pos[b3 + 2] - pos[a3 + 2];
      const lenSq = dx * dx + dy * dy + dz * dz;
      if (lenSq < 1e-12) continue;

      const len = Math.sqrt(lenSq);
      const diff = (len - restLen[i]) / ((wSum + alphaOverDtSq) * len);
      const cx = dx * diff;
      const cy = dy * diff;
      const cz = dz * diff;

      if (wa > 0) {
        pos[a3] += cx * wa;
        pos[a3 + 1] += cy * wa;
        pos[a3 + 2] += cz * wa;
      }
      if (wb > 0) {
        pos[b3] -= cx * wb;
        pos[b3 + 1] -= cy * wb;
        pos[b3 + 2] -= cz * wb;
      }
    }
  }

  _rebuildBodyBustGrid() {
    const tet = this._tetSoft;
    if (!tet || !this._bodyGridHead || !this._bodyGridNext) {
      this._bodyGridReady = false;
      return;
    }
    const bPos = tet._liveBodyWorldPos;
    const bCount = tet._totalBodyBustVerts || 0;
    if (bCount <= 0 || !bPos) {
      this._bodyGridReady = false;
      return;
    }

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    for (let bi = 0; bi < bCount; bi++) {
      const b3 = bi * 3;
      const x = bPos[b3];
      const y = bPos[b3 + 1];
      const z = bPos[b3 + 2];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }

    const pad = 0.025;
    minX -= pad; maxX += pad;
    minY -= pad; maxY += pad;
    minZ -= pad; maxZ += pad;

    const dx = this._bodyGridDimX;
    const dy = this._bodyGridDimY;
    const dz = this._bodyGridDimZ;
    const cellX = Math.max(0.022, (maxX - minX) / dx);
    const cellY = Math.max(0.022, (maxY - minY) / dy);
    const cellZ = Math.max(0.022, (maxZ - minZ) / dz);
    const invX = 1.0 / cellX;
    const invY = 1.0 / cellY;
    const invZ = 1.0 / cellZ;

    this._bodyGridMinX = minX; this._bodyGridMaxX = maxX;
    this._bodyGridMinY = minY; this._bodyGridMaxY = maxY;
    this._bodyGridMinZ = minZ; this._bodyGridMaxZ = maxZ;
    this._bodyGridInvX = invX; this._bodyGridInvY = invY; this._bodyGridInvZ = invZ;

    const head = this._bodyGridHead;
    const next = this._bodyGridNext;
    head.fill(-1);
    const dxMax = dx - 1;
    const dyMax = dy - 1;
    const dzMax = dz - 1;
    const strideY = dx;
    const strideZ = dx * dy;

    for (let bi = 0; bi < bCount; bi++) {
      const b3 = bi * 3;
      const cx = clamp(((bPos[b3] - minX) * invX) | 0, 0, dxMax);
      const cy = clamp(((bPos[b3 + 1] - minY) * invY) | 0, 0, dyMax);
      const cz = clamp(((bPos[b3 + 2] - minZ) * invZ) | 0, 0, dzMax);
      const cell = cx + cy * strideY + cz * strideZ;
      next[bi] = head[cell];
      head[cell] = bi;
    }
    this._bodyGridReady = true;
  }

  _enforceClothBustClearance(part, clearanceM = 0.0042) {
    const tet = this._tetSoft;
    if (!tet || !this._bodyGridReady || clearanceM <= 0.0) return;

    const liveBPos = tet._liveBodyWorldPos;
    const liveBNorm = tet._liveBodyWorldNorm;
    const bodyCount = tet._totalBodyBustVerts || 0;
    if (bodyCount <= 0 || !liveBPos || !liveBNorm) return;

    const head = this._bodyGridHead;
    const next = this._bodyGridNext;
    const minX = this._bodyGridMinX;
    const maxX = this._bodyGridMaxX;
    const minY = this._bodyGridMinY;
    const maxY = this._bodyGridMaxY;
    const minZ = this._bodyGridMinZ;
    const maxZ = this._bodyGridMaxZ;
    const invX = this._bodyGridInvX;
    const invY = this._bodyGridInvY;
    const invZ = this._bodyGridInvZ;
    const dxMax = this._bodyGridDimX - 1;
    const dyMax = this._bodyGridDimY - 1;
    const dzMax = this._bodyGridDimZ - 1;
    const strideY = this._bodyGridDimX;
    const strideZ = this._bodyGridDimX * this._bodyGridDimY;

    const { pos, prevPos, invMass, numParticles, tetBoundMask } = part;
    const nearCheckSq = 0.024 * 0.024;
    const closestBoundSq = 0.038 * 0.038;
    const closestFreeSq = 0.028 * 0.028;

    for (let p = 0; p < numParticles; p++) {
      const p3 = p * 3;
      const origX = pos[p3];
      const origY = pos[p3 + 1];
      const origZ = pos[p3 + 2];
      let px = origX;
      let py = origY;
      let pz = origZ;
      if (px < minX || px > maxX || py < minY || py > maxY || pz < minZ || pz > maxZ) continue;

      const isBound = tetBoundMask ? tetBoundMask[p] === 1 : false;
      const closestLimSq = isBound ? closestBoundSq : closestFreeSq;

      const cx = clamp(((px - minX) * invX) | 0, 0, dxMax);
      const cy = clamp(((py - minY) * invY) | 0, 0, dyMax);
      const cz = clamp(((pz - minZ) * invZ) | 0, 0, dzMax);
      const x0 = cx > 0 ? cx - 1 : 0;
      const x1 = cx < dxMax ? cx + 1 : dxMax;
      const y0 = cy > 0 ? cy - 1 : 0;
      const y1 = cy < dyMax ? cy + 1 : dyMax;
      const z0 = cz > 0 ? cz - 1 : 0;
      const z1 = cz < dzMax ? cz + 1 : dzMax;

      // Single C1-smooth inverse-distance weighted surface plane query (eliminates discrete normal shiver!)
      let wSum = 0.0;
      let spx = 0.0, spy = 0.0, spz = 0.0;
      let snx = 0.0, sny = 0.0, snz = 0.0;
      let closestBi = -1;
      let closestDistSq = Infinity;

      for (let gz = z0; gz <= z1; gz++) {
        const zOff = gz * strideZ;
        for (let gy = y0; gy <= y1; gy++) {
          const yzOff = zOff + gy * strideY;
          for (let gx = x0; gx <= x1; gx++) {
            for (let bi = head[yzOff + gx]; bi >= 0; bi = next[bi]) {
              const b3 = bi * 3;
              const bx = liveBPos[b3];
              const by = liveBPos[b3 + 1];
              const bz = liveBPos[b3 + 2];
              const dx = px - bx;
              const dy = py - by;
              const dz = pz - bz;
              const dSq = dx * dx + dy * dy + dz * dz;
              if (dSq < closestDistSq) {
                closestDistSq = dSq;
                closestBi = bi;
              }
              if (dSq >= nearCheckSq) continue;
              const wN = 1.0 / (dSq + 1.8e-5);
              wSum += wN;
              spx += bx * wN; spy += by * wN; spz += bz * wN;
              snx += liveBNorm[b3] * wN; sny += liveBNorm[b3 + 1] * wN; snz += liveBNorm[b3 + 2] * wN;
            }
          }
        }
      }

      let movedAny = false;
      if (wSum > 0.0 && closestDistSq < closestLimSq) {
        const invW = 1.0 / wSum;
        spx *= invW; spy *= invW; spz *= invW;
        const nLen = Math.sqrt(snx * snx + sny * sny + snz * snz);
        if (nLen > 1e-6) {
          const invN = 1.0 / nLen;
          snx *= invN; sny *= invN; snz *= invN;
          const nDist = (px - spx) * snx + (py - spy) * sny + (pz - spz) * snz;
          if (nDist < clearanceM && nDist > -0.048) {
            const push = clearanceM - nDist;
            px += snx * push;
            py += sny * push;
            pz += snz * push;
            movedAny = true;
          }
        }
      }

      // Exact closest-vertex safety guard so penetration remains strictly 0
      if (closestBi >= 0 && closestDistSq < closestLimSq) {
        const b3 = closestBi * 3;
        const dx = px - liveBPos[b3];
        const dy = py - liveBPos[b3 + 1];
        const dz = pz - liveBPos[b3 + 2];
        const nx = liveBNorm[b3];
        const ny = liveBNorm[b3 + 1];
        const nz = liveBNorm[b3 + 2];
        const nDist = dx * nx + dy * ny + dz * nz;
        if (nDist < clearanceM - 0.0002 && nDist > -0.048) {
          const tSq = (dx * dx + dy * dy + dz * dz) - nDist * nDist;
          if (isBound || nDist < 0.0 || tSq < 0.012 * 0.012) {
            const push = clearanceM - nDist;
            px += nx * push;
            py += ny * push;
            pz += nz * push;
            movedAny = true;
          }
        }
      }

      if (movedAny) {
        pos[p3] = px;
        pos[p3 + 1] = py;
        pos[p3 + 2] = pz;
        const rdx = px - origX;
        const rdy = py - origY;
        const rdz = pz - origZ;
        // Advance prevPos by 92% of clearance depenetration so free/semi-pinned bodice never gets kicked outward!
        if (invMass[p] > 0.0) {
          prevPos[p3] += rdx * 0.92;
          prevPos[p3 + 1] += rdy * 0.92;
          prevPos[p3 + 2] += rdz * 0.92;
          // Accumulate Newton-3rd-law reaction force from live bodice cloth back onto left/right soft tet cage!
          this._clothCoupledCount++;
          const gain = 18.0;
          if (px >= 0.0) {
            this._clothReactAccumL.x -= rdx * gain;
            this._clothReactAccumL.y -= rdy * gain;
            this._clothReactAccumL.z -= rdz * gain;
          } else {
            this._clothReactAccumR.x -= rdx * gain;
            this._clothReactAccumR.y -= rdy * gain;
            this._clothReactAccumR.z -= rdz * gain;
          }
        }
      }
    }
  }

  _updateClothSkinnedOnly(part) {
    part.prevSkinnedPos.set(part.skinnedPos);
    this._evaluatePartSkinning(part);
    if (this._tetSoft && part.tetBinding && part.tetBinding.count > 0) {
      this._tetSoft.evaluateExternalDeformAndClearance(
        part.tetBinding,
        part.skinnedPos,
        part.skinnedPos,
        0.0042
      );
    }
    part.pos.set(part.skinnedPos);
    if (this._tetSoft && this._bodyGridReady) {
      this._enforceClothBustClearance(part, 0.0042);
    }
    part.prevPos.set(part.pos);
    part.needsSync = false;
    this._writePartGeometry(part);
  }

  _stepClothPart(part, dt) {
    // 1. Evaluate exact CPU skinning for current pose (+ volumetric tet bodice deform & clearance)
    part.prevSkinnedPos.set(part.skinnedPos);
    this._evaluatePartSkinning(part);
    if (this._tetSoft && part.tetBinding && part.tetBinding.count > 0) {
      this._tetSoft.evaluateExternalDeformAndClearance(
        part.tetBinding,
        part.skinnedPos,
        part.skinnedPos,
        0.0042
      );
    }

    if (part.needsSync) {
      part.pos.set(part.skinnedPos);
      part.prevPos.set(part.skinnedPos);
      part.prevSkinnedPos.set(part.skinnedPos);
      part.needsSync = false;
      this._writePartGeometry(part);
      return;
    }

    const {
      pos, prevPos, skinnedPos, prevSkinnedPos,
      pinWeights, invMass, freeIndices, pinnedIndices,
      structCons, bendCons,
    } = part;

    const substeps = clamp(Math.round(dt * 240), 3, 6);
    const subDt = dt / substeps;
    const invSubDt = 1.0 / subDt;
    const subDtSq = subDt * subDt;
    const gravY = this._gravityEnabled ? -9.81 : 0.0;
    const dragFactor = Math.exp(-3.1 * subDt);
    const maxStepDist = 5.0 * subDt;
    const maxStepDistSq = maxStepDist * maxStepDist;

    const alphaStruct = 1.8e-6 / subDtSq;
    const alphaBend = 0.0055 / subDtSq;

    const freeCount = freeIndices.length;
    const pinnedCount = pinnedIndices.length;
    const clothCaps = this._clothCapsules;
    const capCount = clothCaps.length;
    const bustL = this._bustL;
    const bustR = this._bustR;
    const useTetMask = Boolean(this._tetSoft && part.tetBoundMask);
    const tetBoundMask = part.tetBoundMask;
    const bustMarginL = bustL.radius + (useTetMask ? 0.003 : 0.009);
    const bustMarginR = bustR.radius + (useTetMask ? 0.003 : 0.009);
    const bustMarginLSq = bustMarginL * bustMarginL;
    const bustMarginRSq = bustMarginR * bustMarginR;
    const clothThickness = 0.008;
    const floorY = 0.012;

    for (let s = 0; s < substeps; s++) {
      const frac = (s + 1) / substeps;
      const invFrac = 1.0 - frac;

      // A. Verlet prediction for free skirt vertices
      for (let k = 0; k < freeCount; k++) {
        const p = freeIndices[k];
        const p3 = p * 3;
        const x = pos[p3];
        const y = pos[p3 + 1];
        const z = pos[p3 + 2];

        let vx = (x - prevPos[p3]) * dragFactor;
        let vy = (y - prevPos[p3 + 1]) * dragFactor;
        let vz = (z - prevPos[p3 + 2]) * dragFactor;

        const vSq = vx * vx + vy * vy + vz * vz;
        if (vSq > maxStepDistSq) {
          const sc = maxStepDist / Math.sqrt(vSq);
          vx *= sc;
          vy *= sc;
          vz *= sc;
        }

        prevPos[p3] = x;
        prevPos[p3 + 1] = y;
        prevPos[p3 + 2] = z;

        pos[p3] = x + vx;
        pos[p3 + 1] = y + vy + gravY * subDtSq;
        pos[p3 + 2] = z + vz;

        // Smooth tether in transition bands + gentle elastic drape memory on free front bodice
        // so collarbone & under-bust folds never dip behind upper sternum or ribcage!
        const pw = pinWeights[p];
        const waistY = this.rigMeta?.waist_y || 0.93;
        if (pw > 0.001) {
          const tx = prevSkinnedPos[p3] * invFrac + skinnedPos[p3] * frac;
          const ty = prevSkinnedPos[p3 + 1] * invFrac + skinnedPos[p3 + 1] * frac;
          const tz = prevSkinnedPos[p3 + 2] * invFrac + skinnedPos[p3 + 2] * frac;
          const blend = pw * pw * 0.42;
          pos[p3] += (tx - pos[p3]) * blend;
          pos[p3 + 1] += (ty - pos[p3 + 1]) * blend;
          pos[p3 + 2] += (tz - pos[p3 + 2]) * blend;
        } else if (useTetMask && tetBoundMask[p] === 1) {
          const tx = prevSkinnedPos[p3] * invFrac + skinnedPos[p3] * frac;
          const ty = prevSkinnedPos[p3 + 1] * invFrac + skinnedPos[p3 + 1] * frac;
          const tz = prevSkinnedPos[p3 + 2] * invFrac + skinnedPos[p3 + 2] * frac;
          pos[p3] += (tx - pos[p3]) * 0.08;
          pos[p3 + 1] += (ty - pos[p3 + 1]) * 0.08;
          pos[p3 + 2] += (tz - pos[p3 + 2]) * 0.08;
        } else if (y > waistY + 0.01) {
          const tx = prevSkinnedPos[p3] * invFrac + skinnedPos[p3] * frac;
          const ty = prevSkinnedPos[p3 + 1] * invFrac + skinnedPos[p3 + 1] * frac;
          const tz = prevSkinnedPos[p3 + 2] * invFrac + skinnedPos[p3 + 2] * frac;
          // Slightly stronger drape memory right under the collarbone (y > 1.24) prevents upper-chest peek!
          const upperMem = y > 1.24 ? 0.24 : 0.10;
          pos[p3] += (tx - pos[p3]) * upperMem;
          pos[p3 + 1] += (ty - pos[p3 + 1]) * upperMem;
          pos[p3 + 2] += (tz - pos[p3 + 2]) * upperMem;
        }
      }

      // B. Interpolate hard-pinned bodice/waist vertices smoothly across substeps
      for (let k = 0; k < pinnedCount; k++) {
        const p = pinnedIndices[k];
        const p3 = p * 3;
        prevPos[p3] = pos[p3];
        prevPos[p3 + 1] = pos[p3 + 1];
        prevPos[p3 + 2] = pos[p3 + 2];
        pos[p3] = prevSkinnedPos[p3] * invFrac + skinnedPos[p3] * frac;
        pos[p3 + 1] = prevSkinnedPos[p3 + 1] * invFrac + skinnedPos[p3 + 1] * frac;
        pos[p3 + 2] = prevSkinnedPos[p3 + 2] * invFrac + skinnedPos[p3 + 2] * frac;
      }

      // C. XPBD distance constraints (alternating sweep direction for symmetry)
      const rev = (s & 1) === 1;
      this._solveDistanceConstraints(pos, invMass, structCons, alphaStruct, rev);
      this._solveDistanceConstraints(pos, invMass, bendCons, alphaBend, !rev);
      // Second crisp structural pass prevents skirt sag/stretching
      this._solveDistanceConstraints(pos, invMass, structCons, alphaStruct, !rev);
      // Mid-step live bodice <-> soft bust coupling keeps free front bodice hugging the deforming soft tissue
      if (this._tetSoft && this._bodyGridReady && (s === 0 || s === substeps - 1)) {
        this._enforceClothBustClearance(part, 0.0046);
      }

      // D. Body capsule + live bust sphere + studio floor collisions (zero-rebound contact velocity damping)
      for (let k = 0; k < freeCount; k++) {
        const p = freeIndices[k];
        const p3 = p * 3;
        const preX = pos[p3];
        const preY = pos[p3 + 1];
        const preZ = pos[p3 + 2];
        let px = preX;
        let py = preY;
        let pz = preZ;
        let hit = false;

        for (let ci = 0; ci < capCount; ci++) {
          const cap = clothCaps[ci];
          // Free upper-bodice verts collide against the exact live bodyBustGrid rather than the
          // oversized coarse torso cylinder (prevents a waist-ledge step above the slim belt!).
          if (cap.id === 'torso' && py > (this.rigMeta?.waist_y || 0.95) + 0.03) {
            continue;
          }
          const ax = cap.a.x;
          const ay = cap.a.y;
          const az = cap.a.z;
          const abx = cap.b.x - ax;
          const aby = cap.b.y - ay;
          const abz = cap.b.z - az;
          const lenSq = abx * abx + aby * aby + abz * abz;
          let t = 0.0;
          if (lenSq > 1e-10) {
            t = clamp(((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / lenSq, 0.0, 1.0);
          }
          const qx = ax + abx * t;
          const qy = ay + aby * t;
          const qz = az + abz * t;
          const dx = px - qx;
          const dy = py - qy;
          const dz = pz - qz;
          // Generous quadriceps clearance on thighs prevents mini-skirt front/side poke-through on deep knee bends!
          const extraCapPad = cap.id && cap.id.startsWith('thigh') ? 0.022 : 0.0;
          const minR = cap.rA + (cap.rB - cap.rA) * t + clothThickness + extraCapPad;
          const distSq = dx * dx + dy * dy + dz * dz;
          if (distSq < minR * minR) {
            if (distSq > 1e-10) {
              const sc = minR / Math.sqrt(distSq);
              px = qx + dx * sc;
              py = qy + dy * sc;
              pz = qz + dz * sc;
            } else {
              pz += minR;
            }
            hit = true;
          }
        }

        // Only collide non-tet-bound skirt vertices against coarse bust spheres (prevents sphere vs tet-mesh shiver!)
        if (!useTetMask || tetBoundMask[p] !== 1) {
          // Live Bust L sphere collision
          {
            const dx = px - bustL.liveCenter.x;
            const dy = py - bustL.liveCenter.y;
            const dz = pz - bustL.liveCenter.z;
            const distSq = dx * dx + dy * dy + dz * dz;
            if (distSq < bustMarginLSq && distSq > 1e-10) {
              const sc = bustMarginL / Math.sqrt(distSq);
              px = bustL.liveCenter.x + dx * sc;
              py = bustL.liveCenter.y + dy * sc;
              pz = bustL.liveCenter.z + dz * sc;
              hit = true;
            }
          }

          // Live Bust R sphere collision
          {
            const dx = px - bustR.liveCenter.x;
            const dy = py - bustR.liveCenter.y;
            const dz = pz - bustR.liveCenter.z;
            const distSq = dx * dx + dy * dy + dz * dz;
            if (distSq < bustMarginRSq && distSq > 1e-10) {
              const sc = bustMarginR / Math.sqrt(distSq);
              px = bustR.liveCenter.x + dx * sc;
              py = bustR.liveCenter.y + dy * sc;
              pz = bustR.liveCenter.z + dz * sc;
              hit = true;
            }
          }
        }

        // Studio floor plane
        if (py < floorY) {
          py = floorY;
          hit = true;
        }

        // NaN / wild-excursion self-healing guard
        if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) {
          px = skinnedPos[p3];
          py = skinnedPos[p3 + 1];
          pz = skinnedPos[p3 + 2];
          prevPos[p3] = px;
          prevPos[p3 + 1] = py;
          prevPos[p3 + 2] = pz;
        } else {
          // Gentle max-excursion tether from skinned pose so wild drags never turn dress inside-out
          const ex = px - skinnedPos[p3];
          const ey = py - skinnedPos[p3 + 1];
          const ez = pz - skinnedPos[p3 + 2];
          const eSq = ex * ex + ey * ey + ez * ez;
          if (eSq > 0.36) { // > 0.60 m from skinned skirt position
            const sc = 0.60 / Math.sqrt(eSq);
            px = skinnedPos[p3] + ex * sc;
            py = skinnedPos[p3 + 1] + ey * sc;
            pz = skinnedPos[p3 + 2] + ez * sc;
          }
        }

        pos[p3] = px;
        pos[p3 + 1] = py;
        pos[p3 + 2] = pz;

        if (hit) {
          // Cancel depenetration kick velocity + smooth silky contact friction (zero resting tremble!)
          prevPos[p3] += (px - preX) * 0.86;
          prevPos[p3 + 1] += (py - preY) * 0.86;
          prevPos[p3 + 2] += (pz - preZ) * 0.86;
          const rvx = px - prevPos[p3];
          const rvy = py - prevPos[p3 + 1];
          const rvz = pz - prevPos[p3 + 2];
          const fric = (rvx * rvx + rvy * rvy + rvz * rvz) < (0.015 * subDt) * (0.015 * subDt) ? 0.72 : 0.36;
          prevPos[p3] += rvx * fric;
          prevPos[p3 + 1] += rvy * fric;
          prevPos[p3 + 2] += rvz * fric;
        }
      }
    }

    // Ensure pinned vertices sit at exact final skinnedPos
    for (let k = 0; k < pinnedCount; k++) {
      const p = pinnedIndices[k];
      const p3 = p * 3;
      pos[p3] = skinnedPos[p3];
      pos[p3 + 1] = skinnedPos[p3 + 1];
      pos[p3 + 2] = skinnedPos[p3 + 2];
    }

    // Post-XPBD bust clearance guard (double pass) so free bodice cloth never peeks skin even under deep arm press
    if (this._tetSoft && part.tetBinding && part.tetBinding.count > 0) {
      this._enforceClothBustClearance(part, 0.0062);
      this._solveDistanceConstraints(pos, invMass, structCons, alphaStruct * 2.5, false);
      this._enforceClothBustClearance(part, 0.0062);
    }

    // Prevent unused variable warning on invSubDt while keeping code clear
    void invSubDt;

    this._writePartGeometry(part);
  }

  _writePartGeometry(part) {
    const {
      clothGeo, pos, normNodes, physTris, normTris, triCount,
      numNormNodes, renderCount, renderToPhys, renderToNorm,
    } = part;

    // 1. Fast zero-allocation area-weighted smooth vertex normals per primitive
    //    (keeps outer Dress_1 outward normals & inner Dress_2 inward normals strictly separated)
    normNodes.fill(0);
    for (let t = 0; t < triCount; t++) {
      const t3 = t * 3;
      const p0 = physTris[t3] * 3;
      const p1 = physTris[t3 + 1] * 3;
      const p2 = physTris[t3 + 2] * 3;

      const ax = pos[p0];
      const ay = pos[p0 + 1];
      const az = pos[p0 + 2];
      const e1x = pos[p1] - ax;
      const e1y = pos[p1 + 1] - ay;
      const e1z = pos[p1 + 2] - az;
      const e2x = pos[p2] - ax;
      const e2y = pos[p2 + 1] - ay;
      const e2z = pos[p2 + 2] - az;

      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;

      const n0 = normTris[t3] * 3;
      const n1 = normTris[t3 + 1] * 3;
      const n2 = normTris[t3 + 2] * 3;

      normNodes[n0] += nx;
      normNodes[n0 + 1] += ny;
      normNodes[n0 + 2] += nz;
      normNodes[n1] += nx;
      normNodes[n1 + 1] += ny;
      normNodes[n1 + 2] += nz;
      normNodes[n2] += nx;
      normNodes[n2 + 1] += ny;
      normNodes[n2 + 2] += nz;
    }

    for (let n = 0; n < numNormNodes; n++) {
      const n3 = n * 3;
      const nx = normNodes[n3];
      const ny = normNodes[n3 + 1];
      const nz = normNodes[n3 + 2];
      const lenSq = nx * nx + ny * ny + nz * nz;
      if (lenSq > 1e-12) {
        const inv = 1.0 / Math.sqrt(lenSq);
        normNodes[n3] = nx * inv;
        normNodes[n3 + 1] = ny * inv;
        normNodes[n3 + 2] = nz * inv;
      } else {
        normNodes[n3] = 0;
        normNodes[n3 + 1] = 1;
        normNodes[n3 + 2] = 0;
      }
    }

    // 2. Scatter welded positions & per-primitive normals into unified BufferGeometry
    const posAttr = clothGeo.attributes.position;
    const normAttr = clothGeo.attributes.normal;
    const posArr = posAttr.array;
    const normArr = normAttr.array;

    if (this._rootIsIdentity) {
      for (let r = 0; r < renderCount; r++) {
        const r3 = r * 3;
        const p3 = renderToPhys[r] * 3;
        const n3 = renderToNorm[r] * 3;
        posArr[r3] = pos[p3];
        posArr[r3 + 1] = pos[p3 + 1];
        posArr[r3 + 2] = pos[p3 + 2];
        normArr[r3] = normNodes[n3];
        normArr[r3 + 1] = normNodes[n3 + 1];
        normArr[r3 + 2] = normNodes[n3 + 2];
      }
    } else {
      const me = this._invRootMat.elements;
      for (let r = 0; r < renderCount; r++) {
        const r3 = r * 3;
        const p3 = renderToPhys[r] * 3;
        const n3 = renderToNorm[r] * 3;
        const x = pos[p3];
        const y = pos[p3 + 1];
        const z = pos[p3 + 2];
        posArr[r3] = me[0] * x + me[4] * y + me[8] * z + me[12];
        posArr[r3 + 1] = me[1] * x + me[5] * y + me[9] * z + me[13];
        posArr[r3 + 2] = me[2] * x + me[6] * y + me[10] * z + me[14];

        const nx = normNodes[n3];
        const ny = normNodes[n3 + 1];
        const nz = normNodes[n3 + 2];
        let lnx = me[0] * nx + me[4] * ny + me[8] * nz;
        let lny = me[1] * nx + me[5] * ny + me[9] * nz;
        let lnz = me[2] * nx + me[6] * ny + me[10] * nz;
        const nl = Math.sqrt(lnx * lnx + lny * lny + lnz * lnz) || 1;
        normArr[r3] = lnx / nl;
        normArr[r3 + 1] = lny / nl;
        normArr[r3 + 2] = lnz / nl;
      }
    }

    posAttr.needsUpdate = true;
    normAttr.needsUpdate = true;
  }

  // ===========================================================================
  // Debug Collider Visuals
  // ===========================================================================

  _initColliderVisuals() {
    this.colliderGroup = new THREE.Group();
    this.colliderGroup.name = 'NeDO_DebugColliders';
    this.colliderGroup.visible = false;

    const armMat = new THREE.MeshBasicMaterial({
      color: COLOR_CAPSULE_ARM,
      wireframe: true,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    const bodyMat = new THREE.MeshBasicMaterial({
      color: COLOR_CAPSULE_BODY,
      wireframe: true,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    });

    for (let i = 0; i < this._capsules.length; i++) {
      const cap = this._capsules[i];
      const avgR = (cap.rA + cap.rB) * 0.5;
      const geo = new THREE.CapsuleGeometry(avgR, Math.max(0.01, cap.restLen), 6, 12);
      const mesh = new THREE.Mesh(geo, cap.isArm ? armMat : bodyMat);
      mesh.name = `Collider_${cap.id}`;
      mesh.renderOrder = 10;
      this.colliderGroup.add(mesh);
      cap.debugMesh = mesh;
    }

    for (let i = 0; i < this._busts.length; i++) {
      const bs = this._busts[i];
      const geo = new THREE.SphereGeometry(bs.radius, 18, 14);
      const fillMat = new THREE.MeshBasicMaterial({
        color: COLOR_BUST_IDLE,
        transparent: true,
        opacity: 0.30,
        depthWrite: false,
      });
      const wireMat = new THREE.MeshBasicMaterial({
        color: COLOR_BUST_IDLE,
        wireframe: true,
        transparent: true,
        opacity: 0.65,
        depthWrite: false,
      });
      const sphere = new THREE.Mesh(geo, fillMat);
      sphere.name = `Collider_bust_${bs.side}`;
      sphere.renderOrder = 11;
      sphere.visible = !this._tetSoft;
      const wire = new THREE.Mesh(geo, wireMat);
      wire.scale.setScalar(1.01);
      wire.renderOrder = 12;
      sphere.add(wire);
      this.colliderGroup.add(sphere);
      bs.debugSphere = sphere;
      bs.debugWire = wire;
    }

    if (this._tetSoft?.debugGroup) {
      this._tetSoft.debugGroup.visible = this._showColliders;
      this.colliderGroup.add(this._tetSoft.debugGroup);
    }

    if (this.scene) {
      this.scene.add(this.colliderGroup);
    }
    this._updateColliderVisuals();
  }

  _updateColliderVisuals() {
    if (!this.colliderGroup.visible) return;

    for (let i = 0; i < this._capsules.length; i++) {
      const cap = this._capsules[i];
      const mesh = cap.debugMesh;
      if (!mesh) continue;
      mesh.position.addVectors(cap.a, cap.b).multiplyScalar(0.5);
      this._v0.subVectors(cap.b, cap.a);
      const len = this._v0.length();
      if (len > 1e-5) {
        this._v0.multiplyScalar(1.0 / len);
        this._safeSetFromUnitVectors(mesh.quaternion, _UP, this._v0, _AXIS_X);
      }
    }

    if (!this._tetSoft) {
      for (let i = 0; i < this._busts.length; i++) {
        const bs = this._busts[i];
        const sphere = bs.debugSphere;
        if (!sphere || !sphere.visible) continue;
        sphere.position.copy(bs.liveCenter);
        const col = bs.contact ? COLOR_BUST_CONTACT : COLOR_BUST_IDLE;
        sphere.material.color.setHex(col);
        sphere.material.opacity = bs.contact ? 0.44 : 0.28;
        if (bs.debugWire) {
          bs.debugWire.material.color.setHex(col);
        }
        // Mirror lateral squish subtly on debug sphere
        const sq = bs.squish;
        sphere.scale.set(1.0 + sq * 0.22, 1.0 + sq * 0.16, 1.0 - sq * 0.22);
      }
    }
  }

  _checkRootIdentity() {
    const e = this.root.matrixWorld.elements;
    const isId =
      Math.abs(e[0] - 1) < 1e-5 && Math.abs(e[5] - 1) < 1e-5 &&
      Math.abs(e[10] - 1) < 1e-5 && Math.abs(e[15] - 1) < 1e-5 &&
      Math.abs(e[12]) < 1e-5 && Math.abs(e[13]) < 1e-5 && Math.abs(e[14]) < 1e-5 &&
      Math.abs(e[1]) < 1e-5 && Math.abs(e[2]) < 1e-5 && Math.abs(e[4]) < 1e-5 &&
      Math.abs(e[6]) < 1e-5 && Math.abs(e[8]) < 1e-5 && Math.abs(e[9]) < 1e-5;
    this._rootIsIdentity = isId;
    if (!isId) {
      this._invRootMat.copy(this.root.matrixWorld).invert();
    }
  }

  _syncDressVisibility() {
    const keepClothMeshForTet = Boolean(this._tetSoft && this._dressTetBinding);
    for (let i = 0; i < this._clothParts.length; i++) {
      const part = this._clothParts[i];
      const showSrc = keepClothMeshForTet ? false : (this._dressVisible && !this._clothEnabled);
      const showCloth = keepClothMeshForTet ? this._dressVisible : (this._dressVisible && this._clothEnabled);
      for (let m = 0; m < part.srcMeshes.length; m++) {
        part.srcMeshes[m].visible = showSrc;
      }
      part.clothMesh.visible = showCloth;
    }
  }

  // ===========================================================================
  // Public API
  // ===========================================================================

  setSoftPreset(presetId) {
    if (presetId && SOFT_PRESETS[presetId]) {
      this._preset = SOFT_PRESETS[presetId];
    } else {
      this._preset = SOFT_PRESETS.FIRM_13KPA;
    }
    if (this._tetSoft) {
      this._tetSoft.setPreset(this._preset.id);
    }
  }

  setSoftStiffnessKpa(kpa) {
    this._preset = interpolateSoftParamsForKpa(kpa);
    if (this._tetSoft) {
      this._tetSoft.setYoungModulusKpa(this._preset.kpa);
    }
  }

  setDressVisible(visible) {
    this._dressVisible = Boolean(visible);
    if (this._dressVisible && this._clothEnabled) {
      for (let i = 0; i < this._clothParts.length; i++) {
        this._clothParts[i].needsSync = true;
      }
    }
    this._syncDressVisibility();
  }

  setClothEnabled(enabled) {
    const next = Boolean(enabled);
    // Respect external Body-Only hide if main.js hid both Dress and Dress_ClothSim directly
    if (this._clothParts.length > 0) {
      let anyVisible = false;
      for (let i = 0; i < this._clothParts.length; i++) {
        const p = this._clothParts[i];
        if (p.clothMesh.visible || p.srcMeshes.some((sm) => sm.visible)) {
          anyVisible = true;
          break;
        }
      }
      this._dressVisible = anyVisible;
    }
    if (next && !this._clothEnabled) {
      for (let i = 0; i < this._clothParts.length; i++) {
        this._clothParts[i].needsSync = true;
      }
    }
    this._clothEnabled = next;
    this._syncDressVisibility();
  }

  setGravity(enabled) {
    this._gravityEnabled = Boolean(enabled);
    if (this._tetSoft) {
      this._tetSoft.setGravity(this._gravityEnabled);
    }
  }

  setShowColliders(visible) {
    this._showColliders = Boolean(visible);
    this.colliderGroup.visible = this._showColliders;
    if (this._tetSoft?.debugGroup) {
      this._tetSoft.debugGroup.visible = this._showColliders;
      if (this._showColliders && typeof this._tetSoft._syncDebugWireframes === 'function') {
        this._tetSoft._syncDebugWireframes(
          this._result.bustContactL,
          this._result.bustContactR,
          this._result.bustMutualContact
        );
      }
    }
    if (this._showColliders) {
      this._updateColliderVisuals();
    }
  }

  applyGlobalImpulse(vec3) {
    if (!vec3 || !isFiniteVec3(vec3)) return;
    const ix = clamp(vec3.x, -4.0, 4.0);
    const iy = clamp(vec3.y, -4.0, 4.0);
    const iz = clamp(vec3.z, -4.0, 4.0);

    if (this._tetSoft) {
      this._tetSoft.applyGlobalImpulse(vec3);
    } else {
      for (let i = 0; i < this._busts.length; i++) {
        this._busts[i].vel.x += ix;
        this._busts[i].vel.y += iy;
        this._busts[i].vel.z += iz;
      }
    }

    // Apply impulse to free cloth skirt particles via Verlet prevPos shift
    const dtNom = 1 / 240; // nominal substep dt
    for (let pi = 0; pi < this._clothParts.length; pi++) {
      const part = this._clothParts[pi];
      const free = part.freeIndices;
      const prev = part.prevPos;
      for (let k = 0; k < free.length; k++) {
        const p3 = free[k] * 3;
        prev[p3] -= ix * dtNom;
        prev[p3 + 1] -= iy * dtNom;
        prev[p3 + 2] -= iz * dtNom;
      }
    }
  }

  /**
   * Injects a velocity impulse ONLY into the volumetric XPBD soft-body bust tetrahedra
   * (leaving skeleton bones and hanging cloth untouched so cloth reacts strictly through
   * real-time two-way contact & clearance coupling).
   */
  applySoftImpulse(vx, vy, vz, { asymmetric = false, rightImpulse = null } = {}) {
    const ix = Number(vx);
    const iy = Number(vy);
    const iz = Number(vz);
    if (!Number.isFinite(ix) || !Number.isFinite(iy) || !Number.isFinite(iz)) return false;

    if (this._tetSoft && typeof this._tetSoft.applySoftImpulse === 'function') {
      return this._tetSoft.applySoftImpulse(ix, iy, iz, { asymmetric, rightImpulse });
    }

    // Fallback for non-tet v1 oscillator mode
    const lx = clamp(ix, -3.4, 3.4);
    const ly = clamp(iy, -3.4, 3.4);
    const lz = clamp(iz, -3.4, 3.4);
    this._bustL.vel.x += lx;
    this._bustL.vel.y += ly;
    this._bustL.vel.z += lz;
    if (asymmetric) {
      if (Array.isArray(rightImpulse) && rightImpulse.length === 3) {
        this._bustR.vel.x += clamp(Number(rightImpulse[0]) || 0, -3.4, 3.4);
        this._bustR.vel.y += clamp(Number(rightImpulse[1]) || 0, -3.4, 3.4);
        this._bustR.vel.z += clamp(Number(rightImpulse[2]) || 0, -3.4, 3.4);
      } else {
        const inSign = lx !== 0 ? Math.sign(lx) : 1.0;
        const inMag = Math.max(Math.abs(lx) * 1.18, Math.abs(ly) * 0.92);
        this._bustR.vel.x += clamp(inSign * inMag, -3.4, 3.4);
        this._bustR.vel.y += clamp(-ly * 0.24, -3.4, 3.4);
        this._bustR.vel.z += clamp(lz * 0.62, -3.4, 3.4);
      }
    } else {
      this._bustR.vel.x += lx;
      this._bustR.vel.y += ly;
      this._bustR.vel.z += lz;
    }
    return true;
  }

  /**
   * Cycles through 3 distinct tactile soft-body bust impulses on repeated clicks:
   * 1. Lateral Swipe Right-Left (+X / -X horizontal slide across the cloth)
   * 2. Upward Lift & Drop (+Y, +Z vertical bounce & soft settle)
   * 3. Asymmetric Pulse (left breast upward-outward, right breast lateral-inward)
   */
  triggerCycledSoftImpulse() {
    const idx = this._softImpulseCycle % 3;
    this._softImpulseCycle += 1;

    let pattern;
    if (idx === 0) {
      const dir = this._softImpulseLateralSign;
      this._softImpulseLateralSign = -dir;
      pattern = {
        index: 0,
        kind: 'lateral_swipe',
        labelKey: dir > 0 ? 'softImpulseLateralRight' : 'softImpulseLateralLeft',
        vx: 2.05 * dir,
        vy: 0.22,
        vz: 0.35,
        asymmetric: false,
        rightImpulse: null,
      };
    } else if (idx === 1) {
      pattern = {
        index: 1,
        kind: 'upward_lift',
        labelKey: 'softImpulseLift',
        vx: 0.0,
        vy: 2.25,
        vz: 0.85,
        asymmetric: false,
        rightImpulse: null,
      };
    } else {
      pattern = {
        index: 2,
        kind: 'asymmetric_pulse',
        labelKey: 'softImpulseAsym',
        vx: 1.40,
        vy: 1.90,
        vz: 0.72,
        asymmetric: true,
        rightImpulse: [1.85, -0.38, 0.48],
      };
    }

    this.applySoftImpulse(pattern.vx, pattern.vy, pattern.vz, {
      asymmetric: pattern.asymmetric,
      rightImpulse: pattern.rightImpulse,
    });
    return pattern;
  }

  reset() {
    this._frameCount = 0;
    this._softImpulseCycle = 0;
    this._softImpulseLateralSign = 1;
    this.root.updateMatrixWorld(true);
    this._updateCapsules();

    const chestAnchor = this._chestAnchor;
    for (let i = 0; i < this._busts.length; i++) {
      const bs = this._busts[i];
      if (chestAnchor) {
        bs.anchorWorld.copy(bs.restCenterInChest).applyMatrix4(chestAnchor.matrixWorld);
      }
      bs.prevAnchorWorld.copy(bs.anchorWorld);
      bs.anchorVel.set(0, 0, 0);
      bs.prevAnchorVel.set(0, 0, 0);
      bs.disp.set(0, 0, 0);
      bs.vel.set(0, 0, 0);
      bs.liveCenter.copy(bs.anchorWorld);
      bs.squish = 0;
      bs.contact = false;
      bs.contactDepth = 0;

      if (bs.bone) {
        bs.bone.position.copy(bs.restPos);
        bs.bone.quaternion.copy(bs.restQuat);
        bs.bone.scale.copy(bs.restScale);
        bs.bone.updateMatrixWorld(true);
      }
    }

    if (this._tetSoft) {
      if (this._spineBone) {
        this._spineBone.updateWorldMatrix(true, false);
      }
      const spineMat = this._spineBone ? this._spineBone.matrixWorld : this._spineRestWorldMat;
      this._tetSoft.reset(spineMat);
      this._bodyGridReady = false;
      this._syncBustStateFromTet(this._tetSoft._telemetry);
    }

    this._result.bustContactL = false;
    this._result.bustContactR = false;
    this._result.bustMutualContact = false;
    this._result.bustDispMm = 0;

    this._checkRootIdentity();
    for (let i = 0; i < this._clothParts.length; i++) {
      const part = this._clothParts[i];
      this._evaluatePartSkinning(part);
      part.pos.set(part.skinnedPos);
      part.prevPos.set(part.skinnedPos);
      part.prevSkinnedPos.set(part.skinnedPos);
      part.needsSync = false;
      this._writePartGeometry(part);
    }

    this._updateColliderVisuals();
  }

  dispose() {
    if (this._tetSoft) {
      this._tetSoft.dispose();
      this._tetSoft = null;
    }
    this._dressTetBinding = null;
    this._tetCount = 0;

    if (this.colliderGroup) {
      if (this.colliderGroup.parent) {
        this.colliderGroup.parent.remove(this.colliderGroup);
      }
      const disposedMats = new Set();
      const disposedGeos = new Set();
      this.colliderGroup.traverse((obj) => {
        if (obj.geometry && !disposedGeos.has(obj.geometry)) {
          disposedGeos.add(obj.geometry);
          obj.geometry.dispose();
        }
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (let i = 0; i < mats.length; i++) {
          const m = mats[i];
          if (m && !disposedMats.has(m)) {
            disposedMats.add(m);
            m.dispose();
          }
        }
      });
    }

    for (let i = 0; i < this._clothParts.length; i++) {
      const part = this._clothParts[i];
      if (part.clothMesh?.parent) {
        part.clothMesh.parent.remove(part.clothMesh);
      }
      part.clothGeo?.dispose();
    }
    this._clothParts.length = 0;
  }

  update(dt, rigState = null) {
    const safeDt = Number.isFinite(dt) ? clamp(dt, 0.0001, 0.033) : 1 / 60;

    // 1. Refresh live capsule colliders from skeleton
    this._updateCapsules();

    // 2. Step soft-body bust simulation (volumetric XPBD tet mesh or v1 rigid-bone fallback)
    let tetState = null;
    if (this._tetSoft) {
      this._lockBustBonesToRest();
      if (this._spineBone) {
        this._spineBone.updateWorldMatrix(true, false);
      }
      const spineWorldMat = this._spineBone ? this._spineBone.matrixWorld : this._spineRestWorldMat;
      const bustDrag = rigState && rigState.bustDrag ? rigState.bustDrag : null;
      tetState = this._tetSoft.step(safeDt, spineWorldMat, this._tetArmCapsules, bustDrag);
      this._rebuildBodyBustGrid();
      this._syncBustStateFromTet(tetState);
    } else {
      this._stepBustPhysics(safeDt, rigState);
    }

    // 3. Update Dress_ClothSim & feed back live Newton-3rd-law bodice reaction into VolumetricTetSoftBody!
    this._clothReactAccumL.set(0, 0, 0);
    this._clothReactAccumR.set(0, 0, 0);
    this._clothCoupledCount = 0;
    let anyDressVisible = false;
    if (this._clothParts.length > 0) {
      if (this._clothEnabled) {
        this._checkRootIdentity();
        for (let i = 0; i < this._clothParts.length; i++) {
          const part = this._clothParts[i];
          if (part.clothMesh.visible) {
            anyDressVisible = true;
            this._stepClothPart(part, safeDt);
          }
        }
      } else if (this._tetSoft) {
        this._checkRootIdentity();
        for (let i = 0; i < this._clothParts.length; i++) {
          const part = this._clothParts[i];
          if (part.clothMesh.visible) {
            anyDressVisible = true;
            this._updateClothSkinnedOnly(part);
          }
        }
      }
    }
    const couplingLive = Boolean(this._tetSoft && this._dressVisible && anyDressVisible && this._clothEnabled);
    if (this._tetSoft) {
      if (couplingLive && this._clothCoupledCount > 0) {
        const invC = 1.0 / Math.max(12, this._clothCoupledCount);
        this._clothReactAccumL.multiplyScalar(invC);
        this._clothReactAccumR.multiplyScalar(invC);
      }
      this._tetSoft.setClothCouplingFeedback(
        couplingLive,
        this._clothReactAccumL,
        this._clothReactAccumR,
        this._clothCoupledCount
      );
    }

    // 4. Update debug collider overlays (only when visible)
    this._updateColliderVisuals();

    this._frameCount++;

    // 5. Populate zero-allocation telemetry payload
    if (tetState) {
      const dispMm = Number.isFinite(tetState.bustDispMm) ? tetState.bustDispMm : 0;
      this._result.bustContactL = Boolean(tetState.bustContactL);
      this._result.bustContactR = Boolean(tetState.bustContactR);
      this._result.bustMutualContact = Boolean(tetState.bustMutualContact);
      this._result.bustDispMm = Math.round(dispMm * 10) * 0.1;
      this._result.tetCount = Number.isFinite(tetState.tetCount) ? tetState.tetCount : this._tetCount;
    } else {
      const maxDispM = Math.max(this._bustL.disp.length(), this._bustR.disp.length());
      this._result.bustContactL = this._bustL.contact;
      this._result.bustContactR = this._bustR.contact;
      this._result.bustMutualContact = false;
      this._result.bustDispMm = Math.round(maxDispM * 10000) * 0.1;
      this._result.tetCount = 0;
    }
    this._result.clothCouplingActive = couplingLive;
    this._result.clothCoupledVerts = couplingLive ? Math.max(this._clothCoupledCount, 1) : 0;
    this._result.clothVerts = this._totalClothVerts;
    this._result.colliderGroup = this.colliderGroup;
    return this._result;
  }
}
