import * as THREE from 'three';

const HANDLE_DEFS = [
  { id: 'hips', labelKey: 'part_hips', kind: 'torso' },
  { id: 'chest', labelKey: 'part_chest', kind: 'torso' },
  { id: 'head', labelKey: 'part_head', kind: 'head' },
  { id: 'hand_l', labelKey: 'part_hand_l', kind: 'limb' },
  { id: 'hand_r', labelKey: 'part_hand_r', kind: 'limb' },
  { id: 'foot_l', labelKey: 'part_foot_l', kind: 'limb' },
  { id: 'foot_r', labelKey: 'part_foot_r', kind: 'limb' },
  { id: 'bust_l', labelKey: 'part_bust_l', kind: 'soft' },
  { id: 'bust_r', labelKey: 'part_bust_r', kind: 'soft' },
];

const _UP = new THREE.Vector3(0, 1, 0);
const _AXIS_X = new THREE.Vector3(1, 0, 0);
const _AXIS_Z = new THREE.Vector3(0, 0, 1);

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function isFiniteVec3(v) {
  return Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z);
}

function normalizeBoneKey(name) {
  return String(name || '').toLowerCase().replace(/[^a-z0-9]/g, '');
}

/**
 * Closest distance squared from point P to line segment AB (zero allocation).
 */
function pointSegmentDistSq(p, a, b, scratchAB, scratchAP) {
  scratchAB.subVectors(b, a);
  scratchAP.subVectors(p, a);
  const lenSq = scratchAB.lengthSq();
  if (lenSq < 1e-10) {
    return scratchAP.lengthSq();
  }
  const t = clamp(scratchAP.dot(scratchAB) / lenSq, 0, 1);
  const dx = scratchAP.x - scratchAB.x * t;
  const dy = scratchAP.y - scratchAB.y * t;
  const dz = scratchAP.z - scratchAB.z * t;
  return dx * dx + dy * dy + dz * dz;
}

/**
 * Real-time interactive 3D IK rig for glTF Y-up humanoid characters.
 * Zero per-frame allocations inside update(dt), hitTestPart(), and getHandles().
 */
export class InteractiveIKRig {
  constructor(rootObject, rigMeta = {}) {
    if (!rootObject) {
      throw new Error('InteractiveIKRig requires a valid rootObject');
    }
    this.root = rootObject;
    this.rigMeta = rigMeta || {};
    this._holdPose = false;
    this._activeHandle = null;

    // Pre-allocated scratch math objects (zero GC churn per frame)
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
    this._v10 = new THREE.Vector3();
    this._q0 = new THREE.Quaternion();
    this._q1 = new THREE.Quaternion();
    this._q2 = new THREE.Quaternion();
    this._q3 = new THREE.Quaternion();
    this._qParent = new THREE.Quaternion();
    this._qInvParent = new THREE.Quaternion();
    this._qCurWorld = new THREE.Quaternion();
    this._qDesiredWorld = new THREE.Quaternion();
    this._m0 = new THREE.Matrix4();
    this._m1 = new THREE.Matrix4();

    // Frame orientation deltas used to align elbow/knee poles with animated torso/pelvis
    this._pelvisDeltaWorldQuat = new THREE.Quaternion();
    this._chestDeltaWorldQuat = new THREE.Quaternion();
    this._hipsOffset = new THREE.Vector3();
    this._grabOffset = new THREE.Vector3();
    this._bustGrabWorld = new THREE.Vector3();
    this._bustGrabLocalInChest = new THREE.Vector3();
    this._bustDragSeq = 0;

    // Facing / basis vectors in world space (glTF Y-up +Z forward default)
    const fw = Array.isArray(this.rigMeta.facing_world) && this.rigMeta.facing_world.length === 3
      ? new THREE.Vector3(this.rigMeta.facing_world[0], this.rigMeta.facing_world[1], this.rigMeta.facing_world[2])
      : new THREE.Vector3(0, 0, 1);
    if (fw.lengthSq() < 1e-6 || !isFiniteVec3(fw)) {
      fw.set(0, 0, 1);
    } else {
      fw.normalize();
    }
    this.facingWorld = fw;
    this.upWorld = new THREE.Vector3(0, 1, 0);
    this.leftWorld = new THREE.Vector3().crossVectors(this.upWorld, this.facingWorld).normalize();
    if (this.leftWorld.lengthSq() < 1e-6) {
      this.leftWorld.set(1, 0, 0);
    }

    // Resolve skeleton bones & cache rest transforms
    this.root.updateMatrixWorld(true);
    this._boneMaps = this._collectBones(this.root);
    this.bones = this._resolveRigBones(this.rigMeta.bones || {});
    this._restMap = new Map();
    this._ikControlledBones = [];
    this._cacheRestPose();

    // Pre-compute anatomical landmarks, limb lengths, and handle states
    this._initLandmarksAndChains();
    this._initHandles();

    // Reusable update() return objects
    this._bustDragState = {
      side: 'left',
      target: new THREE.Vector3(),
      grabOffsetLocal: new THREE.Vector3(),
      grabWorld: new THREE.Vector3(),
      dragSeq: 0,
    };
    this._updateResult = {
      activeHandle: null,
      spinePos: new THREE.Vector3(),
      spineQuat: new THREE.Quaternion(),
      bustDrag: null,
    };

    this._refreshHandlePositions();
  }

  _collectBones(root) {
    const exact = new Map();
    const lower = new Map();
    const norm = new Map();
    const all = [];
    root.traverse((obj) => {
      if (obj && (obj.isBone || obj.type === 'Bone')) {
        all.push(obj);
        if (!exact.has(obj.name)) exact.set(obj.name, obj);
        const lc = obj.name.toLowerCase();
        if (!lower.has(lc)) lower.set(lc, obj);
        const nk = normalizeBoneKey(obj.name);
        if (!norm.has(nk)) norm.set(nk, obj);
      }
    });
    return { exact, lower, norm, all };
  }

  _findBone(primaryName, fallbacks = []) {
    const { exact, lower, norm } = this._boneMaps;
    const candidates = [];
    if (primaryName) candidates.push(primaryName);
    for (let i = 0; i < fallbacks.length; i++) {
      candidates.push(fallbacks[i]);
    }
    for (let i = 0; i < candidates.length; i++) {
      const name = candidates[i];
      if (!name) continue;
      if (exact.has(name)) return exact.get(name);
      const lc = name.toLowerCase();
      if (lower.has(lc)) return lower.get(lc);
      const nk = normalizeBoneKey(name);
      if (norm.has(nk)) return norm.get(nk);
    }
    return null;
  }

  _resolveRigBones(bm) {
    const pelvis = this._findBone(bm.pelvis, ['pelvis', 'hips', 'hip', 'mixamorigHips', 'root_pelvis']);

    const spineNames = Array.isArray(bm.spine) && bm.spine.length > 0
      ? bm.spine
      : ['spine_01', 'spine_02', 'spine_03', 'spine', 'spine1', 'spine2'];
    const spine = [];
    for (let i = 0; i < spineNames.length; i++) {
      const b = this._findBone(spineNames[i]);
      if (b && !spine.includes(b)) spine.push(b);
    }
    if (spine.length === 0) {
      const fb = ['spine_01', 'spine_02', 'spine_03', 'spine', 'chest'];
      for (let i = 0; i < fb.length; i++) {
        const b = this._findBone(fb[i]);
        if (b && !spine.includes(b)) spine.push(b);
      }
    }

    const neck = this._findBone(bm.neck, ['neck_01', 'neck', 'mixamorigNeck']);
    const head = this._findBone(bm.head, ['head', 'mixamorigHead']);

    const la = bm.leftArm || {};
    const ra = bm.rightArm || {};
    const ll = bm.leftLeg || {};
    const rl = bm.rightLeg || {};

    const leftArm = {
      clavicle: this._findBone(la.clavicle, ['clavicle_l', 'shoulder_l', 'clavicle.l', 'LeftShoulder']),
      upper: this._findBone(la.upper, ['upperarm_l', 'upper_arm_l', 'upperarm.l', 'LeftArm']),
      lower: this._findBone(la.lower, ['lowerarm_l', 'forearm_l', 'lowerarm.l', 'LeftForeArm']),
      hand: this._findBone(la.hand, ['hand_l', 'hand.l', 'LeftHand']),
    };

    const rightArm = {
      clavicle: this._findBone(ra.clavicle, ['clavicle_r', 'shoulder_r', 'clavicle.r', 'RightShoulder']),
      upper: this._findBone(ra.upper, ['upperarm_r', 'upper_arm_r', 'upperarm.r', 'RightArm']),
      lower: this._findBone(ra.lower, ['lowerarm_r', 'forearm_r', 'lowerarm.r', 'RightForeArm']),
      hand: this._findBone(ra.hand, ['hand_r', 'hand.r', 'RightHand']),
    };

    const leftLeg = {
      upper: this._findBone(ll.upper, ['thigh_l', 'upperleg_l', 'thigh.l', 'LeftUpLeg']),
      lower: this._findBone(ll.lower, ['calf_l', 'shin_l', 'lowerleg_l', 'calf.l', 'LeftLeg']),
      foot: this._findBone(ll.foot, ['foot_l', 'foot.l', 'LeftFoot']),
    };

    const rightLeg = {
      upper: this._findBone(rl.upper, ['thigh_r', 'upperleg_r', 'thigh.r', 'RightUpLeg']),
      lower: this._findBone(rl.lower, ['calf_r', 'shin_r', 'lowerleg_r', 'calf.r', 'RightLeg']),
      foot: this._findBone(rl.foot, ['foot_r', 'foot.r', 'RightFoot']),
    };

    const bustL = this._findBone(bm.bustL, ['breast_l', 'breast.l', 'boob_l', 'chest_l']);
    const bustR = this._findBone(bm.bustR, ['breast_r', 'breast.r', 'boob_r', 'chest_r']);
    const chestAnchor = spine.length > 0 ? spine[spine.length - 1] : pelvis;

    return {
      pelvis,
      spine,
      chestAnchor,
      neck,
      head,
      leftArm,
      rightArm,
      leftLeg,
      rightLeg,
      bustL,
      bustR,
    };
  }

  _cacheRestPose() {
    const all = this._boneMaps.all;
    for (let i = 0; i < all.length; i++) {
      const bone = all[i];
      const entry = {
        restPos: bone.position.clone(),
        restQuat: bone.quaternion.clone(),
        restScale: bone.scale.clone(),
        restWorldPos: bone.getWorldPosition(new THREE.Vector3()),
        restWorldQuat: bone.getWorldQuaternion(new THREE.Quaternion()),
      };
      this._restMap.set(bone, entry);
    }

    // Track ONLY the bones directly driven by InteractiveIKRig (never overwrite bustL/bustR!)
    const controlled = new Set();
    const b = this.bones;
    const addBone = (bone) => {
      if (bone) controlled.add(bone);
    };
    addBone(b.pelvis);
    for (let i = 0; i < b.spine.length; i++) addBone(b.spine[i]);
    addBone(b.neck);
    addBone(b.head);
    addBone(b.leftArm.clavicle);
    addBone(b.leftArm.upper);
    addBone(b.leftArm.lower);
    addBone(b.rightArm.clavicle);
    addBone(b.rightArm.upper);
    addBone(b.rightArm.lower);
    addBone(b.leftLeg.upper);
    addBone(b.leftLeg.lower);
    addBone(b.rightLeg.upper);
    addBone(b.rightLeg.lower);
    this._ikControlledBones = Array.from(controlled);
  }

  _getRestWorldPos(bone, fallback) {
    if (bone && this._restMap.has(bone)) {
      return this._restMap.get(bone).restWorldPos.clone();
    }
    return fallback.clone();
  }

  _initLandmarksAndChains() {
    const b = this.bones;
    const height = Number.isFinite(this.rigMeta.height_m) ? this.rigMeta.height_m : 1.70;
    const waistY = Number.isFinite(this.rigMeta.waist_y) ? this.rigMeta.waist_y : height * 0.565;

    this._pelvisRestWorld = this._getRestWorldPos(b.pelvis, new THREE.Vector3(0, waistY, 0));
    this._chestRestWorld = this._getRestWorldPos(
      b.chestAnchor,
      new THREE.Vector3(0, height * 0.74, 0)
    );

    const headBonePos = this._getRestWorldPos(b.head, new THREE.Vector3(0, height * 0.89, 0));
    // Place head handle nicely near head center (~7 cm above skull base bone pivot)
    this._headHandleRestWorld = headBonePos.clone().addScaledVector(this.upWorld, 0.07);
    this._headHandleLocalInHead = new THREE.Vector3(0, 0.07, 0);
    if (b.head) {
      this._m0.copy(b.head.matrixWorld).invert();
      this._headHandleLocalInHead.copy(this._headHandleRestWorld).applyMatrix4(this._m0);
    }

    // Pre-compute spine distribution weights (heavier at upper spine for graceful curve)
    const nSpine = b.spine.length;
    this._spineWeights = new Float32Array(nSpine);
    if (nSpine === 1) {
      this._spineWeights[0] = 1.0;
    } else if (nSpine === 2) {
      this._spineWeights[0] = 0.42;
      this._spineWeights[1] = 0.58;
    } else if (nSpine === 3) {
      this._spineWeights[0] = 0.25;
      this._spineWeights[1] = 0.35;
      this._spineWeights[2] = 0.40;
    } else if (nSpine > 3) {
      let sum = 0;
      for (let i = 0; i < nSpine; i++) {
        this._spineWeights[i] = 1.0 + i * 0.45;
        sum += this._spineWeights[i];
      }
      for (let i = 0; i < nSpine; i++) {
        this._spineWeights[i] /= sum;
      }
    }

    // Limb chains
    this._chains = {
      hand_l: this._buildChainMeta(b.leftArm.upper, b.leftArm.lower, b.leftArm.hand, b.leftArm.clavicle, 1, 'arm'),
      hand_r: this._buildChainMeta(b.rightArm.upper, b.rightArm.lower, b.rightArm.hand, b.rightArm.clavicle, -1, 'arm'),
      foot_l: this._buildChainMeta(b.leftLeg.upper, b.leftLeg.lower, b.leftLeg.foot, null, 1, 'leg'),
      foot_r: this._buildChainMeta(b.rightLeg.upper, b.rightLeg.lower, b.rightLeg.foot, null, -1, 'leg'),
    };

    // Bust centers (prefer measured rig_meta.json coordinates, convert to bone-local so handles follow live bust!)
    const bustMeta = this.rigMeta.bust || {};
    this._bustRadiusL = Number.isFinite(bustMeta.left?.radius) ? bustMeta.left.radius : 0.068;
    this._bustRadiusR = Number.isFinite(bustMeta.right?.radius) ? bustMeta.right.radius : 0.068;

    const defaultBustL = this._chestRestWorld.clone()
      .addScaledVector(this.leftWorld, 0.075)
      .addScaledVector(this.facingWorld, 0.115)
      .addScaledVector(this.upWorld, 0.02);
    const defaultBustR = this._chestRestWorld.clone()
      .addScaledVector(this.leftWorld, -0.075)
      .addScaledVector(this.facingWorld, 0.115)
      .addScaledVector(this.upWorld, 0.02);

    this._bustLRestWorld = this._parseMetaVec3(bustMeta.left?.center_world)
      || (b.bustL ? this._getRestWorldPos(b.bustL, defaultBustL).addScaledVector(this.facingWorld, 0.04) : defaultBustL);
    this._bustRRestWorld = this._parseMetaVec3(bustMeta.right?.center_world)
      || (b.bustR ? this._getRestWorldPos(b.bustR, defaultBustR).addScaledVector(this.facingWorld, 0.04) : defaultBustR);

    this._bustLAnchor = b.bustL || b.chestAnchor || b.pelvis;
    this._bustRAnchor = b.bustR || b.chestAnchor || b.pelvis;
    this._bustLLocalInAnchor = this._worldToRestLocal(this._bustLAnchor, this._bustLRestWorld);
    this._bustRLocalInAnchor = this._worldToRestLocal(this._bustRAnchor, this._bustRRestWorld);
  }

  _parseMetaVec3(arr) {
    if (Array.isArray(arr) && arr.length === 3 &&
        Number.isFinite(arr[0]) && Number.isFinite(arr[1]) && Number.isFinite(arr[2])) {
      return new THREE.Vector3(arr[0], arr[1], arr[2]);
    }
    return null;
  }

  _worldToRestLocal(bone, worldPos) {
    const out = worldPos.clone();
    if (bone) {
      this._m0.copy(bone.matrixWorld).invert();
      out.applyMatrix4(this._m0);
    }
    return out;
  }

  _buildChainMeta(upper, lower, end, clavicle, defaultSideSign, type) {
    const valid = Boolean(upper && lower && end);
    let len1 = 0.30;
    let len2 = 0.28;
    let sideSign = defaultSideSign;
    const restDir = new THREE.Vector3(defaultSideSign * 0.2, -1, 0).normalize();
    const endRestWorld = new THREE.Vector3();

    if (valid) {
      const pA = this._restMap.get(upper).restWorldPos;
      const pB = this._restMap.get(lower).restWorldPos;
      const pC = this._restMap.get(end).restWorldPos;
      len1 = Math.max(1e-4, pA.distanceTo(pB));
      len2 = Math.max(1e-4, pB.distanceTo(pC));
      endRestWorld.copy(pC);
      restDir.subVectors(pC, pA);
      if (restDir.lengthSq() > 1e-8) {
        restDir.normalize();
      } else {
        restDir.set(0, -1, 0);
      }
      const lat = this._v0.subVectors(pA, this._pelvisRestWorld).dot(this.leftWorld);
      if (Math.abs(lat) > 0.01) {
        sideSign = lat >= 0 ? 1 : -1;
      }
    }

    const totalLen = len1 + len2;
    const minFactor = type === 'leg' ? 0.22 : 0.15;
    const minDist = Math.max(minFactor * totalLen, Math.abs(len1 - len2) + 0.015 * totalLen);
    const maxDist = 0.995 * totalLen;

    return {
      valid,
      type,
      clavicle,
      upper,
      lower,
      end,
      len1,
      len2,
      totalLen,
      minDist,
      maxDist,
      sideSign,
      restDir,
      endRestWorld,
    };
  }

  _initHandles() {
    this._handles = [];
    this._handleById = new Map();
    this._handleStates = new Map();

    const restPositions = {
      hips: this._pelvisRestWorld,
      chest: this._chestRestWorld,
      head: this._headHandleRestWorld,
      hand_l: this._chains.hand_l.valid ? this._chains.hand_l.endRestWorld : new THREE.Vector3(0.35, 0.95, 0.05),
      hand_r: this._chains.hand_r.valid ? this._chains.hand_r.endRestWorld : new THREE.Vector3(-0.35, 0.95, 0.05),
      foot_l: this._chains.foot_l.valid ? this._chains.foot_l.endRestWorld : new THREE.Vector3(0.11, 0.08, 0.0),
      foot_r: this._chains.foot_r.valid ? this._chains.foot_r.endRestWorld : new THREE.Vector3(-0.11, 0.08, 0.0),
      bust_l: this._bustLRestWorld,
      bust_r: this._bustRRestWorld,
    };

    for (let i = 0; i < HANDLE_DEFS.length; i++) {
      const def = HANDLE_DEFS[i];
      const restPos = restPositions[def.id].clone();
      const handleObj = {
        id: def.id,
        labelKey: def.labelKey,
        worldPos: restPos.clone(),
        kind: def.kind,
      };
      this._handles.push(handleObj);
      this._handleById.set(def.id, handleObj);
      this._handleStates.set(def.id, {
        id: def.id,
        kind: def.kind,
        restWorld: restPos,
        currentTarget: restPos.clone(),
        desiredTarget: restPos.clone(),
        externalTarget: restPos.clone(),
        velocity: new THREE.Vector3(),
        weight: 0,
        isPinned: false,
        hasExternal: false,
      });
    }
  }

  getHandles() {
    return this._handles;
  }

  /**
   * Maps any raycast hit on the character mesh to the most intuitive IK handle.
   */
  hitTestPart(worldPoint, meshName = '') {
    if (!worldPoint || !isFiniteVec3(worldPoint)) {
      return 'hips';
    }
    const nameLower = String(meshName || '').toLowerCase();

    // Direct mesh-name hints for unambiguous accessories / parts
    if (nameLower.includes('hair') || nameLower.includes('circlet') || nameLower.includes('eye')) {
      return 'head';
    }
    if (nameLower.includes('necklace')) {
      return 'chest';
    }
    if (nameLower.includes('belt')) {
      return 'hips';
    }
    if (nameLower.includes('heel')) {
      const dl = worldPoint.distanceToSquared(this._handleById.get('foot_l').worldPos);
      const dr = worldPoint.distanceToSquared(this._handleById.get('foot_r').worldPos);
      return dl <= dr ? 'foot_l' : 'foot_r';
    }
    if (nameLower.includes('bracelet') || nameLower.includes('armband')) {
      const dl = worldPoint.distanceToSquared(this._handleById.get('hand_l').worldPos);
      const dr = worldPoint.distanceToSquared(this._handleById.get('hand_r').worldPos);
      return dl <= dr ? 'hand_l' : 'hand_r';
    }

    // 1. Check bust soft-tissue priority zones (front chest area)
    const bustLPos = this._handleById.get('bust_l').worldPos;
    const bustRPos = this._handleById.get('bust_r').worldPos;
    const chestPos = this._handleById.get('chest').worldPos;

    // Live chest forward vector
    this._v0.copy(this.facingWorld).applyQuaternion(this._chestDeltaWorldQuat);
    const frontDot = this._v1.subVectors(worldPoint, chestPos).dot(this._v0);
    if (frontDot > -0.02) {
      const distSqL = worldPoint.distanceToSquared(bustLPos);
      const distSqR = worldPoint.distanceToSquared(bustRPos);
      const threshL = (this._bustRadiusL * 1.48) ** 2;
      const threshR = (this._bustRadiusR * 1.48) ** 2;
      if (distSqL <= threshL || distSqR <= threshR) {
        return distSqL <= distSqR ? 'bust_l' : 'bust_r';
      }
    }

    // 2. Compare distances to anatomical skeletal segments (zero allocations)
    const b = this.bones;
    let bestId = 'hips';
    let bestScore = Infinity;

    const testSegment = (id, boneA, boneB, bias) => {
      if (!boneA || !boneB) return;
      boneA.getWorldPosition(this._v2);
      boneB.getWorldPosition(this._v3);
      const d = Math.sqrt(pointSegmentDistSq(worldPoint, this._v2, this._v3, this._v4, this._v5));
      const score = d * bias;
      if (score < bestScore) {
        bestScore = score;
        bestId = id;
      }
    };

    const testPoint = (id, pos, bias) => {
      const score = worldPoint.distanceTo(pos) * bias;
      if (score < bestScore) {
        bestScore = score;
        bestId = id;
      }
    };

    // Arms (slight priority so clicking near elbow/forearm picks hand cleanly over torso)
    testSegment('hand_l', b.leftArm.upper, b.leftArm.lower, 0.85);
    testSegment('hand_l', b.leftArm.lower, b.leftArm.hand, 0.78);
    testPoint('hand_l', this._handleById.get('hand_l').worldPos, 0.72);

    testSegment('hand_r', b.rightArm.upper, b.rightArm.lower, 0.85);
    testSegment('hand_r', b.rightArm.lower, b.rightArm.hand, 0.78);
    testPoint('hand_r', this._handleById.get('hand_r').worldPos, 0.72);

    // Legs
    testSegment('foot_l', b.leftLeg.upper, b.leftLeg.lower, 1.05);
    testSegment('foot_l', b.leftLeg.lower, b.leftLeg.foot, 0.82);
    testPoint('foot_l', this._handleById.get('foot_l').worldPos, 0.78);

    testSegment('foot_r', b.rightLeg.upper, b.rightLeg.lower, 1.05);
    testSegment('foot_r', b.rightLeg.lower, b.rightLeg.foot, 0.82);
    testPoint('foot_r', this._handleById.get('foot_r').worldPos, 0.78);

    // Head / Neck
    if (b.neck && b.head) {
      b.neck.getWorldPosition(this._v2);
      this._v3.copy(this._handleById.get('head').worldPos).addScaledVector(this.upWorld, 0.06);
      const d = Math.sqrt(pointSegmentDistSq(worldPoint, this._v2, this._v3, this._v4, this._v5));
      if (d * 0.88 < bestScore) {
        bestScore = d * 0.88;
        bestId = 'head';
      }
    } else {
      testPoint('head', this._handleById.get('head').worldPos, 0.88);
    }

    // Chest (upper spine)
    if (b.spine.length >= 2) {
      testSegment('chest', b.spine[1], b.spine[b.spine.length - 1], 0.96);
    } else {
      testPoint('chest', chestPos, 0.96);
    }

    // Hips / Pelvis
    testPoint('hips', this._handleById.get('hips').worldPos, 0.92);

    return bestId;
  }

  beginDrag(handleId, worldTarget) {
    const st = this._handleStates.get(handleId);
    const handleObj = this._handleById.get(handleId);
    if (!st || !handleObj) return;

    this._activeHandle = handleId;
    this._refreshHandlePositions();

    // Soft-tissue bust drags track the EXACT clicked spot relative to spine_03 so XPBD squishes/pulls locally
    if (handleId === 'bust_l' || handleId === 'bust_r') {
      this._bustDragSeq++;
      const grabPt = (worldTarget && isFiniteVec3(worldTarget)) ? worldTarget : handleObj.worldPos;
      this._bustGrabWorld.copy(grabPt);
      const chestAnchor = this.bones.chestAnchor || this.bones.pelvis;
      if (chestAnchor) {
        chestAnchor.updateMatrixWorld(false);
        this._m0.copy(chestAnchor.matrixWorld).invert();
        this._bustGrabLocalInChest.copy(grabPt).applyMatrix4(this._m0);
      } else {
        this._bustGrabLocalInChest.copy(grabPt);
      }
      this._grabOffset.set(0, 0, 0);
      st.currentTarget.copy(grabPt);
      st.desiredTarget.copy(grabPt);
      st.velocity.set(0, 0, 0);
      st.weight = 1.0;
      st.isPinned = false;
      return;
    }

    if (worldTarget && isFiniteVec3(worldTarget)) {
      // Preserve grab offset so clicking midway along a limb never causes a mousedown snap
      this._grabOffset.subVectors(handleObj.worldPos, worldTarget);
      const maxOffset = 0.36;
      if (this._grabOffset.lengthSq() > maxOffset * maxOffset) {
        this._grabOffset.setLength(maxOffset);
      }
    } else {
      this._grabOffset.set(0, 0, 0);
    }

    if (st.weight < 0.05) {
      st.currentTarget.copy(handleObj.worldPos);
      st.velocity.set(0, 0, 0);
    }

    if (worldTarget && isFiniteVec3(worldTarget)) {
      st.desiredTarget.copy(worldTarget).add(this._grabOffset);
    } else {
      st.desiredTarget.copy(handleObj.worldPos);
    }
    st.weight = 1.0;
    st.isPinned = this._holdPose && st.kind !== 'soft';
  }

  updateDrag(worldTarget) {
    if (!this._activeHandle || !worldTarget || !isFiniteVec3(worldTarget)) return;
    const st = this._handleStates.get(this._activeHandle);
    if (!st) return;
    st.desiredTarget.copy(worldTarget).add(this._grabOffset);
  }

  endDrag() {
    if (!this._activeHandle) return;
    const st = this._handleStates.get(this._activeHandle);
    if (st) {
      if (st.kind === 'soft') {
        st.isPinned = false;
        st.weight = 0;
      } else if (this._holdPose) {
        st.isPinned = true;
      } else {
        st.isPinned = false;
      }
    }
    this._activeHandle = null;
    this._grabOffset.set(0, 0, 0);
  }

  setHoldPose(hold) {
    this._holdPose = Boolean(hold);
    if (!this._holdPose) {
      this._handleStates.forEach((st) => {
        if (st.id !== this._activeHandle) {
          st.isPinned = false;
        }
      });
    }
  }

  setExternalTarget(handleId, worldPos) {
    const st = this._handleStates.get(handleId);
    if (!st || !worldPos || !isFiniteVec3(worldPos)) return;
    if (!st.hasExternal && st.weight < 0.05 && this._activeHandle !== handleId) {
      const handleObj = this._handleById.get(handleId);
      if (handleObj) st.currentTarget.copy(handleObj.worldPos);
      st.velocity.set(0, 0, 0);
    }
    st.externalTarget.copy(worldPos);
    st.hasExternal = true;
  }

  clearExternalTargets() {
    this._handleStates.forEach((st) => {
      st.hasExternal = false;
    });
  }

  resetPose() {
    this._activeHandle = null;
    this._grabOffset.set(0, 0, 0);
    this._hipsOffset.set(0, 0, 0);
    this._pelvisDeltaWorldQuat.identity();
    this._chestDeltaWorldQuat.identity();

    this._handleStates.forEach((st) => {
      st.currentTarget.copy(st.restWorld);
      st.desiredTarget.copy(st.restWorld);
      st.externalTarget.copy(st.restWorld);
      st.velocity.set(0, 0, 0);
      st.weight = 0;
      st.isPinned = false;
      st.hasExternal = false;
    });

    this._restoreIKBonesToRest();
    this.root.updateMatrixWorld(true);
    this._refreshHandlePositions();
  }

  _restoreIKBonesToRest() {
    const bones = this._ikControlledBones;
    for (let i = 0; i < bones.length; i++) {
      const bone = bones[i];
      const rest = this._restMap.get(bone);
      if (rest) {
        bone.position.copy(rest.restPos);
        bone.quaternion.copy(rest.restQuat);
      }
    }
  }

  /**
   * Critically/under-damped analytical-style spring step toward goal (zero allocations).
   */
  _springStepVec3(pos, vel, goal, omega, zeta, dt) {
    // Semi-implicit exponential damping for rock-solid stability at any dt <= 0.033
    const dx = goal.x - pos.x;
    const dy = goal.y - pos.y;
    const dz = goal.z - pos.z;
    const k = omega * omega;
    const c = 2.0 * zeta * omega;

    const ax = k * dx - c * vel.x;
    const ay = k * dy - c * vel.y;
    const az = k * dz - c * vel.z;

    vel.x += ax * dt;
    vel.y += ay * dt;
    vel.z += az * dt;

    // Velocity safety clamp to avoid overshoot on sudden drags
    const vSq = vel.x * vel.x + vel.y * vel.y + vel.z * vel.z;
    if (vSq > 225.0) {
      const inv = 15.0 / Math.sqrt(vSq);
      vel.x *= inv;
      vel.y *= inv;
      vel.z *= inv;
    }

    pos.x += vel.x * dt;
    pos.y += vel.y * dt;
    pos.z += vel.z * dt;

    if (!isFiniteVec3(pos) || !isFiniteVec3(vel)) {
      pos.copy(goal);
      vel.set(0, 0, 0);
    }
  }

  _safeSetFromUnitVectors(outQuat, vFrom, vTo, fallbackAxis) {
    const dot = clamp(vFrom.dot(vTo), -1, 1);
    if (dot > 0.999999) {
      outQuat.identity();
      return outQuat;
    }
    if (dot < -0.999999) {
      this._v10.crossVectors(vFrom, fallbackAxis || _AXIS_X);
      if (this._v10.lengthSq() < 1e-6) {
        this._v10.crossVectors(vFrom, _AXIS_Z);
      }
      if (this._v10.lengthSq() < 1e-6) {
        this._v10.copy(_UP);
      } else {
        this._v10.normalize();
      }
      outQuat.setFromAxisAngle(this._v10, Math.PI);
      return outQuat;
    }
    outQuat.setFromUnitVectors(vFrom, vTo).normalize();
    return outQuat;
  }

  _clampQuatAngle(q, maxAngleRad) {
    if (q.w < 0) {
      q.x = -q.x;
      q.y = -q.y;
      q.z = -q.z;
      q.w = -q.w;
    }
    const halfAngle = Math.acos(clamp(q.w, -1, 1));
    const angle = halfAngle * 2.0;
    if (angle > maxAngleRad && angle > 1e-6) {
      const s = Math.sin(halfAngle);
      if (s > 1e-6) {
        this._v10.set(q.x / s, q.y / s, q.z / s).normalize();
        q.setFromAxisAngle(this._v10, maxAngleRad);
      } else {
        q.identity();
      }
    }
    return q;
  }

  /**
   * Apply a world-space delta rotation onto bone without assuming bone-local axis orientation:
   * newLocalQuat = inv(parentWorldQuat) * deltaWorldQuat * (parentWorldQuat * curLocalQuat)
   */
  _applyWorldDeltaQuat(bone, deltaWorldQuat) {
    if (!bone) return;
    if (bone.parent) {
      bone.parent.getWorldQuaternion(this._qParent);
    } else {
      this._qParent.identity();
    }
    this._qCurWorld.copy(this._qParent).multiply(bone.quaternion);
    this._qDesiredWorld.copy(deltaWorldQuat).multiply(this._qCurWorld);
    this._qInvParent.copy(this._qParent).invert();
    bone.quaternion.copy(this._qInvParent).multiply(this._qDesiredWorld).normalize();

    if (!Number.isFinite(bone.quaternion.x) || !Number.isFinite(bone.quaternion.y) ||
        !Number.isFinite(bone.quaternion.z) || !Number.isFinite(bone.quaternion.w)) {
      const rest = this._restMap.get(bone);
      if (rest) bone.quaternion.copy(rest.restQuat);
      else bone.quaternion.identity();
    }
    bone.updateMatrixWorld(true);
  }

  _updateHandleStates(dt) {
    this._handleStates.forEach((st) => {
      if (st.kind === 'soft') {
        // Bust handles forward drag targets directly to CoupledPhysicsSim
        if (this._activeHandle === st.id) {
          this._springStepVec3(st.currentTarget, st.velocity, st.desiredTarget, 30.0, 1.0, dt);
          st.weight = 1.0;
        } else if (st.hasExternal) {
          this._springStepVec3(st.currentTarget, st.velocity, st.externalTarget, 24.0, 1.0, dt);
          st.weight = 1.0;
        } else {
          st.weight = 0.0;
          st.velocity.set(0, 0, 0);
        }
        return;
      }

      const isActive = this._activeHandle === st.id;
      if (isActive) {
        this._springStepVec3(st.currentTarget, st.velocity, st.desiredTarget, 28.0, 1.0, dt);
        st.weight = Math.min(1.0, st.weight + dt * 14.0);
      } else if (st.hasExternal) {
        this._springStepVec3(st.currentTarget, st.velocity, st.externalTarget, 22.0, 1.0, dt);
        st.weight = Math.min(1.0, st.weight + dt * 10.0);
      } else if (st.isPinned && this._holdPose) {
        this._springStepVec3(st.currentTarget, st.velocity, st.desiredTarget, 20.0, 1.0, dt);
        st.weight = Math.min(1.0, st.weight + dt * 10.0);
      } else if (st.weight > 0) {
        // Smoothly spring-damp back toward rest world position
        this._springStepVec3(st.currentTarget, st.velocity, st.restWorld, 11.5, 0.88, dt);
        const distSq = st.currentTarget.distanceToSquared(st.restWorld);
        const velSq = st.velocity.lengthSq();
        if (distSq < 1e-6 && velSq < 1e-4) {
          st.currentTarget.copy(st.restWorld);
          st.velocity.set(0, 0, 0);
          st.weight = 0;
        } else if (distSq < 4e-4) {
          st.weight = Math.max(0, st.weight - dt * 5.0);
        }
      }
    });
  }

  _solvePelvis() {
    const pelvis = this.bones.pelvis;
    this._hipsOffset.set(0, 0, 0);
    this._pelvisDeltaWorldQuat.identity();
    if (!pelvis) return;

    const st = this._handleStates.get('hips');
    if (st.weight <= 1e-4) return;

    this._hipsOffset.subVectors(st.currentTarget, st.restWorld).multiplyScalar(st.weight);
    this._hipsOffset.x = clamp(this._hipsOffset.x, -0.45, 0.45);
    this._hipsOffset.y = clamp(this._hipsOffset.y, -0.35, 0.35);
    this._hipsOffset.z = clamp(this._hipsOffset.z, -0.45, 0.45);

    // World translation -> pelvis.parent local position (safe for any armature scale/rot!)
    this._v0.copy(this._pelvisRestWorld).add(this._hipsOffset);
    if (pelvis.parent) {
      this._m0.copy(pelvis.parent.matrixWorld).invert();
      pelvis.position.copy(this._v0).applyMatrix4(this._m0);
    } else {
      pelvis.position.copy(this._v0);
    }

    // Subtle organic hip tilt & yaw driven by lateral/fore-aft displacement
    const lat = this._hipsOffset.dot(this.leftWorld);
    const fwd = this._hipsOffset.dot(this.facingWorld);
    const rollAngle = clamp(-lat * 0.45, -0.22, 0.22);
    const yawAngle = clamp(lat * 0.38, -0.25, 0.25);
    const pitchAngle = clamp(fwd * 0.22, -0.14, 0.14);

    this._q0.setFromAxisAngle(this.upWorld, yawAngle);
    this._q1.setFromAxisAngle(this.facingWorld, rollAngle);
    this._q2.setFromAxisAngle(this.leftWorld, pitchAngle);
    this._pelvisDeltaWorldQuat.copy(this._q0).multiply(this._q1).multiply(this._q2).normalize();

    this._applyWorldDeltaQuat(pelvis, this._pelvisDeltaWorldQuat);
  }

  _solveSpine() {
    const spine = this.bones.spine;
    const chestAnchor = this.bones.chestAnchor;
    this._chestDeltaWorldQuat.copy(this._pelvisDeltaWorldQuat);
    if (spine.length === 0 || !chestAnchor) return;

    const st = this._handleStates.get('chest');
    if (st.weight <= 1e-4) return;

    const baseBone = spine[0];
    baseBone.getWorldPosition(this._v0);
    chestAnchor.getWorldPosition(this._v1);

    // vRest = current rest-spine chest direction after pelvis move
    this._v2.subVectors(this._v1, this._v0);
    if (this._v2.lengthSq() < 1e-4) {
      this._v2.copy(this.upWorld).multiplyScalar(0.32);
    }

    // vGoal = direction from spine base to target chest position
    this._v3.subVectors(st.currentTarget, this._v0);
    this._v3.lerp(this._v2, 1.0 - st.weight);
    if (this._v3.lengthSq() < 1e-5) return;

    this._v2.normalize();
    this._v3.normalize();

    this._safeSetFromUnitVectors(this._q0, this._v2, this._v3, this.facingWorld);
    this._clampQuatAngle(this._q0, 0.78); // max ~45 deg lean

    // Subtle spinal twist when pulling chest laterally
    const latDelta = this._v4.subVectors(st.currentTarget, this._v1).dot(this.leftWorld) * st.weight;
    const twistYaw = clamp(latDelta * 0.75, -0.42, 0.42);
    this._q1.setFromAxisAngle(this.upWorld, twistYaw);
    this._q0.premultiply(this._q1).normalize();
    this._clampQuatAngle(this._q0, 0.85);

    // Distribute lean/twist smoothly across spine chain
    for (let i = 0; i < spine.length; i++) {
      this._q2.identity().slerp(this._q0, this._spineWeights[i]);
      this._applyWorldDeltaQuat(spine[i], this._q2);
    }

    // Record net chest world delta relative to rest pose for arm pole orientation
    const chestRest = this._restMap.get(chestAnchor);
    if (chestRest) {
      chestAnchor.getWorldQuaternion(this._qCurWorld);
      this._qInvParent.copy(chestRest.restWorldQuat).invert();
      this._chestDeltaWorldQuat.copy(this._qCurWorld).multiply(this._qInvParent).normalize();
    }
  }

  _solveNeckAndHead() {
    const { neck, head } = this.bones;
    if (!neck && !head) return;

    const st = this._handleStates.get('head');
    if (st.weight <= 1e-4) return;

    const pivotBone = neck || head;
    pivotBone.getWorldPosition(this._v0);

    // Compute natural head handle position after spine solve
    if (head) {
      this._v1.copy(this._headHandleLocalInHead).applyMatrix4(head.matrixWorld);
    } else {
      this._v1.copy(this._v0).addScaledVector(this.upWorld, 0.14);
    }

    this._v2.subVectors(this._v1, this._v0);
    if (this._v2.lengthSq() < 1e-4) {
      this._v2.copy(this.upWorld).multiplyScalar(0.14);
    }

    this._v3.subVectors(st.currentTarget, this._v0);
    this._v3.lerp(this._v2, 1.0 - st.weight);
    if (this._v3.lengthSq() < 1e-5) return;

    this._v2.normalize();
    this._v3.normalize();

    this._safeSetFromUnitVectors(this._q0, this._v2, this._v3, this.facingWorld);

    // Add natural head yaw toward horizontal pull direction (+X left -> +Y yaw)
    this._v4.subVectors(st.currentTarget, this._v1);
    const latPull = this._v4.dot(this.leftWorld) * st.weight;
    const headYaw = clamp(latPull * 1.4, -0.58, 0.58);
    this._q1.setFromAxisAngle(this.upWorld, headYaw);
    this._q0.premultiply(this._q1).normalize();
    this._clampQuatAngle(this._q0, 0.78); // prevent unnatural backward head twist

    if (neck && head) {
      this._q2.identity().slerp(this._q0, 0.36);
      this._applyWorldDeltaQuat(neck, this._q2);
      this._q2.identity().slerp(this._q0, 0.64);
      this._applyWorldDeltaQuat(head, this._q2);
    } else {
      this._applyWorldDeltaQuat(head || neck, this._q0);
    }
  }

  _solveArmChain(handleId) {
    const chain = this._chains[handleId];
    const st = this._handleStates.get(handleId);
    if (!chain || !chain.valid || !st || st.weight <= 1e-4) return;

    // 1. Subtle clavicle follow so raised or crossed arms look anatomical
    if (chain.clavicle) {
      chain.clavicle.getWorldPosition(this._v0);
      chain.end.getWorldPosition(this._v1);
      this._v2.subVectors(this._v1, this._v0);
      this._v3.subVectors(st.currentTarget, this._v0);
      if (this._v2.lengthSq() > 1e-5 && this._v3.lengthSq() > 1e-5) {
        this._v2.normalize();
        this._v3.normalize();
        this._safeSetFromUnitVectors(this._q0, this._v2, this._v3, this.facingWorld);
        this._q1.identity().slerp(this._q0, 0.22 * st.weight);
        this._clampQuatAngle(this._q1, 0.28);
        this._applyWorldDeltaQuat(chain.clavicle, this._q1);
      }
    }

    // 2. Read live shoulder (A), elbow (B), hand (C) after clavicle update
    chain.upper.getWorldPosition(this._v0); // A
    chain.lower.getWorldPosition(this._v1); // B
    chain.end.getWorldPosition(this._v2);   // C

    // Blend current rest end pos toward IK target by handle weight
    this._v3.lerpVectors(this._v2, st.currentTarget, st.weight); // T

    // Build smooth anatomical elbow pole vector in torso frame:
    // - Hanging naturally at sides: elbow points anatomically BACKWARD (-Z) and barely outward
    //   so arms hang gracefully along the body instead of flaring out sideways like crab wings.
    // - Only when the hand lifts toward chest/front or crosses midline: smoothly swing elbow
    //   down-outward-forward so forearms clear the ribcage while shoulders stay relaxed.
    const s = chain.sideSign;
    const chestPos = this._v9;
    if (this.bones.chestAnchor) {
      this.bones.chestAnchor.getWorldPosition(chestPos);
    } else {
      chestPos.copy(this._chestRestWorld);
    }
    const curFwd = this._v7.copy(this.facingWorld).applyQuaternion(this._chestDeltaWorldQuat);
    const curLeft = this._v6.copy(this.leftWorld).applyQuaternion(this._chestDeltaWorldQuat);
    const curUp = this._v5.copy(this.upWorld).applyQuaternion(this._chestDeltaWorldQuat);

    // Measure hand target relative to shoulder (forward) and chest (height + lateral)
    const fwdRelShoulder = this._v8.subVectors(this._v3, this._v0).dot(curFwd);
    const latRelChest = this._v8.subVectors(this._v3, chestPos).dot(curLeft) * s;
    const upRelChest = this._v8.subVectors(this._v3, chestPos).dot(curUp);

    // Gate forward/outward elbow flare by height so relaxed low-hanging hands stay sleek & backward-hinged
    const heightAlpha = clamp((upRelChest + 0.22) / 0.20, 0.0, 1.0);
    const frontAlpha = clamp((fwdRelShoulder - 0.075) / 0.12, 0.0, 1.0) * heightAlpha;
    const crossAlpha = clamp((0.16 - latRelChest) / 0.14, 0.0, 1.0) * (fwdRelShoulder > 0.0 ? Math.max(heightAlpha, 0.35) : 0.0);
    const fwdBias = Math.max(frontAlpha, crossAlpha * 0.94);
    const smoothBias = fwdBias * fwdBias * (3.0 - 2.0 * fwdBias);

    // Relaxed hang: (s*0.18, -0.18, -0.96) -> Crossed over chest: (s*0.64, -0.58, +0.46)
    const poleX = s * (0.18 + (0.64 - 0.18) * smoothBias);
    const poleY = -0.18 + (-0.58 - -0.18) * smoothBias;
    const poleZ = -0.96 + (0.46 - -0.96) * smoothBias;

    this._v4.set(0, 0, 0)
      .addScaledVector(this.leftWorld, poleX)
      .addScaledVector(this.upWorld, poleY)
      .addScaledVector(this.facingWorld, poleZ)
      .normalize()
      .applyQuaternion(this._chestDeltaWorldQuat)
      .normalize();

    this._solveTwoBoneAnalytical(chain, this._v0, this._v1, this._v2, this._v3, this._v4);
  }

  _solveLegChain(handleId) {
    const chain = this._chains[handleId];
    const st = this._handleStates.get(handleId);
    if (!chain || !chain.valid || !st) return;

    const hipsMoved = this._hipsOffset.lengthSq() > 1e-6;
    if (st.weight <= 1e-4 && !hipsMoved) return;

    chain.upper.getWorldPosition(this._v0); // Hip A
    chain.lower.getWorldPosition(this._v1); // Knee B
    chain.end.getWorldPosition(this._v2);   // Foot C

    if (st.weight > 1e-4) {
      this._v3.lerpVectors(this._v2, st.currentTarget, st.weight);
      // Prevent feet from plunging deep under the floor
      const floorMin = chain.endRestWorld.y - 0.05;
      if (this._v3.y < floorMin) this._v3.y = floorMin;
    } else {
      // Auto-plant feet on the studio floor when hips crouch/sway, lift cleanly on jumps
      const autoWeight = clamp(this._hipsOffset.length() / 0.015, 0, 1);
      this._v5.copy(chain.endRestWorld);
      if (this._hipsOffset.y > 0.02) {
        this._v5.y += (this._hipsOffset.y - 0.02) * 0.85;
      }
      this._v3.lerpVectors(this._v2, this._v5, autoWeight);
    }

    // Forward anatomical knee pole (+Z forward, slight outward splay)
    this._v4.set(0, 0, 0)
      .addScaledVector(this.leftWorld, chain.sideSign * 0.16)
      .addScaledVector(this.upWorld, 0.05)
      .addScaledVector(this.facingWorld, 0.985)
      .normalize()
      .applyQuaternion(this._pelvisDeltaWorldQuat)
      .normalize();

    this._solveTwoBoneAnalytical(chain, this._v0, this._v1, this._v2, this._v3, this._v4);
  }

  /**
   * Exact 2-bone analytical law-of-cosines IK solver (zero allocation, zero NaN).
   * Modifies chain.upper and chain.lower quaternions in world space -> bone local space.
   */
  _solveTwoBoneAnalytical(chain, posA, posB, posC, targetT, poleDir) {
    const L1 = chain.len1;
    const L2 = chain.len2;

    // Direction from root joint A to target T
    const u = this._v5.subVectors(targetT, posA);
    let dRaw = u.length();
    if (dRaw < 1e-6) {
      u.copy(chain.restDir);
      dRaw = chain.minDist;
    } else {
      u.multiplyScalar(1.0 / dRaw);
    }

    const d = clamp(dRaw, chain.minDist, chain.maxDist);

    // Law of cosines for upper-limb angle alpha from u
    const cosAlpha = clamp((L1 * L1 + d * d - L2 * L2) / (2.0 * L1 * d), -1.0, 1.0);
    const sinAlpha = Math.sqrt(Math.max(0.0, 1.0 - cosAlpha * cosAlpha));

    // Orthogonalize pole vector against u with rock-solid fallbacks
    const pPerp = this._v6.copy(poleDir).addScaledVector(u, -poleDir.dot(u));
    if (pPerp.lengthSq() < 1e-6) {
      pPerp.copy(this.leftWorld).multiplyScalar(chain.sideSign);
      pPerp.addScaledVector(u, -pPerp.dot(u));
    }
    if (pPerp.lengthSq() < 1e-6) {
      pPerp.copy(this.upWorld).negate();
      pPerp.addScaledVector(u, -pPerp.dot(u));
    }
    if (pPerp.lengthSq() < 1e-6) {
      pPerp.copy(this.facingWorld);
    } else {
      pPerp.normalize();
    }

    // Desired upper direction e1 = u * cosAlpha + pPerp * sinAlpha
    const e1 = this._v7.copy(u).multiplyScalar(cosAlpha).addScaledVector(pPerp, sinAlpha).normalize();
    // Desired middle joint B' = A + e1 * L1, clamped target T' = A + u * d
    const bDes = this._v8.copy(posA).addScaledVector(e1, L1);
    const tClamped = this._v9.copy(posA).addScaledVector(u, d);
    // Desired lower direction e2 = normalize(T' - B')
    const e2 = this._v9.sub(bDes);
    if (e2.lengthSq() < 1e-8) {
      e2.copy(u);
    } else {
      e2.normalize();
    }

    // 1. Rotate upper bone from current (B - A) -> e1
    const c1 = this._v8.subVectors(posB, posA);
    if (c1.lengthSq() > 1e-8) {
      c1.normalize();
      this._safeSetFromUnitVectors(this._q0, c1, e1, pPerp);
      this._applyWorldDeltaQuat(chain.upper, this._q0);
    }

    // 2. Re-read live lower (B_new) and end (C_new), rotate lower bone -> e2
    chain.lower.getWorldPosition(this._v1);
    chain.end.getWorldPosition(this._v2);
    const c2 = this._v8.subVectors(this._v2, this._v1);
    if (c2.lengthSq() > 1e-8) {
      c2.normalize();
      this._safeSetFromUnitVectors(this._q0, c2, e2, pPerp);
      this._applyWorldDeltaQuat(chain.lower, this._q0);
    }
  }

  _refreshHandlePositions() {
    const b = this.bones;

    if (b.pelvis) {
      b.pelvis.getWorldPosition(this._handleById.get('hips').worldPos);
    }
    if (b.chestAnchor) {
      b.chestAnchor.getWorldPosition(this._handleById.get('chest').worldPos);
    }
    if (b.head) {
      this._handleById.get('head').worldPos
        .copy(this._headHandleLocalInHead)
        .applyMatrix4(b.head.matrixWorld);
    }
    if (b.leftArm.hand) {
      b.leftArm.hand.getWorldPosition(this._handleById.get('hand_l').worldPos);
    }
    if (b.rightArm.hand) {
      b.rightArm.hand.getWorldPosition(this._handleById.get('hand_r').worldPos);
    }
    if (b.leftLeg.foot) {
      b.leftLeg.foot.getWorldPosition(this._handleById.get('foot_l').worldPos);
    }
    if (b.rightLeg.foot) {
      b.rightLeg.foot.getWorldPosition(this._handleById.get('foot_r').worldPos);
    }
    if (this._bustLAnchor) {
      this._handleById.get('bust_l').worldPos
        .copy(this._bustLLocalInAnchor)
        .applyMatrix4(this._bustLAnchor.matrixWorld);
    }
    if (this._bustRAnchor) {
      this._handleById.get('bust_r').worldPos
        .copy(this._bustRLocalInAnchor)
        .applyMatrix4(this._bustRAnchor.matrixWorld);
    }
  }

  update(dt) {
    const safeDt = Number.isFinite(dt) ? clamp(dt, 0.0001, 0.033) : 1 / 60;

    // 1. Advance handle spring targets
    this._updateHandleStates(safeDt);

    // 2. Restore IK-owned bones to clean rest pose before solving hierarchy top-down
    this._restoreIKBonesToRest();
    this.root.updateMatrixWorld(true);

    // 3. Solve in strict hierarchy order: pelvis -> spine -> neck/head -> arms -> legs
    this._solvePelvis();
    this._solveSpine();
    this._solveNeckAndHead();
    this._solveArmChain('hand_l');
    this._solveArmChain('hand_r');
    this._solveLegChain('foot_l');
    this._solveLegChain('foot_r');

    // 4. Final world matrix sync & live handle world positions
    this.root.updateMatrixWorld(true);
    this._refreshHandlePositions();

    // 5. Populate reusable return payload
    const chestAnchor = this.bones.chestAnchor || this.bones.pelvis;
    if (chestAnchor) {
      chestAnchor.getWorldPosition(this._updateResult.spinePos);
      chestAnchor.getWorldQuaternion(this._updateResult.spineQuat);
    } else {
      this._updateResult.spinePos.copy(this._chestRestWorld);
      this._updateResult.spineQuat.identity();
    }

    this._updateResult.activeHandle = this._activeHandle;

    const bustLSt = this._handleStates.get('bust_l');
    const bustRSt = this._handleStates.get('bust_r');
    if (this._activeHandle === 'bust_l' || bustLSt.hasExternal) {
      this._bustDragState.side = 'left';
      this._bustDragState.target.copy(bustLSt.currentTarget);
      if (this._activeHandle === 'bust_l') {
        this._bustDragState.grabOffsetLocal.copy(this._bustGrabLocalInChest);
        if (chestAnchor) {
          this._bustDragState.grabWorld.copy(this._bustGrabLocalInChest).applyMatrix4(chestAnchor.matrixWorld);
        } else {
          this._bustDragState.grabWorld.copy(this._bustGrabWorld);
        }
        this._bustDragState.dragSeq = this._bustDragSeq;
      } else {
        const hPos = this._handleById.get('bust_l').worldPos;
        this._bustDragState.grabWorld.copy(hPos);
        if (chestAnchor) {
          this._m0.copy(chestAnchor.matrixWorld).invert();
          this._bustDragState.grabOffsetLocal.copy(hPos).applyMatrix4(this._m0);
        } else {
          this._bustDragState.grabOffsetLocal.copy(hPos);
        }
        this._bustDragState.dragSeq = -1;
      }
      this._updateResult.bustDrag = this._bustDragState;
    } else if (this._activeHandle === 'bust_r' || bustRSt.hasExternal) {
      this._bustDragState.side = 'right';
      this._bustDragState.target.copy(bustRSt.currentTarget);
      if (this._activeHandle === 'bust_r') {
        this._bustDragState.grabOffsetLocal.copy(this._bustGrabLocalInChest);
        if (chestAnchor) {
          this._bustDragState.grabWorld.copy(this._bustGrabLocalInChest).applyMatrix4(chestAnchor.matrixWorld);
        } else {
          this._bustDragState.grabWorld.copy(this._bustGrabWorld);
        }
        this._bustDragState.dragSeq = this._bustDragSeq;
      } else {
        const hPos = this._handleById.get('bust_r').worldPos;
        this._bustDragState.grabWorld.copy(hPos);
        if (chestAnchor) {
          this._m0.copy(chestAnchor.matrixWorld).invert();
          this._bustDragState.grabOffsetLocal.copy(hPos).applyMatrix4(this._m0);
        } else {
          this._bustDragState.grabOffsetLocal.copy(hPos);
        }
        this._bustDragState.dragSeq = -1;
      }
      this._updateResult.bustDrag = this._bustDragState;
    } else {
      this._updateResult.bustDrag = null;
    }

    return this._updateResult;
  }
}
