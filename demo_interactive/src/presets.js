import * as THREE from 'three';

const VALID_MODES = new Set(['idle', 'arm_bust', 'bounce', 'spin']);

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

/**
 * Built-in smooth scripted motion presets driving InteractiveIKRig & CoupledPhysicsSim.
 * Modes: 'idle', 'arm_bust', 'bounce', 'spin'. Zero per-frame allocations inside update(dt).
 */
export class DemoPosePlayer {
  constructor(ikRig, physicsSim, rigMeta = {}) {
    this.ikRig = ikRig;
    this.physicsSim = physicsSim;
    this.rigMeta = rigMeta || {};

    this._mode = 'idle';
    this._playing = false;
    this._elapsed = 0.0;

    // Anatomical basis vectors matching rig_meta.json (glTF Y-up +Z forward)
    const fw = Array.isArray(this.rigMeta.facing_world) && this.rigMeta.facing_world.length === 3
      ? new THREE.Vector3(this.rigMeta.facing_world[0], this.rigMeta.facing_world[1], this.rigMeta.facing_world[2])
      : new THREE.Vector3(0, 0, 1);
    this._fwd = fw.lengthSq() > 1e-6 ? fw.normalize() : new THREE.Vector3(0, 0, 1);
    this._up = new THREE.Vector3(0, 1, 0);
    this._left = new THREE.Vector3().crossVectors(this._up, this._fwd).normalize();
    if (this._left.lengthSq() < 1e-6) this._left.set(1, 0, 0);

    // Cache rest handle positions from ikRig (all in world meters)
    this._rest = {
      hips: new THREE.Vector3(0, 0.96, 0),
      chest: new THREE.Vector3(0, 1.26, 0),
      head: new THREE.Vector3(0, 1.56, 0),
      hand_l: new THREE.Vector3(0.32, 0.94, 0.04),
      hand_r: new THREE.Vector3(-0.32, 0.94, 0.04),
      foot_l: new THREE.Vector3(0.11, 0.08, 0),
      foot_r: new THREE.Vector3(-0.11, 0.08, 0),
      bust_l: new THREE.Vector3(0.075, 1.28, 0.11),
      bust_r: new THREE.Vector3(-0.075, 1.28, 0.11),
    };

    if (this.ikRig && typeof this.ikRig.getHandles === 'function') {
      const handles = this.ikRig.getHandles();
      for (let i = 0; i < handles.length; i++) {
        const h = handles[i];
        if (h && this._rest[h.id] && h.worldPos) {
          this._rest[h.id].copy(h.worldPos);
        }
      }
    }

    const bustMeta = this.rigMeta.bust || {};
    this._bustRadiusL = Number.isFinite(bustMeta.left?.radius) ? bustMeta.left.radius : 0.068;
    this._bustRadiusR = Number.isFinite(bustMeta.right?.radius) ? bustMeta.right.radius : 0.068;
    this._bustMid = new THREE.Vector3().addVectors(this._rest.bust_l, this._rest.bust_r).multiplyScalar(0.5);

    // Compute natural relaxed standing hand positions beside the outer thighs
    // (~98% arm extension after clavicle drape -> sleek ~18-22 deg natural elbow curve, zero crab arms!)
    const height = Number.isFinite(this.rigMeta.height_m) ? this.rigMeta.height_m : 1.70;
    const scale = height / 1.70;
    this._relaxedHandL = this._rest.hips.clone()
      .addScaledVector(this._left, 0.216 * scale)
      .addScaledVector(this._up, -0.024 * scale)
      .addScaledVector(this._fwd, 0.004 * scale);
    this._relaxedHandR = this._rest.hips.clone()
      .addScaledVector(this._left, -0.216 * scale)
      .addScaledVector(this._up, -0.024 * scale)
      .addScaledVector(this._fwd, 0.004 * scale);

    // Pre-allocated scratch target vectors (zero GC churn)
    this._tHips = new THREE.Vector3();
    this._tChest = new THREE.Vector3();
    this._tHead = new THREE.Vector3();
    this._tHandL = new THREE.Vector3();
    this._tHandR = new THREE.Vector3();
    this._vTmpA = new THREE.Vector3();
    this._vTmpB = new THREE.Vector3();
  }

  play(mode = 'idle') {
    const chosen = VALID_MODES.has(mode) ? mode : 'idle';
    this._mode = chosen;
    this._playing = true;
    this._elapsed = 0.0;
    if (this.ikRig) {
      this.ikRig.clearExternalTargets();
    }
  }

  stop() {
    this._playing = false;
    this._mode = 'manual';
    if (this.ikRig) {
      this.ikRig.clearExternalTargets();
    }
  }

  getMode() {
    return this._playing ? this._mode : 'manual';
  }

  /**
   * Helper: set outVec = restPos + left*dx + up*dy + fwd*dz (zero allocations).
   */
  _offsetFrom(outVec, basePos, dx, dy, dz) {
    outVec.copy(basePos)
      .addScaledVector(this._left, dx)
      .addScaledVector(this._up, dy)
      .addScaledVector(this._fwd, dz);
    return outVec;
  }

  update(dt) {
    if (!this._playing || !this.ikRig) return;
    const safeDt = Number.isFinite(dt) ? clamp(dt, 0.0001, 0.033) : 1 / 60;
    this._elapsed += safeDt;

    // Gentle ease-in envelope so switching presets feels fluid
    const env = smoothstep(0.0, 0.35, this._elapsed);
    const t = this._elapsed;

    switch (this._mode) {
      case 'idle':
        this._updateIdle(t, env);
        break;
      case 'arm_bust':
        this._updateArmBust(t, env);
        break;
      case 'bounce':
        this._updateBounce(t, env);
        break;
      case 'spin':
        this._updateSpin(t, env);
        break;
      default:
        break;
    }
  }

  _updateIdle(t, env) {
    const breath = Math.sin(t * 1.75);
    const sway = Math.sin(t * 0.72);
    const sway2 = Math.sin(t * 0.48 + 0.8);

    this._offsetFrom(
      this._tHips,
      this._rest.hips,
      sway * 0.014 * env,
      (-0.004 + Math.cos(t * 1.44) * 0.003) * env,
      sway2 * 0.005 * env
    );

    this._offsetFrom(
      this._tChest,
      this._rest.chest,
      sway * 0.018 * env,
      (breath * 0.008) * env,
      (0.005 + breath * 0.006) * env
    );

    this._offsetFrom(
      this._tHead,
      this._rest.head,
      Math.sin(t * 0.58 + 0.4) * 0.018 * env,
      (breath * 0.005 + Math.sin(t * 0.85) * 0.004) * env,
      Math.cos(t * 0.65) * 0.008 * env
    );

    this._offsetFrom(
      this._tHandL,
      this._relaxedHandL,
      (Math.sin(t * 0.72 + 0.5) * 0.018) * env,
      (Math.sin(t * 1.75 - 0.3) * 0.012) * env,
      (Math.cos(t * 0.9) * 0.014) * env
    );

    this._offsetFrom(
      this._tHandR,
      this._relaxedHandR,
      (Math.sin(t * 0.72 + 1.1) * 0.018) * env,
      (Math.sin(t * 1.75 + 0.2) * 0.012) * env,
      (Math.sin(t * 0.85) * 0.014) * env
    );

    this.ikRig.setExternalTarget('hips', this._tHips);
    this.ikRig.setExternalTarget('chest', this._tChest);
    this.ikRig.setExternalTarget('head', this._tHead);
    this.ikRig.setExternalTarget('hand_l', this._tHandL);
    this.ikRig.setExternalTarget('hand_r', this._tHandR);
  }

  /**
   * Arm-vs-Bust Collision & Cleavage Squeeze Showcase:
   * - Phase 1: Left forearm glides and indents outer/front left bust (local squish + volume bulge).
   * - Phase 2: Right forearm mirrors on right bust.
   * - Phase 3: Both forearms gently squeeze inward against the outer sides of BOTH breasts
   *   simultaneously -> clear local arm indentation + Bust-L<->Bust-R mutual cleavage compression
   *   -> clean open-arm elastic rebound, with zero upper-arm torso clipping.
   */
  _updateArmBust(t, env) {
    const cycle = 7.2; // full 3-phase cycle in seconds
    const u = (t % cycle) / cycle; // [0, 1)

    const leftSolo = smoothstep(0.02, 0.09, u) * (1.0 - smoothstep(0.24, 0.31, u));
    const rightSolo = smoothstep(0.32, 0.39, u) * (1.0 - smoothstep(0.54, 0.61, u));
    const dualSqueeze = smoothstep(0.62, 0.72, u) * (1.0 - smoothstep(0.90, 0.98, u));

    const leftActive = Math.min(1.0, leftSolo + dualSqueeze);
    const rightActive = Math.min(1.0, rightSolo + dualSqueeze);

    const bustR = Math.max(this._bustRadiusL, this._bustRadiusR);
    const minFrontZ = bustR * 0.80;
    const pressOscL = Math.sin(t * 3.4);
    const pressOscR = Math.sin(t * 3.4 + 1.1);
    // Smooth bilateral squeeze pulse during Phase 3 (0 -> 1 -> 0.55 -> 1)
    const squeezePulse = 0.68 + 0.32 * Math.sin((u - 0.62) * Math.PI * 6.5);

    // Relaxed ready pose held comfortably outward & in front of bust plane so entry/exit glides smoothly without slicing the bust
    this._offsetFrom(
      this._vTmpA,
      this._relaxedHandL,
      0.06 * env,
      0.16 * env,
      0.21 * env
    );

    // Left hand:
    // - Solo phase: presses & glides across front-outer left breast dome
    // - Phase 3 (dualSqueeze): sweeps symmetrically inward along outer left breast toward sternum,
    //   angling the forearm inward+upward to compress bust_l medially into bust_r!
    let sweepLX;
    let sweepLY;
    let sweepLZ;
    if (dualSqueeze > 0.05) {
      const sq = dualSqueeze * squeezePulse;
      sweepLX = 0.135 - sq * 0.105; // +0.135 -> +0.030 (forearm presses outer bust inward!)
      sweepLY = 0.008 + sq * 0.026; // gentle upward lift matching anatomical cleavage push
      sweepLZ = Math.max(minFrontZ, bustR * (1.12 - sq * 0.44)); // ~0.219 -> ~0.189 m
    } else {
      sweepLX = 0.055 + Math.cos(t * 2.7) * 0.075; // [-0.020, +0.130]
      sweepLY = 0.004 + pressOscL * 0.022;
      sweepLZ = Math.max(minFrontZ, bustR * (1.12 - Math.max(0.0, pressOscL) * 0.38));
    }
    this._offsetFrom(
      this._vTmpB,
      this._bustMid,
      clamp(sweepLX, -0.03, 0.16),
      sweepLY,
      sweepLZ
    );
    this._tHandL.lerpVectors(this._vTmpA, this._vTmpB, leftActive * env);

    // Right hand relaxed ready pose (outward & in front of bust plane)
    this._offsetFrom(
      this._vTmpA,
      this._relaxedHandR,
      -0.06 * env,
      0.16 * env,
      0.21 * env
    );

    // Right hand mirrors cleanly (symmetrical bilateral inward squeeze in Phase 3, >= 6 cm between wrists)
    let sweepRX;
    let sweepRY;
    let sweepRZ;
    if (dualSqueeze > 0.05) {
      const sq = dualSqueeze * squeezePulse;
      sweepRX = -0.135 + sq * 0.105; // -0.135 -> -0.030
      sweepRY = 0.008 + sq * 0.026;
      sweepRZ = Math.max(minFrontZ, bustR * (1.12 - sq * 0.44));
    } else {
      sweepRX = -0.055 - Math.cos(t * 2.7) * 0.075; // [-0.130, +0.020]
      sweepRY = 0.004 + pressOscR * 0.022;
      sweepRZ = Math.max(minFrontZ, bustR * (1.12 - Math.max(0.0, pressOscR) * 0.38));
    }
    this._offsetFrom(
      this._vTmpB,
      this._bustMid,
      clamp(sweepRX, -0.16, 0.03),
      sweepRY,
      sweepRZ
    );
    this._tHandR.lerpVectors(this._vTmpA, this._vTmpB, rightActive * env);

    // Subtle poised torso & head breathing
    const torsoTurn = (leftSolo - rightSolo) * 0.018;
    this._offsetFrom(
      this._tHips,
      this._rest.hips,
      -torsoTurn * 0.45 * env,
      (-0.007 + Math.sin(t * 1.8) * 0.004) * env,
      0.0
    );
    this._offsetFrom(
      this._tChest,
      this._rest.chest,
      torsoTurn * env,
      Math.sin(t * 1.8) * 0.006 * env,
      (0.008 + dualSqueeze * 0.012) * env
    );
    this._offsetFrom(
      this._tHead,
      this._rest.head,
      -torsoTurn * 0.72 * env,
      (-0.004 - dualSqueeze * 0.006) * env,
      0.012 * env
    );

    this.ikRig.setExternalTarget('hips', this._tHips);
    this.ikRig.setExternalTarget('chest', this._tChest);
    this.ikRig.setExternalTarget('head', this._tHead);
    this.ikRig.setExternalTarget('hand_l', this._tHandL);
    this.ikRig.setExternalTarget('hand_r', this._tHandR);
  }

  /**
   * Vertical Elastic Bounce:
   * Smooth rhythmic knee-bend & buoyant rebound generating clean vertical spine_03 acceleration
   * so volumetric tetrahedral soft-body wave lag & skirt float read with crystal clarity.
   */
  _updateBounce(t, env) {
    const freq = 1.55; // smooth rhythmic bounce tuned to natural soft-tissue wave lag
    const ph = t * Math.PI * 2.0 * freq;

    // Smooth buoyant wave: crisp bottom turnaround -> floaty apex so vertical phase lag is unmistakable
    const s = Math.sin(ph);
    const bounceY = (s * 0.070 + Math.sin(2.0 * ph - 0.55) * 0.012 - 0.030) * env;
    const swayX = Math.sin(ph * 0.5) * 0.022 * env;

    this._offsetFrom(
      this._tHips,
      this._rest.hips,
      swayX,
      bounceY,
      Math.cos(ph) * 0.010 * env
    );

    // Slight phase-lagged chest motion enhances smooth vertical acceleration & natural recoil
    const chestY = (Math.sin(ph - 0.16) * 0.075 - 0.024) * env;
    this._offsetFrom(
      this._tChest,
      this._rest.chest,
      swayX * 1.08,
      chestY,
      (0.014 + Math.sin(ph - 0.30) * 0.012) * env
    );

    this._offsetFrom(
      this._tHead,
      this._rest.head,
      swayX * 0.76,
      chestY * 0.90,
      (0.012 + Math.sin(ph - 0.48) * 0.010) * env
    );

    // Arms poised naturally beside waist/hips & bouncing softly in phase lag (clear of chest)
    const armBounce = Math.sin(ph - 0.40) * 0.055 * env;
    this._offsetFrom(
      this._tHandL,
      this._relaxedHandL,
      (0.055 + Math.sin(ph * 0.5) * 0.018) * env,
      0.065 * env + armBounce,
      0.052 * env
    );
    this._offsetFrom(
      this._tHandR,
      this._relaxedHandR,
      (-0.055 + Math.sin(ph * 0.5) * 0.018) * env,
      0.065 * env + armBounce,
      0.052 * env
    );

    this.ikRig.setExternalTarget('hips', this._tHips);
    this.ikRig.setExternalTarget('chest', this._tChest);
    this.ikRig.setExternalTarget('head', this._tHead);
    this.ikRig.setExternalTarget('hand_l', this._tHandL);
    this.ikRig.setExternalTarget('hand_r', this._tHandR);
  }

  /**
   * Hip Sway & Skirt Twirl:
   * Figure-8 hip sway + S-curve torso counter-wave + sweeping dancer arms
   * making the XPBD skirt billow and flow gracefully around the thighs.
   */
  _updateSpin(t, env) {
    const w = 2.65; // lively figure-8 sway angular velocity

    const hipX = Math.sin(w * t) * 0.145 * env;
    const hipZ = Math.sin(2.0 * w * t) * 0.078 * env;
    const hipY = (-0.040 + Math.cos(2.0 * w * t) * 0.026) * env;

    this._offsetFrom(this._tHips, this._rest.hips, hipX, hipY, hipZ);

    // Phase-shifted S-curve counter-sway through the spine
    const chestX = Math.sin(w * t - 0.65) * 0.095 * env;
    const chestZ = Math.cos(w * t) * 0.055 * env;
    const chestY = (-0.025 + Math.cos(2.0 * w * t - 0.4) * 0.020) * env;
    this._offsetFrom(this._tChest, this._rest.chest, chestX, chestY, chestZ);

    const headX = Math.sin(w * t - 1.05) * 0.068 * env;
    const headZ = Math.cos(w * t - 0.4) * 0.042 * env;
    this._offsetFrom(this._tHead, this._rest.head, headX, chestY * 0.85, headZ);

    // Sweeping dancer arm waves gracefully orbiting inside arm reach
    this._offsetFrom(
      this._tHandL,
      this._relaxedHandL,
      (0.11 + Math.cos(w * t) * 0.085) * env,
      (0.17 + Math.sin(w * t + 0.5) * 0.11) * env,
      (0.08 + Math.sin(w * t) * 0.12) * env
    );
    this._offsetFrom(
      this._tHandR,
      this._relaxedHandR,
      (-0.11 + Math.cos(w * t + Math.PI) * 0.085) * env,
      (0.17 + Math.sin(w * t + Math.PI + 0.5) * 0.11) * env,
      (0.08 + Math.sin(w * t + Math.PI) * 0.12) * env
    );

    this.ikRig.setExternalTarget('hips', this._tHips);
    this.ikRig.setExternalTarget('chest', this._tChest);
    this.ikRig.setExternalTarget('head', this._tHead);
    this.ikRig.setExternalTarget('hand_l', this._tHandL);
    this.ikRig.setExternalTarget('hand_r', this._tHandR);
  }
}
