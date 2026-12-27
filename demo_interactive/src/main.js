import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { InteractiveIKRig } from './ik_rig.js';
import { CoupledPhysicsSim } from './physics_sim.js';
import { DemoPosePlayer } from './presets.js';
import { I18nManager } from './i18n.js';

// Progressive enhancement for native <input type="checkbox" switch>
if (!('switch' in HTMLInputElement.prototype)) {
  import('input-switch-polyfill');
}

const DEFAULT_CAM_POS = new THREE.Vector3(0.26, 1.02, 3.12);
const DEFAULT_CAM_TARGET = new THREE.Vector3(0, 0.86, 0);
const HANDLE_IDS = [
  'hips',
  'chest',
  'head',
  'hand_l',
  'hand_r',
  'foot_l',
  'foot_r',
  'bust_l',
  'bust_r',
];
const CAMERA_ORBIT_STEP_RAD = Math.PI / 14;
const CAMERA_ZOOM_IN_FACTOR = 0.88;
const CAMERA_ZOOM_OUT_FACTOR = 1 / CAMERA_ZOOM_IN_FACTOR;
const HANDLE_NUDGE_STEP_M = 0.06;
const SOFT_HANDLE_NUDGE_STEP_M = 0.025;

const OUTFIT_STYLES = {
  dark: {
    visible: true,
    useOriginalMap: true,
    fallbackColor: 0x1a1d26,
    tintColor: 0xe6e9f2,
    roughness: 0.48,
    metalness: 0.06,
  },
  burgundy: {
    visible: true,
    useOriginalMap: true,
    tintColor: 0xffffff,
    fallbackColor: 0x5c1424,
    roughness: 0.62,
    metalness: 0.02,
  },
  ivory: {
    visible: true,
    useOriginalMap: false,
    color: 0xede7db,
    roughness: 0.34,
    metalness: 0.05,
  },
  body_only: {
    visible: false,
  },
};

const HANDLE_COLORS = {
  idleDefault: new THREE.Color(0xf2e9d8),
  idleSoft: new THREE.Color(0xd8b26e),
  active: new THREE.Color(0xf6d591),
};

function createHandleTexture(isSoft) {
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const cx = size / 2;
  const cy = size / 2;

  // Soft radial halo
  const halo = ctx.createRadialGradient(cx, cy, 10, cx, cy, 56);
  halo.addColorStop(0, isSoft ? 'rgba(233, 201, 140, 0.42)' : 'rgba(244, 241, 234, 0.30)');
  halo.addColorStop(0.55, isSoft ? 'rgba(216, 178, 110, 0.16)' : 'rgba(216, 178, 110, 0.10)');
  halo.addColorStop(1, 'rgba(216, 178, 110, 0)');
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(cx, cy, 56, 0, Math.PI * 2);
  ctx.fill();

  // Outer crisp ring
  ctx.strokeStyle = 'rgba(255, 252, 245, 0.92)';
  ctx.lineWidth = isSoft ? 4.2 : 3.6;
  ctx.beginPath();
  ctx.arc(cx, cy, 34, 0, Math.PI * 2);
  ctx.stroke();

  if (isSoft) {
    // Inner subtle ring for soft-body zones
    ctx.strokeStyle = 'rgba(233, 201, 140, 0.85)';
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.arc(cx, cy, 20, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Luminous core dot
  ctx.fillStyle = '#ffffff';
  ctx.beginPath();
  ctx.arc(cx, cy, isSoft ? 6.5 : 7.5, 0, Math.PI * 2);
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function extractAlphaMapFromTexture(srcTex) {
  const img = srcTex?.image;
  if (!img || !img.width || !img.height) return null;
  try {
    const w = img.width;
    const h = img.height;
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    const d = imgData.data;
    for (let i = 0; i < d.length; i += 4) {
      const a = d[i + 3];
      d[i] = a;
      d[i + 1] = a;
      d[i + 2] = a;
      d[i + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);

    const alphaTex = new THREE.CanvasTexture(c);
    alphaTex.flipY = srcTex.flipY;
    alphaTex.wrapS = srcTex.wrapS;
    alphaTex.wrapT = srcTex.wrapT;
    alphaTex.repeat.copy(srcTex.repeat);
    alphaTex.offset.copy(srcTex.offset);
    alphaTex.center.copy(srcTex.center);
    alphaTex.rotation = srcTex.rotation;
    alphaTex.colorSpace = THREE.NoColorSpace;
    alphaTex.needsUpdate = true;
    return alphaTex;
  } catch {
    return null;
  }
}

function createContactShadowTexture() {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const cx = size / 2;
  const grad = ctx.createRadialGradient(cx, cx, 8, cx, cx, cx);
  grad.addColorStop(0, 'rgba(0, 0, 0, 0.56)');
  grad.addColorStop(0.38, 'rgba(0, 0, 0, 0.24)');
  grad.addColorStop(0.72, 'rgba(0, 0, 0, 0.05)');
  grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createStudioEnvironment(scene) {
  const floorGroup = new THREE.Group();
  floorGroup.name = 'StudioStage';

  // Seamless matte dark slate studio floor
  const floorGeo = new THREE.CircleGeometry(14, 96);
  const floorMat = new THREE.MeshStandardMaterial({
    color: 0x11151e,
    roughness: 0.86,
    metalness: 0.08,
  });
  const floorMesh = new THREE.Mesh(floorGeo, floorMat);
  floorMesh.rotation.x = -Math.PI / 2;
  floorMesh.receiveShadow = true;
  floorGroup.add(floorMesh);

  // Subtle grounded contact shadow disc
  const shadowPlane = new THREE.Mesh(
    new THREE.PlaneGeometry(1.15, 1.15),
    new THREE.MeshBasicMaterial({
      map: createContactShadowTexture(),
      transparent: true,
      depthWrite: false,
      opacity: 0.9,
    })
  );
  shadowPlane.rotation.x = -Math.PI / 2;
  shadowPlane.position.y = 0.0012;
  floorGroup.add(shadowPlane);

  // Concentric brushed champagne-gold reference rings
  const ringConfigs = [
    { inner: 0.505, outer: 0.514, opacity: 0.34 },
    { inner: 0.945, outer: 0.952, opacity: 0.2 },
    { inner: 1.475, outer: 1.481, opacity: 0.12 },
  ];

  for (const cfg of ringConfigs) {
    const ringGeo = new THREE.RingGeometry(cfg.inner, cfg.outer, 96);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xd8b26e,
      transparent: true,
      opacity: cfg.opacity,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.002;
    floorGroup.add(ring);
  }

  // Subtle cardinal floor ticks
  const tickPoints = [];
  for (let i = 0; i < 4; i++) {
    const angle = (i * Math.PI) / 2;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    tickPoints.push(
      new THREE.Vector3(cos * 0.48, 0.0022, sin * 0.48),
      new THREE.Vector3(cos * 0.56, 0.0022, sin * 0.56),
      new THREE.Vector3(cos * 0.92, 0.0022, sin * 0.92),
      new THREE.Vector3(cos * 0.99, 0.0022, sin * 0.99)
    );
  }
  const tickGeo = new THREE.BufferGeometry().setFromPoints(tickPoints);
  const tickMat = new THREE.LineBasicMaterial({
    color: 0xd8b26e,
    transparent: true,
    opacity: 0.26,
  });
  floorGroup.add(new THREE.LineSegments(tickGeo, tickMat));

  scene.add(floorGroup);

  // Studio 3-point + soft ground bounce lighting
  const hemiLight = new THREE.HemisphereLight(0xdbe6f6, 0x241f1b, 0.45);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xfff4e4, 2.25);
  keyLight.position.set(2.1, 3.4, 2.5);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 9.0;
  keyLight.shadow.camera.left = -1.5;
  keyLight.shadow.camera.right = 1.5;
  keyLight.shadow.camera.top = 2.2;
  keyLight.shadow.camera.bottom = -0.35;
  keyLight.shadow.bias = -0.0004;
  keyLight.shadow.normalBias = 0.018;
  keyLight.shadow.radius = 3;
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0x9ec0e8, 0.95);
  fillLight.position.set(-2.6, 1.9, 1.6);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xf4ca84, 1.9);
  rimLight.position.set(-0.9, 2.35, -2.4);
  scene.add(rimLight);

  const bounceLight = new THREE.DirectionalLight(0xcbb39c, 0.35);
  bounceLight.position.set(0.1, 0.35, 1.85);
  scene.add(bounceLight);
}

class StudioApp {
  constructor() {
    this.i18n = new I18nManager('zh');

    this.dom = {
      canvas: document.getElementById('studio-canvas'),
      rail: document.getElementById('studio-rail'),
      btnTogglePause: document.getElementById('btn-toggle-pause'),
      iconPause: document.getElementById('icon-pause'),
      iconPlay: document.getElementById('icon-play'),
      pauseBtnLabel: document.getElementById('pause-btn-label'),
      btnToggleDrawer: document.getElementById('btn-toggle-drawer'),
      btnSoftImpulse: document.getElementById('btn-soft-impulse'),
      softImpulseTag: document.getElementById('soft-impulse-tag'),
      btnResetPose: document.getElementById('btn-reset-pose'),
      btnReleaseHandle: document.getElementById('btn-release-handle'),
      cameraActionButtons: Array.from(document.querySelectorAll('[data-camera-action]')),
      handleSelectButtons: Array.from(document.querySelectorAll('[data-handle-id]')),
      nudgeActionButtons: Array.from(document.querySelectorAll('[data-nudge-axis]')),
      btnDismissHint: document.getElementById('btn-dismiss-hint'),
      btnRetryLoad: document.getElementById('btn-retry-load'),
      hintPill: document.getElementById('hint-pill'),
      hoverPill: document.getElementById('hover-pill'),
      hoverPillTitle: document.getElementById('hover-pill-title'),
      hoverPillSub: document.getElementById('hover-pill-sub'),
      fpsValue: document.getElementById('fps-value'),
      stiffnessSlider: document.getElementById('slider-stiffness-kpa'),
      stiffnessValue: document.getElementById('stiffness-kpa-value'),
      outfitNote: document.getElementById('outfit-note'),
      toggleCloth: document.getElementById('toggle-cloth'),
      toggleGravity: document.getElementById('toggle-gravity'),
      toggleHandles: document.getElementById('toggle-handles'),
      toggleColliders: document.getElementById('toggle-colliders'),
      telemetryPart: document.getElementById('telemetry-part'),
      telemetryContact: document.getElementById('telemetry-contact'),
      telemetryContactText: document.getElementById('telemetry-contact-text'),
      telemetryContactSides: document.getElementById('telemetry-contact-sides'),
      telemetryMutual: document.getElementById('telemetry-mutual'),
      telemetryMutualText: document.getElementById('telemetry-mutual-text'),
      telemetryCoupling: document.getElementById('telemetry-coupling'),
      telemetryCouplingText: document.getElementById('telemetry-coupling-text'),
      telemetryDisp: document.getElementById('telemetry-disp'),
      telemetryDispBar: document.getElementById('telemetry-disp-bar'),
      telemetryTetRow: document.getElementById('telemetry-tet-row'),
      telemetryTetCount: document.getElementById('telemetry-tet-count'),
      telemetryClothRow: document.getElementById('telemetry-cloth-row'),
      telemetryClothVerts: document.getElementById('telemetry-cloth-verts'),
      loadingOverlay: document.getElementById('loading-overlay'),
      loadingPanel: document.querySelector('#loading-overlay .overlay-panel'),
      loadingStatus: document.getElementById('loading-status'),
      loadingProgress: document.getElementById('loading-progress'),
      loadingPercent: document.getElementById('loading-percent'),
      errorOverlay: document.getElementById('error-overlay'),
      errorMessage: document.getElementById('error-message'),
    };

    this.reducedMotionQuery =
      typeof window.matchMedia === 'function'
        ? window.matchMedia('(prefers-reduced-motion: reduce)')
        : null;
    this.prefersReducedMotion = Boolean(this.reducedMotionQuery?.matches);

    this.previousFocusTarget = null;
    this.modalSessionActive = false;
    this.state = {
      mode: 'idle',
      paused: this.prefersReducedMotion,
      holdPose: false,
      stiffness: 'MEDIUM_8KPA',
      stiffnessKpa: 8.0,
      outfit: 'burgundy',
      clothEnabled: true,
      gravityEnabled: true,
      showHandles: true,
      showColliders: false,
      drawerCollapsed: window.matchMedia('(max-width: 720px)').matches,
    };

    // Loaded character & simulation subsystems
    this.rigMeta = null;
    this.softTets = null;
    this.modelRoot = null;
    this.ikRig = null;
    this.physicsSim = null;
    this.posePlayer = null;
    this.characterMeshes = [];
    this.dressMeshes = [];
    this.dressMaterialSnapshots = [];

    // 3D handle overlay sprites
    this.handleGroup = new THREE.Group();
    this.handleGroup.name = 'InteractiveHandles';
    this.handleTextures = {
      default: createHandleTexture(false),
      soft: createHandleTexture(true),
    };
    this.handleSprites = new Map();

    // Pointer drag, keyboard/button nudge & hover state
    this.activePointerId = null;
    this.dragHandleId = null;
    this.selectedHandleId = null;
    this.nudgedHandleId = null;
    this.hoveredHandleId = null;
    this.hoverPillDismissedHandleId = null;
    this.hoverPillAnchorHandleId = null;
    this.hoverPillHovered = false;
    this.hoverPillHideTimer = null;
    this.lastPointerX = 0;
    this.lastPointerY = 0;
    this.dragPlane = new THREE.Plane();
    this.dragHandleOffset = new THREE.Vector3();
    this.dragLastTarget = new THREE.Vector3();
    this.nudgeTarget = new THREE.Vector3();

    // Smooth camera reset lerp
    this.cameraResetAlpha = 1;
    this.cameraResetStartPos = new THREE.Vector3();
    this.cameraResetStartTarget = new THREE.Vector3();
    this.defaultCamPos = DEFAULT_CAM_POS.clone();
    this.defaultCamTarget = DEFAULT_CAM_TARGET.clone();

    // Pre-allocated scratch math objects (zero per-frame GC churn)
    this.raycaster = new THREE.Raycaster();
    this.ndc = new THREE.Vector2();
    this.tmpVecA = new THREE.Vector3();
    this.tmpVecB = new THREE.Vector3();
    this.tmpVecC = new THREE.Vector3();
    this.tmpCamForward = new THREE.Vector3();
    this.tmpCamRight = new THREE.Vector3();
    this.tmpCamUp = new THREE.Vector3();
    this.tmpSpherical = new THREE.Spherical();

    // FPS & throttled telemetry tracking
    this.lastFrameTime = performance.now();
    this.fpsFrames = 0;
    this.fpsAccumSec = 0;
    this.telemetryAccumSec = 0;
    this.lastContactKey = '';
    this.lastMutualKey = '';
    this.lastCouplingKey = '';
    this.lastPartKey = '';
    this.lastTetCount = -1;
    this.lastSoftImpulseKey = '';
    this.softImpulseFlashTimer = null;

    this.initRendererAndScene();
    this.bindUI();
    this.bindReducedMotionPreference();
    this.bindPointerAndKeyboard();
    this.syncLanguageUI();
    this.setPaused(this.state.paused);
    this.setDrawerCollapsed(this.state.drawerCollapsed);
    this.loadAssets();
    this.startLoop();
  }

  initRendererAndScene() {
    const canvas = this.dom.canvas;
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: 'high-performance',
      alpha: false,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b0e15);
    this.scene.fog = new THREE.FogExp2(0x0b0e15, 0.088);

    // Procedural PBR environment reflections via RoomEnvironment
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const roomEnv = new RoomEnvironment();
    this.envRT = pmrem.fromScene(roomEnv, 0.04);
    this.scene.environment = this.envRT.texture;
    this.scene.environmentIntensity = 0.72;
    roomEnv.dispose();
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(36, window.innerWidth / window.innerHeight, 0.05, 50);
    this.camera.position.copy(this.defaultCamPos);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.copy(this.defaultCamTarget);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.minDistance = 0.58;
    this.controls.maxDistance = 5.4;
    this.controls.minPolarAngle = 0.12;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.update();

    this.controls.addEventListener('start', () => {
      this.cameraResetAlpha = 1;
    });

    createStudioEnvironment(this.scene);
    this.scene.add(this.handleGroup);

    this.handleResize();
    window.addEventListener('resize', () => this.handleResize());
  }

  handleResize() {
    const width = window.innerWidth;
    const height = window.innerHeight;
    if (width <= 0 || height <= 0) return;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  bindUI() {
    // Language switcher
    const langRadios = document.querySelectorAll('input[name="studio-lang"]');
    for (const radio of langRadios) {
      radio.checked = radio.value === this.i18n.getLang();
      radio.addEventListener('change', () => {
        if (radio.checked) {
          this.i18n.setLang(radio.value);
          this.syncDynamicTranslations();
        }
      });
    }

    // Global pause / resume simulation
    if (this.dom.btnTogglePause) {
      this.dom.btnTogglePause.addEventListener('click', () => {
        this.setPaused(!this.state.paused);
      });
    }

    // Drawer collapse / expand
    this.dom.btnToggleDrawer.addEventListener('click', () => {
      this.setDrawerCollapsed(!this.state.drawerCollapsed);
    });

    // Stage camera single-pointer buttons
    for (const btn of this.dom.cameraActionButtons) {
      btn.addEventListener('click', () => {
        const action = btn.dataset.cameraAction;
        if (action === 'orbit-left') this.orbitCameraBy(-CAMERA_ORBIT_STEP_RAD, 0);
        else if (action === 'orbit-right') this.orbitCameraBy(CAMERA_ORBIT_STEP_RAD, 0);
        else if (action === 'orbit-up') this.orbitCameraBy(0, -CAMERA_ORBIT_STEP_RAD);
        else if (action === 'orbit-down') this.orbitCameraBy(0, CAMERA_ORBIT_STEP_RAD);
        else if (action === 'zoom-in') this.zoomCameraBy(CAMERA_ZOOM_IN_FACTOR);
        else if (action === 'zoom-out') this.zoomCameraBy(CAMERA_ZOOM_OUT_FACTOR);
      });
    }

    // Handle selector single-pointer buttons
    for (const btn of this.dom.handleSelectButtons) {
      btn.addEventListener('click', () => {
        const handleId = btn.dataset.handleId;
        if (handleId) {
          this.selectHandle(handleId);
        }
      });
    }

    // Handle directional nudge single-pointer buttons
    for (const btn of this.dom.nudgeActionButtons) {
      btn.addEventListener('click', () => {
        const axis = btn.dataset.nudgeAxis;
        if (axis) {
          this.nudgeSelectedHandle(axis);
        }
      });
    }

    // Release active handle button
    if (this.dom.btnReleaseHandle) {
      this.dom.btnReleaseHandle.addEventListener('click', () => {
        this.releaseActiveHandle();
      });
    }

    // Demo playback modes
    const modeRadios = document.querySelectorAll('input[name="demo-mode"]');
    for (const radio of modeRadios) {
      radio.addEventListener('change', () => {
        if (!radio.checked) return;
        this.state.mode = radio.value;
        if (this.posePlayer) {
          this.posePlayer.play(this.state.mode);
        }
      });
    }

    // Soft Impulse quick-action button
    if (this.dom.btnSoftImpulse) {
      this.dom.btnSoftImpulse.addEventListener('click', () => this.triggerSoftImpulse());
    }

    // Reset button
    this.dom.btnResetPose.addEventListener('click', () => this.resetAll());

    // Drag behavior toggle (Spring Back vs Hold Pose)
    const dragRadios = document.querySelectorAll('input[name="drag-mode"]');
    for (const radio of dragRadios) {
      radio.addEventListener('change', () => {
        if (!radio.checked) return;
        this.state.holdPose = radio.value === 'hold';
        if (this.ikRig) {
          this.ikRig.setHoldPose(this.state.holdPose);
        }
      });
    }

    // Soft-body stiffness presets <-> continuous kPa slider bidirectional sync
    const PRESET_TO_KPA = {
      SOFT_4KPA: 4.0,
      MEDIUM_8KPA: 8.0,
      FIRM_13KPA: 13.5,
      FIRM_15KPA: 15.0,
    };
    const stiffRadios = document.querySelectorAll('input[name="soft-stiffness"]');
    const syncStiffnessUI = (kpa, fromPresetId = null) => {
      const clamped = Math.min(30.0, Math.max(1.0, Number(kpa) || 13.5));
      this.state.stiffnessKpa = clamped;
      if (this.dom.stiffnessSlider) {
        this.dom.stiffnessSlider.value = clamped.toFixed(1);
      }
      if (this.dom.stiffnessValue) {
        this.dom.stiffnessValue.textContent = `${clamped.toFixed(1)} kPa`;
      }
      let matchedPreset = fromPresetId;
      if (!matchedPreset) {
        for (const [pid, pkpa] of Object.entries(PRESET_TO_KPA)) {
          if (Math.abs(clamped - pkpa) < 0.05) {
            matchedPreset = pid;
            break;
          }
        }
      }
      this.state.stiffness = matchedPreset || 'CUSTOM';
      for (const r of stiffRadios) {
        r.checked = r.value === matchedPreset;
      }
      if (this.physicsSim) {
        if (matchedPreset) {
          this.physicsSim.setSoftPreset(matchedPreset);
        } else {
          this.physicsSim.setSoftStiffnessKpa(clamped);
        }
      }
    };

    for (const radio of stiffRadios) {
      radio.addEventListener('change', () => {
        if (!radio.checked) return;
        const targetKpa = PRESET_TO_KPA[radio.value] ?? 13.5;
        syncStiffnessUI(targetKpa, radio.value);
      });
    }
    if (this.dom.stiffnessSlider) {
      this.dom.stiffnessSlider.addEventListener('input', () => {
        syncStiffnessUI(parseFloat(this.dom.stiffnessSlider.value), null);
      });
    }

    // Outfit & material presets
    const outfitRadios = document.querySelectorAll('input[name="outfit-preset"]');
    for (const radio of outfitRadios) {
      radio.addEventListener('change', () => {
        if (!radio.checked) return;
        this.state.outfit = radio.value;
        this.applyOutfitPreset(this.state.outfit);
      });
    }

    // Native switch toggles
    this.dom.toggleCloth.addEventListener('change', () => {
      this.state.clothEnabled = this.dom.toggleCloth.checked;
      this.syncClothAndDressVisibility();
    });

    this.dom.toggleGravity.addEventListener('change', () => {
      this.state.gravityEnabled = this.dom.toggleGravity.checked;
      if (this.physicsSim) {
        this.physicsSim.setGravity(this.state.gravityEnabled);
      }
    });

    this.dom.toggleHandles.addEventListener('change', () => {
      this.state.showHandles = this.dom.toggleHandles.checked;
      this.handleGroup.visible = this.state.showHandles;
    });

    this.dom.toggleColliders.addEventListener('change', () => {
      this.state.showColliders = this.dom.toggleColliders.checked;
      if (this.physicsSim) {
        this.physicsSim.setShowColliders(this.state.showColliders);
      }
    });

    // Dismiss hint pill
    this.dom.btnDismissHint.addEventListener('click', () => {
      const focusInsideHint = this.dom.hintPill.contains(document.activeElement);
      this.dom.hintPill.hidden = true;
      if (focusInsideHint) {
        this.focusTopbarFallback();
      }
    });

    // Retry asset load
    this.dom.btnRetryLoad.addEventListener('click', () => {
      this.loadAssets();
    });
    for (const dialog of [this.dom.loadingOverlay, this.dom.errorOverlay]) {
      dialog.addEventListener('cancel', (e) => e.preventDefault());
    }
  }

  bindReducedMotionPreference() {
    if (!this.reducedMotionQuery) return;
    const handleChange = (event) => {
      this.prefersReducedMotion = Boolean(event.matches);
      if (this.prefersReducedMotion) {
        this.setPaused(true);
        if (this.cameraResetAlpha < 1) {
          this.snapCameraToDefault();
        }
      }
    };

    if (typeof this.reducedMotionQuery.addEventListener === 'function') {
      this.reducedMotionQuery.addEventListener('change', handleChange);
    } else if (typeof this.reducedMotionQuery.addListener === 'function') {
      this.reducedMotionQuery.addListener(handleChange);
    }
  }

  setPaused(paused) {
    this.state.paused = Boolean(paused);
    if (!this.dom.btnTogglePause) return;
    this.dom.btnTogglePause.setAttribute('aria-pressed', String(this.state.paused));
    if (this.dom.iconPause) {
      this.dom.iconPause.hidden = this.state.paused;
    }
    if (this.dom.iconPlay) {
      this.dom.iconPlay.hidden = !this.state.paused;
    }
    if (this.dom.pauseBtnLabel) {
      this.dom.pauseBtnLabel.textContent = this.i18n.t(this.state.paused ? 'resumeSim' : 'pauseSim');
    }
    this.dom.btnTogglePause.setAttribute(
      'aria-label',
      this.i18n.t(this.state.paused ? 'resumeSimAria' : 'pauseSimAria')
    );
  }

  syncLanguageUI() {
    this.i18n.applyToDocument();
    this.syncDynamicTranslations();
  }

  syncDynamicTranslations() {
    const toggleKey = this.state.drawerCollapsed ? 'expandPanel' : 'collapsePanel';
    this.dom.btnToggleDrawer.setAttribute('aria-label', this.i18n.t(toggleKey));
    this.setPaused(this.state.paused);
    this.lastContactKey = '';
    this.lastMutualKey = '';
    this.lastCouplingKey = '';
    this.lastPartKey = '';
    this.lastTetCount = -1;

    const activeId = this.dragHandleId || this.hoveredHandleId || this.hoverPillAnchorHandleId;
    if (activeId && !this.dom.hoverPill.hidden) {
      this.updateHoverPillContent(activeId, Boolean(this.dragHandleId));
    }
    if (this.lastSoftImpulseKey && this.dom.softImpulseTag) {
      this.dom.softImpulseTag.textContent = this.i18n.t(this.lastSoftImpulseKey);
    }
    this.syncActivePartTelemetry();
  }

  focusTopbarFallback() {
    const isFocusableVisible = (el) => {
      if (!el || el.disabled || el.hidden) return false;
      const rect = el.getBoundingClientRect();
      return rect.width > 0 && rect.height > 0 && getComputedStyle(el).visibility !== 'hidden';
    };

    if (isFocusableVisible(this.dom.btnToggleDrawer)) {
      this.dom.btnToggleDrawer.focus();
      return;
    }

    const topbar = document.querySelector('.studio-topbar');
    if (!topbar) return;
    const candidates = topbar.querySelectorAll(
      'button:not([disabled]), input:not([disabled]), [href], [tabindex]:not([tabindex="-1"])'
    );
    for (const el of candidates) {
      if (isFocusableVisible(el)) {
        el.focus();
        return;
      }
    }
  }

  setDrawerCollapsed(collapsed) {
    if (collapsed && this.dom.rail.contains(document.activeElement)) this.dom.btnToggleDrawer.focus();
    this.state.drawerCollapsed = collapsed;
    this.dom.rail.dataset.collapsed = String(collapsed);
    this.dom.rail.inert = collapsed;
    this.dom.btnToggleDrawer.setAttribute('aria-expanded', String(!collapsed));
    const toggleKey = collapsed ? 'expandPanel' : 'collapsePanel';
    this.dom.btnToggleDrawer.setAttribute('aria-label', this.i18n.t(toggleKey));
  }

  isAnyOverlayOpen() {
    return this.modalSessionActive || this.dom.loadingOverlay.open || this.dom.errorOverlay.open;
  }

  isElementFocusable(el) {
    if (!el || !el.isConnected || el.disabled || el.hidden || el === document.body ||
        el === document.documentElement || el.closest('[hidden], [inert], dialog:not([open])')) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== 'hidden';
  }

  switchModalOverlay(dialog, focusTarget) {
    if (!this.modalSessionActive) {
      const active = document.activeElement;
      this.previousFocusTarget = this.isElementFocusable(active) ? active : null;
      this.modalSessionActive = true;
    }
    // Open successor before closing predecessor: no interval with active page shortcut.
    if (!dialog.open) dialog.showModal();
    for (const other of [this.dom.loadingOverlay, this.dom.errorOverlay]) {
      if (other !== dialog && other.open) other.close();
    }
    focusTarget?.focus();
  }

  closeModalSession() {
    for (const dialog of [this.dom.loadingOverlay, this.dom.errorOverlay]) {
      if (dialog.open) dialog.close();
    }
    this.modalSessionActive = false;
    const target = this.previousFocusTarget;
    this.previousFocusTarget = null;
    if (this.isElementFocusable(target)) target.focus();
    else this.focusTopbarFallback();
  }

  cancelActivePointer() {
    const id = this.activePointerId;
    if (id === null) return false;
    // Mark canceled before release, to avoid lostpointercapture reentering endDrag.
    this.activePointerId = null;
    this.dragHandleId = null;
    this.hoveredHandleId = null;
    this.ikRig?.endDrag();
    const canvas = this.dom.canvas;
    try { if (canvas.hasPointerCapture?.(id)) canvas.releasePointerCapture(id); } catch { /* already released */ }
    this.controls.enabled = true;
    canvas.dataset.cursor = '';
    this.hoverPillDismissedHandleId = null;
    this.hideHoverPill();
    return true;
  }

  setLoadingProgress(percent, statusKey) {
    const clamped = Math.max(0, Math.min(100, Math.round(percent)));
    this.dom.loadingProgress.value = clamped;
    this.dom.loadingPercent.textContent = `${clamped}%`;
    if (statusKey) {
      this.dom.loadingStatus.textContent = this.i18n.t(statusKey);
    }
  }

  showError(message) {
    this.dom.errorMessage.textContent = message;
    this.switchModalOverlay(this.dom.errorOverlay, this.dom.btnRetryLoad);
  }

  disposeCurrentModel() {
    if (this.posePlayer) {
      this.posePlayer.stop();
      this.posePlayer = null;
    }
    if (this.physicsSim?.colliderGroup?.parent) {
      this.physicsSim.colliderGroup.parent.remove(this.physicsSim.colliderGroup);
    }
    this.physicsSim = null;
    this.ikRig = null;
    this.softTets = null;
    this.lastContactKey = '';
    this.lastMutualKey = '';
    this.lastCouplingKey = '';
    this.lastPartKey = '';
    this.lastTetCount = -1;
    if (this.softImpulseFlashTimer !== null) {
      clearTimeout(this.softImpulseFlashTimer);
      this.softImpulseFlashTimer = null;
    }
    this.lastSoftImpulseKey = '';
    if (this.dom.softImpulseTag) {
      this.dom.softImpulseTag.hidden = true;
      this.dom.softImpulseTag.textContent = '';
    }
    if (this.dom.btnSoftImpulse) {
      this.dom.btnSoftImpulse.dataset.pulsing = 'false';
    }

    if (this.modelRoot) {
      this.scene.remove(this.modelRoot);
      this.modelRoot.traverse((obj) => {
        if (obj.isMesh) {
          obj.geometry?.dispose();
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          for (const m of mats) {
            m?.dispose?.();
          }
        }
      });
      this.modelRoot = null;
    }

    for (const sprite of this.handleSprites.values()) {
      this.handleGroup.remove(sprite);
      sprite.material?.dispose();
    }
    this.handleSprites.clear();
    if (Array.isArray(this.dressMaterialSnapshots)) {
      for (const snap of this.dressMaterialSnapshots) {
        snap.extractedAlphaMap?.dispose?.();
      }
    }
    this.characterMeshes = [];
    this.dressMeshes = [];
    this.dressMaterialSnapshots = [];
  }

  async loadAssets() {
    this.cancelActivePointer();
    this.disposeCurrentModel();
    this.switchModalOverlay(this.dom.loadingOverlay, this.dom.loadingPanel);
    this.setLoadingProgress(5, 'loadingMeta');

    const metaUrl = new URL('assets/rig_meta.json', document.baseURI).href;
    const softTetsUrl = new URL('assets/soft_tets.json', document.baseURI).href;
    const glbUrl = new URL('assets/character_demo.glb', document.baseURI).href;

    try {
      const [metaRes, softTetsData] = await Promise.all([
        fetch(metaUrl, { cache: 'no-cache' }),
        fetch(softTetsUrl, { cache: 'no-cache' })
          .then((res) => (res.ok ? res.json() : null))
          .catch(() => null),
      ]);
      if (!metaRes.ok) {
        throw new Error(`MISSING_ASSET:${metaRes.status}`);
      }
      this.rigMeta = await metaRes.json();
      this.softTets =
        softTetsData && typeof softTetsData === 'object' && (softTetsData.left || softTetsData.right)
          ? softTetsData
          : null;
      this.setLoadingProgress(16, 'loadingModel');

      const loader = new GLTFLoader();
      const gltf = await new Promise((resolve, reject) => {
        loader.load(
          glbUrl,
          resolve,
          (progressEvt) => {
            if (progressEvt.lengthComputable && progressEvt.total > 0) {
              const ratio = progressEvt.loaded / progressEvt.total;
              this.setLoadingProgress(16 + ratio * 74, 'loadingModel');
            }
          },
          reject
        );
      });

      this.setLoadingProgress(93, 'loadingPhysics');

      this.modelRoot = gltf.scene;
      this.modelRoot.name = 'CharacterRoot';
      this.scene.add(this.modelRoot);
      this.modelRoot.updateMatrixWorld(true);

      this.prepareCharacterMaterials();

      // Scale camera framing cleanly to character height_m so crown-to-heels sits with balanced margins
      const h = Number(this.rigMeta?.height_m);
      if (Number.isFinite(h) && h > 0.4) {
        const scale = h / 1.7;
        this.defaultCamTarget.copy(DEFAULT_CAM_TARGET).multiplyScalar(scale);
        this.defaultCamPos.copy(DEFAULT_CAM_POS).multiplyScalar(scale);
        this.camera.position.copy(this.defaultCamPos);
        this.controls.target.copy(this.defaultCamTarget);
        this.controls.update();
      }

      // Initialize IK rig, coupled soft-body & cloth physics, and demo pose player
      this.ikRig = new InteractiveIKRig(this.modelRoot, this.rigMeta);
      this.ikRig.setHoldPose(this.state.holdPose);

      this.physicsSim = new CoupledPhysicsSim(this.modelRoot, this.rigMeta, this.scene, this.softTets);
      if (this.physicsSim.colliderGroup && !this.physicsSim.colliderGroup.parent) {
        this.scene.add(this.physicsSim.colliderGroup);
      }

      if (this.state.stiffness && this.state.stiffness !== 'CUSTOM') {
        this.physicsSim.setSoftPreset(this.state.stiffness);
      } else {
        this.physicsSim.setSoftStiffnessKpa(this.state.stiffnessKpa);
      }
      this.physicsSim.setGravity(this.state.gravityEnabled);
      this.physicsSim.setShowColliders(this.state.showColliders);

      this.posePlayer = new DemoPosePlayer(this.ikRig, this.physicsSim, this.rigMeta);

      // Re-index character & dress meshes AFTER physicsSim creates Dress_ClothSim
      this.collectCharacterAndDressMeshes();
      this.applyOutfitPreset(this.state.outfit);
      this.buildHandleSprites();

      this.posePlayer.play(this.state.mode);
      this.setLoadingProgress(100, 'loadingPhysics');
      this.closeModalSession();
    } catch (err) {
      const msg = String(err?.message || err || '');
      const isMissing =
        msg.includes('MISSING_ASSET') ||
        msg.includes('404') ||
        msg.includes('Failed to fetch') ||
        msg.includes('Unexpected token');
      this.showError(isMissing ? this.i18n.t('errorMissing') : `${this.i18n.t('errorGeneric')}${msg}`);
    }
  }

  prepareCharacterMaterials() {
    if (!this.modelRoot) return;
    this.modelRoot.traverse((obj) => {
      if (!obj.isMesh) return;
      obj.castShadow = true;
      obj.receiveShadow = true;
      obj.frustumCulled = false;

      const name = (obj.name || '').toLowerCase();
      const parentName = (obj.parent?.name || '').toLowerCase();
      const isDressObj = name.includes('dress') || parentName.includes('dress');

      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        if (!mat) continue;
        if (isDressObj && mat.vertexColors) {
          // COLOR_0 stores skirt cloth pin weights (R=0, G=B=1); disable vertexColors so skirt isn't tinted cyan
          mat.vertexColors = false;
          mat.needsUpdate = true;
        }
        if (mat.isMeshStandardMaterial || mat.isMeshPhysicalMaterial) {
          mat.envMapIntensity = Math.min(mat.envMapIntensity ?? 1.0, 1.15);
        }
      }
    });
  }

  collectCharacterAndDressMeshes() {
    if (Array.isArray(this.dressMaterialSnapshots)) {
      for (const snap of this.dressMaterialSnapshots) {
        snap.extractedAlphaMap?.dispose?.();
      }
    }
    this.characterMeshes = [];
    this.dressMeshes = [];
    this.dressMaterialSnapshots = [];

    if (!this.modelRoot) return;

    const dressMetaLower = (this.rigMeta?.mesh_names?.dress || 'Dress').toLowerCase();
    const seenMaterials = new Set();

    this.modelRoot.traverse((obj) => {
      if (!obj.isMesh) return;
      obj.castShadow = true;
      obj.receiveShadow = true;
      obj.frustumCulled = false;

      this.characterMeshes.push(obj);

      const name = obj.name || '';
      const nameLower = name.toLowerCase();
      const parentName = obj.parent?.name || '';
      const parentLower = parentName.toLowerCase();
      const isDress =
        nameLower === dressMetaLower ||
        parentLower === dressMetaLower ||
        name.startsWith('Dress_ClothSim') ||
        parentName === 'Dress_ClothSim' ||
        nameLower.includes('dress') ||
        parentLower.includes('dress');

      if (isDress) {
        this.dressMeshes.push(obj);
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const mat of mats) {
          if (!mat || seenMaterials.has(mat)) continue;
          seenMaterials.add(mat);
          if (mat.vertexColors) {
            mat.vertexColors = false;
            mat.needsUpdate = true;
          }
          const hasAlphaCutout = Boolean(mat.transparent || (mat.alphaTest && mat.alphaTest > 0));
          const extractedAlphaMap =
            hasAlphaCutout && !mat.alphaMap && mat.map ? extractAlphaMapFromTexture(mat.map) : null;
          this.dressMaterialSnapshots.push({
            mat,
            color: mat.color ? mat.color.clone() : null,
            emissive: mat.emissive ? mat.emissive.clone() : null,
            emissiveIntensity: mat.emissiveIntensity,
            roughness: mat.roughness,
            metalness: mat.metalness,
            map: mat.map || null,
            alphaMap: mat.alphaMap || null,
            extractedAlphaMap,
          });
        }
      }
    });
  }

  applyOutfitPreset(presetId) {
    const cfg = OUTFIT_STYLES[presetId] || OUTFIT_STYLES.dark;
    const isBodyOnly = !cfg.visible;
    this.dom.outfitNote.hidden = !isBodyOnly;

    if (!isBodyOnly && Array.isArray(this.dressMaterialSnapshots)) {
      for (const snap of this.dressMaterialSnapshots) {
        const { mat } = snap;
        // Preserve brushed champagne/gold piping trim intact across all clothed outfit presets!
        const matNameLow = (mat.name || '').toLowerCase();
        if (matNameLow.includes('piping') || matNameLow.includes('trim') || matNameLow.includes('gold')) {
          if (mat.color && snap.color) mat.color.copy(snap.color);
          if (typeof mat.roughness === 'number' && typeof snap.roughness === 'number') mat.roughness = snap.roughness;
          if (typeof mat.metalness === 'number' && typeof snap.metalness === 'number') mat.metalness = snap.metalness;
          continue;
        }
        const hasAlphaCutout = Boolean(mat.transparent || (mat.alphaTest && mat.alphaTest > 0));

        if (cfg.useOriginalMap) {
          let dirty = false;
          if (mat.map !== snap.map) {
            mat.map = snap.map;
            dirty = true;
          }
          if (mat.alphaMap !== snap.alphaMap) {
            mat.alphaMap = snap.alphaMap;
            dirty = true;
          }
          if (dirty) mat.needsUpdate = true;

          if (mat.color) {
            if (snap.map) {
              mat.color.copy(snap.color || new THREE.Color(cfg.tintColor));
            } else {
              mat.color.setHex(cfg.fallbackColor);
            }
          }
          if (mat.emissive && snap.emissive) {
            mat.emissive.copy(snap.emissive);
            mat.emissiveIntensity = snap.emissiveIntensity ?? 1;
          }
        } else if (hasAlphaCutout && snap.extractedAlphaMap) {
          // Detach dark albedo map while preserving lace cutout via extracted alphaMap
          let dirty = false;
          if (mat.map !== null) {
            mat.map = null;
            dirty = true;
          }
          if (mat.alphaMap !== snap.extractedAlphaMap) {
            mat.alphaMap = snap.extractedAlphaMap;
            dirty = true;
          }
          if (dirty) mat.needsUpdate = true;

          if (mat.color) {
            mat.color.setHex(cfg.color);
          }
          if (mat.emissive && snap.emissive) {
            mat.emissive.copy(snap.emissive);
            mat.emissiveIntensity = snap.emissiveIntensity ?? 1;
          }
        } else if (hasAlphaCutout && snap.map) {
          // Fallback if alphaMap extraction unavailable: keep map and lift tint
          if (mat.map !== snap.map) {
            mat.map = snap.map;
            mat.needsUpdate = true;
          }
          if (mat.color) {
            mat.color.setHex(cfg.color);
          }
          if (mat.emissive) {
            mat.emissive.setHex(cfg.color);
            mat.emissiveIntensity = 0.22;
          }
        } else {
          let dirty = false;
          if (mat.map !== null) {
            mat.map = null;
            dirty = true;
          }
          if (mat.alphaMap !== snap.alphaMap) {
            mat.alphaMap = snap.alphaMap;
            dirty = true;
          }
          if (dirty) mat.needsUpdate = true;

          if (mat.color) {
            mat.color.setHex(cfg.color);
          }
          if (mat.emissive && snap.emissive) {
            mat.emissive.copy(snap.emissive);
            mat.emissiveIntensity = snap.emissiveIntensity ?? 1;
          }
        }

        if (typeof mat.roughness === 'number') {
          mat.roughness = cfg.roughness;
        }
        if (typeof mat.metalness === 'number') {
          mat.metalness = cfg.metalness;
        }
      }
    }

    this.syncClothAndDressVisibility();
  }

  syncClothAndDressVisibility() {
    const dressVisible = this.state.outfit !== 'body_only';
    const effectiveCloth = dressVisible && this.state.clothEnabled;

    if (this.physicsSim) {
      if (typeof this.physicsSim.setDressVisible === 'function') {
        this.physicsSim.setDressVisible(dressVisible);
      }
      this.physicsSim.setClothEnabled(effectiveCloth);
    }

    if (Array.isArray(this.dressMeshes)) {
      const hasClothSimMesh = this.dressMeshes.some(
        (mesh) => mesh.name.startsWith('Dress_ClothSim') || mesh.parent?.name === 'Dress_ClothSim'
      );
      for (const mesh of this.dressMeshes) {
        const isClothSimMesh =
          mesh.name.startsWith('Dress_ClothSim') || mesh.parent?.name === 'Dress_ClothSim';
        if (!dressVisible) {
          mesh.visible = false;
        } else if (hasClothSimMesh) {
          // Keep Dress_ClothSim visible whenever outfit !== 'body_only' even when skirt cloth is off,
          // so bodice bust-following & clearance stay active with zero nipple poke-through.
          mesh.visible = isClothSimMesh;
        } else {
          mesh.visible = true;
        }
      }
    }
  }

  buildHandleSprites() {
    for (const sprite of this.handleSprites.values()) {
      this.handleGroup.remove(sprite);
      sprite.material?.dispose();
    }
    this.handleSprites.clear();

    if (!this.ikRig) return;
    const handles = this.ikRig.getHandles();

    for (const h of handles) {
      const isSoft = h.kind === 'soft';
      const mat = new THREE.SpriteMaterial({
        map: isSoft ? this.handleTextures.soft : this.handleTextures.default,
        color: isSoft ? HANDLE_COLORS.idleSoft.clone() : HANDLE_COLORS.idleDefault.clone(),
        transparent: true,
        opacity: 0.62,
        depthTest: false,
        depthWrite: false,
      });
      const sprite = new THREE.Sprite(mat);
      sprite.renderOrder = 50;
      sprite.position.copy(h.worldPos);
      sprite.userData = { handleId: h.id, kind: h.kind };
      this.handleGroup.add(sprite);
      this.handleSprites.set(h.id, sprite);
    }

    this.handleGroup.visible = this.state.showHandles;
  }

  updateHandleSprites() {
    if (!this.ikRig || !this.state.showHandles) return;
    const handles = this.ikRig.getHandles();
    const camPos = this.camera.position;

    for (const h of handles) {
      const sprite = this.handleSprites.get(h.id);
      if (!sprite) continue;

      sprite.position.copy(h.worldPos);
      const dist = Math.max(0.45, camPos.distanceTo(h.worldPos));
      const isDragged = this.dragHandleId === h.id || this.nudgedHandleId === h.id;
      const isSelected = this.selectedHandleId === h.id;
      const isHovered = this.hoveredHandleId === h.id;
      const isSoft = h.kind === 'soft';

      const baseScale = isSoft ? 0.032 : 0.036;
      const scaleMult = isDragged ? 1.42 : isHovered || isSelected ? 1.28 : 1.0;
      const s = dist * baseScale * scaleMult;
      sprite.scale.set(s, s, 1);

      const mat = sprite.material;
      if (isDragged || isHovered || isSelected) {
        mat.color.copy(HANDLE_COLORS.active);
        mat.opacity = 0.98;
      } else {
        mat.color.copy(isSoft ? HANDLE_COLORS.idleSoft : HANDLE_COLORS.idleDefault);
        mat.opacity = this.dragHandleId || this.nudgedHandleId ? 0.25 : 0.6;
      }
    }
  }

  getNDC(clientX, clientY, outVec) {
    const rect = this.dom.canvas.getBoundingClientRect();
    outVec.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    outVec.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    return rect;
  }

  raycastCharacterMeshes() {
    const visibleMeshes = this.characterMeshes.filter((m) => {
      let cur = m;
      while (cur) {
        if (!cur.visible) return false;
        cur = cur.parent;
      }
      return true;
    });
    if (visibleMeshes.length === 0) return null;

    this.raycaster.setFromCamera(this.ndc, this.camera);
    const hits = this.raycaster.intersectObjects(visibleMeshes, false);
    return hits.length > 0 ? hits[0] : null;
  }

  findHitAtClient(clientX, clientY, pointerType = 'mouse', exactSurface = false) {
    if (!this.ikRig || !this.modelRoot) return null;

    const rect = this.getNDC(clientX, clientY, this.ndc);
    const px = clientX - rect.left;
    const py = clientY - rect.top;

    const handles = this.ikRig.getHandles();
    const handleMap = new Map(handles.map((h) => [h.id, h]));

    // 1. Direct handle screen-space proximity pick (high precision, works cleanly through fabric)
    if (this.state.showHandles && handles.length > 0) {
      const pickRadiusPx = pointerType === 'touch' ? 32 : 22;
      let bestHandle = null;
      let bestScore = Infinity;

      for (const h of handles) {
        this.tmpVecA.copy(h.worldPos).project(this.camera);
        if (this.tmpVecA.z < -1 || this.tmpVecA.z > 1) continue;

        const sx = (this.tmpVecA.x * 0.5 + 0.5) * rect.width;
        const sy = (-this.tmpVecA.y * 0.5 + 0.5) * rect.height;
        const distPx = Math.hypot(px - sx, py - sy);

        if (distPx <= pickRadiusPx) {
          // Favor handles closer to pointer, breaking ties by camera depth
          const score = distPx + this.tmpVecA.z * 4;
          if (score < bestScore) {
            bestScore = score;
            bestHandle = h;
          }
        }
      }

      if (bestHandle) {
        let hitPoint = bestHandle.worldPos.clone();
        if (exactSurface && (bestHandle.id === 'bust_l' || bestHandle.id === 'bust_r')) {
          const surfaceHit = this.raycastCharacterMeshes();
          if (surfaceHit && surfaceHit.point.distanceToSquared(bestHandle.worldPos) <= 0.14 * 0.14) {
            hitPoint = surfaceHit.point.clone();
          }
        }
        return {
          handleId: bestHandle.id,
          hitPoint,
          handleWorldPos: bestHandle.worldPos.clone(),
          viaHandle: true,
        };
      }
    }

    // 2. Direct 3D character mesh raycasting -> ikRig.hitTestPart(...)
    const firstHit = this.raycastCharacterMeshes();
    if (!firstHit) return null;

    const partId = this.ikRig.hitTestPart(firstHit.point, firstHit.object.name);
    if (!partId) return null;

    const matchedHandle = handleMap.get(partId);
    return {
      handleId: partId,
      hitPoint: firstHit.point.clone(),
      handleWorldPos: matchedHandle ? matchedHandle.worldPos.clone() : firstHit.point.clone(),
      viaHandle: false,
    };
  }

  updateHoverPillContent(partId, isDragging) {
    this.dom.hoverPillTitle.textContent = this.i18n.partName(partId);
    if (isDragging) {
      this.dom.hoverPillSub.textContent = this.i18n.t('dragDepthHint');
      this.dom.hoverPillSub.hidden = false;
    } else {
      this.dom.hoverPillSub.hidden = true;
    }
  }

  cancelHoverPillHideTimer() {
    if (this.hoverPillHideTimer !== null) {
      clearTimeout(this.hoverPillHideTimer);
      this.hoverPillHideTimer = null;
    }
  }

  scheduleHoverPillHide(delayMs = 180) {
    if (this.hoverPillHideTimer !== null) return;
    this.hoverPillHideTimer = window.setTimeout(() => {
      this.hoverPillHideTimer = null;
      if (!this.hoverPillHovered && this.activePointerId === null) {
        this.hoveredHandleId = null;
        this.dom.canvas.dataset.cursor = '';
        this.hideHoverPill();
      }
    }, delayMs);
  }

  positionHoverPill(clientX, clientY, isDragging = false) {
    this.cancelHoverPillHideTimer();
    const pill = this.dom.hoverPill;
    pill.dataset.dragging = String(Boolean(isDragging));
    pill.hidden = false;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const rect = pill.getBoundingClientRect();
    const offsetX = isDragging ? 18 : 14;
    const offsetY = -16;

    let x = clientX + offsetX;
    let y = clientY + offsetY;
    if (x + rect.width + 12 > vw) {
      x = clientX - rect.width - 16;
    }
    if (y < 12) {
      y = clientY + 20;
    }
    if (y + rect.height + 12 > vh) {
      y = vh - rect.height - 12;
    }

    pill.style.transform = `translate3d(${Math.round(x)}px, ${Math.round(y)}px, 0)`;
  }

  hideHoverPill() {
    this.cancelHoverPillHideTimer();
    this.hoverPillHovered = false;
    this.hoverPillAnchorHandleId = null;
    this.dom.hoverPill.hidden = true;
    this.dom.hoverPill.dataset.dragging = 'false';
  }

  clearPresetRadios() {
    const checked = document.querySelector('input[name="demo-mode"]:checked');
    if (checked) {
      checked.checked = false;
    }
    this.state.mode = 'manual';
  }

  selectPresetRadio(mode) {
    const radio = document.querySelector(`input[name="demo-mode"][value="${mode}"]`);
    if (radio) {
      radio.checked = true;
    }
    this.state.mode = mode;
  }

  orbitCameraBy(deltaAzimuth, deltaPolar) {
    if (!this.camera || !this.controls) return;
    this.cameraResetAlpha = 1;
    const offset = this.tmpVecA.copy(this.camera.position).sub(this.controls.target);
    this.tmpSpherical.setFromVector3(offset);
    this.tmpSpherical.theta += deltaAzimuth;
    this.tmpSpherical.phi = THREE.MathUtils.clamp(
      this.tmpSpherical.phi + deltaPolar,
      this.controls.minPolarAngle,
      this.controls.maxPolarAngle
    );
    this.tmpSpherical.makeSafe();
    offset.setFromSpherical(this.tmpSpherical);
    this.camera.position.copy(this.controls.target).add(offset);
    this.camera.lookAt(this.controls.target);
    this.controls.update();
  }

  zoomCameraBy(scaleFactor) {
    if (!this.camera || !this.controls) return;
    this.cameraResetAlpha = 1;
    const offset = this.tmpVecA.copy(this.camera.position).sub(this.controls.target);
    const currentDist = offset.length();
    if (currentDist < 1e-6) return;
    const nextDist = THREE.MathUtils.clamp(
      currentDist * scaleFactor,
      this.controls.minDistance,
      this.controls.maxDistance
    );
    offset.setLength(nextDist);
    this.camera.position.copy(this.controls.target).add(offset);
    this.controls.update();
  }

  syncHandleSelectorUI() {
    for (const btn of this.dom.handleSelectButtons) {
      const isSelected = Boolean(this.selectedHandleId && btn.dataset.handleId === this.selectedHandleId);
      btn.setAttribute('aria-pressed', String(isSelected));
    }
  }

  selectHandle(handleId) {
    if (!HANDLE_IDS.includes(handleId)) return;
    if (this.nudgedHandleId && this.nudgedHandleId !== handleId) {
      this.ikRig?.endDrag();
      this.nudgedHandleId = null;
    }
    this.selectedHandleId = handleId;
    this.syncHandleSelectorUI();
    this.syncActivePartTelemetry();
    this.updateHandleSprites();
  }

  cycleHandle(step) {
    if (HANDLE_IDS.length === 0) return;
    const currentIdx = this.selectedHandleId ? HANDLE_IDS.indexOf(this.selectedHandleId) : -1;
    let nextIdx;
    if (currentIdx === -1) {
      nextIdx = step >= 0 ? 0 : HANDLE_IDS.length - 1;
    } else {
      nextIdx = (currentIdx + step + HANDLE_IDS.length) % HANDLE_IDS.length;
    }
    this.selectHandle(HANDLE_IDS[nextIdx]);
  }

  stepManualPoseWhenPaused() {
    if (!this.state.paused) return;
    let rigState = null;
    let simState = null;
    const stepDt = 1 / 60;
    for (let i = 0; i < 4; i++) {
      if (this.ikRig) {
        rigState = this.ikRig.update(stepDt);
      }
      if (this.physicsSim) {
        simState = this.physicsSim.update(stepDt, rigState);
      }
    }
    if (this.ikRig) {
      this.updateHandleSprites();
    }
    if (rigState || simState) {
      this.updateTelemetry(stepDt, rigState, simState);
    }
  }

  nudgeSelectedHandle(direction) {
    if (!this.selectedHandleId) {
      this.selectHandle(HANDLE_IDS[0]);
    }
    const handleId = this.selectedHandleId;
    if (!handleId || !this.ikRig) return;

    if (this.posePlayer) {
      this.posePlayer.stop();
      this.clearPresetRadios();
    }

    if (this.nudgedHandleId !== handleId) {
      if (this.nudgedHandleId) {
        this.ikRig.endDrag();
      }
      const handles = this.ikRig.getHandles();
      const handleObj = handles.find((h) => h.id === handleId);
      if (!handleObj) return;
      this.nudgeTarget.copy(handleObj.worldPos);
      this.ikRig.beginDrag(handleId, this.nudgeTarget);
      this.nudgedHandleId = handleId;
    }

    this.camera.updateMatrixWorld(false);
    this.tmpCamRight.setFromMatrixColumn(this.camera.matrixWorld, 0).normalize();
    this.tmpCamUp.setFromMatrixColumn(this.camera.matrixWorld, 1).normalize();
    this.camera.getWorldDirection(this.tmpCamForward).normalize();

    const isSoft = handleId === 'bust_l' || handleId === 'bust_r';
    const step = isSoft ? SOFT_HANDLE_NUDGE_STEP_M : HANDLE_NUDGE_STEP_M;

    if (direction === 'left') this.nudgeTarget.addScaledVector(this.tmpCamRight, -step);
    else if (direction === 'right') this.nudgeTarget.addScaledVector(this.tmpCamRight, step);
    else if (direction === 'up') this.nudgeTarget.addScaledVector(this.tmpCamUp, step);
    else if (direction === 'down') this.nudgeTarget.addScaledVector(this.tmpCamUp, -step);
    else if (direction === 'forward') this.nudgeTarget.addScaledVector(this.tmpCamForward, step);
    else if (direction === 'back') this.nudgeTarget.addScaledVector(this.tmpCamForward, -step);

    this.ikRig.updateDrag(this.nudgeTarget);
    this.syncActivePartTelemetry();
    this.updateHandleSprites();
    this.stepManualPoseWhenPaused();
  }

  releaseActiveHandle() {
    const hadPointerDrag = this.activePointerId !== null;
    const hadNudgeDrag = this.nudgedHandleId !== null;

    if (hadPointerDrag && this.dom.canvas.hasPointerCapture?.(this.activePointerId)) {
      try {
        this.dom.canvas.releasePointerCapture(this.activePointerId);
      } catch {
        // Ignore release errors.
      }
    }

    if (hadPointerDrag || hadNudgeDrag) {
      this.ikRig?.endDrag();
    }

    this.activePointerId = null;
    this.dragHandleId = null;
    this.nudgedHandleId = null;
    this.controls.enabled = true;
    this.dom.canvas.dataset.cursor = '';
    this.hideHoverPill();
    this.syncActivePartTelemetry();
    this.updateHandleSprites();
    if (hadPointerDrag || hadNudgeDrag) {
      this.stepManualPoseWhenPaused();
    }
  }

  bindPointerAndKeyboard() {
    const canvas = this.dom.canvas;
    const hoverPill = this.dom.hoverPill;

    hoverPill.addEventListener('pointerenter', () => {
      this.hoverPillHovered = true;
      this.cancelHoverPillHideTimer();
    });

    hoverPill.addEventListener('pointerleave', () => {
      this.hoverPillHovered = false;
      if (this.activePointerId === null) {
        this.scheduleHoverPillHide(180);
      }
    });

    // Capture phase ensures character/handle hit intercepts BEFORE OrbitControls starts rotating
    canvas.addEventListener(
      'pointerdown',
      (e) => {
        if (e.button !== 0) return;
        this.cameraResetAlpha = 1;

        const hit = this.findHitAtClient(e.clientX, e.clientY, e.pointerType, true);
        if (!hit) {
          this.hoverPillDismissedHandleId = null;
          this.hideHoverPill();
          return;
        }

        e.preventDefault();
        e.stopImmediatePropagation();

        if (this.nudgedHandleId) {
          this.ikRig?.endDrag();
          this.nudgedHandleId = null;
        }

        if (this.posePlayer) {
          this.posePlayer.stop();
          this.clearPresetRadios();
        }

        this.controls.enabled = false;
        this.activePointerId = e.pointerId;
        this.dragHandleId = hit.handleId;
        this.selectedHandleId = hit.handleId;
        this.hoveredHandleId = hit.handleId;
        this.syncHandleSelectorUI();
        this.hoverPillDismissedHandleId = null;
        this.hoverPillHovered = false;
        this.hoverPillAnchorHandleId = null;
        this.lastPointerX = e.clientX;
        this.lastPointerY = e.clientY;

        try {
          canvas.setPointerCapture(e.pointerId);
        } catch {
          // Ignore if capture is unsupported in synthetic events.
        }

        // Build camera-facing drag plane anchored at hit point with zero jump offset
        const isBustHandle = hit.handleId === 'bust_l' || hit.handleId === 'bust_r';
        this.camera.getWorldDirection(this.tmpCamForward);
        this.dragPlane.setFromNormalAndCoplanarPoint(this.tmpCamForward, hit.hitPoint);

        if (isBustHandle) {
          // Pass exact surface hit point so volumetric XPBD squishes/pulls the clicked spot directly
          this.dragHandleOffset.set(0, 0, 0);
          this.dragLastTarget.copy(hit.hitPoint);
          this.ikRig.beginDrag(hit.handleId, hit.hitPoint);
        } else {
          this.dragHandleOffset.copy(hit.handleWorldPos).sub(hit.hitPoint);
          this.dragLastTarget.copy(hit.handleWorldPos);
          this.ikRig.beginDrag(hit.handleId, this.dragLastTarget);
        }
        canvas.dataset.cursor = 'grabbing';
        this.updateHoverPillContent(hit.handleId, true);
        this.positionHoverPill(e.clientX, e.clientY, true);
      },
      { capture: true }
    );

    canvas.addEventListener('pointermove', (e) => {
      if (this.activePointerId !== null && e.pointerId === this.activePointerId && this.ikRig) {
        const dy = e.clientY - this.lastPointerY;
        this.lastPointerX = e.clientX;
        this.lastPointerY = e.clientY;

        this.getNDC(e.clientX, e.clientY, this.ndc);
        this.raycaster.setFromCamera(this.ndc, this.camera);
        this.camera.getWorldDirection(this.tmpCamForward);

        if (e.shiftKey) {
          // Smooth depth movement along camera forward axis with seamless plane re-anchoring
          const depthDelta = -dy * 0.0045;
          this.dragLastTarget.addScaledVector(this.tmpCamForward, depthDelta);
          this.dragPlane.setFromNormalAndCoplanarPoint(this.tmpCamForward, this.dragLastTarget);
          if (this.raycaster.ray.intersectPlane(this.dragPlane, this.tmpVecB)) {
            this.dragHandleOffset.copy(this.dragLastTarget).sub(this.tmpVecB);
          }
        } else if (this.raycaster.ray.intersectPlane(this.dragPlane, this.tmpVecB)) {
          this.dragLastTarget.copy(this.tmpVecB).add(this.dragHandleOffset);
        }

        this.ikRig.updateDrag(this.dragLastTarget);
        this.positionHoverPill(e.clientX, e.clientY, true);
        return;
      }

      // Hover detection only when not dragging or orbiting
      if (e.buttons !== 0) {
        this.hoverPillDismissedHandleId = null;
        this.hideHoverPill();
        return;
      }

      const hit = this.findHitAtClient(e.clientX, e.clientY, e.pointerType);
      if (hit) {
        this.cancelHoverPillHideTimer();
        this.hoveredHandleId = hit.handleId;
        canvas.dataset.cursor = 'grab';

        if (this.hoverPillDismissedHandleId === hit.handleId) {
          return;
        }
        this.hoverPillDismissedHandleId = null;

        const needsReposition =
          hoverPill.hidden ||
          this.hoverPillAnchorHandleId !== hit.handleId ||
          hoverPill.dataset.dragging === 'true';
        if (needsReposition) {
          this.hoverPillAnchorHandleId = hit.handleId;
          this.updateHoverPillContent(hit.handleId, false);
          this.positionHoverPill(e.clientX, e.clientY, false);
        }
      } else {
        this.hoveredHandleId = null;
        this.hoverPillDismissedHandleId = null;
        canvas.dataset.cursor = '';
        if (!hoverPill.hidden && !this.hoverPillHovered) {
          this.scheduleHoverPillHide(180);
        }
      }
    });

    const endDragPointer = (e) => {
      if (this.activePointerId === null || e.pointerId !== this.activePointerId) return;

      this.activePointerId = null;
      this.dragHandleId = null;
      try { if (canvas.hasPointerCapture?.(e.pointerId)) canvas.releasePointerCapture(e.pointerId); } catch { /* already released */ }
      this.ikRig?.endDrag();
      this.controls.enabled = true;

      const hoverHit = this.findHitAtClient(e.clientX, e.clientY, e.pointerType);
      if (hoverHit) {
        this.hoveredHandleId = hoverHit.handleId;
        this.hoverPillDismissedHandleId = null;
        this.hoverPillAnchorHandleId = hoverHit.handleId;
        canvas.dataset.cursor = 'grab';
        this.updateHoverPillContent(hoverHit.handleId, false);
        this.positionHoverPill(e.clientX, e.clientY, false);
      } else {
        this.hoveredHandleId = null;
        this.hoverPillDismissedHandleId = null;
        canvas.dataset.cursor = '';
        this.hideHoverPill();
      }
    };

    canvas.addEventListener('pointerup', endDragPointer);
    canvas.addEventListener('pointercancel', (e) => {
      if (e.pointerId === this.activePointerId) this.cancelActivePointer();
    });
    canvas.addEventListener('lostpointercapture', (e) => {
      if (e.pointerId === this.activePointerId) this.cancelActivePointer();
    });
    canvas.addEventListener('pointerleave', (e) => {
      if (this.activePointerId === null) {
        if (e.relatedTarget && (e.relatedTarget === hoverPill || hoverPill.contains(e.relatedTarget))) {
          return;
        }
        this.hoveredHandleId = null;
        this.hoverPillDismissedHandleId = null;
        canvas.dataset.cursor = '';
        if (!hoverPill.hidden && !this.hoverPillHovered) {
          this.scheduleHoverPillHide(180);
        }
      }
    });

    // Double-click empty background smoothly resets camera & pose
    canvas.addEventListener('dblclick', (e) => {
      const hit = this.findHitAtClient(e.clientX, e.clientY, 'mouse');
      if (!hit) {
        this.resetAll();
      }
    });

    // Canvas keyboard navigation: Arrow orbit, +/- zoom, [/] cycle handles, Shift+Arrow & PageUp/PageDown nudge, Escape release
    canvas.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      if (e.shiftKey) {
        if (e.key === 'ArrowLeft') {
          e.preventDefault();
          this.nudgeSelectedHandle('left');
          return;
        }
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          this.nudgeSelectedHandle('right');
          return;
        }
        if (e.key === 'ArrowUp') {
          e.preventDefault();
          this.nudgeSelectedHandle('up');
          return;
        }
        if (e.key === 'ArrowDown') {
          e.preventDefault();
          this.nudgeSelectedHandle('down');
          return;
        }
      }

      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        this.orbitCameraBy(-CAMERA_ORBIT_STEP_RAD, 0);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        this.orbitCameraBy(CAMERA_ORBIT_STEP_RAD, 0);
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        this.orbitCameraBy(0, -CAMERA_ORBIT_STEP_RAD);
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        this.orbitCameraBy(0, CAMERA_ORBIT_STEP_RAD);
      } else if (e.key === '+' || e.key === '=' || e.code === 'NumpadAdd') {
        e.preventDefault();
        this.zoomCameraBy(CAMERA_ZOOM_IN_FACTOR);
      } else if (e.key === '-' || e.key === '_' || e.code === 'NumpadSubtract') {
        e.preventDefault();
        this.zoomCameraBy(CAMERA_ZOOM_OUT_FACTOR);
      } else if (e.key === '[') {
        e.preventDefault();
        this.cycleHandle(-1);
      } else if (e.key === ']') {
        e.preventDefault();
        this.cycleHandle(1);
      } else if (e.key === 'PageUp') {
        e.preventDefault();
        this.nudgeSelectedHandle('forward');
      } else if (e.key === 'PageDown') {
        e.preventDefault();
        this.nudgeSelectedHandle('back');
      } else if (e.key === 'Escape') {
        e.preventDefault();
        this.releaseActiveHandle();
      }
    });

    // Keep existing I/R/Space meanings; never hijack native controls or text composition.
    window.addEventListener('keydown', (e) => {
      if (this.isAnyOverlayOpen() || e.defaultPrevented || e.isComposing) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === 'Escape') {
        if (this.cancelActivePointer()) e.preventDefault();
        else if (this.nudgedHandleId && typeof this.releaseActiveHandle === 'function') {
          e.preventDefault();
          this.releaseActiveHandle();
        } else if (!hoverPill.hidden) {
          e.preventDefault();
          this.hoverPillDismissedHandleId = this.hoveredHandleId || this.hoverPillAnchorHandleId;
          this.hideHoverPill();
        }
        return;
      }
      const interactive = (el) => el?.isContentEditable ||
        el?.closest?.('input,textarea,select,button,a[href],[contenteditable]:not([contenteditable="false"]),[role="button"],[role="textbox"],[role="slider"],[role="combobox"],[role="checkbox"],[role="radio"]');
      if (interactive(document.activeElement) || interactive(e.target)) return;
      if (e.key === 'p' || e.key === 'P') {
        e.preventDefault();
        this.setPaused(!this.state.paused);
      } else if (e.key === 'i' || e.key === 'I' || e.code === 'Space' || e.key === ' ') {
        e.preventDefault();
        this.triggerSoftImpulse();
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        this.resetAll();
      }
    });
  }

  triggerSoftImpulse() {
    if (!this.physicsSim || typeof this.physicsSim.triggerCycledSoftImpulse !== 'function') return;

    // Switch scripted full-body demo modes to calm idle so pure soft-body <-> cloth sliding reads clearly
    if (
      this.posePlayer &&
      (this.state.mode === 'arm_bust' || this.state.mode === 'bounce' || this.state.mode === 'spin')
    ) {
      this.selectPresetRadio('idle');
      this.posePlayer.play('idle');
    }

    const pattern = this.physicsSim.triggerCycledSoftImpulse();
    if (pattern?.labelKey && this.dom.softImpulseTag) {
      this.lastSoftImpulseKey = pattern.labelKey;
      this.dom.softImpulseTag.textContent = this.i18n.t(pattern.labelKey);
      this.dom.softImpulseTag.hidden = false;
    }

    if (this.dom.btnSoftImpulse) {
      if (this.softImpulseFlashTimer !== null) {
        clearTimeout(this.softImpulseFlashTimer);
      }
      this.dom.btnSoftImpulse.dataset.pulsing = 'true';
      this.softImpulseFlashTimer = window.setTimeout(() => {
        this.dom.btnSoftImpulse.dataset.pulsing = 'false';
        this.softImpulseFlashTimer = null;
      }, 360);
    }
  }

  snapCameraToDefault() {
    this.camera.position.copy(this.defaultCamPos);
    this.controls.target.copy(this.defaultCamTarget);
    this.cameraResetAlpha = 1;
    this.controls.update();
  }

  resetAll() {
    if (this.activePointerId !== null || this.nudgedHandleId !== null) {
      this.ikRig?.endDrag();
      this.activePointerId = null;
      this.dragHandleId = null;
      this.nudgedHandleId = null;
      this.controls.enabled = true;
      this.dom.canvas.dataset.cursor = '';
      this.hideHoverPill();
    }
    this.selectedHandleId = null;
    this.syncHandleSelectorUI();
    this.syncActivePartTelemetry();

    if (this.ikRig) {
      this.ikRig.resetPose();
      this.updateHandleSprites();
    }
    if (this.physicsSim) {
      this.physicsSim.reset();
    }
    if (this.posePlayer) {
      this.selectPresetRadio('idle');
      this.posePlayer.play('idle');
    }

    if (this.softImpulseFlashTimer !== null) {
      clearTimeout(this.softImpulseFlashTimer);
      this.softImpulseFlashTimer = null;
    }
    this.lastSoftImpulseKey = '';
    if (this.dom.softImpulseTag) {
      this.dom.softImpulseTag.hidden = true;
      this.dom.softImpulseTag.textContent = '';
    }
    if (this.dom.btnSoftImpulse) {
      this.dom.btnSoftImpulse.dataset.pulsing = 'false';
    }

    if (this.prefersReducedMotion) {
      this.snapCameraToDefault();
    } else {
      this.cameraResetStartPos.copy(this.camera.position);
      this.cameraResetStartTarget.copy(this.controls.target);
      this.cameraResetAlpha = 0;
    }
  }

  updateCameraReset(dt) {
    if (this.cameraResetAlpha >= 1) return;
    if (this.prefersReducedMotion) {
      this.snapCameraToDefault();
      return;
    }
    this.cameraResetAlpha = Math.min(1, this.cameraResetAlpha + dt * 3.4);
    const t = 1 - Math.pow(1 - this.cameraResetAlpha, 3);
    this.camera.position.lerpVectors(this.cameraResetStartPos, this.defaultCamPos, t);
    this.controls.target.lerpVectors(this.cameraResetStartTarget, this.defaultCamTarget, t);
  }

  syncActivePartTelemetry(rigState = null) {
    const activePart =
      this.dragHandleId ||
      this.nudgedHandleId ||
      rigState?.activeHandle ||
      this.hoveredHandleId ||
      this.selectedHandleId ||
      '';
    if (activePart !== this.lastPartKey) {
      this.lastPartKey = activePart;
      this.dom.telemetryPart.textContent = activePart
        ? this.i18n.partName(activePart)
        : this.i18n.t('telemetryPartNone');
    }
  }

  updateTelemetry(dt, rigState, simState) {
    const contactL = Boolean(simState?.bustContactL);
    const contactR = Boolean(simState?.bustContactR);
    const anyContact = contactL || contactR;
    const contactKey = `${contactL ? 1 : 0}${contactR ? 1 : 0}`;

    // Immediate update on collision edge transition
    if (contactKey !== this.lastContactKey) {
      this.lastContactKey = contactKey;
      this.dom.telemetryContact.dataset.active = String(anyContact);
      this.dom.telemetryContactText.textContent = this.i18n.t(
        anyContact ? 'telemetryContactActive' : 'telemetryContactIdle'
      );

      if (anyContact) {
        const sides = [];
        if (contactL) sides.push(this.i18n.t('sideLeft'));
        if (contactR) sides.push(this.i18n.t('sideRight'));
        this.dom.telemetryContactSides.textContent = sides.join(' · ');
        this.dom.telemetryContactSides.hidden = false;
      } else {
        this.dom.telemetryContactSides.hidden = true;
      }
    }

    const mutualContact = Boolean(simState?.bustMutualContact);
    const mutualKey = mutualContact ? '1' : '0';

    // Immediate update on Bust<->Bust mutual cleavage contact transition
    if (mutualKey !== this.lastMutualKey) {
      this.lastMutualKey = mutualKey;
      this.dom.telemetryMutual.dataset.active = String(mutualContact);
      this.dom.telemetryMutualText.textContent = this.i18n.t(
        mutualContact ? 'telemetryMutualActive' : 'telemetryMutualIdle'
      );
    }

    const couplingActive = Boolean(simState?.clothCouplingActive);
    const couplingKey = couplingActive ? '1' : '0';
    if (this.dom.telemetryCoupling && couplingKey !== this.lastCouplingKey) {
      this.lastCouplingKey = couplingKey;
      this.dom.telemetryCoupling.dataset.active = String(couplingActive);
      this.dom.telemetryCouplingText.textContent = this.i18n.t(
        couplingActive ? 'telemetryCouplingActive' : 'telemetryCouplingIdle'
      );
    }

    // Volumetric tetrahedral soft-body badge (shown whenever tetCount > 0)
    const tetCount = Number.isFinite(simState?.tetCount) ? Math.max(0, Math.round(simState.tetCount)) : 0;
    if (tetCount !== this.lastTetCount) {
      this.lastTetCount = tetCount;
      if (tetCount > 0) {
        const tetUnit = this.i18n.t('telemetryTetUnit');
        this.dom.telemetryTetCount.textContent = tetUnit
          ? `${tetCount.toLocaleString()} ${tetUnit}`
          : tetCount.toLocaleString();
        this.dom.telemetryTetRow.hidden = false;
      } else {
        this.dom.telemetryTetRow.hidden = true;
      }
    }

    // Active part readout
    this.syncActivePartTelemetry(rigState);

    // Throttle high-frequency numeric telemetry to ~18 Hz
    this.telemetryAccumSec += dt;
    if (this.telemetryAccumSec < 0.055) return;
    this.telemetryAccumSec = 0;

    const dispMm = Number.isFinite(simState?.bustDispMm) ? Math.max(0, simState.bustDispMm) : 0;
    this.dom.telemetryDisp.textContent = dispMm.toFixed(1);
    const meterRatio = Math.min(1, dispMm / 28);
    this.dom.telemetryDispBar.style.transform = `scaleX(${meterRatio.toFixed(3)})`;

    const clothVerts = Number.isFinite(simState?.clothVerts) ? simState.clothVerts : 0;
    if (clothVerts > 0 && this.state.clothEnabled && this.state.outfit !== 'body_only') {
      this.dom.telemetryClothVerts.textContent = clothVerts.toLocaleString();
      this.dom.telemetryClothRow.hidden = false;
    } else {
      this.dom.telemetryClothRow.hidden = true;
    }
  }

  startLoop() {
    const tick = (now) => {
      requestAnimationFrame(tick);

      const rawDt = (now - this.lastFrameTime) / 1000;
      this.lastFrameTime = now;
      const dt = Math.min(Math.max(rawDt, 0.001), 0.05);

      // Smooth FPS badge update every 250 ms
      this.fpsFrames += 1;
      this.fpsAccumSec += rawDt;
      if (this.fpsAccumSec >= 0.25) {
        const fps = Math.round(this.fpsFrames / this.fpsAccumSec);
        this.dom.fpsValue.textContent = String(Math.min(240, Math.max(1, fps)));
        this.fpsFrames = 0;
        this.fpsAccumSec = 0;
      }

      this.updateCameraReset(dt);
      this.controls.update();

      if (!this.state.paused) {
        let rigState = null;
        let simState = null;

        if (this.posePlayer) {
          this.posePlayer.update(dt);
        }
        if (this.ikRig) {
          rigState = this.ikRig.update(dt);
          this.updateHandleSprites();
        }
        if (this.physicsSim) {
          simState = this.physicsSim.update(dt, rigState);
        }

        this.updateTelemetry(dt, rigState, simState);
      } else {
        if (this.ikRig) {
          this.updateHandleSprites();
        }
        this.syncActivePartTelemetry();
      }

      this.renderer.render(this.scene, this.camera);
    };

    requestAnimationFrame(tick);
  }
}

window.__nedoStudio = new StudioApp();
