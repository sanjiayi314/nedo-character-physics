export const DICTIONARY = {
  zh: {
    pageTitle: 'NeDO 实时角色物理工作室',
    brandTitle: 'NeDO Interactive Studio',
    collapsePanel: '收起控制面板',
    expandPanel: '展开控制面板',
    languageGroup: '界面语言',
    fpsUnit: 'FPS',
    loadingTitle: '正在准备交互舞台',
    loadingMeta: '读取骨骼与碰撞配置…',
    loadingModel: '加载角色网格与贴图…',
    loadingPhysics: '初始化逆向动力学与布料解算器…',
    errorTitle: '未能加载角色演示资源',
    errorMissing:
      '未找到 /assets/character_demo.glb 或 /assets/rig_meta.json。请先运行 export_demo_glb.py 导出资源后再重试。',
    errorGeneric: '加载场景时发生错误：',
    retry: '重新加载',
    hintText:
      '拖拽或方向键环绕 · +/- 缩放 · [ / ] 切手柄 · Shift+方向键 / PgUp / PgDn 微调 · P 暂停 · I / Space 推力 · R 复位',
    dismissHint: '关闭操作提示',
    pauseSim: '暂停',
    resumeSim: '恢复',
    pauseSimAria: '暂停仿真动画（快捷键 P）',
    resumeSimAria: '恢复仿真动画（快捷键 P）',
    pauseShortcut: 'P',
    sectionStageControls: '舞台与手柄控制',
    stageCameraGroup: '相机视角控制',
    camOrbitLeft: '左旋',
    camOrbitRight: '右旋',
    camOrbitUp: '上仰',
    camOrbitDown: '下俯',
    camZoomIn: '放大',
    camZoomOut: '缩小',
    camOrbitLeftAria: '向左环绕视角',
    camOrbitRightAria: '向右环绕视角',
    camOrbitUpAria: '向上环绕视角',
    camOrbitDownAria: '向下环绕视角',
    camZoomInAria: '放大视角',
    camZoomOutAria: '缩小视角',
    stageHandleGroup: '选择角色手柄',
    handleHips: '腰胯',
    handleChest: '胸腔',
    handleHead: '头部',
    handleHandL: '左手臂',
    handleHandR: '右手臂',
    handleFootL: '左脚踝',
    handleFootR: '右脚踝',
    handleBustL: '左侧软体',
    handleBustR: '右侧软体',
    stageNudgeGroup: '微调当前手柄',
    nudgeLeft: '左移',
    nudgeRight: '右移',
    nudgeUp: '上移',
    nudgeDown: '下移',
    nudgeForward: '前推',
    nudgeBack: '后拉',
    nudgeLeftAria: '向左微调当前手柄',
    nudgeRightAria: '向右微调当前手柄',
    nudgeUpAria: '向上微调当前手柄',
    nudgeDownAria: '向下微调当前手柄',
    nudgeForwardAria: '向前微调当前手柄',
    nudgeBackAria: '向后微调当前手柄',
    releaseHandle: '释放当前手柄',
    releaseShortcut: 'Esc',
    sectionDemo: '演示动作',
    modeArmBust: '抱胸防穿模',
    modeArmBustSub: 'Arm↔Bust 碰撞',
    modeBounce: '弹性跳动',
    modeBounceSub: '软体惯性回弹',
    modeSpin: '旋转摆裙',
    modeSpinSub: '布料随动飘摆',
    modeIdle: '自由待机',
    modeIdleSub: '自然呼吸微动',
    softImpulse: '软体推力',
    softImpulseShortcut: 'I',
    softImpulseAria: '施加软体物理推力（快捷键 I 或空格）',
    softImpulseLateralRight: '横向右摆',
    softImpulseLateralLeft: '横向左摆',
    softImpulseLift: '上托回弹',
    softImpulseAsym: '非对称脉冲',
    resetPose: '复位姿态与视角',
    resetShortcut: 'R',
    sectionDragMode: '拖拽模式',
    dragSpring: '松手回弹',
    dragHold: '保持姿势',
    sectionStiffness: '软体弹性模量',
    stiffnessSliderAria: '软体弹性模量滑块 (1 到 30 kPa)',
    stiffSoftHint: '柔软',
    stiffFirmHint: '紧实',
    stiffSoft4: '极软 4 kPa',
    stiffMed8: '偏软 8 kPa',
    stiffFirm13: '真实自然 13.5 kPa',
    stiffFirm15: '紧实 15 kPa',
    sectionOutfit: '服饰与材质',
    outfitDark: '暗夜礼服',
    outfitBurgundy: '酒红丝绒',
    outfitIvory: '圣洁纯白',
    outfitBodyOnly: '卸下外衣',
    outfitBodyOnlyNote: '素体视图，便于观察手臂与软胸物理碰撞',
    sectionToggles: '物理与视图选项',
    toggleCloth: '实时布料裙摆',
    toggleGravity: '重力模拟',
    toggleHandles: '显示拖拽手柄',
    toggleColliders: '显示碰撞体',
    sectionTelemetry: '实时物理遥测',
    telemetryPartLabel: '当前交互部位',
    telemetryPartNone: '未选中',
    telemetryContactLabel: '手臂与软胸碰撞',
    telemetryContactIdle: '未触发接触',
    telemetryContactActive: '实体碰撞生效',
    telemetryMutualLabel: '双胸互挤碰撞',
    telemetryMutualIdle: '未接触',
    telemetryMutualActive: '双胸挤压生效',
    telemetryCouplingLabel: '布料↔软体耦合',
    telemetryCouplingIdle: '素体无布料',
    telemetryCouplingActive: '双向耦合生效',
    telemetryDispLabel: '软胸实时位移',
    telemetryTetLabel: 'XPBD 四面体',
    telemetryTetUnit: 'tets',
    telemetryClothLabel: '布料解算顶点',
    telemetryUnitMm: 'mm',
    sideLeft: '左',
    sideRight: '右',
    dragDepthHint: '按住 Shift 调整前后深度',
    parts: {
      hips: '腰胯',
      chest: '胸腔与脊柱',
      head: '头部与颈部',
      hand_l: '左手臂',
      hand_r: '右手臂',
      foot_l: '左脚踝',
      foot_r: '右脚踝',
      bust_l: '左侧软体',
      bust_r: '右侧软体',
      body: '躯干',
    },
    canvasLabel: 'NeDO 实时三维角色交互画布',
    canvasRoleDescription: '三维交互舞台',
    canvasKeyboardInstructions:
      '方向键环绕旋转视角，加号与减号缩放，方括号键 [ 和 ] 切换 9 个角色手柄，Shift 加方向键或 PageUp 与 PageDown 微调当前手柄，Escape 释放手柄，P 暂停或恢复仿真，I 或空格施加软体推力，R 复位姿态与视角。',
    controlsLandmark: '交互工作室控制面板',
  },
  en: {
    pageTitle: 'NeDO Interactive Studio',
    brandTitle: 'NeDO Interactive Studio',
    collapsePanel: 'Collapse studio controls',
    expandPanel: 'Expand studio controls',
    languageGroup: 'Interface language',
    fpsUnit: 'FPS',
    loadingTitle: 'Preparing interactive stage',
    loadingMeta: 'Reading rig and collider metadata...',
    loadingModel: 'Loading character mesh and materials...',
    loadingPhysics: 'Initializing IK solver and coupled physics...',
    errorTitle: 'Unable to load studio assets',
    errorMissing:
      'Could not find /assets/character_demo.glb or /assets/rig_meta.json. Run export_demo_glb.py to generate the demo assets, then retry.',
    errorGeneric: 'An error occurred while loading the scene: ',
    retry: 'Retry',
    hintText:
      'Drag or Arrows orbit · +/- zoom · [ / ] switch handle · Shift+Arrows / PgUp / PgDn nudge · P pause · I / Space impulse · R reset',
    dismissHint: 'Dismiss interaction hint',
    pauseSim: 'Pause',
    resumeSim: 'Resume',
    pauseSimAria: 'Pause simulation animation (shortcut P)',
    resumeSimAria: 'Resume simulation animation (shortcut P)',
    pauseShortcut: 'P',
    sectionStageControls: 'Stage & handle controls',
    stageCameraGroup: 'Camera orbit & zoom',
    camOrbitLeft: 'Left',
    camOrbitRight: 'Right',
    camOrbitUp: 'Up',
    camOrbitDown: 'Down',
    camZoomIn: 'Zoom in',
    camZoomOut: 'Zoom out',
    camOrbitLeftAria: 'Orbit camera left',
    camOrbitRightAria: 'Orbit camera right',
    camOrbitUpAria: 'Orbit camera up',
    camOrbitDownAria: 'Orbit camera down',
    camZoomInAria: 'Zoom camera in',
    camZoomOutAria: 'Zoom camera out',
    stageHandleGroup: 'Select character handle',
    handleHips: 'Hips',
    handleChest: 'Chest',
    handleHead: 'Head',
    handleHandL: 'Left arm',
    handleHandR: 'Right arm',
    handleFootL: 'Left foot',
    handleFootR: 'Right foot',
    handleBustL: 'Left bust',
    handleBustR: 'Right bust',
    stageNudgeGroup: 'Nudge selected handle',
    nudgeLeft: 'Left',
    nudgeRight: 'Right',
    nudgeUp: 'Up',
    nudgeDown: 'Down',
    nudgeForward: 'Forward',
    nudgeBack: 'Back',
    nudgeLeftAria: 'Nudge selected handle left',
    nudgeRightAria: 'Nudge selected handle right',
    nudgeUpAria: 'Nudge selected handle up',
    nudgeDownAria: 'Nudge selected handle down',
    nudgeForwardAria: 'Nudge selected handle forward',
    nudgeBackAria: 'Nudge selected handle back',
    releaseHandle: 'Release handle',
    releaseShortcut: 'Esc',
    sectionDemo: 'Demo actions',
    modeArmBust: 'Arm-bust contact',
    modeArmBustSub: 'Anti-clipping demo',
    modeBounce: 'Elastic bounce',
    modeBounceSub: 'Soft-body rebound',
    modeSpin: 'Skirt twirl',
    modeSpinSub: 'Live cloth flow',
    modeIdle: 'Free idle',
    modeIdleSub: 'Natural breathing',
    softImpulse: 'Soft Impulse',
    softImpulseShortcut: 'I',
    softImpulseAria: 'Apply soft-body bust impulse (shortcut I or Space)',
    softImpulseLateralRight: 'Lateral →',
    softImpulseLateralLeft: '← Lateral',
    softImpulseLift: 'Lift & Drop',
    softImpulseAsym: 'Asymmetric',
    resetPose: 'Reset pose and camera',
    resetShortcut: 'R',
    sectionDragMode: 'Drag behavior',
    dragSpring: 'Spring back',
    dragHold: 'Hold pose',
    sectionStiffness: 'Soft-body stiffness',
    stiffnessSliderAria: 'Soft-body stiffness slider (1 to 30 kPa)',
    stiffSoftHint: 'Soft',
    stiffFirmHint: 'Firm',
    stiffSoft4: 'Ultra soft 4 kPa',
    stiffMed8: 'Soft 8 kPa',
    stiffFirm13: 'Natural 13.5 kPa',
    stiffFirm15: 'Firm 15 kPa',
    sectionOutfit: 'Outfit and material',
    outfitDark: 'Obsidian gown',
    outfitBurgundy: 'Burgundy velvet',
    outfitIvory: 'Ivory silk',
    outfitBodyOnly: 'Body only',
    outfitBodyOnlyNote: 'Clear view of arm-to-bust physical contact',
    sectionToggles: 'Physics and viewport',
    toggleCloth: 'Live skirt cloth',
    toggleGravity: 'Gravity',
    toggleHandles: 'Drag handles',
    toggleColliders: 'Show colliders',
    sectionTelemetry: 'Live telemetry',
    telemetryPartLabel: 'Active part',
    telemetryPartNone: 'None',
    telemetryContactLabel: 'Arm↔Bust Contact',
    telemetryContactIdle: 'Standby',
    telemetryContactActive: 'Contact active',
    telemetryMutualLabel: 'Bust↔Bust Contact',
    telemetryMutualIdle: 'Clear',
    telemetryMutualActive: 'Cleavage Contact',
    telemetryCouplingLabel: 'Cloth↔Soft Coupling',
    telemetryCouplingIdle: 'Bare (unclothed)',
    telemetryCouplingActive: 'Two-Way Active',
    telemetryDispLabel: 'Bust displacement',
    telemetryTetLabel: 'XPBD Soft Tets',
    telemetryTetUnit: '',
    telemetryClothLabel: 'Cloth vertices',
    telemetryUnitMm: 'mm',
    sideLeft: 'L',
    sideRight: 'R',
    dragDepthHint: 'Hold Shift to adjust depth',
    parts: {
      hips: 'Hips',
      chest: 'Chest and spine',
      head: 'Head and neck',
      hand_l: 'Left arm',
      hand_r: 'Right arm',
      foot_l: 'Left foot',
      foot_r: 'Right foot',
      bust_l: 'Left bust',
      bust_r: 'Right bust',
      body: 'Torso',
    },
    canvasLabel: 'NeDO interactive 3D character physics stage',
    canvasRoleDescription: 'Interactive 3D stage',
    canvasKeyboardInstructions:
      'Use Arrow keys to orbit the camera, plus and minus to zoom, left and right brackets to cycle the 9 character handles, Shift plus Arrow keys or PageUp and PageDown to nudge the active handle, Escape to release the handle, P to pause or resume simulation, I or Space for soft impulse, and R to reset pose and camera.',
    controlsLandmark: 'Studio control panel',
  },
};

export class I18nManager {
  constructor(defaultLang = 'zh') {
    let initial = defaultLang;
    try {
      const saved = window.localStorage.getItem('nedo_studio_lang');
      if (saved === 'zh' || saved === 'en') {
        initial = saved;
      }
    } catch {
      // Ignore storage errors in restricted contexts.
    }
    this.lang = initial;
    this.listeners = new Set();
  }

  getLang() {
    return this.lang;
  }

  setLang(lang) {
    if (lang !== 'zh' && lang !== 'en') return;
    this.lang = lang;
    try {
      window.localStorage.setItem('nedo_studio_lang', lang);
    } catch {
      // Ignore storage errors.
    }
    this.applyToDocument();
    for (const cb of this.listeners) {
      cb(lang);
    }
  }

  onChange(cb) {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  t(key) {
    const table = DICTIONARY[this.lang] || DICTIONARY.zh;
    if (key in table) return table[key];
    return DICTIONARY.en[key] ?? key;
  }

  partName(partId) {
    const cleanId = typeof partId === 'string' ? partId.replace(/^part_/, '') : '';
    const table = DICTIONARY[this.lang]?.parts || DICTIONARY.zh.parts;
    return table[cleanId] || DICTIONARY.en.parts[cleanId] || cleanId || this.t('telemetryPartNone');
  }

  applyToDocument(root = document) {
    document.documentElement.lang = this.lang === 'zh' ? 'zh-CN' : 'en';
    document.title = this.t('pageTitle');

    const textNodes = root.querySelectorAll('[data-i18n]');
    for (const el of textNodes) {
      const key = el.getAttribute('data-i18n');
      if (key) {
        el.textContent = this.t(key);
      }
    }

    const ariaNodes = root.querySelectorAll('[data-i18n-aria]');
    for (const el of ariaNodes) {
      const key = el.getAttribute('data-i18n-aria');
      if (key) {
        el.setAttribute('aria-label', this.t(key));
      }
    }

    const roleDescNodes = root.querySelectorAll('[data-i18n-roledescription]');
    for (const el of roleDescNodes) {
      const key = el.getAttribute('data-i18n-roledescription');
      if (key) {
        el.setAttribute('aria-roledescription', this.t(key));
      }
    }
  }
}
