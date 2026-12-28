# SPDX-License-Identifier: Apache-2.0
"""Lightweight zero-dependency Chinese / English localization for blender_nedo UI.

All EnumProperty item tuples are stored as immutable module-level constants so
Blender's C RNA layer never sees garbage-collected Python strings.
"""

from __future__ import annotations

import re

import bpy


def default_ui_language() -> str:
    """Match Blender's active UI locale on first load (ZH for Chinese UI, else EN)."""
    try:
        locale = str(getattr(bpy.app.translations, "locale", "") or "").lower()
        if locale.startswith("zh"):
            return "ZH"
    except Exception:
        pass
    return "EN"


def get_lang(context: bpy.types.Context | None = None) -> str:
    """Return active UI language code ('ZH' or 'EN')."""
    ctx = context if context is not None else getattr(bpy, "context", None)
    scene = getattr(ctx, "scene", None) if ctx is not None else None
    settings = getattr(scene, "nedo_settings", None) if scene is not None else None
    if settings is not None:
        val = getattr(settings, "ui_language", "")
        if val in ("ZH", "EN"):
            return val
    return default_ui_language()


# ---------------------------------------------------------------------------
# Static GC-safe EnumProperty item tables (keep historical item order stable
# so saved .blend integer indices remain compatible across versions)
# ---------------------------------------------------------------------------

_ENUMS_ZH: dict[str, tuple[tuple[str, str, str], ...]] = {
    "managed_runtime_profile": (
        ('LIVE_PREVIEW', '实时预览', '独立 Python 3.12 + WebGPU'),
        ('LOCAL_CUDA', '本地 CUDA', '需另行核验 NVIDIA、上游 NeDO 与权重'),
        ('LOCAL_AMD_OPENCL', '本地 AMD OpenCL', '需另行核验已审查的运行时及 LUT'),
        ('LOCAL_CPU', '本地 CPU', 'CPU 基线工具与测试依赖'),
    ),
    "execution_mode": (
        ("GPUDOCK_DIRECT", "Colab 云端直连 (GPUDock)", "一键通过本机 GPUDock 自动申请 Colab 显卡求解并自动释放"),
        ("FOLDER_SYNC", "同步目录 (Drive / 本地)", "将作业导出到 Google Drive 或本地同步目录，由远端手动监听求解"),
        ("LOCAL_SOLVE", "本地解算", "默认使用 NVIDIA CUDA；AMD OpenCL 预览需要单独启用并验证"),
    ),
    "local_device": (
        ("AUTO", "自动检测 (需 NVIDIA CUDA)", "检测本机 NVIDIA CUDA 显卡与 NeDO 权重；不可用时拦截并提示改用 Colab"),
        ("CUDA", "强制 NVIDIA CUDA 显卡", "强制使用本机 NVIDIA CUDA 显卡求解"),
        ("CPU", "仅离线测试 (无真物理 — 需 Colab)", "CPU 无法运行真实 NeDO 物理，仅用于开发者离线管线测试"),
        ("AMD_OPENCL", "AMD RX 6650 XT OpenCL 预览 (Windows)", "实验功能：须在偏好设置中明确启用，配置本地运行环境并通过实际硬件检测。不会自动回退"),
    ),
    "recess_mode": (
        ("MONOTONIC_REMESH", "无折叠单调重网格 (推荐)", "单调平整软体基底并二次重网格，彻底杜绝胸下/臀下折面穿模"),
        ("RADIAL_NORMAL", "旧版法线内缩", "沿表面法线直接向内收缩（仅适合极浅内缩）"),
        ("FOOTPRINT_REMESH", "软体足迹内缩 (v0.6)", "与单调内缩相同，但严格只在真实软体区域内下沉，其余身体保持原样"),
    ),
    "auto_cage_region": (
        ("BUST_AUTO", "胸部（自动识别/无骨几何兜底）", "自动识别 UE4/Rigify/MMD/KKBP/VRoid 左右胸部；无胸骨时自动几何识别"),
        ("AUTO_ALL", "全自动（胸+臀一键同建）", "一键自动识别并同时构建胸部与臀部（若存在）及累加防折叠代理"),
        ("GLUTES_AUTO", "臀部（自动识别左右）", "自动识别左右臀部顶点组"),
        ("ABDOMEN_AUTO", "腹部（自动/几何前腹）", "自动识别腹部顶点组或几何定位前腹软组织，锚定下脊柱/骨盆"),
        ("THIGHS_AUTO", "大腿（自动识别左右）", "自动识别左右大腿软组织并各自独立锚定左右大腿骨骼"),
        ("ARMS_AUTO", "上臂（自动识别左右）", "自动识别左右上臂后侧软组织并各自独立锚定左右上臂骨骼"),
        ("FROM_SELECTION", "当前编辑选区（任意部位手动选面）", "根据身体网格编辑模式选区生成软体笼，自动按左右单侧匹配对应骨骼"),
        ("CUSTOM", "自定义顶点组", "手动指定 1 个或左右 2 个自定义软体顶点组，各自独立锚定对应骨骼"),
    ),
    "proxy_collider_scope": (
        ("FULL_BODY", "全身水密代理 (默认)", "完整角色身体网格作为碰撞体"),
        ("TORSO_AND_ARMS", "躯干与手臂 (上衣加速)", "自动裁剪保留骨盆至肩臂区间并封口，上衣/胸部碰撞更精细且更省算力"),
        ("INCLUDE_VGROUP", "仅包含指定选区/顶点组", "只将指定顶点组（或编辑选区）生成水密碰撞体"),
        ("EXCLUDE_VGROUP", "排除指定选区/顶点组", "从全身碰撞体中剔除指定区域（如头发/头部/饰品/手指）"),
        ("HEIGHT_RANGE", "自定义高度区间 (Z%)", "按角色归一化身高比例 [Z_min, Z_max] 裁剪碰撞范围"),
    ),
    "auto_cage_preset": (
        ("FIRM_13KPA", "紧实自然 (13.5 kPa)", "较克制的自然弹性，不易大幅度下垂或过冲"),
        ("MEDIUM_8KPA", "柔和律动 (8 kPa 推荐)", "明显柔和律动，日常与舞蹈晃动观感均衡"),
        ("SOFT_4KPA", "极软高弹 (4 kPa)", "非常柔软，大幅度舞蹈下垂与回弹较强"),
        ("FIRM_15KPA", "强力支撑 (15 kPa)", "更紧实克制的微弹效果"),
        ("CUSTOM", "自定义弹性 (滑块)", "使用下方软硬刚度滑块指定的自定义 kPa 值"),
        ("SOFT_2KPA", "柔嫩超软 (2 kPa)", "真实软脂肪弹性区间 (2 kPa)，下垂与大动态晃动最明显"),
    ),
    "soft_preset": (
        ("FIRM_13KPA", "紧实自然 (13.5 kPa)", "较克制的自然弹性 (13.5 kPa)"),
        ("MEDIUM_8KPA", "柔和律动 (8 kPa 推荐)", "明显柔和律动 (8 kPa)"),
        ("SOFT_4KPA", "极软高弹 (4 kPa)", "极软组织 (4 kPa)"),
        ("FIRM_15KPA", "强力支撑 (15 kPa)", "强力支撑 (15 kPa)"),
        ("CUSTOM", "自定义物理参数", "手动填写杨氏模量与密度"),
        ("SOFT_2KPA", "柔嫩超软 (2 kPa)", "柔嫩软脂肪组织 (2 kPa)"),
    ),
    "tissue_preset": (
        ("UNIFORM", "均匀均质", "与 v0.6 兼容的均匀单刚度软体，不改变旧场景物理结果"),
        ("NATURAL_SOFT", "自然柔软分层", "表层偏柔、胸壁根部平滑过渡的自然分层肉感"),
        ("ANATOMICAL_LAYERED", "解剖级分层肉感", "皮下脂肪表层、内部核心与上部悬韧带四场分层，消除均质果冻感"),
        ("ATHLETIC_FIRM", "紧致支撑分层", "核心更紧实、上部支撑更强，同时保留表层自然压陷"),
    ),
    "cloth_preset": (
        ("COTTON", "棉质日常 (Cotton)", "适中垂坠与挺括感，适合日常衣裙"),
        ("SPANDEX", "紧身弹性 (Spandex)", "贴身抗拉伸面料，适合紧身衣/连衣裙上身"),
        ("SILK", "真丝轻盈 (Silk)", "轻薄柔顺易飘动，适合纱裙/礼服裙摆"),
        ("CUSTOM", "自定义面料", "手动填写克重、拉伸与抗弯参数"),
    ),
    "normalization_mode": (
        ("DUAL_DOMAIN", "双域解耦 (推荐)", "布料与软体分别归一化，防止软体质量淹没布料梯度"),
        ("UNIFIED", "统一归一化 (对比用)", "所有顶点共用单组统计量（仅用于 A/B 测试）"),
        ("PER_CAGE", "逐笼归一化", "布料共享一域，每个软体笼独立计算梯度统计与步长"),
    ),
    "pin_mode": (
        ("OFF", "关闭", "沿用原附着目标"),
        ("AUDIT", "仅检查", "记录附着冲突，沿用原目标"),
        ("CORRECT", "限幅修正", "按邻近表面修正小冲突，无法安全修正时停止"),
        ("RIGID_KABSCH", "刚体拟合 (Kabsch)", "把附着点作为一个刚体拟合到移动代理碰撞体上（适合刚性内核）"),
    ),
    "pin_attachment_mode": (
        ("AUTO", "自动 (推荐)", "跟随全局固定模式"),
        ("TRIANGLE", "三角面附着", "每个固定顶点跟随代理碰撞体上最近的三角面"),
        ("RIGID_KABSCH", "刚体拟合 (Kabsch)", "整组固定顶点作为一个刚体跟随代理碰撞体，不随蒙皮抖动"),
    ),
    "pin_axes": (
        ("XYZ", "全部轴 (XYZ)", "固定顶点在三个世界轴上都被约束"),
        ("Z", "仅垂直 (Z 导轨)", "仅约束竖直方向，布料可沿水平面自由滑动（垂直导轨）"),
        ("XY", "仅水平 (XY 平面)", "仅约束水平面，布料可沿竖直方向自由滑动"),
        ("X", "仅 X 轴", "仅约束世界 X 轴"),
        ("Y", "仅 Y 轴", "仅约束世界 Y 轴"),
    ),
    "ui_mode": (
        ("EXPRESS", "简易", "精简 4 步向导模式：隐藏专家参数，自动固定衣服、一键修复问题并导出视频"),
        ("EXPERT", "专业", "完整专业模式：展开全部碰撞范围、底层物理参数、跨布料缝合与高级控制"),
    ),
    "express_garment_type": (
        ("TOP_STRAPS", "上衣 / 吊带 / 连衣裙", "自动固定肩带与领口附近贴身区域，其余自由晃动"),
        ("STRAPLESS", "抹胸 / 束胸", "自动固定上沿开口边界环，下方自由贴身"),
        ("SKIRT_WAIST", "半裙 / 裤子", "自动固定腰头边界环，裙摆/裤腿自由摆动"),
        ("FREE_SCARF", "自由丝巾 / 披风 (不固定)", "不设固定点，整块布料完全自由滑落与飘动"),
    ),
    "express_test_motion": (
        ("BOUNCE", "原地轻跳 (看弹跳)", "给角色加 2 次柔和原地弹跳（物体级动画，不挑骨架）"),
        ("TWIST", "左右转身 (看甩动)", "给角色加平滑左右转身（物体级动画，不挑骨架）"),
        ("JOG", "小跑颠簸 (看连续晃动)", "给角色加轻快小跑上下律动（物体级动画，不挑骨架）"),
    ),
    "express_camera_framing": (
        ("FULL", "全身", "自动对准角色全身并留出运动安全边距"),
        ("UPPER", "半身", "对准上半身与衣服互动区域"),
        ("CLOSEUP", "特写", "对准胸腰特写，清晰观察软体与布料贴合"),
    ),
    "live_preview_backend": (
        ("AUTO", "自动选择 (推荐)", "Windows AMD 自动优先 D3D12，NVIDIA/Linux 自动优先 Vulkan，macOS 使用 Metal"),
        ("D3D12", "Direct3D 12 (Windows)", "强制使用 Windows D3D12 WebGPU 后端（AMD RDNA 推荐）"),
        ("VULKAN", "Vulkan", "强制使用 Vulkan WebGPU 后端"),
        ("METAL", "Metal (macOS)", "强制使用 Apple Metal WebGPU 后端"),
        ("MOCK", "CPU 模拟回退 (仅测试)", "纯 CPU 弹性模拟回退，无需 WebGPU 驱动（用于测试或无显卡环境）"),
    ),
    "rigid_accessory_parent": (
        ("CLOTH", "主布料 (Cloth)", "刚性配饰跟随主布料或仿真代理的三角面运动"),
        ("BODY", "身体 (Body)", "刚性配饰跟随角色身体网格的三角面运动"),
    ),
}

_ENUMS_EN: dict[str, tuple[tuple[str, str, str], ...]] = {
    "managed_runtime_profile": (
        ('LIVE_PREVIEW', 'Live Preview', 'Isolated Python 3.12 + WebGPU'),
        ('LOCAL_CUDA', 'Local CUDA', 'Requires separate NVIDIA, upstream NeDO and weight validation'),
        ('LOCAL_AMD_OPENCL', 'Local AMD OpenCL', 'Requires a separately reviewed runtime and LUT'),
        ('LOCAL_CPU', 'Local CPU', 'CPU baseline tools and test dependencies'),
    ),
    "execution_mode": (
        ("GPUDOCK_DIRECT", "Colab Direct (GPUDock)", "One-click Colab GPU solve via local gpudock-core with auto GPU release"),
        ("FOLDER_SYNC", "Sync Folder (Drive / Local)", "Export inbox/outbox bundles to a shared Google Drive or local folder"),
        ("LOCAL_SOLVE", "Local Solve", "Defaults to NVIDIA CUDA; AMD OpenCL Preview requires separate opt-in and verification"),
    ),
    "local_device": (
        ("AUTO", "Auto (Requires NVIDIA CUDA)", "Require local NVIDIA CUDA GPU + NeDO weights; fails fast with Colab hint otherwise"),
        ("CUDA", "Force NVIDIA CUDA GPU", "Require local NVIDIA CUDA GPU acceleration"),
        ("CPU", "Offline Test Only (No Physics)", "CPU cannot run real NeDO physics; use Colab Direct instead"),
        ("AMD_OPENCL", "AMD RX 6650 XT OpenCL Preview (Windows)", "Experimental: opt in, select a reviewed local runtime, and pass the live hardware check. No fallback"),
    ),
    "recess_mode": (
        ("MONOTONIC_REMESH", "Fold-Free Monotonic (Rec.)", "Monotonically flatten recess pocket + 2nd voxel remesh (0 overhang creases)"),
        ("RADIAL_NORMAL", "Legacy Radial Normal", "Direct inward normal displacement (shallow recess only)"),
        ("FOOTPRINT_REMESH", "Soft Footprint (v0.6)", "Same monotonic recess, but only sinks inside the real soft-region footprint; the rest of the body is untouched"),
    ),
    "auto_cage_region": (
        ("BUST_AUTO", "Bust (Auto + Boneless Fallback)", "Auto-detect bust vertex groups (UE4/Rigify/MMD/KKBP/VRoid) or geometric chest domes"),
        ("AUTO_ALL", "Auto All (Bust + Glutes)", "Detect and build Bust + Glutes (if present) with one cumulative fold-free proxy"),
        ("GLUTES_AUTO", "Glutes (Auto L/R)", "Auto-detect left/right glute vertex groups"),
        ("ABDOMEN_AUTO", "Abdomen (Auto / Front Belly)", "Detect abdomen/belly vertex group or geometric front belly anchored to lower spine"),
        ("THIGHS_AUTO", "Thighs (Auto L/R)", "Detect left/right thigh fleshy cushions anchored independently to each thigh bone"),
        ("ARMS_AUTO", "Upper Arms (Auto L/R)", "Detect left/right upper-arm tricep cushions anchored independently to each arm bone"),
        ("FROM_SELECTION", "From Edit Selection (Any Region)", "Build soft cage(s) from Edit-Mode selected faces with per-side bone anchoring"),
        ("CUSTOM", "Custom Vertex Group", "Pick 1 or 2 custom vertex groups on Body Object with per-side bone anchoring"),
    ),
    "proxy_collider_scope": (
        ("FULL_BODY", "Full Body (Default)", "Use entire character body mesh as watertight collider"),
        ("TORSO_AND_ARMS", "Torso & Arms (Fast Upper)", "Crop and cap pelvis-to-shoulders + arms for finer/faster upper-body contact"),
        ("INCLUDE_VGROUP", "Include Selection / VG Only", "Build watertight collider strictly from the selected region or vertex group"),
        ("EXCLUDE_VGROUP", "Exclude Selection / VG", "Build full-body collider minus excluded regions (e.g. hair/head/accessories)"),
        ("HEIGHT_RANGE", "Height Range (Z%)", "Crop collider cleanly between normalized body height Z_min and Z_max"),
    ),
    "auto_cage_preset": (
        ("FIRM_13KPA", "Realistic (13.5 kPa)", "M3-verified realistic bounce without excessive whip"),
        ("MEDIUM_8KPA", "Medium Soft (8 kPa Rec.)", "Softer bounce for gentle motion"),
        ("SOFT_4KPA", "Very Soft (4 kPa)", "Very soft tissue with strong sag and bounce"),
        ("FIRM_15KPA", "Firm Support (15 kPa)", "Subtle firm elastic support"),
        ("CUSTOM", "Custom (Slider)", "Use custom kPa elasticity from the slider below"),
        ("SOFT_2KPA", "Ultra Soft (2 kPa)", "Biomechanical soft adipose range (2 kPa) with pronounced sag and jiggle"),
    ),
    "soft_preset": (
        ("FIRM_13KPA", "Realistic (13.5 kPa)", "M3-verified realistic stiffness (13.5 kPa)"),
        ("MEDIUM_8KPA", "Medium Soft (8 kPa)", "Medium softness (8 kPa)"),
        ("SOFT_4KPA", "Very Soft (4 kPa)", "Very soft tissue (4 kPa)"),
        ("FIRM_15KPA", "Firm Support (15 kPa)", "Firm support (15 kPa)"),
        ("CUSTOM", "Custom Physics", "Manually set Young's modulus and density"),
        ("SOFT_2KPA", "Ultra Soft (2 kPa)", "Ultra-soft adipose tissue (2 kPa)"),
    ),
    "tissue_preset": (
        ("UNIFORM", "Uniform", "Homogeneous single-stiffness tissue (v0.6 default, 100% legacy compatible)"),
        ("NATURAL_SOFT", "Natural Soft", "Gentle layered softness with compliant surface and smooth chest-wall transition"),
        ("ANATOMICAL_LAYERED", "Anatomical Layered", "Four-field anatomical layering (base, subcutaneous fat, inner core, upper support)"),
        ("ATHLETIC_FIRM", "Athletic Firm", "Firmer inner core and upper suspension support with subtle surface compliance"),
    ),
    "cloth_preset": (
        ("COTTON", "Cotton (Everyday)", "Balanced drape and stiffness"),
        ("SPANDEX", "Spandex (Tight Elastic)", "High stretch resistance for form-fitting garments"),
        ("SILK", "Silk (Light Flowing)", "Lightweight low-bending drape for dresses/skirts"),
        ("CUSTOM", "Custom Fabric", "Manually set density, stretch, and bending"),
    ),
    "normalization_mode": (
        ("DUAL_DOMAIN", "Dual-Domain (Rec.)", "Independent cloth & soft-body normalization sharing one 110K checkpoint"),
        ("UNIFIED", "Unified (A/B Only)", "Single global normalization across all vertices"),
        ("PER_CAGE", "Per cage", "One optimizer domain for cloth and one per soft cage"),
    ),
    "pin_mode": (
        ("OFF", "Off", "Use original attachment targets"),
        ("AUDIT", "Audit only", "Report conflicts and keep original targets"),
        ("CORRECT", "Limited correction", "Correct small conflicts and stop on unsafe corrections"),
        ("RIGID_KABSCH", "Rigid fit (Kabsch)", "Fit pinned vertices to the moving proxy as one rigid body (for rigid cores)"),
    ),
    "pin_attachment_mode": (
        ("AUTO", "Auto (Recommended)", "Follow Global Pin Mode"),
        ("TRIANGLE", "Triangle", "Each pinned vertex follows its nearest triangle on the proxy collider"),
        ("RIGID_KABSCH", "Rigid fit (Kabsch)", "The whole pinned set follows the proxy collider as one rigid body, without skin jitter"),
    ),
    "pin_axes": (
        ("XYZ", "All axes (XYZ)", "Pinned vertices are constrained on all three world axes"),
        ("Z", "Vertical only (Z rail)", "Constrain height only; cloth can slide horizontally (vertical guide rail)"),
        ("XY", "Horizontal only (XY plane)", "Constrain the horizontal plane only; cloth can move vertically"),
        ("X", "X only", "Constrain world X only"),
        ("Y", "Y only", "Constrain world Y only"),
    ),
    "ui_mode": (
        ("EXPRESS", "Easy", "Guided 4-step Easy Mode: hides jargon, auto-pins garments, 1-click fixes & MP4 export"),
        ("EXPERT", "Pro", "Full Pro Mode: all collider scopes, solver parameters, cross-stitches & advanced controls"),
    ),
    "express_garment_type": (
        ("TOP_STRAPS", "Top / Straps / Dress", "Auto-pin shoulder & collar band near body; lower garment moves freely"),
        ("STRAPLESS", "Strapless / Bandeau", "Auto-pin upper opening boundary loop"),
        ("SKIRT_WAIST", "Skirt / Pants", "Auto-pin waist boundary loop so hem flows freely"),
        ("FREE_SCARF", "Free Scarf / Cape (No Pin)", "0-pin fully free cloth drape & drop"),
    ),
    "express_test_motion": (
        ("BOUNCE", "Gentle Hop", "2 gentle vertical hops (object-level animation, works on any rig)"),
        ("TWIST", "Left-Right Turn", "Smooth torso turn left and right (works on any rig)"),
        ("JOG", "Light Jog Bounce", "Rhythmic light jog bounce (works on any rig)"),
    ),
    "express_camera_framing": (
        ("FULL", "Full Body", "Auto-frame entire character with motion margin"),
        ("UPPER", "Upper Body", "Frame upper body & garment interaction"),
        ("CLOSEUP", "Close-Up", "Close-up bust/torso framing"),
    ),
    "live_preview_backend": (
        ("AUTO", "Auto (Recommended)", "Windows AMD prefers D3D12, NVIDIA/Linux prefers Vulkan, macOS uses Metal"),
        ("D3D12", "Direct3D 12 (Windows)", "Force Windows D3D12 WebGPU backend (recommended for AMD RDNA)"),
        ("VULKAN", "Vulkan", "Force Vulkan WebGPU backend"),
        ("METAL", "Metal (macOS)", "Force Apple Metal WebGPU backend"),
        ("MOCK", "CPU Mock Fallback (Test Only)", "Pure-CPU elastic mock fallback without WebGPU driver"),
    ),
    "rigid_accessory_parent": (
        ("CLOTH", "Main Cloth", "Rigid accessory follows the main cloth or simulation proxy triangle frame"),
        ("BODY", "Character Body", "Rigid accessory follows the character body triangle frame"),
    ),
}


def get_enum_items(key: str, context: bpy.types.Context | None) -> tuple[tuple[str, str, str], ...]:
    table = _ENUMS_ZH if get_lang(context) == "ZH" else _ENUMS_EN
    return table[key]


# ---------------------------------------------------------------------------
# UI Text Translations
# ---------------------------------------------------------------------------

_STRINGS: dict[str, tuple[str, str]] = {
    "managed_preference_applied": ("已将通过自检的 Python 路径填入偏好设置。", "Verified Python path applied to Preferences."),
    "managed_online_disabled": ("Blender 已禁用网络访问，未开始下载。可使用离线资源后手动设置已验证的 Python 路径。", "Blender online access is disabled; downloads were not started. Use offline resources and manually set the verified Python path."),
    "managed_refresh": ("刷新安装状态", "Refresh installation status"),
    "managed_backend_hint": ("推荐后端", "Recommended backends"),
    "managed_title": ('一键托管运行环境', 'Managed runtime setup'),
    "managed_detect": ('检测本机硬件', 'Detect local hardware'),
    "managed_detecting": ('正在检测本机硬件…', 'Detecting local hardware…'),
    "managed_probe_failed": ('硬件检测失败，请检查本机设备和驱动。', 'Hardware probe failed; check your devices and drivers.'),
    "managed_recommended": ('推荐配置', 'Recommended profiles'),
    "managed_uv_missing": ('未找到 uv。请安装受信 uv 后重新检测。', 'uv was not found. Install trusted uv and detect again.'),
    "managed_present": ('已找到 Python（尚未验证依赖）', 'Python found (dependencies not verified)'),
    "managed_detect_hint": ('点击检测查看硬件推荐（仅本地检测）。', 'Detect to see recommendations (local inspection only).'),
    "managed_profile": ('配置档', 'Profile'),
    "managed_root": ('自定义安装目录（可留空）', 'Custom install root (optional)'),
    "managed_overwrite": ('验证成功后替换已有 Python 路径', 'Replace existing Python path after verification'),
    "managed_lut": ('已审查的 LUT 目录（可选）', 'Reviewed LUT directory (optional)'),
    "managed_confirm_hint": ('安装须明确确认，可能联网下载；不会污染 Blender 自带 Python。', 'Installation needs explicit consent and may download packages; Blender Python is unchanged.'),
    "managed_solver_hint": ('CPU/CUDA/OpenCL 仍需按后端指引核验 NeDO、权重/运行时，不会自动切换后端。', 'CPU/CUDA/OpenCL require backend readiness checks; the active backend is never changed automatically.'),
    "managed_cancel": ('取消安装', 'Cancel installation'),
    "managed_install": ('安装托管环境…', 'Install managed runtime…'),
    "managed_ipc_failed": ("Blender 无法与新解释器交换预览数据；原路径未改。请检查外部解释器的预览连接，不要放宽系统权限。", "Blender could not exchange preview data with the new interpreter. Your path was kept. Check the external preview connection; do not weaken system permissions."),
    "managed_offline_hint": ('断网时请用可信离线 uv/Python 与轮子，详见状态回执。', 'For offline setup, use trusted local uv/Python and wheels; see the status receipt.'),
    "managed_no_preferences": ('无法读取插件偏好设置。', 'Addon preferences unavailable.'),
    "managed_request_failed": ('托管环境安装未启动，请查看状态。', 'Managed runtime installation not started; see status.'),
    "managed_state_idle": ('尚未安装', 'Idle'),
    "managed_state_queued": ('等待开始', 'Queued'),
    "managed_state_installing": ('正在安装', 'Installing'),
    "managed_state_checking": ('正在自检', 'Checking'),
    "managed_state_succeeded": ('运行环境自检通过', 'Environment self-check passed'),
    "managed_state_failed": ('失败（未替换原 Python 路径）', 'Failed (existing Python path retained)'),
    "managed_state_cancelling": ('正在取消', 'Cancelling'),
    "managed_state_cancelled": ('已取消', 'Cancelled'),
    # key: (ZH, EN)
    "panel_title": ("NeDO 角色软体布料", "NeDO Character Physics"),
    "lang_label": ("界面语言", "Language"),

    # Step 1: Body & Soft-Body
    "sec_1_title": ("1. 角色身体与软体部位", "1. Character & Soft-Body"),
    "body_object": ("角色身体", "Body Mesh"),
    "btn_smart_detect": ("智能识别角色", "Auto-Detect Scene"),
    "auto_region": ("软体部位", "Soft Region"),
    "sel_region_name": ("选区名称", "Region Name"),
    "sel_split_lr": ("跨中线自动拆分为左右", "Auto Split L/R"),
    "btn_build_sel_soft": ("从编辑选区生成软体笼", "Build Soft Cage from Selection"),
    "collider_scope_box": ("碰撞体范围（自动 / 手动选区）", "Collider Range (Auto / Manual Selection)"),
    "collider_scope": ("碰撞范围", "Collider Scope"),
    "collider_vg": ("范围顶点组", "Scope VG"),
    "collider_z_min": ("高度下限", "Z Min"),
    "collider_z_max": ("高度上限", "Z Max"),
    "collider_offset_mm": ("表面偏置 (mm)", "Surface Offset (mm)"),
    "btn_edit_body": ("编辑选区", "Edit Body"),
    "btn_exit_edit": ("完成选区", "Done Edit"),
    "btn_sel_include": ("仅选中区域参与碰撞", "Selected Area Only"),
    "btn_sel_exclude": ("排除选中区域碰撞", "Exclude Selected Area"),
    "btn_sel_recess": ("让选中区域向内凹陷", "Recess Selected Area"),
    "btn_sel_clear": ("恢复默认全身碰撞", "Reset to Full Body"),
    "collider_adv_title": ("高级：自定义碰撞体范围", "Advanced: Custom Collider Range"),
    "collider_adv_custom_tag": ("已自定义", "Custom"),
    "btn_collider_paint": ("开始绘制碰撞区域", "Paint Collider Region"),
    "btn_refine_soft": ("微调当前软体范围", "Refine Active Soft Region"),
    "btn_refine_soft_one": ("微调：{region}范围", "Refine: {region}"),
    "btn_refine_soft_multi": ("微调：{region}", "Refine: {region}"),
    "region_fam_bust": ("胸部", "Bust"),
    "region_fam_glutes": ("臀部", "Glutes"),
    "region_fam_thigh": ("大腿", "Thigh"),
    "region_fam_upperarm": ("上臂", "Upper Arm"),
    "region_fam_abdomen": ("腹部", "Abdomen"),
    "btn_apply_soft_sel": ("应用并更新软体笼", "Apply & Update Soft Cages"),
    "btn_cancel_edit": ("取消退出", "Cancel"),
    "btn_exit_edit_plain": ("退出编辑", "Exit Edit Mode"),
    "sel_toolbar_refine": ("正在微调 · {region} 软体范围", "Refining · {region} Soft Region"),
    "sel_refine_orange_hint": (
        "橙色选中面 = 已载入的自动范围，直接涂抹或擦除微调即可",
        "Orange faces = loaded auto region; paint or erase directly",
    ),
    "sel_toolbar_soft_new": ("正在绘制软体选区", "Painting Soft-Body Region"),
    "sel_toolbar_collider": ("正在绘制碰撞体范围", "Painting Collider Region"),
    "sel_toolbar_manual": ("身体编辑模式 · 刷选工具", "Body Edit Mode · Paint Tools"),
    "sel_faces_ready": ("已选 {n} 个面（可应用）", "Selected: {n} faces (ready)"),
    "sel_faces_need": ("已选 {n} 个面（请涂抹目标区域）", "Selected: {n} faces (paint target area)"),
    "sel_all_selected_warn": (
        "当前已全选，加选画笔不会有变化 — 请先「清空选区」或切「橡皮擦」",
        "Whole mesh selected — Paint (+) has no effect. Click Clear or switch to Eraser (-).",
    ),
    "sel_brush_shortcut_hint": ("左键拖动涂抹 · Ctrl+左键临时擦除", "LMB drag to paint · Ctrl+LMB quick erase"),
    "vg_l": ("主/左顶点组", "VG (L / Primary)"),
    "vg_r": ("右顶点组(可选)", "VG (R Optional)"),
    "custom_body_required": ("自定义选区需先明确指定身体网格", "Assign the intended Body Mesh before choosing a custom region."),
    "soft_stiffness": ("软硬弹性", "Stiffness"),
    "soft_kpa_slider": ("软硬刚度 (kPa，越小越软)", "Stiffness (kPa, lower=softer)"),
    "soft_kpa_hint": ("2-4 kPa 偏软弹性，6-8 kPa 紧实自然", "2-4 kPa soft jiggle, 6-8 kPa natural firm"),
    "btn_auto_build": ("一键生成软体笼与碰撞体", "Auto-Build Soft Cages & Proxy"),
    "btn_toggle_helpers": ("显示/隐藏软体笼与代理", "Show/Hide Cages & Proxy"),
    "btn_toggle_soft_cages": ("软体笼 (紫)", "Soft Cages (Purple)"),
    "btn_toggle_proxy": ("碰撞代理 (青)", "Body Proxy (Cyan)"),
    "helper_vis_legend": ("紫色=局部软体笼 · 青色=全身碰撞代理", "Purple = Soft Cages · Cyan = Body Proxy"),
    "btn_paint_select": ("进入刷选", "Paint Select"),
    "btn_clear_selection": ("清空选区", "Clear Selection"),
    "btn_brush_add": ("加选画笔 (+)", "Paint (+)"),
    "btn_brush_sub": ("橡皮擦 (-)", "Eraser (-)"),
    "sel_brush_radius": ("笔刷大小", "Brush Radius"),
    "btn_mirror_sel": ("左右镜像补齐", "Mirror L/R"),
    "btn_load_soft_sel": ("载入现有软体微调", "Load Soft Region to Edit"),
    "status_details": ("完整信息", "Full message"),
    "sel_stale": (
        "检测到旧选区（{n} 个顶点），点「进入刷选」将自动清空重选。",
        "Existing selection ({n} vertices). Paint Select clears it so you can start fresh.",
    ),
    "sel_guide_1": ("① 左键累加涂选（松开再涂不丢失），可切「橡皮擦」取消", "1. Drag to ADD faces (keeps prior strokes) or switch to Eraser (-)"),
    "sel_guide_2": ("② 可只涂一侧点「左右镜像补齐」，选好点生成软体笼", "2. Paint one side & click Mirror L/R, then Build Soft Cage"),
    "sel_count_ready": ("已选 {n} 个顶点（可生成）", "Selected: {n} verts (ready)"),
    "sel_count_need": ("已选 {n} 个顶点（需至少 12 个）", "Selected: {n} verts (need >= 12)"),
    "proxy_ready": ("碰撞代理已就绪", "Proxy Ready"),
    "proxy_missing": ("尚未生成碰撞代理（点下方一键生成）", "No proxy yet (click Auto-Build below)"),
    "soft_list_label": ("已配置软体区域", "Active Soft Regions"),
    "no_soft_hint": (
        "不需软体可跳过，直接在下方高级中仅生成碰撞代理",
        "Optional: for cloth-only scenes, generate Proxy Collider under Advanced below",
    ),
    "soft_preset": ("软硬手感", "Softness"),
    "soft_damping": ("软体阻尼 (防乱颤)", "Soft Damping"),
    "soft_mirror_sync": ("左右对称同步修改", "Mirror L/R Changes"),
    "soft_young": ("杨氏模量 (Pa)", "Young's Modulus (Pa)"),
    "soft_density": ("体积密度 (kg/m³)", "Density (kg/m^3)"),
    "soft_cage": ("软体笼物体", "Soft Cage"),
    "soft_pin": ("背面固定组", "Cage Pin VG"),
    "soft_target_body": ("回挂目标身体", "Target Body"),
    "soft_target_vg": ("表面融合权重", "Target Skin VG"),

    # Advanced Setup foldout
    "adv_setup": ("高级：碰撞体与软体细节", "Advanced: Proxy & Cage Details"),
    "proxy_collider": ("代理碰撞体", "Proxy Collider"),
    "proxy_voxel": ("代理精度 (m)", "Proxy Voxel (m)"),
    "recess_mode": ("内缩算法", "Recess Mode"),
    "recess_vg": ("内缩顶点组", "Recess VG"),
    "recess_depth": ("内缩深度 (m)", "Recess Depth (m)"),
    "btn_gen_proxy": ("仅生成/重建代理碰撞体", "Generate Proxy Only"),
    "cage_voxel": ("软体笼精度 (m)", "Cage Voxel (m)"),
    "rebuild_proxy": ("建笼时同步重建防折叠代理", "Rebuild Fold-Free Proxy"),

    # Step 2: Cloth Garments
    "sec_2_title": ("2. 服装布料", "2. Cloth Garments"),
    "cloth_obj": ("服装物体", "Garment Mesh"),
    "cloth_preset": ("面料手感", "Fabric Preset"),
    "cloth_pin": ("固定顶点组(可选)", "Pin Group (Opt.)"),
    "cloth_pin_release": ("释放帧 (-1不放)", "Release Frame (-1=Keep)"),
    "cloth_density": ("面密度 (kg/m²)", "Density (kg/m^2)"),
    "cloth_stretch": ("抗拉伸倍率", "Stretch Scale"),
    "cloth_bend": ("抗弯刚度 ke", "Bending ke"),
    "btn_clear_pen": ("一键消除布料初始穿模", "Clear Cloth Rest Penetration"),
    "btn_repair_cloth": ("修复非流形接缝", "Repair Non-Manifold Seams"),
    "unassigned": ("<未指定>", "<Unassigned>"),
    "no_cage": ("<无笼>", "<No Cage>"),

    # Step 3: Frame Range & Compute
    "sec_3_title": ("3. 帧范围与算力后端", "3. Frame Range & Compute"),
    "frame_start": ("起始帧", "Start"),
    "frame_end": ("结束帧", "End"),
    "btn_sync_frames": ("同步场景帧", "Sync Scene Frames"),
    "exec_mode": ("运行方式", "Mode"),
    "btn_check_gd": ("检测连接", "Check GPUDock"),
    "btn_release_gd": ("紧急释放显卡", "Release GPU"),
    "btn_check_local": ("检测本地环境", "Check Local Env"),
    "btn_check_amd": ("检测 AMD OpenCL 预览硬件", "Check AMD OpenCL Preview"),
    "amd_opencl_autobind": ("验证的 AMD 结果会自动回绑。本场景有已完成的验证记录后，可重挂其缓存。", "Verified AMD results bind automatically. This scene can rebind caches after a verified completion."),
    "amd_norm_changed_during_export": (
        "导出过程中 AMD 设置已变更。请重新提交。",
        "AMD settings changed during export. Submit again.",
    ),
    "amd_opencl_hint": ("仅验证 Windows x64 的 RX 6650 XT；不会回退", "Windows x64 RX 6650 XT only; no fallback"),
    "local_device_lbl": ("计算设备", "Local Device"),
    "gpu_order_lbl": ("显卡队列", "GPU Order"),
    "sync_dir": ("同步目录", "Sync Folder"),

    # Advanced Solver foldout
    "adv_solver": ("高级：解算精度与缓存", "Advanced: Solver & Cache"),
    "substeps": ("每帧子步数", "Substeps / Frame"),
    "preroll": ("静息预卷 (秒)", "Pre-Roll (s)"),
    "iterations": ("优化迭代次数", "Iterations"),
    "opt_mode": ("优化器模式", "Optimizer Mode"),
    "friction": ("全局摩擦力", "Global Friction"),
    "poisson": ("软体泊松比", "Soft Poisson"),
    "global_damping": ("全局速度阻尼", "Global Damping"),
    "shrink_ratio": ("收缩后长度比例", "Final length ratio"),
    "shrink_start_frame": ("收缩起始帧", "Contraction start"),
    "shrink_end_frame": ("收缩结束帧", "Contraction end"),
    "shrink_group": ("周向坐标顶点组", "Material U group"),
    "seam_group_a": ("缝线 A 顶点组", "Seam A group"),
    "seam_group_b": ("缝线 B 顶点组", "Seam B group"),
    "seam_open_frame": ("开缝帧（-1 保持闭合）", "Open seam (-1 keeps closed)"),
    "sparse_target_transfer": ("稀疏传输（仅同机回导）", "Sparse transfer (same computer)"),
    "fixed_baseline": ("固定基准网格", "Reuse fixed mesh baseline"),
    "fixed_baseline_path": ("上次基准包（首次留空）", "Previous baseline (optional)"),
    "cage_diagnostics": ("逐笼诊断与失稳保护", "Per-cage diagnostic guard"),
    "relative_damping": ("软体相对刚体运动阻尼", "Rigid-frame soft damping"),
    "short_tet_contact_filter": ("过滤短四面体内对角", "Filter short tet diagonals"),
    "pin_mode": ("动态附着", "Dynamic attachments"),
    "stitch_stiffness": ("缝线刚度", "Stitch stiffness"),
    "ground_enabled": ("地面接触", "Ground contact"),
    "ground_z": ("地面高度 Z", "Ground Z"),
    "ground_friction": ("地面摩擦", "Ground friction"),
    "body_rad": ("身体碰撞厚度 (m)", "Body Contact (m)"),
    "cloth_rad": ("布料碰撞厚度 (m)", "Cloth Contact (m)"),
    "clear_gap": ("初始推离间隙 (mm)", "Clearance Gap (mm)"),
    "cache_dir": ("本地缓存目录", "Local Cache Dir"),

    # Step 4: Solve & Playback
    "sec_4_title": ("4. 开始解算与回放", "4. Solve & Playback"),
    "btn_solve_colab": ("一键云端解算 (Colab)", "Solve on Colab (GPUDock)"),
    "btn_solve_local": ("开始本地 CUDA 显卡解算", "Solve Locally (NVIDIA CUDA)"),
    "btn_solve_amd": ("开始 AMD OpenCL 预览解算", "Solve (AMD OpenCL Preview)"),
    "local_cuda_req_hint": ("真实物理需 NVIDIA CUDA 显卡，无 N 卡请切 Colab 直连", "Real NeDO physics requires NVIDIA CUDA — use Colab Direct"),
    "btn_solve_sync": ("导出并等待解算", "Solve with NeDO"),
    "btn_cancel": ("取消", "Cancel"),
    "btn_preflight": ("导出前体检", "Pre-Flight"),
    "btn_import": ("手动导入", "Import"),
    "btn_rebind_amd": ("重挂已验证的 AMD 缓存", "Rebind Verified AMD Caches"),
    "btn_clear_cache": ("清除缓存", "Clear"),
    "btn_export_abc": ("导出 Alembic (.abc)", "Export Alembic (.abc)"),
    "btn_export_usd": ("导出 USD (.usd)", "Export USD (.usd)"),
    "soft_amplitude": ("软体回放幅度", "Soft-Body Amplitude"),
    "preflight_lbl": ("体检结果", "Pre-Flight"),
    "job_lbl": ("当前任务", "Job"),
    "status_lbl": ("状态", "Status"),
    "progress_lbl": ("进度", "Progress"),

    # Preferences
    "pref_local_box": ("本地解算设备与 NVIDIA CUDA 设置", "Local Device & NVIDIA CUDA Settings"),
    "pref_local_py": ("本地 Python 路径", "Local Python"),
    "pref_local_device": ("计算设备", "Compute Device"),
    "pref_amd_box": ("实验性 AMD OpenCL 预览（默认关闭）", "Experimental AMD OpenCL Preview (Off by Default)"),
    "pref_amd_enable": ("启用 AMD OpenCL 预览", "Enable AMD OpenCL Preview"),
    "pref_amd_python": ("AMD OpenCL 预览 Python", "AMD OpenCL Preview Python"),
    "pref_amd_experimental_normalization": (
        "允许双域或统一模式（实验）", "Allow Dual-Domain / Unified (Experimental)",
    ),
    "pref_amd_experimental_normalization_hint": (
        "仍需硬件检查，不会自动回退。",
        "Hardware check still required. No fallback.",
    ),
    "pref_amd_config": ("AMD OpenCL 预览运行配置 JSON", "AMD OpenCL Preview Runtime JSON"),
    "pref_amd_trusted": ("只使用已审查的本地运行环境。不会自动安装。", "Use only a reviewed local runtime. Nothing is installed automatically."),
    "pref_gd_box": ("GPUDock 云端直连设置（通常留空自动识别）", "GPUDock Direct Colab (Auto-Detected if Blank)"),
    "pref_sync_box": ("同步目录模式设置（可选）", "Folder Sync Mode (Optional)"),
    "pref_gd_py": ("GPUDock Python 路径", "GPUDock Python"),
    "pref_repo": ("NeDO 仓库目录", "NeDO Repo Folder"),
    "pref_gpu_order": ("显卡申请顺序", "Colab GPU Priority"),
    "pref_retry": ("排队重试间隔 (秒)", "Queue Retry (s)"),
    "pref_wait": ("最长排队等待 (分)", "Max Wait (min)"),
    "pref_total_timeout": ("最长解算超时 (分)", "Solve Timeout (min)"),
    "pref_default_sync": ("默认同步目录", "Default Sync Dir"),

    # v0.6.0: soft cages / cloth pins
    "soft_gravity_scale": ("静置重力比例 (0=无下垂)", "Gravity Scale (0 = no sag)"),
    "soft_pin_attachment": ("固定附着方式", "Pin Attachment"),
    "cloth_pin_stiffness": ("固定刚度 (0=硬固定)", "Pin Stiffness (0 = hard)"),
    "cloth_pin_axes": ("固定约束轴", "Pin Axes"),
    "btn_sync_rigid_cores": ("同步刚性内核到身体与代理", "Sync Rigid Cores (Body + Proxy)"),

    # v0.7.0: anatomical layered soft tissue
    "tissue_preset": ("组织分布", "Tissue Distribution"),
    "adv_tissue": ("高级组织微调", "Advanced Tissue"),
    "tissue_surface_softness": ("表层柔软度", "Surface Softness"),
    "tissue_core_firmness": ("核心紧实度", "Core Firmness"),
    "tissue_upper_support": ("上部悬韧带支撑", "Upper Support"),

    # v0.7.0: M2 Live Viewport Preview (WebGPU / tinyNeDO v2)
    "pref_live_box": ("实时视口预览 GPU（WebGPU / tinyNeDO v2）", "Live Viewport Preview GPU (WebGPU / tinyNeDO v2)"),
    "pref_live_py": ("实时预览 Python 路径", "Live Preview Python"),
    "pref_live_backend": ("实时预览图形后端", "Live Preview Backend"),
    "btn_check_live_env": ("检测实时预览 GPU", "Check Live Preview GPU"),
    "btn_live_start": ("▶ 实时预览", "▶ Live Preview"),
    "btn_live_stop": ("■ 停止预览", "■ Stop Preview"),
    "btn_live_reset": ("重置", "Reset"),
    "live_preview_label": ("视口实时预览", "Live Viewport Preview"),
    "live_preview_no_soft_hint": ("请先生成软体笼以启用实时预览", "Build soft-body cages first to enable Live Preview"),
    "live_preview_transport_normals": ("实验性自定义法线随动", "Transport authored normals (experimental)"),
    "live_preview_auto_stop_hint": (
        "点击编辑、准备、导入或导出将自动退出实时预览",
        "Edit, prepare, import, or export actions will auto-stop Live Preview",
    ),
    "live_sync_lbl": ("热同步", "Sync"),

    # v0.6.0: solver
    "draft_mode": ("快速预览模式 (3-4 分钟)", "Draft Preview (fast)"),
    "deep_preflight": ("深度本地体检 (5 项检查)", "Deep Local Pre-Flight (5 gates)"),
    "cross_stitch_label": ("跨布料缝合", "Cross-Cloth Stitches"),
    "cross_stitch_hint": ("先在「服装布料」中添加至少两件布料", "Add at least two garments in Cloth Garments first"),
    "cross_stitch_cloth_a": ("布料 A 序号", "Cloth A #"),
    "cross_stitch_cloth_b": ("布料 B 序号", "Cloth B #"),
    "cross_stitch_vg_a": ("布料 A 顶点组", "Cloth A VG"),
    "cross_stitch_vg_b": ("布料 B 顶点组", "Cloth B VG"),
    "cross_stitch_break": ("断开帧 (-1 保持闭合)", "Break Frame (-1 = keep)"),
    "cross_stitch_stiffness": ("缝合刚度", "Stitch Stiffness"),
    "use_post_release_friction": ("释放后切换摩擦", "Staged Post-Release Friction"),
    "post_release_friction": ("释放后摩擦系数", "Post-Release Friction"),
    "post_release_frame": ("切换帧 (-1 自动)", "Switch Frame (-1 = auto)"),
    "colab_resilience_label": ("Colab 连接与复用", "Colab Resilience & Reuse"),
    "max_reconnects": ("断线重连次数", "WebSocket Reconnects"),
    "keep_remote_runtime": ("解算后保持 Colab 运行时", "Keep Colab Runtime Warm"),
    "reuse_remote_runtime": ("复用运行时名称", "Reuse Runtime Name"),
    "colab_warm_ready": ("已保存运行时（未检查在线状态）", "Saved runtime (availability not checked)"),
    "btn_clear_reuse_runtime": ("清空", "Clear"),

    # Express Easy Mode & One-Click Ergonomics
    "exp_sec_1": ("① 角色与测试动作", "1. Character & Motion"),
    "exp_sec_2": ("② 软体手感与衣服固定", "2. Softness & Clothes"),
    "exp_sec_3": ("③ 检查与开始解算", "3. Check & Solve"),
    "exp_sec_4": ("④ 预览与一键导出视频", "4. Preview & Export Video"),
    "btn_exp_detect": ("自动识别角色和衣服", "Auto-Detect Character & Clothes"),
    "btn_exp_motion": ("加测试动作", "Add Test Motion"),
    "btn_exp_clear_motion": ("清除测试动作", "Clear Motion"),
    "btn_exp_prepare": ("一键准备角色与衣服", "One-Click Prepare All"),
    "btn_exp_autopin": ("自动固定衣服", "Auto-Pin"),
    "btn_exp_pin_more": ("多钉一点", "+More"),
    "btn_exp_pin_less": ("少钉一点", "-Less"),
    "btn_exp_clear_pin_vis": ("关闭红/橙高亮", "Hide Pin Preview"),
    "btn_exp_camera": ("切镜头", "Frame"),
    "btn_exp_mp4": ("一键导出 MP4 视频", "Export Preview MP4"),
    "exp_garment_type": ("衣服类型", "Garment Type"),
    "exp_pin_expand": ("固定范围", "Pin Width"),
    "exp_pin_hint": ("橙色=跟随身体，灰色=自由飘动", "Orange = pinned to body, Gray = free"),
    "exp_issues_title": ("发现问题（可点下方一键修复）", "Issues Found (Click Fix)"),
    "exp_issues_manual_title": ("发现问题（请按提示处理）", "Issues Found"),
    "exp_warnings_title": ("提示信息（不影响解算，无需修复）", "Notes (Safe to Solve)"),
    "btn_open_gpu_prefs": ("显卡设置", "GPU Setup"),
    "btn_exp_soft_only": ("仅模拟软体（跳过脏衣服）", "Soft-Body Only (Skip Cloth)"),
    "btn_exp_split_cloth": ("拆分衣服部件", "Split Cloth Parts"),
    "exp_triage_title": ("衣服可模拟性评估", "Garment Suitability"),
    "amd_expired_hint": ("请先点上方「检查 AMD OpenCL 预览」通过验证再解算", "Click 'Check AMD OpenCL Preview' above before solving"),
    "pref_amd_select_hint": ("请同时将上方「计算设备」选为「AMD OpenCL 预览」才会生效", "Also set Compute Device above to 'AMD OpenCL Preview'"),
    "exp_all_clear": ("检查全部通过，可以直接解算", "All checks passed — ready to solve"),
    "exp_more_export": ("更多导出 / 缓存操作", "More Export & Cache"),
    "btn_fix": ("一键修复", "Auto-Fix"),
    "fix_sync_frames": ("同步帧范围", "Sync Frames"),
    "fix_reset_contact": ("恢复碰撞厚度", "Reset Contact"),
    "fix_iterations": ("修复迭代次数", "Fix Iterations"),
    "fix_build_proxy": ("一键生成代理", "Build Proxy"),
    "fix_move_mod": ("调整修改器顺序", "Reorder Mod"),
    "fix_scale": ("自动校正身高", "Fix Scale"),
    "fix_repair_cloth": ("修复衣服接缝", "Repair Seams"),
    "fix_bind_cloth": ("自动绑骨架跟随", "Auto-Bind Rig"),
    "fix_amd_per_cage": ("切为逐笼归一化", "Use Per-Cage"),
    "fix_amd_per_cage_stale": (
        "当前不需切换为每笼一域。请重新运行预检。",
        "Per-Cage is not required here. Run Pre-Flight Check again.",
    ),
    "fix_proxy_visibility": ("修复代理可见性", "Fix Proxy Visibility"),
    "issue_AMD_BROADPHASE_EXCEEDED": ("AMD 宽相候选对超限", "AMD broad-phase candidate capacity exceeded"),
    "issue_AMD_BROADPHASE_NEAR_LIMIT": ("AMD 宽相接近容量上限", "AMD broad-phase capacity near limit"),
    "issue_AMD_BROADPHASE_PENDING": ("正在计算 AMD 宽相预算，暂不可提交", "Checking AMD pair budget; submission blocked until complete"),
    "issue_AMD_BROADPHASE_FAILED": ("未能验证 AMD 宽相预算", "Could not validate the AMD pair budget"),
    "issue_CLOTH_PROXY_RECEIPT_MISMATCH": ("仿真代理凭据不匹配（请撤销代理和跟随）", "Simulation proxy receipt mismatch (restore garment source)"),
    "btn_build_cloth_proxy": ("建立低模仿真代理", "Build simulation proxy"),
    "btn_bind_cloth_followers": ("绑定服装跟随件", "Bind garment followers"),
    "btn_restore_cloth_source": ("撤销代理和跟随", "Restore garment source"),
    "cloth_follower_drawer": ("代理与随动高级参数", "Proxy & Follower Options"),
    "broadphase_pair_capacity": ("宽相容量请求（受设备预算限制）", "Broadphase capacity request (device-limited)"),
    "broadphase_component_filter": ("实时部件包围盒前置筛选（不关闭碰撞）", "Live component bounds filter (keeps all possible collisions)"),
    "soft_pinch_recovery": ("局部夹死有界恢复（可有残余穿透）", "Bounded local pinch recovery (may retain penetration)"),
    "pinch_receipt": ("局部恢复帧数 / 最大残余穿透 mm", "Local recovery frames / max residual penetration mm"),
    "pinch_fuse": ("夹死恢复已熔断", "Pinch recovery fuse triggered"),
    "dense_dance_preset": ("长舞蹈：请求 1048576 对", "Long dance: request 1048576 pairs"),
    "dance_preprocessing": ("舞服预处理（仅作用于模拟代理）", "Dance preprocessing (simulation proxy only)"),
    "dance_preroll": ("静息到首帧预热（帧）", "Rest-to-first-pose pre-roll (frames)"),
    "dance_15": ("舞蹈推荐：15 帧", "Dance preset: 15 frames"),
    "initial_overlap_exemption": ("审计初始自交（分离后恢复碰撞）", "Audit initial self-overlaps (collide after separation)"),
    "strip_inner_shell": ("剥除紧贴内壳", "Strip matching inner shell"),
    "sanitize_topology": ("清洗代理拓扑", "Clean proxy topology"),
    "merge_distance_m": ("代理焊接距离 (m)", "Proxy weld distance (m)"),
    "target_tris": ("代理三角面预算", "Proxy triangle budget"),
    "auto_clearance_mm": ("代理推离净空 (mm)", "Proxy clearance push-out (mm)"),
    "clearance_proxy_recheck": ("构建净空代理并深度复查", "Build clearance proxy and recheck"),
    "use_strict_rest_clearance": ("启用严格静息间隙校验", "Strict Rest Clearance Check"),
    "minimum_rest_clearance_mm": ("最小静息间隙 (mm)", "Min Rest Clearance (mm)"),
    "btn_prefill_followers": ("载入检测候选", "Load Detected Candidates"),
    "btn_exp_prefill_followers": ("载入候选并配置", "Load & Configure Candidates"),
    "exp_follower_banner_title": ("检测到可绑定的随动衣物与配饰", "Detected Bindable Followers & Accessories"),
    "exp_follower_banner_summary": (
        "贴身 {skin} · 刚性配饰 {rigid} · 滚边/饰带 {trim}",
        "Skin-conform {skin} · Rigid {rigid} · Trims {trim}",
    ),
    "exp_follower_review_hint": (
        "含 {review} 个待人工确认或脏网格候选（请确认父级或先清理穿插）",
        "{review} candidate(s) need manual review (confirm parent or fix intersections)",
    ),
    "follower_body_override": ("随动身体覆写 (可选)", "Follower Body Override (Optional)"),
    "skin_conform_label": ("贴身随动衣物 (丝袜/紧身件)", "Skin-Conform Garments (Stockings/Socks)"),
    "skin_conform_obj": ("贴身网格", "Skin-Conform Mesh"),
    "rigid_accessory_label": ("刚性配饰 (铃铛/胸针/扣件)", "Rigid Accessories (Bells/Brooches/Clasps)"),
    "rigid_accessory_obj": ("配饰网格", "Accessory Mesh"),
    "rigid_accessory_parent": ("附着父级", "Attach Parent"),
    "rigid_accessory_anchor_vg": ("锚点顶点组 (可选)", "Anchor Vertex Group (Optional)"),
    "follower_ring_names": ("滚边/饰环 (分号分隔)", "Ring Trims (semicolon-separated)"),
    "follower_soft_tie_names": ("身体随动系带 (分号分隔)", "Soft Ties (semicolon-separated)"),
    "soft_tie_anchor_label": ("系带锚点 (扣眼/挂点)", "Soft-Tie Anchors (Eyelets/Attachments)"),
    "soft_tie_obj": ("系带网格", "Soft Tie Mesh"),
    "soft_tie_anchor_obj": ("锚点对象", "Anchor Object"),
    "soft_tie_anchor_vg": ("锚点顶点组 (可选)", "Anchor Vertex Group (Optional)"),
    "follower_anti_poke_group": ("胸颈防穿模顶点组", "Anti-Poke Vertex Group"),
    "follower_clearance_mm": ("局部防穿模间隙 (mm)", "Local Clearance (mm)"),
    "local_smooth_iterations": ("局部平滑迭代次数", "Local Smooth Iterations"),
    "local_smooth_req_hint": (
        "需先指定防穿模顶点组且间隙 > 0 mm 才能启用局部平滑",
        "Requires an anti-poke vertex group and clearance > 0 mm",
    ),
    "follower_allow_visual_self_intersection": (
        "允许已审查的视觉自穿插",
        "Allow Reviewed Visual Self-Intersections",
    ),
    "err_solver_running_follower_edit": (
        "解算器正在运行，暂不可修改随动配置。",
        "Cannot edit follower configuration while the solver is running.",
    ),
    "err_cloth_proxy_readonly": (
        "服装模拟代理处于激活状态（只读）。请先执行「撤销代理和跟随 / 还原服装源网格」(nedo.restore_cloth_sources) 再修改布料。",
        "Cloth simulation proxy is active (read-only). Run Restore Cloth Sources (nedo.restore_cloth_sources) before modifying cloth.",
    ),
    "err_cloth_proxy_readonly_targets": (
        "受管服装代理（{targets}）处于激活状态（只读）。请先执行「撤销代理和跟随 / 还原服装源网格」(nedo.restore_cloth_sources) 再修改。",
        "Owned cloth simulation proxy ({targets}) is active (read-only). Run Restore Cloth Sources (nedo.restore_cloth_sources) before modifying.",
    ),
    "err_solver_running_cloth_edit": (
        "解算器正在运行，请先完成或取消当前解算再修改布料。",
        "Finish or cancel the active solver before modifying cloth.",
    ),
    "preflight_cloth_proxy_readonly_hint": (
        "（当前为受管服装代理，禁止原地自动修复；请先执行「撤销代理和跟随」(nedo.restore_cloth_sources) 还原源网格后再修复）",
        " (owned cloth simulation proxy is read-only; run Restore Cloth Sources (nedo.restore_cloth_sources) before repairing)",
    ),
    "hint_restore_proxy_before_fix": (
        "代理网格处于只读保护态，请先撤销代理和跟随还原源网格后再修复",
        "Proxy mesh is read-only; restore garment source before repairing",
    ),
    "fix_soft_only": ("清空布料及缝合，仅保留软体", "Clear cloth and stitches (soft-body only)"),
    "fix_push_cloth": ("推离软体笼", "Push Outward"),
    "fix_remove_cloth": ("移除冲突衣物", "Remove Conflicting Garment"),
    "fix_manual_pin": ("请手动调整固定组或启用弹性固定", "Adjust manual pin group or enable pin stiffness"),
    "fix_repin": ("重新避笼固定", "Re-Pin Away"),
    "issue_AMD_REQUIRES_PER_CAGE": ("AMD 多软体笼需使用逐笼归一化", "AMD multi-cage requires Per-Cage mode"),
    "issue_PROXY_DIVERGENCE": ("碰撞代理未跟随身体移动", "Proxy collider diverged from body"),
    "issue_CLOTH_INITIAL_OVERLAP": ("已审计的初始交叠对（新交叠不豁免）", "Audited initial overlap pairs (new overlaps not exempt)"),
    "issue_CLOTH_PIN_STAB": ("衣服固定点在运动中刺入软体笼", "Cloth pin stabs into soft cage"),
    "issue_CLOTH_SELF_INTERSECT": ("衣服初始存在大量自穿插（建议仅模拟软体或拆分部件）", "Cloth has rest-pose self-intersections"),
    "issue_CLOTH_CAGE_INTERSECT": ("衣服三角面穿插软体笼", "Cloth triangles intersect soft cage"),
    "issue_FRAME_RANGE_INVALID": ("结束帧小于起始帧", "End frame < start frame"),
    "issue_CONTACT_RADIUS_INVALID": ("碰撞厚度数值无效", "Invalid contact radius"),
    "issue_SOLVER_ITERATIONS_LOW": ("迭代次数低于 30", "Iterations below 30"),
    "issue_NO_SIM_ITEMS": ("尚未添加衣服或软体区", "No cloth or soft body added"),
    "issue_PROXY_MISSING": ("缺少身体碰撞代理", "Proxy collider missing"),
    "issue_PROXY_NOT_WATERTIGHT": ("碰撞代理未封闭水密", "Proxy is not watertight"),
    "issue_PROXY_UNBOUND": ("碰撞代理未绑定到身体", "Proxy deform unbound"),
    "issue_PROXY_TARGET_MISMATCH": ("碰撞代理目标与当前身体不一致", "Proxy target mismatch"),
    "issue_PRE_ARMATURE_TOPO_MOD": ("骨架前存在拓扑修改器", "Topology modifier before Armature"),
    "issue_BODY_SCALE_INVALID": ("角色身高比例异常", "Character height out of range"),
    "issue_BODY_SCALE_NONSTANDARD": ("角色身高偏离常规全身范围", "Non-standard character height"),
    "issue_CLOTH_NON_MANIFOLD": ("衣服存在非流形重叠边", "Non-manifold cloth seams"),
    "issue_CLOTH_UNRIGGED_PIN": ("已固定衣服未绑定骨架", "Pinned cloth has no Armature"),
    "issue_CLOTH_PIN_MISSING": ("指定的固定顶点组不存在", "Pin vertex group missing"),
    "issue_CLOTH_PIN_EMPTY": ("固定顶点组权重为空", "Pin vertex group is empty"),
    "issue_BODY_EMPTY": ("角色网格顶点数为 0", "Character mesh has 0 vertices"),
    "issue_MMD_AUTOEXEC_DISABLED": ("未开启自动运行 Python 脚本，建议为 MMD 开启", "Auto Run Python Scripts is off (enable for MMD)"),
    "issue_BODY_SHAPE_KEYS_OVERRIDE": ("软体区形态键由物理缓存接管（其余部位不受影响）", "Shape keys in soft region overridden by cache"),
    "issue_CLOTH_MISSING": ("存在未指定网格的布料槽位", "Cloth slot has no mesh assigned"),
    "issue_CLOTH_EMPTY": ("衣服网格面数为 0", "Cloth mesh has 0 faces"),
    "issue_CLOTH_ALL_DEGENERATE": ("衣服全为零面积退化面", "Cloth has only degenerate faces"),
    "issue_CLOTH_DEGENERATE_FACES": ("含少量零面积面（解算时自动清理）", "Minor degenerate faces (auto-cleaned)"),
    "issue_CLOTH_MODIFIERS_TEMP_DISABLED": ("导出时将临时关闭旧缓存/细分修改器并自动还原", "Existing cache/topo modifiers temp-disabled on export"),
    "issue_SOFT_CAGE_MISSING": ("存在未指定笼体的软体槽位", "Soft-body slot has no cage assigned"),
    "issue_SOFT_CAGE_NOT_WATERTIGHT": ("软体笼网格未封闭水密", "Soft-body cage is not watertight"),
    "issue_SOFT_PIN_MISSING": ("软体笼缺少固定顶点组", "Soft cage missing pin vertex group"),
    "issue_SOFT_PIN_EMPTY": ("软体笼固定顶点组为空", "Soft cage pin vertex group is empty"),
    "issue_SOFT_TARGET_MISSING": ("软体槽位未指定目标身体", "Soft slot missing target body"),
    "issue_SOFT_TARGET_VG_MISSING": ("软体目标身体缺少对应顶点组", "Soft target body missing vertex group"),
    "issue_SOFT_TARGET_VG_EMPTY": ("软体目标顶点组权重为空", "Soft target vertex group is empty"),
    "issue_SOLVER_SETTING_INVALID": ("解算器高级参数无效", "Invalid solver parameter"),
    "issue_SOLVER_SETTING_WARNING": ("解算参数提示（详见状态报告）", "Solver parameter notice"),
    "issue_DEEP_SKIPPED": ("已跳过深度体检（请先修复错误）", "Deep pre-flight skipped until errors fixed"),
    "issue_DEEP_PREFLIGHT_ERROR": ("深度体检发现错误", "Deep pre-flight error"),
    "issue_DEEP_PREFLIGHT_WARNING": ("深度体检提示", "Deep pre-flight warning"),
    "issue_DEEP_PREFLIGHT_FAILED": ("深度体检运行异常", "Deep pre-flight failed to run"),
    "issue_EXPRESS_PREPARE_ERROR": ("一键准备部分步骤失败", "One-Click Prepare step failed"),
}


_ZH_STATUS_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^Check AMD OpenCL Preview before submitting\.$"), "提交前请先检测 AMD OpenCL 预览环境。"),
    (re.compile(r"^AMD OpenCL Preview is off\..*$"), "AMD OpenCL 预览已关闭，请在 NeDO 插件偏好设置中启用。"),
    (re.compile(r"^AMD OpenCL Preview is unavailable on this platform.*$"), "AMD OpenCL 预览仅支持 Windows x64。"),
    (re.compile(r"^Choose the reviewed AMD Python.*$"), "请在 NeDO 插件偏好设置中选择已审核的 AMD Python 和运行时 JSON 文件。"),
    (re.compile(r"^Checking (?:real AMD hardware and runtime|AMD OpenCL Preview).*$"), "正在检测 AMD 显卡和 OpenCL 运行环境…"),
    (re.compile(r"^Preview probe passed: (AMD .+? \(OpenCL\))\. No solve submitted\.$"), r"\1 检测通过，尚未提交解算。"),
    (re.compile(r"^(AMD .+? \(OpenCL\)) ready.*$"), r"\1 已就绪。"),
    (re.compile(r"^AMD OpenCL Preview check timed out\..*$"), "AMD OpenCL 预览检测超时，未提交解算。"),
    (re.compile(r"^AMD OpenCL Preview check failed:\s*(.+)$"), r"AMD OpenCL 预览检测失败：\1"),
    (re.compile(r"^AMD OpenCL Preview (?:is )?unavailable[.:]?\s*(.*)$"), r"AMD OpenCL 预览不可用。\1"),
    (re.compile(r"^An AMD OpenCL Preview check is already running\.$"), "AMD OpenCL 预览检测正在进行。"),
    (re.compile(r"^AMD OpenCL Preview configuration check .+$"), "AMD OpenCL 预览配置缺失、已更改或不受信任。"),
    (re.compile(r"^AMD OpenCL Preview did not verify .+$"), "所选 RX 6650 XT 与运行环境未通过验证。"),
    (re.compile(r"^AMD OpenCL Preview runtime or configuration changed.*$"), "AMD OpenCL 运行环境或配置已更改，请重新检测。"),
    (re.compile(r"^Choose the reviewed AMD runtime's python.exe.*$"), "请选择已审核的 AMD 运行环境中的 python.exe，避免使用别名或包装程序。"),
    (re.compile(r"^Choose a reviewed AMD OpenCL Preview .json .+$"), "请选择已审核的 AMD OpenCL 预览 JSON 配置文件。"),
    (re.compile(r"^Choose an absolute local (.+?) path .+$"), r"请为 \1 选择本地绝对路径，不能使用相对路径或网络路径。"),
    (re.compile(r"^The AMD OpenCL Preview (.+?) must be a local file\.$"), r"AMD OpenCL 预览的 \1 必须是本地文件。"),
    (re.compile(r"^The AMD OpenCL Preview runtime JSON is empty or too large\.$"), "AMD OpenCL 运行时 JSON 文件为空或过大。"),
    (re.compile(r"^The installed AMD OpenCL Preview launcher must .+$"), "AMD OpenCL 预览启动器必须位于本扩展内。"),
    (re.compile(r"^This extension does not include the AMD OpenCL Preview launcher\.$"), "本扩展缺少 AMD OpenCL 预览启动器。"),
    (re.compile(r"^The installed AMD OpenCL source manifest must .+$"), "AMD OpenCL 源文件清单必须位于本扩展内。"),
    (re.compile(r"^The installed AMD OpenCL source manifest is empty or too large\.$"), "AMD OpenCL 源文件清单为空或过大。"),
    (re.compile(r"^Duplicate field in AMD OpenCL worker response\.$"), "AMD OpenCL 工作进程返回了重复字段。"),
    (re.compile(r"^Nonfinite value in AMD OpenCL worker response\.$"), "AMD OpenCL 工作进程返回了非有限数值。"),
    (re.compile(r"^AMD OpenCL worker response must be an object\.$"), "AMD OpenCL 工作进程必须返回 JSON 对象。"),
    (re.compile(r"^AMD OpenCL Preview launcher did not return .+$"), "AMD OpenCL 预览启动器未返回预期结果。"),
    (re.compile(r"^AMD OpenCL job identity .+$"), "AMD OpenCL 任务标识无效或已过期。"),
    (re.compile(r"^AMD OpenCL Preview requires .+$"), "请使用本次导出的本地任务输入和输出目录。"),
    (re.compile(r"^AMD OpenCL Preview log path .+$"), "AMD OpenCL 预览日志路径超出了本地工作目录。"),
    (re.compile(r"^AMD OpenCL Preview blocked:\s*(.+)$"), r"AMD OpenCL 预览已阻止提交：\1"),
    (re.compile(r"^AMD OpenCL Preview requested \((.+)\).+$"), r"已请求 AMD OpenCL 预览（\1），正在验证工作进程。"),
    (re.compile(r"^Idle$"), "空闲"),
    (re.compile(r"^Colab GPU released; saved warm runtime cleared$"), "已释放 Colab 显卡，并清空已保存的暖机名称"),
    (
        re.compile(r"^Cleared saved warm runtime; next solve will allocate a fresh GPU$"),
        "已清空暖机复用名称，下次提交将重新申请 GPU",
    ),
    (
        re.compile(r"^Cancelled:\s*(.+?)\s*\|\s*Cleared released warm runtime; next submit will allocate a fresh GPU$"),
        r"已取消：\1 | 已清空失效暖机名称，下次提交将重新申请 GPU",
    ),
    (re.compile(r"^Cancelled$"), "已取消"),
    (re.compile(r"^Cancelled:\s*(.+)$"), r"已取消：\1"),
    (re.compile(r"^Pre-flight:\s*(.+)$"), r"导出体检：\1"),
    (re.compile(r"^OK\s*\((\d+)\s+warning\(s\)\)$"), r"通过（\1 条警告）"),
    (
        re.compile(r"^FAILED\s*\((\d+)\s+error\(s\),\s*(\d+)\s+warning\(s\)\)$"),
        r"未通过（\1 个错误，\2 条警告）",
    ),
    (re.compile(r"^FAILED\s*\((\d+)\s+error\(s\)\)$"), r"未通过（\1 个错误）"),
    (
        re.compile(r"^Done:\s*imported\s+(\d+)\s+cache\(s\)\s*\|\s*Warm GPU kept:\s*(.+)$"),
        r"完成：已导入 \1 个缓存 | 已保留暖机：\2",
    ),
    (re.compile(r"^Done:\s*imported\s+(\d+)\s+cache\(s\)$"), r"完成：已导入 \1 个缓存"),
    (re.compile(r"^Imported\s+(\d+)\s+cache\(s\)$"), r"已导入 \1 个缓存"),
    (re.compile(r"^Cleared\s+(\d+)\s+cache\(s\)$"), r"已清除 \1 个缓存"),
    (re.compile(r"^Exported\s+Alembic:\s*(.+)$"), r"已导出 Alembic：\1"),
    (re.compile(r"^Exported\s+USD:\s*(.+)$"), r"已导出 USD：\1"),
    (re.compile(r"^Alembic\s+export\s+failed:\s*(.+)$"), r"Alembic 导出失败：\1"),
    (re.compile(r"^USD\s+export\s+failed:\s*(.+)$"), r"USD 导出失败：\1"),
    (re.compile(r"^Local\s+CUDA\s+unavailable:\s*(.+)$"), r"本地 CUDA 不可用：\1"),
    (re.compile(r"^Built\s+(\d+)\s+soft cage\(s\)\s*\[anchor:\s*(.+)\]$"), r"已生成 \1 个软体笼 [锚定：\2]"),
    (re.compile(r"^Built\s+(\d+)\s+selection cage\(s\)$"), r"已从选区生成 \1 个软体笼"),
    (re.compile(r"^Proxy created:\s*(.+)$"), r"碰撞代理已生成：\1"),
    (re.compile(r"^Cloth meshes already manifold$"), "布料网格均已流形"),
    (re.compile(r"^Repaired\s+(\d+)\s+seam edge\(s\)\s*\(\+(\d+)v\)$"), r"已修复 \1 条非流形边（+\2 顶点）"),
    (
        re.compile(r"^Cloth clearance:\s*pushed\s+(\d+)v\s*\(min=([\-0-9.]+)mm,\s*pen=(\d+)\)$"),
        r"布料穿模清理：推离 \1 顶点（最小间隙 \2mm，剩余穿模 \3）",
    ),
    (re.compile(r"^Detected body=(.+),\s*soft=(\d+)$"), r"已识别身体=\1，软体区=\2"),
    (re.compile(r"^Test motion:\s*([A-Z]+)\s*\((.+)\)$"), r"已添加测试动作：\1（帧 \2）"),
    (re.compile(r"^Collider\s+([A-Z]+):\s*(.+)$"), r"碰撞体范围 (\1)：\2"),
    (re.compile(r"^Colab Direct\s*\((.+)\)$"), r"Colab 云端直连（\1）"),
    (re.compile(r"^Local Solve\s*\((.+)\)$"), r"本地解算（\1）"),
    (re.compile(r"^Queued\s*\((.+)\)$"), r"已排队（\1）"),
    (re.compile(r"^Resuming\s*\((.+)\)$"), r"正在恢复任务（\1）"),
    (re.compile(r"^Previous session ended — click Import or Solve$"), "上次会话已结束 — 请点击导入或重新解算"),
    (re.compile(r"^Import failed:\s*(.+)$"), r"导入失败：\1"),
    (re.compile(r"^Export failed:\s*(.+)$"), r"导出失败：\1"),
    (re.compile(r"^Auto-build failed:\s*(.+)$"), r"一键建笼失败：\1"),
    (re.compile(r"^Selection cage failed:\s*(.+)$"), r"选区建笼失败：\1"),
    (re.compile(r"^GPUDock launch failed:\s*(.+)$"), r"GPUDock 启动失败：\1"),
    (re.compile(r"^Local solve launch failed:\s*(.+)$"), r"本地解算启动失败：\1"),
    (re.compile(r"^Live Preview Ready:\s*(.+)$"), r"实时预览已就绪：\1"),
    (re.compile(r"^Live Preview unavailable:\s*(.+)$"), r"实时预览不可用：\1"),
    (re.compile(r"^Live Preview check failed:\s*(.+)$"), r"实时预览检测失败：\1"),
    (
        re.compile(r"^Cloth simulation proxy is active \(read-only\)\..*$"),
        "服装模拟代理处于激活状态（只读）。请先执行「撤销代理和跟随 / 还原服装源网格」(nedo.restore_cloth_sources) 再修改布料。",
    ),
    (
        re.compile(r"^Owned cloth simulation proxy \((.+?)\) is active \(read-only\)\..*$"),
        r"受管服装代理（\1）处于激活状态（只读）。请先执行「撤销代理和跟随 / 还原服装源网格」(nedo.restore_cloth_sources) 再修改。",
    ),
    (
        re.compile(r"^Finish or cancel the active solver before modifying cloth\.$"),
        "解算器正在运行，请先完成或取消当前解算再修改布料。",
    ),
    (
        re.compile(r"^Failed:\s*(.+?)\s*\|\s*Cleared unavailable warm runtime \((.+?)\); submit again to allocate a fresh GPU$"),
        r"失败：\1 | 已自动清空失效暖机（\2），下次提交将重新申请 GPU",
    ),
    (
        re.compile(r"^Failed:\s*(.+?)\s*\|\s*Cleared released warm runtime; next submit will allocate a fresh GPU$"),
        r"失败：\1 | 已自动清空已释放暖机，下次提交将重新申请 GPU",
    ),
    (re.compile(r"^Failed:\s*(.+)$"), r"失败：\1"),
)


def localize_runtime_text(context: bpy.types.Context | None, text: str) -> str:
    """Translate standard runtime status / preflight summaries into Chinese when ZH is active."""
    raw = str(text or "")
    if not raw or get_lang(context) != "ZH":
        return raw
    out = raw
    for pat, repl in _ZH_STATUS_PATTERNS:
        new_out, count = pat.subn(repl, out)
        if count > 0:
            out = new_out
            # Allow nested "Pre-flight: OK (...)" / "Pre-flight: FAILED (...)" to translate both prefix and body
            for prefix in ("导出体检：", "AMD OpenCL 预览检测失败：", "AMD OpenCL 预览已阻止提交：", "失败："):
                if out.startswith(prefix):
                    return prefix + localize_runtime_text(context, out[len(prefix):])
            return out
    return out


def tr(context: bpy.types.Context | None, key: str) -> str:
    """Translate a UI string key into the active language ('ZH' or 'EN')."""
    pair = _STRINGS.get(key)
    if pair is None:
        return key
    return pair[0] if get_lang(context) == "ZH" else pair[1]
