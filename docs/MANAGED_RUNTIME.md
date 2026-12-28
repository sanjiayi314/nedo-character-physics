# Managed local runtime / 托管本机运行时

This is a feature of the animation-studio development branch. Installing or enabling the Blender add-on does **not** install Python packages or download weights. Choose only the profile you need in **Edit → Preferences → Add-ons → NeDO**. **Detect** reads local hardware; **Install** is a separate, explicit action.

这是动画工作分支的功能。启用插件不会安装任何依赖或下载模型。在 **编辑 → 偏好设置 → 插件 → NeDO** 查看硬件建议，选择一个配置档，再明确点击安装。探测到显卡不等于对应后端已经能烘焙。

| Profile | What it prepares / 用途 | What it does not prove / 仍须确认 |
|---|---|---|
| LIVE_PREVIEW | Python 3.12 + wgpu, NumPy, SciPy，外部实时预览 | Actual adapter and driver are checked when starting preview. 显卡驱动是否能工作仍须启动预览确认。 |
| LOCAL_CPU | NumPy/SciPy CPU base，CPU 基础工具 | Not a substitute for a full learned NeDO solve; experimental CPU needs a trusted checkout, weights, Torch and other worker dependencies. 不代表完整 CPU 求解链就绪。 |
| LOCAL_CUDA | NumPy/SciPy + Warp，CUDA 基础环境 | Production baking also needs a supported NVIDIA GPU/driver, compatible Torch/CUDA/Triton, upstream code and weights. 不是自动取得授权模型或 CUDA 驱动。 |
| LOCAL_AMD_OPENCL | NumPy/SciPy + PyOpenCL，独立本机环境 | The native backend still enforces its [audited runtime and LUT checks](amd_opencl_setup.md). 不会跳过已审查的 CPython 3.12.5、驱动、LUT、模型与原生闭包检查。 |

**Location and existing settings / 路径与手动设置。** The default managed root is `%LOCALAPPDATA%\nedo_runtime` on Windows or `~/.local/share/nedo_runtime` on Linux/macOS. Each profile gets its own directory. For a custom root choose a private, writable local folder, not Blender, an existing virtual environment or a shared project. The installer checks the new interpreter before offering it to the corresponding preference; existing nonempty paths are preserved unless overwrite is explicitly selected. 安装与 Blender 自带 Python 和用户 Miniforge 隔离；不要把已有项目、Python 或虚拟环境当作安装位置。

**Offline / 无网络。** If uv is not installed, obtain a trusted uv executable through your normal software installation process. The add-on does not run a remote installer for you. If offline, use an already provisioned external interpreter and set its path manually, or prepare a private environment from trusted Python and wheels on an authorized machine. Inspect the reported stage and redacted error before retrying. 不要为排除代理/证书问题关闭 TLS 校验，也不要把口令粘进诊断日志。

**Live Preview IPC / 实时预览进程通信。** Preview requires more than importing wgpu: Blender and the external interpreter must be able to read and write the same temporary shared-memory buffer. Setup checks this before saving the preview interpreter path. If the OS denies the round trip, installation is not marked ready, and the previous preference is left in place. 看见显卡型号或成功导入 wgpu 不能证明 Blender ↔ 外部 Python 通道可用；如被操作系统拒绝，请记录失败阶段，不要放宽系统权限。该检查不代表已完成真实动画烘焙。

**Automation / 自动化。** Use the API catalog (`describe_capabilities()`) for the exact signatures of `detect_gpu_hardware`, `install_managed_runtime`, `get_managed_runtime_status` and `cancel_managed_runtime_install`. Starting installation requires explicit authorization. Poll the status until the self-check finishes; queuing an install does not mean it succeeded. 取消仅针对本次安装，不会终止其他 Python 或 Blender 任务。
