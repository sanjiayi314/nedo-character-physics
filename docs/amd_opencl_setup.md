# AMD OpenCL preview setup (Windows x64)

The preview is opt-in. It runs the resident solver on the installed AMD OpenCL
driver and uses a dedicated Python environment for CPU host work. It needs no CUDA SDK,
NVIDIA driver, NVRTC, ZLUDA, or precompiled PTX. Use the
[AMD driver for your GPU](https://www.amd.com/en/support/download/drivers.html);
not every AMD card or driver is qualified. Ordinary CPU, NVIDIA CUDA, and
GPUDock setups do not need these instructions.

Use short local paths for the Blender profile and job cache on Windows. This
experimental route requires at least eight points in each learned-optimizer
domain: the cloth and each cage for per-cage mode, cloth and all soft-body
vertices for a mixed dual-domain solve, or all vertices for unified mode.
Smaller domains fail explicitly rather than silently changing arithmetic.

> **Tested configuration:** Windows 10 x64 build 19045, AMD Radeon
> RX 6650 XT (gfx1032), AMD display driver 32.0.21045.16010, and
> conda-forge CPython 3.12.5. Blender 5.4 Alpha was used for the installed
> add-on check. Other configurations have not been qualified. Python 3.11.9
> is for offline table generation only. If the device check fails, do not
> enable this backend or modify system DLLs.

Keep dependencies, model weights, lookup files, and caches outside the add-on
and Blender. Nothing below is bundled or installed automatically. Use a
private runtime, not a system Python or Blender's Python. The legacy numeric
pins are for this backend only: do not give this runtime untrusted Python
source or a different checkpoint.

## 1. Prepare the worker Python 3.12.5 and its CPU dependencies

Run the OpenCL solver with a dedicated **conda-forge CPython 3.12.5 x64**
interpreter. The Windows process also hosts CPU-only PyTorch and Warp. Use
`-I -S -B` when bringing up the worker yourself: ordinary site directories
and `PYTHONPATH` are not part of this lane. The tested CPU-only Python 3.11.9
setup is useful **only** for generating the tables in step 4, not for
starting the OpenCL worker.

Create a new prefix, never modify Miniforge's base environment. Pin the
[official conda-forge Python archive](https://conda.anaconda.org/conda-forge/win-64/python-3.12.5-h889d299_0_cpython.conda):
`python-3.12.5-h889d299_0_cpython.conda`, SHA-256
`4cef304eb8877fd3094c14b57097ccc1b817b4afbf2223dd45d2b61e44064740`.
This is distinct from a Python.org NuGet interpreter. Do not substitute a
different interpreter/driver combination without verifying it.

~~~powershell
$workerPrefix = 'C:\NeDOExternal\worker312'
conda create --prefix $workerPrefix --override-channels --strict-channel-priority --no-default-packages -c conda-forge 'python=3.12.5=h889d299_0_cpython' 'pip'
if ($LASTEXITCODE -ne 0) { throw 'Could not create the worker Python prefix' }
$py = Join-Path $workerPrefix 'python.exe'
$record = Get-Content -Raw -LiteralPath (Join-Path $workerPrefix 'conda-meta\python-3.12.5-h889d299_0_cpython.json') | ConvertFrom-Json
if ($record.sha256 -ne '4cef304eb8877fd3094c14b57097ccc1b817b4afbf2223dd45d2b61e44064740') { throw 'Unexpected worker Python package' }
$workerSite = 'C:\NeDOExternal\worker-packages'
& $py -I -B -m pip --isolated install --target $workerSite --index-url https://pypi.org/simple --require-hashes --only-binary=:all: --no-deps --no-compile -r .\docs\amd_opencl_worker-win-cp312.txt
if ($LASTEXITCODE -ne 0) { throw 'Locked CPU dependencies failed' }
~~~

Run this from the add-on source checkout, and choose a fresh `$workerSite`.
The [runtime lock](./amd_opencl_worker-win-cp312.txt) pins PyTorch's official
**CPU-only** wheel and every supporting package. The worker must see the
externally supplied package directory explicitly, rather than inheriting
packages from Blender or a different environment.

| Publisher file | SHA-256 |
| --- | --- |
| [torch-2.2.1+cpu-cp312-cp312-win_amd64.whl](https://download.pytorch.org/whl/cpu/torch/) | `039128fcb5548122465b15f679b8831c47d14f0d6c28c1f1b631f8019c104720` |
| [numpy-1.26.4-cp312-cp312-win_amd64.whl](https://pypi.org/project/numpy/1.26.4/#files) | `08beddf13648eb95f8d867350f6a018a4be2e5ad54c8d8caed89ebca558b2818` |
| [scipy-1.14.1-cp312-cp312-win_amd64.whl](https://pypi.org/project/scipy/1.14.1/#files) | `2ff38e22128e6c03ff73b6bb0f85f897d2362f8c052e3b8ad00532198fbdae3f` |
| [trimesh-5.1.0-py3-none-any.whl](https://pypi.org/project/trimesh/5.1.0/#files) | `0fa85d1d131e321b683c00747c20090200b92071298b905ea588f609eb204c89` |
| [PyYAML-6.0.2-cp312-cp312-win_amd64.whl](https://pypi.org/project/PyYAML/6.0.2/#files) | `7e7401d0de89a9a855c839bc697c079a4af81cf878373abd7dc625847d25cbd8` |
## 2. Install the exact CPU-only Warp in a separate prefix

Use the conda-forge
[`warp-lang-1.18.0-cpu_py312h9d924d1_0.conda`](https://conda.anaconda.org/conda-forge/win-64/warp-lang-1.18.0-cpu_py312h9d924d1_0.conda)
package (31,475,852 bytes, SHA-256
`864e49e72030b5b84691490ac0ee910748e91ab45bf0855c02344ddee376a330`).
Unlike plain `pip install warp-lang` on Windows or the default Conda variant,
this particular CPU build does not use CUDA. The package and its licenses
remain external; don't copy its binaries into the add-on.

~~~powershell
$warpPrefix = 'C:\NeDOExternal\warp-cpu312'
conda create --prefix $warpPrefix --override-channels --strict-channel-priority --no-default-packages -c conda-forge 'python=3.12' 'warp-lang=1.18.0=cpu_py312h9d924d1_0'
if ($LASTEXITCODE -ne 0) { throw 'Could not create the new CPU Warp prefix' }
$record = Get-Content -Raw -LiteralPath (Join-Path $warpPrefix 'conda-meta\warp-lang-1.18.0-cpu_py312h9d924d1_0.json') | ConvertFrom-Json
if ($record.sha256 -ne '864e49e72030b5b84691490ac0ee910748e91ab45bf0855c02344ddee376a330') { throw 'Unexpected CPU Warp package' }
$warpSite = Join-Path $warpPrefix 'Lib\site-packages'
$pin = @{
    'warp.dll' = 'c06cc6ec715840f60fa9ece4466f9d3e213d3dbb71833372eaf7fe3a47cbb9fa'
    'warp-clang.dll' = '205f3d37da1e90a6fd50c77841a66019d6b7fef3f59e05d9570f8eeac24a9afd'
}
foreach ($name in $pin.Keys) {
    $dll = Join-Path $warpSite ('warp\bin\' + $name)
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $dll).Hash -ne $pin[$name]) { throw "Unexpected DLL: $name" }
}
~~~

[Conda creates](https://docs.conda.io/projects/conda/en/stable/commands/create.html)
this prefix with its external Windows runtime packages; don't use an existing
environment. It is separate from the dedicated CPU Torch interpreter in step 1.
`warp_site` means the exact verified site directory, not a CUDA wheel location.
For a CPU-only bootstrap check, evaluate the compiled flag and device list:

~~~powershell
$warpCache = 'C:\NeDOExternal\warp-cache'
& $py -I -S -B -c "import ctypes,pathlib,sys; p=pathlib.Path(sys.argv[1]); d=ctypes.CDLL(str(p/'warp'/'bin'/'warp.dll'),winmode=0x1100); assert d.wp_is_cuda_enabled()==0 and d.wp_is_mathdx_enabled()==0; sys.path[:0]=[str(p),sys.argv[3]]; import torch,numpy,warp; assert torch.__version__=='2.2.1+cpu' and torch.version.cuda is None and torch.version.hip is None and numpy.__version__=='1.26.4'; assert warp.__version__=='1.18.0'; warp.config.kernel_cache_dir=sys.argv[2]; warp.init(); assert [x.alias for x in warp.get_devices()]==['cpu']" $warpSite $warpCache $workerSite
if ($LASTEXITCODE -ne 0) { throw 'CPU Warp verification failed' }
~~~

Maintainers: an [explicit upstream source build](https://github.com/NVIDIA/warp/blob/v1.18.0/build_lib.py)
uses `--no-cuda --standalone --no-use-libmathdx` with a compatible LLVM SDK.
That is a separate build with different binary hashes, not a substitute for
this pin. A GPU hidden from a CUDA-enabled build is also not equivalent.

## 3. Get the public NeDO checkout and weights

Use [the official NeDO source](https://github.com/zhojyu/nedo/tree/50b39c715a5ccbe2599a58eaea6a425e58de780c)
at commit `50b39c715a5ccbe2599a58eaea6a425e58de780c`:

~~~powershell
git clone https://github.com/zhojyu/nedo.git C:\NeDOExternal\nedo-upstream
git -C C:\NeDOExternal\nedo-upstream checkout --detach 50b39c715a5ccbe2599a58eaea6a425e58de780c
git -C C:\NeDOExternal\nedo-upstream rev-parse HEAD
Get-FileHash -Algorithm SHA256 -LiteralPath C:\NeDOExternal\nedo-upstream\checkpoints\2026-12-05.pt
~~~

The upstream [`checkpoints/2026-12-05.pt`](https://github.com/zhojyu/nedo/blob/50b39c715a5ccbe2599a58eaea6a425e58de780c/checkpoints/2026-12-05.pt)
must be 462,235 bytes, SHA-256
`2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`.
The preview reads the pinned source and weights, not the upstream CUDA training
stack. Do not install the upstream training environment to perform this setup.

## 4. Generate and verify the external tables

The public source-only generator uses a separate dedicated **CPU CPython
3.11.9**, and never starts OpenCL. You can skip generation if you have
already generated the four files with this exact procedure and can verify
them. **Do not select this interpreter as the solver worker.**

Extract the official [PSF Python 3.11.9 x64 NuGet standalone package](https://www.nuget.org/packages/python/3.11.9)
in a new directory after checking `python.3.11.9.nupkg` SHA-256
`9283876d58c017e0e846f95b490da3bca0fc0a6ee1134b2870677cfb7eec3c67`.
From `amd_opencl/cpu_oracle` in the public source checkout:

~~~powershell
$oraclePy = 'C:\NeDOExternal\oracle311\tools\python.exe'
& $oraclePy -I -B -m pip --isolated install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: --no-deps --no-compile -r .\requirements-win-cp311.txt
if ($LASTEXITCODE -ne 0) { throw 'Locked CPU oracle dependencies failed' }
& $oraclePy -B -s .\build_luts.py fingerprint
& $oraclePy -B -s .\build_luts.py build C:\NeDOExternal\lookup
& $oraclePy -B -s .\build_luts.py verify C:\NeDOExternal\lookup
~~~
The output directory must be new for `build`. Generation needs no GPU, model,
or network after setup. Keep the following four files outside the add-on.
Stop if your CPU/math build produces different bytes; do not edit the pins.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `TanhCore221R01.u32` | 1,024,860 | `445915cd5f7755afd4e4336bfae60907fd06a5165c948813bd26da2a28c12a49` |
| `ExpCore221R01.u32` | 32,460,096 | `c026ec8f0a50eda09e8faf2b67af99e879985d59cfff7f26108cefb2dc3c499d` |
| `Sqrt221R01.bin` | 4,194,304 | `c0774fdb84709da8592ae26734d7a9efc3dc55ae0d2fe57e1ff8af75698a4110` |
| `atan2f_public_table.json` | 6,453 | `5530e538c50e1f9f063a08e116aa5d08329a9978dcde9f4df08fc518574b8677` |

## 5. Connect the external runtime

Save a JSON config outside the source directory. Use your real absolute paths
instead of the examples. Windows forward slashes avoid JSON escaping.

~~~json
{
  "schema": "nedo-amd-opencl-config-1",
  "upstream_root": "C:/NeDOExternal/nedo-upstream",
  "weights": "C:/NeDOExternal/nedo-upstream/checkpoints/2026-12-05.pt",
  "lut_dir": "C:/NeDOExternal/lookup",
  "warp_site": "C:/NeDOExternal/warp-cpu312/Lib/site-packages",
  "python_extra_sites": ["C:/NeDOExternal/worker-packages"]
}
~~~

`upstream_root` contains the `nedo` package; it is not the package itself.
`python_extra_sites` is explicit for this setup. When a trusted alternative launcher
has already loaded the verified dependencies at startup it may be empty. If you installed any
elsewhere, list only those exact verified sites; do not grant access to arbitrary environments.

Select the external Python executable and config file in the add-on
preferences. Use AMD OpenCL only after the explicit device check succeeds.
If it fails, correct the reported dependency or driver issue before solving.
The CPU bootstrap and table checks above do not qualify GPU performance,
simulation quality, or Blender rendering.

## 6. Use the v0.7.0 preview features

A test profile is recommended before replacing an existing installation. Install
the extension ZIP from disk, choose **AMD OpenCL Preview** and the reviewed
external interpreter/config in the add-on preferences, and run **Check AMD
Hardware**. The extension has the same Blender ID as earlier releases. For
multi-cage dual-domain or unified normalization explicitly enable **Allow
Dual-Domain / Unified (Experimental)** in add-on preferences, select your
optimizer mode, then recheck hardware. Per-cage remains the safe default for
automatic preparation when this option is off. Ground/friction, compliant
cloth-pin stiffness and axes, and soft cage gravity retain their existing
Blender controls. Ground contact affects free cloth, not the soft cages.
Disable Ground Contact before submitting a Soft-Body Only solve.
Soft-body attachment motion is separate from the special
stitch-input format below.

**Manual rebind.** After a normal local AMD job completes and Blender records its
verified result, save the scene. With the same Blender user profile and original
input, result and local PC2 files, **Rebind Verified AMD Caches** can restore a
missing binding without a solve. Existing working bindings are left alone.
This will not vouch for old uncertified outputs, re-create deleted/altered PC2
files, reuse a stale target topology/vertex-group/frame mapping, or transfer a
verification ticket across user profiles.

**Curated special stitch / body attachment CLI.** This is a separate trusted
work-order path, not an option exposed by the Blender exporter. An otherwise
valid manifest-verified job with the schema defined in
[the parser](../nedo_hybrid/native_attachment_input.py) requires the explicit
worker flag `--experimental-native-stitch-attachments`. Targets are evaluated
from the authored body triangles at each substep. Ordinary cloth seams do
not require the flag. Keep the work order in a trusted local directory; this is an opt-in testing format with deliberately bounded topology, frame counts and source sizes, not a general importer for third-party bundles. Only the supported curated input subset is accepted; in
particular do not combine it with native checkpoints. The normal strict initial
intersection and ordered-contact checks still apply.

**CLI pause/resume.** Use the same job inbox and unchanged inputs/build, weights,
configuration and GPU. Run the native worker with a fresh job outbox, unique
launch nonce and pinned config hash as usual. To stop after a complete output
frame, add `--pause-after N --checkpoint-out NEW.NPZ`. Choose a new local path
outside the inbox and outbox. A successful pause reports the checkpoint SHA-256
and publishes no PC2 or completion marker. Verify the SHA-256 from the trusted
pause output, then launch another worker with a different fresh outbox and nonce
and `--resume-checkpoint CHECKPOINT.NPZ --expect-checkpoint-sha256 HEX`. Keep
`--acceptance-frame-state` and experimental normalization options identical
across segments if originally used. Only the final completed run produces
bindable PC2 files. A pause is not a completed Blender task.

## 7. What was actually tested

| Path | Short fixture evidence |
| --- | --- |
| Z / XY compliant pins and per-cage gravity | Three Windows RX 6650 XT work orders (pin axes and timed releases, gravity factors 0.29 and 0.73, and the combined case). 12 PC2 files and 12 full frame-state files matched CPU references byte-for-byte. |
| Ground and friction | Two same-input arms (positive and zero friction), with ground contact and other forces active, matched CPU references in eight PC2 and eight frame-state files. Ground contact was observed in solved frames; this fixture did not exercise cloth pressing back on a cage resting on the floor. |
| Moving spring attachment | Two stitch rows and four changing body targets, 240 resident sparse stitch iterations. Two PC2 and five full frame states matched the same input on CPU. |
| Native checkpoint | Independent four-frame two-cloth/two-cage dual-domain CLI runs: continuous, paused at frame 2, and resumed in a fresh process. Final four PC2 and four frame states matched byte-for-byte. The sample tests pin releases, not a long active-contact sequence. |
| Blender registration, solve and manual rebind | Separate private Blender 5.4 profiles for dual and unified normalization. Ordinary AMD submit and automatic initial binding succeeded. In a fresh Blender process one known binding was removed and manually restored without a worker launch. All four caches evaluated consistently, with zero observed vertex error after rebind. |

These are limited numerical and workflow checks on the configuration above.
No benchmark speed guarantee, general GPU-vendor or OS support, production scene
coverage, or all-feature combination claim is made. Do not overwrite your only
working configuration or rely on this experimental route for critical jobs.
