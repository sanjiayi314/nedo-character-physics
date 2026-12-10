# Contributing to `nedo-character-physics`

Contributions—bug fixes, solver improvements, Blender UX enhancements, documentation updates, and test coverage—are warmly welcome!

## Prerequisites

- **Python**: `3.11+`
- **Git**
- **Blender** *(for extension & headless integration tests)*: `4.2 LTS` – `5.x`
- **Node.js 20+** *(optional, only if modifying `demo_interactive/`)*

## Development Setup

```bash
git clone https://github.com/sanjiayi314/nedo-character-physics.git
cd nedo-character-physics

# Create and activate a virtual environment
python -m venv .venv

# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# Install editable package with dev dependencies
pip install -e ".[dev]"

# Install CPU-only PyTorch to run the full hybrid solver CPU unit test suite
pip install --index-url https://download.pytorch.org/whl/cpu torch
```

Optional dependency groups in [`pyproject.toml`](pyproject.toml):

- `pip install -e ".[meshing]"` — tetrahedralization backends (`wildmeshing`, `pytetwild`, `trimesh`)
- `pip install -e ".[solver]"` — PyTorch + PyYAML for local GPU/CPU solving

## Running Tests

### 1. Python CPU & Bridge Unit Tests

Run all non-Blender unit tests with strict warnings-as-errors:

```bash
pytest -v -W error --ignore=tests/test_blender_headless.py
```

### 2. Offline Folder-Watcher Smoke Test

```bash
python -m worker.folder_watcher --sync-dir ./tmp_sync --mock-solve --once
```

### 3. Headless Blender Integration Tests

Run the full Blender extension pipeline (auto-cage builder, monotonic proxy, rest penetration clearance, export/import, GPUDock/local execution flows) headlessly:

- **Linux**:
  ```bash
  blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_headless.py
  ```
- **macOS**:
  ```bash
  /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_headless.py
  ```
- **Windows (PowerShell)**:
  ```powershell
  & "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe" --background --factory-startup --python-exit-code 1 --python tests\test_blender_headless.py
  ```

### 4. Procedural Showcase Character Check

Verify the zero-copyright procedural showcase figure and automated NeDO setup end-to-end:

```bash
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/generate_demo_character.py -- \
  --output ./tmp_showcase.blend --run-nedo-setup
```

## Packaging the Standalone Extension

Build the self-contained single-zip release archive (which bundles `nedo_hybrid/` and `worker/` inside `_bundled_runtime/`):

```bash
# Pure-Python archive build
python scripts/build_release.py --output-dir dist

# Build + official Blender extension validate & build
python scripts/build_release.py --output-dir dist --blender /path/to/blender
```

## Architectural & Compliance Rules

1. **Apache-2.0 License Compatibility**: Do **not** introduce AGPL (e.g., TetGen) or GPL-only Python dependencies (e.g., Gmsh) into `nedo_hybrid/` or `worker/`. Add `# SPDX-License-Identifier: Apache-2.0` headers to new source files.
2. **Zero External Dependencies inside `blender_nedo/`**: Keep the Blender add-on strictly compatible with Blender's built-in Python (`stdlib`, `bpy`, `bmesh`, `mathutils`, `numpy`). Heavy compute packages belong in `nedo_hybrid/` or `worker/`.
3. **No Personal Paths or Copyrighted Assets**: Never commit machine-specific paths, `.blend` / `.glb` / `.pc2` binaries, pretrained checkpoints, or third-party character assets.
4. **Bilingual UI Parity**: When adding or changing user-facing Blender N-Panel labels or tooltips, update both English and Simplified Chinese entries in `blender_nedo/i18n.py`.
5. **Blender 4.2 LTS – 5.x Compatibility**: Avoid Blender 5.x-only API calls without graceful fallbacks.

## Pull Request Checklist

- [ ] All CPU and bridge tests pass: `pytest -v -W error --ignore=tests/test_blender_headless.py`
- [ ] Headless Blender integration tests pass on Blender 4.2+ / 5.x (when touching `blender_nedo/`)
- [ ] `python scripts/build_release.py --output-dir dist` succeeds cleanly (when touching packaging or runtime paths)
- [ ] No personal file paths, secrets, checkpoints, or binary 3D assets committed
- [ ] New UI strings include both EN and ZH translations in `blender_nedo/i18n.py`
- [ ] Documentation (`README.md`, `README_CN.md`, `CHANGELOG.md`) updated for user-facing changes
