param(
    [int]$Port = 5173,
    [switch]$Preview,
    [switch]$NoOpen
)

$ErrorActionPreference = 'Stop'
$DemoDir = $PSScriptRoot
Set-Location -LiteralPath $DemoDir

Write-Host ''
Write-Host '=================================================' -ForegroundColor DarkYellow
Write-Host '  NeDO Interactive Studio - Real-Time 3D Demo' -ForegroundColor Yellow
Write-Host '=================================================' -ForegroundColor DarkYellow

# Verify Node.js & npm
if (-not (Get-Command node -ErrorAction SilentlyContinue) -or -not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Host '[ERROR] Node.js / npm not found on PATH. Please install Node.js 18+ first.' -ForegroundColor Red
    exit 1
}

# Install dependencies automatically if node_modules is missing
if (-not (Test-Path -LiteralPath (Join-Path $DemoDir 'node_modules'))) {
    Write-Host '[INFO] node_modules not found. Installing local dependencies...' -ForegroundColor Cyan
    npm install --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) {
        Write-Host '[ERROR] npm install failed.' -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

# Advisory check for exported GLB & rig metadata
$glbPath = Join-Path $DemoDir 'public\assets\character_demo.glb'
$metaPath = Join-Path $DemoDir 'public\assets\rig_meta.json'
if (-not (Test-Path -LiteralPath $glbPath) -or -not (Test-Path -LiteralPath $metaPath)) {
    Write-Host '[WARN] Demo character assets missing in public\assets\ (expected character_demo.glb + rig_meta.json).' -ForegroundColor Yellow
    Write-Host '       Generate a copyright-free character with ..\scripts\generate_demo_character.py' -ForegroundColor Yellow
    Write-Host '       or pass your own .blend to export_demo_glb.py via Blender first.' -ForegroundColor Yellow
}

if ($Preview) {
    if (-not (Test-Path -LiteralPath (Join-Path $DemoDir 'dist'))) {
        Write-Host '[INFO] Building production bundle...' -ForegroundColor Cyan
        npm run build
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    $previewArgs = @('run', 'preview', '--', '--port', "$Port", '--host', '127.0.0.1')
    if (-not $NoOpen) { $previewArgs += '--open' }
    Write-Host "[INFO] Serving production build on http://127.0.0.1:$Port ..." -ForegroundColor Green
    & npm @previewArgs
    exit $LASTEXITCODE
}

$devArgs = @('run', 'dev', '--', '--port', "$Port", '--host', '127.0.0.1')
if (-not $NoOpen) { $devArgs += '--open' }
Write-Host "[INFO] Starting interactive studio on http://127.0.0.1:$Port ..." -ForegroundColor Green
Write-Host '       Press Ctrl+C to stop the local server.' -ForegroundColor DarkGray
& npm @devArgs
exit $LASTEXITCODE
