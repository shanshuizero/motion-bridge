$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$workspace = Split-Path $repo
$engine = Join-Path $PSScriptRoot 'src-tauri/resources/engine'
$assets = Join-Path $engine 'product-assets'
New-Item -ItemType Directory -Force $assets | Out-Null
foreach ($package in 'product','fbxpipe','rig_v2','umf','schema') {
    $source = Join-Path $repo $package
    $destination = Join-Path $engine $package
    robocopy $source $destination /E /XD __pycache__ /XF '*.pyc' /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "Failed to stage $package" }
}
foreach ($name in 'rig.json','unified_biped_reference.fbx','unified_biped_reference_maya_cm.fbx') {
    if (Test-Path -LiteralPath (Join-Path $assets $name)) { continue }
    Copy-Item -LiteralPath (Join-Path $workspace "base_joint/unified_biped_v2/$name") -Destination $assets -Force
}
$standardDir = Join-Path $assets 'base_human_skeleton'
New-Item -ItemType Directory -Force $standardDir | Out-Null
foreach ($name in 'rig.json','standard.json','base_human_skeleton_tpose.fbx','base_human_skeleton_tpose_maya_cm.fbx') {
    Copy-Item -LiteralPath (Join-Path $workspace "base_joint/base_human_skeleton/$name") -Destination $standardDir -Force
}
foreach ($name in 'joint-ranker-quality-v2.npz','orientation-policy-quality-v2.npz') {
    Copy-Item -LiteralPath (Join-Path $workspace "retarget_anims/$name") -Destination $assets -Force
}
if ($env:MOTION_BRIDGE_FORECAST) {
    $forecast = (Resolve-Path -LiteralPath $env:MOTION_BRIDGE_FORECAST).Path
    $runtime = (Resolve-Path -LiteralPath $env:MOTION_BRIDGE_ORT).Path
    $destination = New-Item -ItemType Directory -Force (Join-Path $assets 'motion-forecast')
    foreach ($file in 'forecast-report.json','chain-dynamics.onnx','feature-normalization.npz') {
        Copy-Item -LiteralPath (Join-Path $forecast $file) -Destination $destination.FullName -Force
    }
    robocopy $runtime (Join-Path $assets 'ort-runtime') /E /XD __pycache__ /XF '*.pyc' /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw 'Failed to stage ONNX Runtime CPU' }
}
if ($env:MOTION_BRIDGE_PORTABLE_PYTHON) {
    $python = (Resolve-Path -LiteralPath $env:MOTION_BRIDGE_PORTABLE_PYTHON).Path
    if (!(Test-Path -LiteralPath (Join-Path $python 'python.exe') -PathType Leaf)) {
        throw 'Portable runtime needs python.exe'
    }
    & (Join-Path $python 'python.exe') -s -E -c "import sys, fbx, numpy, pygltflib, importlib.metadata as m; assert sys.version_info[:3] == (3, 10, 20); assert m.version('fbx') == '2020.3.9'; assert numpy.__version__ == '1.26.4'; assert pygltflib.__version__ == '1.16.5'"
    if ($LASTEXITCODE -ne 0) { throw 'Portable Python/FBX runtime validation failed' }
    robocopy $python (Join-Path $engine 'python') /E /XD __pycache__ /XF '*.pyc' /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw 'Failed to stage portable runtime' }
}
exit 0
