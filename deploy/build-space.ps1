# Assembles deploy\dist\space : a folder you push to a (PRIVATE) Hugging Face Space. Run from the repo root:  .\deploy\build-space.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $PSScriptRoot "dist\space"
$models = Join-Path $root "models"
# Single files the backend needs. The OLD CT artifacts (model_ct.pt, labels_ct.json, ood_ct.npz) are deliberately NOT shipped.
$need = "dino_head_ct.npz","dino_head_ct.json","input_limits.json","model_hist.pt","labels_hist.json","ood_hist.npz"
# Files the pinned DINOv2 snapshot must contain
$encoder = "config.json","preprocessor_config.json","model.safetensors","README.md","PINNED_REVISION.txt"
$missing = @()
foreach ($f in $need) { if (-not (Test-Path (Join-Path $models $f))) { $missing += "models\$f" } }
foreach ($f in $encoder) { if (-not (Test-Path (Join-Path $models "dinov2-base\$f"))) { $missing += "models\dinov2-base\$f" } }
if ($missing.Count -gt 0) {
    throw ("Missing required files, refusing to build (never deploy without every model and guard file):`n  " + ($missing -join "`n  ") +
           "`nSee models\README.md for where each file comes from.")
}
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Force "$out\models" | Out-Null
Copy-Item "$PSScriptRoot\space\*" $out -Recurse -Force
Copy-Item "$PSScriptRoot\space\.gitattributes" $out -Force
Copy-Item "$root\backend\app" "$out\app" -Recurse -Force
Get-ChildItem "$out\app" -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
Copy-Item "$root\backend\requirements.txt" $out
foreach ($f in $need) { Copy-Item (Join-Path $models $f) "$out\models\$f" }
# encoder snapshot: the whole folder except the huggingface_hub .cache folder
New-Item -ItemType Directory -Force "$out\models\dinov2-base" | Out-Null
Get-ChildItem (Join-Path $models "dinov2-base") -Force | Where-Object { $_.Name -ne ".cache" } |
    ForEach-Object { Copy-Item $_.FullName "$out\models\dinov2-base\$($_.Name)" -Recurse -Force }
$mb = [math]::Round((Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1MB, 1)
Write-Host "Space folder ready: $out ($mb MB)"
Get-ChildItem $out -Recurse -File | ForEach-Object { "  {0,10:N1} MB  {1}" -f ($_.Length / 1MB), $_.FullName.Substring($out.Length + 1) }
