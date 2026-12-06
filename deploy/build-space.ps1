# Assembles deploy\dist\space : a folder you push to a (PRIVATE) Hugging Face Space. Run from the repo root:  .\deploy\build-space.ps1
# -ModelsDir (optional, default = <repo>\models) lets you build from, or test the checks against, another models folder.
param([string]$ModelsDir = "", [switch]$NoSubtype)   # -NoSubtype: leave the CT subtype head out even if it exists (the app then shows no subtype hint)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $PSScriptRoot "dist\space"
$models = if ($ModelsDir) { $ModelsDir } else { Join-Path $root "models" }
# OPTIONAL CT subtype head (schema 1.6): shipped only when BOTH files exist; exactly one of them is an error.
$subtype = "dino_subtype_ct.npz","dino_subtype_ct.json"
# Single files the backend needs (ct_window_probe.* = the CT window check: without it the detector would answer mediastinal slices as if they were lung-window ones). The OLD CT artifacts (model_ct.pt, labels_ct.json, ood_ct.npz) are deliberately NOT shipped.
$need = "dino_head_ct.npz","dino_head_ct.json","ct_window_probe.npz","ct_window_probe.json","input_limits.json","model_hist.pt","labels_hist.json","ood_hist.npz"
# Files the pinned DINOv2 snapshot must contain
$encoder = "config.json","preprocessor_config.json","model.safetensors","README.md","PINNED_REVISION.txt"
$missing = @()
foreach ($f in $need) { if (-not (Test-Path (Join-Path $models $f))) { $missing += "models\$f" } }
foreach ($f in $encoder) { if (-not (Test-Path (Join-Path $models "dinov2-base\$f"))) { $missing += "models\dinov2-base\$f" } }
if ($missing.Count -gt 0) {
    throw ("Missing required files, refusing to build (never deploy without every model and guard file):`n  " + ($missing -join "`n  ") +
           "`nSee models\README.md for where each file comes from.")
}
$subPresent = if ($NoSubtype) { @() } else { @($subtype | Where-Object { Test-Path (Join-Path $models $_) }) }
if ($subPresent.Count -eq 1) {
    throw ("Only one of the two subtype files exists (found: models\" + $subPresent[0] + "). Provide BOTH dino_subtype_ct.npz and dino_subtype_ct.json, or neither. Refusing to build.")
}
$subtypeIncluded = ($subPresent.Count -eq 2)
# Rebuild in place but KEEP the folder's own .git (history, remote, LFS config), so a rebuild is a normal commit + push.
if (Test-Path $out) { Get-ChildItem $out -Force | Where-Object { $_.Name -ne ".git" } | Remove-Item -Recurse -Force }
New-Item -ItemType Directory -Force "$out\models" | Out-Null
Copy-Item "$PSScriptRoot\space\*" $out -Recurse -Force
Copy-Item "$PSScriptRoot\space\.gitattributes" $out -Force
Copy-Item "$root\backend\app" "$out\app" -Recurse -Force
Get-ChildItem "$out\app" -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
Copy-Item "$root\backend\requirements.txt" $out
foreach ($f in $need) { Copy-Item (Join-Path $models $f) "$out\models\$f" }
if ($subtypeIncluded) {
    foreach ($f in $subtype) { Copy-Item (Join-Path $models $f) "$out\models\$f" }
    $meta = [IO.File]::ReadAllText((Join-Path $models "dino_subtype_ct.json"), [Text.Encoding]::UTF8) | ConvertFrom-Json
    $prov = if ($null -ne $meta.provisional) { [string]$meta.provisional } else { "false (key absent)" }
    Write-Host "subtype head: included (provisional=$prov)"
    if ($meta.provisional -eq $true) { Write-Warning "The subtype head is PROVISIONAL (not validated). Replace it with the training\dino_subtype.ipynb export before any use beyond local testing." }
} else {
    Write-Host "subtype head: NOT included, the app will have no CT subtype hint"
}
# encoder snapshot: the whole folder except the huggingface_hub .cache folder
New-Item -ItemType Directory -Force "$out\models\dinov2-base" | Out-Null
Get-ChildItem (Join-Path $models "dinov2-base") -Force | Where-Object { $_.Name -ne ".cache" } |
    ForEach-Object { Copy-Item $_.FullName "$out\models\dinov2-base\$($_.Name)" -Recurse -Force }
$mb = [math]::Round((Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1MB, 1)
Write-Host "Space folder ready: $out (final size $mb MB)"
Get-ChildItem $out -Recurse -File | ForEach-Object { "  {0,10:N1} MB  {1}" -f ($_.Length / 1MB), $_.FullName.Substring($out.Length + 1) }
