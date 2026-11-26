# Assembles deploy\dist\space : a folder you push to a (PRIVATE) Hugging Face Space. Run from the repo root:  .\deploy\build-space.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $PSScriptRoot "dist\space"
$need = "model_ct.pt","labels_ct.json","ood_ct.npz","model_hist.pt","labels_hist.json","ood_hist.npz","input_limits.json"
foreach ($f in $need) { if (-not (Test-Path (Join-Path $root "models\$f"))) { throw "models\$f is missing: do not deploy without every guard file" } }
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Force "$out\models" | Out-Null
Copy-Item "$PSScriptRoot\space\*" $out -Recurse -Force
Copy-Item "$PSScriptRoot\space\.gitattributes" $out -Force
Copy-Item "$root\backend\app" "$out\app" -Recurse -Force
Get-ChildItem "$out\app" -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
Copy-Item "$root\backend\requirements.txt" $out
foreach ($f in $need) { Copy-Item (Join-Path $root "models\$f") "$out\models\$f" }
$mb = [math]::Round((Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1MB, 1)
Write-Host "Space folder ready: $out ($mb MB)"
Get-ChildItem $out -Recurse -File | ForEach-Object { "  " + $_.FullName.Substring($out.Length + 1) }
