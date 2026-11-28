# Train common-sense model, evaluate, then train the unfiltered baseline and evaluate.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path logs | Out-Null
$log = "logs/train_chain.log"
function Say($m) { $line = "$(Get-Date -Format 'HH:mm:ss') $m"; Write-Host $line; Add-Content -Path $log -Value $line -Encoding UTF8 }
Remove-Item logs/TRAIN_DONE -ErrorAction SilentlyContinue

Say "waiting for tokenized data"
while (-not (Test-Path "data/tokenized_common/meta.json") -or -not (Test-Path "data/tokenized_base/meta.json")) {
    Start-Sleep -Seconds 60
}
Say "data ready"

Say "train common model"
python train/train.py --config configs/common_100m.toml --max-minutes 360 *>> $log

Say "evaluate common"
python eval/mc_probe.py --ckpt checkpoints/common_100m/best.pt --tag common *>> $log
python eval/evaluate.py --ckpt checkpoints/common_100m/best.pt --tag common --data-dir data/tokenized_common *>> $log

Say "train base model"
python train/train.py --config configs/base_100m.toml --max-minutes 360 *>> $log

Say "evaluate base"
python eval/mc_probe.py --ckpt checkpoints/base_100m/best.pt --tag base *>> $log
python eval/evaluate.py --ckpt checkpoints/base_100m/best.pt --tag base --data-dir data/tokenized_base *>> $log

Say "plot"
python scripts/plot_metrics.py *>> $log

Set-Content -Path logs/TRAIN_DONE -Value "done $(Get-Date -Format s)" -Encoding UTF8
Say "TRAIN_DONE"
