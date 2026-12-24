# Rebuilds the leak-free split: all rotated and mirrored copies of a photograph stay in one subset.
# The first random split is kept in Datasets\Original_Split.
# Note: Retraining\06_install.py also copies the retrained models into Models\.
$ErrorActionPreference = "Stop"
$python = "C:\Users\Saifu\anaconda3\envs\env_py310\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

& $python "$PSScriptRoot\Retraining\01_grouped_split.py"
if ($LASTEXITCODE -ne 0) { throw "The split could not be created." }
& $python "$PSScriptRoot\Retraining\06_install.py"
if ($LASTEXITCODE -ne 0) { throw "The split could not be installed." }
