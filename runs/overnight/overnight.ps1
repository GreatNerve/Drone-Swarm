# Unattended overnight training (started 2026-12-03). Safe to re-run: every step resumes or skips if already done.
# Log: runs/overnight/overnight.log   Summary: runs/overnight/STATUS.md
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\rmayank\Documents\nsht6\Drone-Swarm'
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
$dir = Join-Path $root 'runs\overnight'
$log = Join-Path $dir 'overnight.log'
$status = Join-Path $dir 'STATUS.md'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'

function Note($text) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $text"
    Add-Content -Path $log -Value $line
    Add-Content -Path $status -Value "- $line"
}

# Runs one command; on a crash re-runs the same command (which resumes) up to $tries times.
function Step($name, [string[]]$cmd, $tries = 5) {
    for ($i = 1; $i -le $tries; $i++) {
        Note "START $name (attempt $i): python $($cmd -join ' ')"
        & $py @cmd 2>&1 | ForEach-Object { "$_" } | Add-Content -Path $log
        $code = $LASTEXITCODE
        if ($code -eq 0) { Note "DONE  $name"; return $true }
        Note "FAIL  $name exit code $code"
        if ($code -eq 2) { return $false }  # argument error: retrying will not help
        Start-Sleep -Seconds 60
    }
    return $false
}

function LastScore($folder) {
    $file = Join-Path $root "$folder\evaluations.jsonl"
    if (-not (Test-Path $file)) { return -1 }
    $last = Get-Content $file | Where-Object { $_.Trim() } | Select-Object -Last 1
    return [double](($last | ConvertFrom-Json).plain_score)
}

if (-not (Test-Path $status)) { Set-Content -Path $status -Value "# Overnight training status`n" }
Note "Overnight run started on $env:COMPUTERNAME"

# ---- Part A: full-day GPU run without a teacher (README 'Full-day run', steps 2-4) ----
$okNew = Step 'trial-new (1M steps, slot features)' @('-m', 'swarmflow', 'practice', '--device', 'cuda', '--steps', '1000000', '--output', 'models/trial-new')
$okOld = Step 'trial-old (1M steps, no slot features)' @('-m', 'swarmflow', 'practice', '--device', 'cuda', '--steps', '1000000', '--no-slot-features', '--output', 'models/trial-old')
$new = LastScore 'models/trial-new'; $old = LastScore 'models/trial-old'
Note ("Trial scores: trial-new {0:N3}, trial-old {1:N3}" -f $new, $old)

$full = @('-m', 'swarmflow', 'practice', '--device', 'cuda', '--output', 'models/fullday')
if ($old -gt $new) { $full += '--no-slot-features'; Note 'trial-old won: full run uses --no-slot-features' }
else { Note 'trial-new won (or tie): full run keeps slot features' }
$bestTrial = [Math]::Max($new, $old)

if ($bestTrial -le 0.944 -and -not (Test-Path (Join-Path $root 'models\fullday\latest.pt'))) {
    Note ("SKIPPED full-day run: best trial score {0:N3} is not above 0.944 (README stop rule)" -f $bestTrial)
} elseif (Step 'fullday (20M steps)' $full) {
    Step 'showcase models/fullday' @('-m', 'swarmflow', 'showcase', 'models/fullday', '--output', 'models/fullday/showcase') | Out-Null
    $stress = Join-Path $dir 'stress.txt'; $stressF = Join-Path $dir 'stress-safety-filter.txt'
    Note "START stress tests -> $stress"
    & $py -m swarmflow.stress controller models/fullday/best.pt --seeds 12 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $stress | Add-Content -Path $log
    Note "DONE  stress (exit $LASTEXITCODE)"
    Note "START stress tests with safety filter -> $stressF"
    & $py -m swarmflow.stress controller models/fullday/best.pt --seeds 12 --safety-filter 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $stressF | Add-Content -Path $log
    Note "DONE  stress --safety-filter (exit $LASTEXITCODE)"
}

# ---- Part B: curriculum pipeline (make training) into a fresh folder; existing models/ untouched ----
Step 'pipeline seed 0 -> models/pipeline-20261203' @('-m', 'swarmflow', 'pipeline', '--seeds', '0', '--models', 'models/pipeline-20261203') | Out-Null
& $py -m swarmflow status --models models/pipeline-20261203 2>&1 | ForEach-Object { "$_" } | Add-Content -Path $status

Note 'Overnight run finished'
