# Record the SO-101 H5 dataset (reports/SO101_RECORDING_PLAN.md) block by block from the schedule CSV.
#
# Run in PowerShell from the so101_arm folder with the (lerobot) env active:
#     powershell -ExecutionPolicy Bypass -File <path>\record_h5_v2.ps1 -Schedule <path>\recording_schedule_v2.csv
# Options: -DryRun (print the commands, record nothing), -StopAfterRound N (stop when round N, 1-10, is complete), -PlaySounds (enable spoken audio cues).
#
# Progress is read from the dataset itself (meta\info.json: total_episodes), so you can stop at any time and run the
# script again: it continues at the next schedule row. One dataset, stored locally, never pushed by this script.
#
# Camera check (Windows can exchange the camera indices): existing episodes are checked and a live preview must be
# confirmed at the start, and the new episodes are checked after every block. Recording stops if top and wrist are swapped.
param(
    [Parameter(Mandatory = $true)][string]$Schedule,
    [string]$Name = "so101_h5_v2",
    [string]$FollowerPort = "COM6",
    [string]$LeaderPort = "COM7",
    [int]$TopIndex = 2,
    [int]$WristIndex = 1,
    [int]$MaxRelativeTarget = 10,
    [int]$EpisodeTimeS = 60,
    [int]$ResetTimeS = 60,
    [int]$StopAfterRound = 10,
    [string]$Root = "",
    [string]$LeRobotDir = "",
    [string]$PythonExe = "C:\ProgramData\anaconda3\envs\lerobot\python.exe",
    [switch]$PlaySounds,
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"

# Resolve the lerobot Conda Python executable (child powershell.exe processes reset Conda back to 'base')
if (-not (Test-Path -Path $PythonExe -ErrorAction SilentlyContinue)) {
    $PythonExe = "python"
} else {
    $envDir = Split-Path -Parent $PythonExe
    $env:PATH = "$envDir;$envDir\Library\bin;$envDir\Scripts;$env:PATH"
}

# Resolve the lerobot source folder so python -m lerobot.scripts.lerobot_record always finds lerobot.scripts
$candidateDirs = @()
if ($LeRobotDir -ne "") { $candidateDirs += $LeRobotDir }
$candidateDirs += @(
    "Z:\lerobot",
    "\\c1staffhome1\STAFFHOME1\Kumars\lerobot",
    (Join-Path $env:USERPROFILE "lerobot")
)
$resolvedSrc = ""
foreach ($dir in $candidateDirs) {
    $srcPath = "$dir\src"  # Join-Path fails if the drive (Z:) does not exist
    if (Test-Path -Path "$srcPath\lerobot\scripts\lerobot_record.py" -ErrorAction SilentlyContinue) {
        $resolvedSrc = $srcPath
        break
    }
}
if ($resolvedSrc -ne "") {
    if ($env:PYTHONPATH) {
        $env:PYTHONPATH = "$resolvedSrc;$env:PYTHONPATH"
    } else {
        $env:PYTHONPATH = $resolvedSrc
    }
} elseif ($LeRobotDir -ne "") {
    throw "Could not find src\lerobot\scripts\lerobot_record.py under -LeRobotDir '$LeRobotDir'."
}

$rows = @(Import-Csv $Schedule)
if ($Root -eq "") { $Root = Join-Path $env:USERPROFILE ".cache\huggingface\lerobot\local\$Name" }
$info = Join-Path $Root "meta\info.json"
$cameras = "{ top: {type: opencv, index_or_path: $TopIndex, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: DSHOW}, wrist: {type: opencv, index_or_path: $WristIndex, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: DSHOW} }"

function Get-Done {
    if (Test-Path $info) { return [int]((Get-Content $info -Raw | ConvertFrom-Json).total_episodes) }
    return 0
}

$utilities = Join-Path (Split-Path -Parent $PSScriptRoot) "utilities"
$checkScript = Join-Path $utilities "fix_swapped_cameras.py"
$previewScript = Join-Path $utilities "preview_camera.py"
foreach ($file in @($checkScript, $previewScript)) {
    if (-not (Test-Path $file)) { throw "Camera check not found: $file. Run this script from a complete so101_arm folder." }
}

# Check the recorded episodes from $First on. Returns $true if recording may continue.
function Test-RecordedCameras([int]$First) {
    Write-Host "Checking the cameras in the recorded episodes from $First on..." -ForegroundColor Cyan
    & $PythonExe $checkScript $Root --check --from-episode $First | Out-Host
    $code = $LASTEXITCODE
    if ($code -eq 0) { return $true }
    if ($code -eq 3) {
        Write-Host "STOPPED: the top and wrist cameras are swapped in the episodes listed above." -ForegroundColor Red
        Write-Host "1. Write a corrected copy, then use it in place of the old dataset folder:"
        Write-Host "     python utilities\fix_swapped_cameras.py `"$Root`" `"${Root}_fixed`""
        Write-Host "2. Run this script again and check the preview. If the views are swapped there, add: -TopIndex $WristIndex -WristIndex $TopIndex"
        return $false
    }
    Write-Host "The cameras could not be checked (see the message above). Look at the videos with utilities\view_episode.py." -ForegroundColor Red
    return ((Read-Host "c = continue without this check, anything else = quit") -eq "c")
}

# Show both cameras live and ask. Returns $true only if the user confirms the views.
function Confirm-LiveCameras {
    Write-Host "Opening the camera preview. Look at both views, then close the window (q)." -ForegroundColor Cyan
    & $PythonExe $previewScript --top $TopIndex --wrist $WristIndex | Out-Host
    if ($LASTEXITCODE -ne 0) { Write-Host "The camera preview failed." -ForegroundColor Red; return $false }
    if ((Read-Host "Did Top show the OVERHEAD view and Wrist the GRIPPER view? y = yes, anything else = no") -eq "y") { return $true }
    Write-Host "STOPPED: nothing was recorded. If the views were swapped, run this script again with: -TopIndex $WristIndex -WristIndex $TopIndex" -ForegroundColor Red
    return $false
}

if (-not $DryRun) {
    if ((Get-Done) -gt 0 -and -not (Test-RecordedCameras 0)) { exit 1 }
    if ((Get-Done) -lt $rows.Count -and -not (Confirm-LiveCameras)) { exit 1 }
}

while ($true) {
    $done = Get-Done
    if ($done -ge $rows.Count) { Write-Host "All $($rows.Count) episodes are recorded in $Root." -ForegroundColor Green; break }
    $row = $rows[$done]
    $round = [int]$row.round + 1
    if ($round -gt $StopAfterRound) { Write-Host "Round $StopAfterRound is complete ($done episodes). Stopping." -ForegroundColor Green; break }
    $block = $row.block
    $todo = @($rows | Where-Object { $_.block -eq $block -and [int]$_.episode -ge $done })

    Write-Host ""
    Write-Host "=== Round $round of 10, block $block : $($todo.Count) episode(s) to record ===" -ForegroundColor Cyan
    Write-Host "Instruction: $($row.instruction)" -ForegroundColor Yellow
    Write-Host "ep   red  blue yellow green | green tray  black tray"
    foreach ($r in $todo) {
        Write-Host ("{0,-4} {1,-4} {2,-4} {3,-6} {4,-5} | {5,-11} {6}" -f $r.episode, $r.'red cube', $r.'blue cube',
            $r.'yellow cube', $r.'green cube', $r.'green tray', $r.'black tray')
    }

    $playSoundsFlag = if ($PlaySounds) { "true" } else { "false" }
    $cmd = @("-m", "lerobot.scripts.lerobot_record",
        "--robot.type=so101_follower", "--robot.port=$FollowerPort", "--robot.id=my_so101_follower",
        "--robot.num_read_retries=40", "--robot.max_relative_target=$MaxRelativeTarget",
        "--robot.position_p_coefficient=12", "--robot.cameras=$cameras",
        "--teleop.type=so101_leader", "--teleop.port=$LeaderPort", "--teleop.id=my_so101_leader",
        "--teleop.num_read_retries=20", "--display_data=false", "--play_sounds=$playSoundsFlag",
        "--dataset.repo_id=local/$Name", "--dataset.root=$Root", "--dataset.no_stamp=true",
        "--dataset.num_episodes=$($todo.Count)", "--dataset.episode_time_s=$EpisodeTimeS",
        "--dataset.reset_time_s=$ResetTimeS", "--dataset.single_task=$($row.instruction)",
        "--dataset.push_to_hub=false")
    if (Test-Path $info) { $cmd += "--resume=true" }

    if ($DryRun) {
        Write-Host "DRY RUN (PYTHONPATH=$env:PYTHONPATH):" -ForegroundColor DarkGray
        Write-Host "  $PythonExe $($cmd -join ' ')" -ForegroundColor DarkGray
        break
    }
    $answer = Read-Host "Place the objects for episode $done as listed, arm in start pose. Enter = record, q = quit"
    if ($answer -eq "q") { break }
    & $PythonExe @cmd
    $after = Get-Done
    if ($after -gt $done -and -not (Test-RecordedCameras $done)) { exit 1 }
    if ($after -ne $done + $todo.Count) {
        Write-Host "Block $block ended with $($after - $done) of $($todo.Count) episodes saved (total $after)." -ForegroundColor Red
        Write-Host "If you stopped on purpose, run the script again to continue. If an incomplete episode was saved, delete it first (plan, section 4)."
        $answer = Read-Host "Enter = continue with the next row, q = quit"
        if ($answer -eq "q") { break }
    }
}
