"""Run h5/record_h5_v2.ps1 in PowerShell with a stand-in for Python: no cameras, robot or LeRobot needed."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
POWERSHELL = shutil.which("powershell.exe") or shutil.which("pwsh")
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is not available")

# Logs each call; "records" the requested episodes; the camera check returns the next code from check_codes.txt
FAKE_PYTHON = r"""
$line = $args -join ' '
Add-Content -Path (Join-Path $PSScriptRoot 'calls.txt') -Value $line
if ($line -match 'fix_swapped_cameras') {
    $file = Join-Path $PSScriptRoot 'check_codes.txt'
    $codes = @(Get-Content $file)
    Set-Content -Path $file -Value @($codes | Select-Object -Skip 1)
    exit [int]$codes[0]
}
if ($line -match 'lerobot_record') {
    $null = $line -match '--dataset.num_episodes=(\d+)'; $n = [int]$Matches[1]
    $info = Join-Path $PSScriptRoot 'data\meta\info.json'
    $total = 0
    if (Test-Path $info) { $total = (Get-Content $info -Raw | ConvertFrom-Json).total_episodes }
    $null = New-Item -ItemType Directory -Force (Split-Path $info)
    Set-Content -Path $info -Value ('{"total_episodes": ' + ($total + $n) + '}')
}
exit 0
"""


def native(path):
    if POWERSHELL.startswith("/mnt/"):  # Windows PowerShell started from WSL
        return subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    return str(path)


def run(tmp_path, answers, check_codes=(), recorded=0, options=()):
    (tmp_path / "python.ps1").write_text(FAKE_PYTHON)
    (tmp_path / "check_codes.txt").write_text("\n".join(map(str, check_codes)) + "\n")
    if recorded:
        (tmp_path / "data/meta").mkdir(parents=True)
        (tmp_path / "data/meta/info.json").write_text(json.dumps({"total_episodes": recorded}))
    cmd = [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", native(REPO / "h5/record_h5_v2.ps1"),
           "-Schedule", native(REPO / "h5/recording_schedule_v2.csv"), "-PythonExe", native(tmp_path / "python.ps1"),
           "-Root", native(tmp_path) + "/data", *options]
    cwd = "/mnt/c" if POWERSHELL.startswith("/mnt/") else tmp_path
    result = subprocess.run(cmd, input="".join(a + "\n" for a in answers), capture_output=True, text=True,
                            errors="replace", timeout=60, cwd=cwd, check=False)
    log = tmp_path / "calls.txt"
    calls = log.read_text(encoding="utf-8-sig").splitlines() if log.exists() else []
    names = {"preview_camera": "preview", "fix_swapped_cameras": "check", "lerobot_record": "record"}
    return result, [next(v for k, v in names.items() if k in c) for c in calls], calls


def test_checks_after_every_block(tmp_path):
    result, order, calls = run(tmp_path, ["y", "", "", "q"], check_codes=[0, 0])
    assert order == ["preview", "record", "check", "record", "check"], result.stdout + result.stderr
    assert "--top 2 --wrist 1" in calls[0]
    assert calls[2].endswith("--check --from-episode 0") and calls[4].endswith("--check --from-episode 5")


def test_stops_when_new_block_is_swapped(tmp_path):
    result, order, _ = run(tmp_path, ["y", "", ""], check_codes=[3])
    assert order == ["preview", "record", "check"], result.stdout + result.stderr
    assert result.returncode == 1 and "-TopIndex 1 -WristIndex 2" in result.stdout


def test_stops_when_existing_episodes_are_swapped(tmp_path):
    result, order, _ = run(tmp_path, ["y", ""], check_codes=[3], recorded=10)
    assert order == ["check"] and result.returncode == 1, result.stdout + result.stderr


@pytest.mark.parametrize("answer", ["n", ""])
def test_stops_when_preview_is_not_confirmed(tmp_path, answer):
    result, order, _ = run(tmp_path, [answer, ""])
    assert order == ["preview"] and result.returncode == 1, result.stdout + result.stderr


@pytest.mark.parametrize("answer, expected", [("c", ["check", "preview"]), ("", ["check"])])
def test_failed_check_needs_an_explicit_continue(tmp_path, answer, expected):
    result, order, _ = run(tmp_path, [answer, "y", "q"], check_codes=[1], recorded=10)
    assert order == expected, result.stdout + result.stderr


def test_dry_run_uses_no_cameras(tmp_path):
    result, order, _ = run(tmp_path, [], recorded=10, options=["-DryRun"])
    assert order == [] and "DRY RUN" in result.stdout, result.stdout + result.stderr
