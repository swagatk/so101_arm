# H5 Multi-Task Recording Helper (`record_h5_v2.ps1`)

Helper workflow for recording the 300-episode multi-task SO-101 dataset (`recording_schedule_v2.csv`: 10 rounds × 6 blocks × 5 episodes = 300 episodes across 6 colour-conditioned pick-and-place instructions) block by block on Windows using `lerobot.scripts.lerobot_record`.

---

## Files in This Folder

* **`record_h5_v2.ps1`** — PowerShell runner that reads `meta\info.json` (`total_episodes`) from the local dataset, selects the next unrecorded block from the schedule CSV, prints the instruction and object positions (`P1`–`P6`, `C1`–`C3`) for each episode in that block, waits for confirmation, and launches `python -m lerobot.scripts.lerobot_record` (automatically adding `--resume=true` after the first block).
* **`recording_schedule_v2.csv`** — 300-row schedule specifying `episode` (`0`–`299`), `round` (`0`–`9`, displayed as `1`–`10` by the script), `block` (`0`–`59`), `instruction`, and exact table positions for all four cubes (`red`, `blue`, `yellow`, `green`) and both trays (`green tray`, `black tray`).

---

## Prerequisites

1. Verify both external USB cameras and the laptop webcam are detected (`Status = OK`). The script opens the `Top` / `Wrist` preview itself (see [Camera Check](#camera-check)); close any other preview window first so the cameras are free.
2. Ensure both arms (`my_so101_follower` on `COM6`, `my_so101_leader` on `COM7`) are clamped, powered on, and calibrated (see `..\README.md` and `..\camera_setup.md`).
3. Keep the **PowerShell window focused** during recording so `pynput` captures `→`, `←`, and `ESC`.

---

## Quick Start

Run from the **`so101_arm`** root folder in PowerShell (adding `-NoProfile` skips Conda/OneDrive profile startup lag):

```powershell
# 1. Preview the exact command for the next block without opening hardware or recording
powershell -NoProfile -ExecutionPolicy Bypass -File h5\record_h5_v2.ps1 `
  -Schedule h5\recording_schedule_v2.csv `
  -DryRun

# 2. Record up through Round 2 (stops automatically once episode 59 is saved)
powershell -NoProfile -ExecutionPolicy Bypass -File h5\record_h5_v2.ps1 `
  -Schedule h5\recording_schedule_v2.csv `
  -StopAfterRound 2

# 3. Record with spoken voice cues enabled ("Recording episode X", "Reset the environment", ...)
powershell -NoProfile -ExecutionPolicy Bypass -File h5\record_h5_v2.ps1 `
  -Schedule h5\recording_schedule_v2.csv `
  -StopAfterRound 2 `
  -PlaySounds
```

*(If you run from inside the `h5\` folder instead of `so101_arm\`, use `.\record_h5_v2.ps1 -Schedule .\recording_schedule_v2.csv ...`.)*

---

## Script Arguments Reference

| Parameter | Type | Default | Description |
|---|---|---|---|
| `-Schedule` | `string` *(required)* | — | Path to the schedule CSV file (e.g., `h5\recording_schedule_v2.csv`). |
| `-Name` | `string` | `"so101_h5_v2"` | Dataset name (`--dataset.repo_id=local/<Name>`). Also sets the default folder name under `%USERPROFILE%\.cache\huggingface\lerobot\local\<Name>`. |
| `-FollowerPort` | `string` | `"COM6"` | Serial `COM` port for the SO-101 follower arm (`--robot.port`). |
| `-LeaderPort` | `string` | `"COM7"` | Serial `COM` port for the SO-101 leader arm (`--teleop.port`). |
| `-TopIndex` | `int` | `2` | OpenCV/DirectShow index for the overhead (`top`) USB camera (`640x480 @ 30 FPS`, `MJPG` + `DSHOW`). |
| `-WristIndex` | `int` | `1` | OpenCV/DirectShow index for the gripper (`wrist`) USB camera (`640x480 @ 30 FPS`, `MJPG` + `DSHOW`). |
| `-MaxRelativeTarget` | `int` | `10` | Per-frame joint step limit (`--robot.max_relative_target`). Raise (e.g., `20`–`25`) if gripper clamping feels too slow. |
| `-EpisodeTimeS` | `int` | `60` | Maximum duration in seconds of each recorded episode (`--dataset.episode_time_s`) before automatically entering reset. |
| `-ResetTimeS` | `int` | `60` | Reset countdown in seconds between episodes (`--dataset.reset_time_s`) to return the arm to start pose and place the 6 objects. Press `→` early once ready. |
| `-StopAfterRound` | `int` | `10` | Stops cleanly after completing round `N` (`1`–`10`, where each round is 6 blocks / 30 episodes). |
| `-Root` | `string` | `""` *(auto)* | Custom local dataset directory (`--dataset.root`). When omitted, defaults to `%USERPROFILE%\.cache\huggingface\lerobot\local\<Name>`. |
| `-LeRobotDir` | `string` | `""` *(auto)* | Path to your local `lerobot` repo clone (containing `src\lerobot\scripts\lerobot_record.py`). Auto-checks `Z:\lerobot`, `\\c1staffhome1\STAFFHOME1\Kumars\lerobot`, and `%USERPROFILE%\lerobot`. |
| `-PythonExe` | `string` | `"C:\ProgramData\anaconda3\envs\lerobot\python.exe"` | Path to the `lerobot` Conda environment's `python.exe` (falls back to `python` on `PATH` if not found). |
| `-PlaySounds` | `switch` | Off (`false`) | Passes `--play_sounds=true` so Windows TTS announces episode starts, environment resets, re-records, and stops. Omit for silent operation (`--play_sounds=false`). |
| `-DryRun` | `switch` | Off | Prints the next block table, resolved `PYTHONPATH`, and full `lerobot_record` command line, then exits without touching hardware or files. |

---

## Common Usage Examples

### Swap Camera Indices or COM Ports
If Windows enumerates `top` as index `1` and `wrist` as index `2` (or assigns different `COM` ports):
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File h5\record_h5_v2.ps1 `
  -Schedule h5\recording_schedule_v2.csv `
  -TopIndex 1 `
  -WristIndex 2 `
  -FollowerPort COM6 `
  -LeaderPort COM7 `
  -PlaySounds
```

### Faster Gripper Response & Shorter Reset Window
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File h5\record_h5_v2.ps1 `
  -Schedule h5\recording_schedule_v2.csv `
  -MaxRelativeTarget 20 `
  -EpisodeTimeS 45 `
  -ResetTimeS 45 `
  -StopAfterRound 3 `
  -PlaySounds
```

### Record a Separate Scratch / Practice Dataset
Use `-Name` (and/or `-Root`) so practice trials never write into `so101_h5_v2`:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File h5\record_h5_v2.ps1 `
  -Schedule h5\recording_schedule_v2.csv `
  -Name so101_h5_practice `
  -StopAfterRound 1 `
  -PlaySounds
```

### Specify Custom LeRobot Repo and Python Paths
When running on another Windows machine where Conda or `lerobot` lives in a different folder:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File h5\record_h5_v2.ps1 `
  -Schedule h5\recording_schedule_v2.csv `
  -PythonExe "$env:USERPROFILE\miniforge3\envs\lerobot\python.exe" `
  -LeRobotDir "$env:USERPROFILE\src\lerobot" `
  -DryRun
```

---

## How Block Progress & Resuming Work

1. Before every block, `record_h5_v2.ps1` reads `total_episodes` from `<Root>\meta\info.json` (`0` if the dataset does not exist yet).
2. It looks up `recording_schedule_v2.csv` at row `total_episodes`, identifies all remaining episodes in that `block` (normally 5 episodes; fewer if a previous block stopped partway through), and prints the object layout table:
   * Set the 4 cubes (`P1`–`P6`) and 2 trays (`C1`–`C3`) for the **first listed episode**, move the arm to the start pose via the leader arm, and press **`Enter`** (or **`q`** to quit before starting the block).
3. Inside the block, LeRobot records the remaining episodes back-to-back with a `-ResetTimeS` pause between episodes (no reset pause after the final episode of the block — you place the next block's first layout at the script's `Enter = record, q = quit` prompt).
4. Because progress comes directly from `meta\info.json`, you can quit (`q`) between blocks or stop after any round and re-run the exact same command later to continue automatically from the next unrecorded episode.

---

## Camera Check

Windows can exchange the camera indices after a reconnect or restart. This happened in `so101_pick_place_task1_100ep`: 81 of 100 episodes have the two views swapped. The script therefore checks the cameras (except with `-DryRun`):

1. **Existing episodes, at the start:** if the dataset already has episodes, all of them are checked.
2. **Live preview, at the start:** the preview opens with the indices that will be used for recording. Close it with `q` and answer `y` only if **Top shows the overhead view and Wrist the gripper view**. If they are swapped, run the script again with `-TopIndex` and `-WristIndex` exchanged.
3. **New episodes, after every block:** the check compares how much each picture moves (the overhead camera is fixed).

If swapped episodes are found, recording stops and at most one block is affected. Do not delete them: `utilities\fix_swapped_cameras.py` writes a corrected copy (the script prints the command). Rename the old folder, give the corrected copy its name, and run the script again.

---

## Keyboard Controls During a Block

Keep the **PowerShell terminal focused** while LeRobot is recording:

| Key | Phase | Action |
|---|---|---|
| **`→` (Right Arrow)** | During an episode | Task succeeded — finish the current episode immediately and enter the reset phase. |
| **`→` (Right Arrow)** | During reset | Next episode's objects are placed and arm is in start pose — skip remaining reset countdown and start recording the next episode. |
| **`←` (Left Arrow)** | During an episode | Attempt failed — discard the current attempt and re-record the **same** episode row. |
| **`ESC`** | **During reset only** | Stop the block early and keep all completed episodes saved so far. |

> **Important:** Avoid pressing **`ESC` during an active episode** — LeRobot saves the unfinished episode on exit, advancing `total_episodes` by 1 so the schedule would shift by one row. If an incomplete **last** episode was accidentally saved (for example, episode index `24`), delete that last index before continuing:
>
> ```powershell
> python -m lerobot.scripts.lerobot_edit_dataset `
>   --repo_id=local/so101_h5_v2 `
>   --root="$env:USERPROFILE\.cache\huggingface\lerobot\local\so101_h5_v2" `
>   --operation.type=delete_episodes `
>   --operation.episode_indices="[24]"
> ```
> *(Only delete the most recently saved episode index this way so earlier episode indices stay aligned with `recording_schedule_v2.csv`.)*
