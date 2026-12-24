# SO-101 Camera Setup & Episode Recording Guide (Windows)

Complete reference for connecting USB cameras, aligning views, recording imitation learning episodes, inspecting/editing recorded datasets, and uploading datasets to Hugging Face Hub on a non-admin Windows machine using `python -m lerobot.scripts.*` and the helper scripts in `utilities\`.

---

## 1. Hardware & Port Configuration

* **Follower Arm (`my_so101_follower`):** `COM6` (check power brick rating — `12V` for Pro or `5V` for Standard; keep labeled so it is never swapped with the leader).
* **Leader Arm (`my_so101_leader`):** `COM7` (`5V` power brick).
* **Overhead Camera (`top`):** Standard UVC USB webcam (e.g., index `2`).
* **Wrist Camera (`wrist`):** Standard UVC USB webcam (e.g., index `1`).
* **USB Topology:** Connect one camera directly to a laptop USB port and put at most one camera on an external USB hub (alongside the low-bandwidth serial adapters) so two `640x480 @ 30 FPS` streams do not saturate a single USB 2.0 hub uplink.
* **Camera Compatibility:** Use standard plug-and-play UVC webcams. Industrial USB3 Vision / GigE Vision cameras (such as the Dobot Vision Kit / VX500) require vendor SDK drivers (admin rights) and do not expose standard OpenCV UVC streams.

---

## 2. Environment Activation & Prerequisites

Open **PowerShell** in this project root (`so101_arm`) and activate the `lerobot` Conda environment:

```powershell
conda activate lerobot
```

*(Because `lerobot` is installed into the Conda environment via `pip install -e ".[feetech,deepdiff-dep]"` or `pip install lerobot[deepdiff-dep]`, `python -m lerobot.scripts.*` works from any folder. Running from the `so101_arm` root lets you call `utilities\preview_camera.py`, `utilities\view_episode.py`, and `utilities\debug_teleop.py` directly.)*

Verify these tools and packages are available:
* **`lerobot[deepdiff-dep]` (`deepdiff`):** Required by LeRobot for feature-schema validation when resuming recordings (`--resume=true`) or editing/merging datasets (`lerobot_edit_dataset`). Install if missing:
  ```powershell
  pip install lerobot[deepdiff-dep]
  ```
* **`av` (PyAV):** Used by LeRobot to encode chunked AV1 `.mp4` videos and by `utilities\view_episode.py` to decode and extract individual episode clips without relying on `ffmpeg.exe`.
* **`opencv-python-headless`, `pillow`, and `tkinter`:** Used for UVC webcam capture and the live alignment window in `utilities\preview_camera.py`.
* **`pynput`:** Captures keyboard controls (such as **Right Arrow `→`**, **Left Arrow `←`**, and **`ESC`**) during episode recording.
* **VLC Media Player:** Installed on Windows (`C:\Program Files\VideoLAN\VLC\vlc.exe`) and used by `utilities\view_episode.py` to play extracted episode clips.

> **Windows AppLocker Note:** Always invoke LeRobot entry points via `python -m lerobot.scripts.<script_name>` and pass `--display_data=false`. Direct `.exe` wrappers (`lerobot-record.exe`) and the bundled `rerun.exe` viewer trigger `Access is denied (os error 5)` on managed Windows machines.

---

## 3. Detect & Verify Camera Indices

Close the Windows Camera app and any open preview windows first (Windows allows only one process to open a webcam at a time).

### 3.1 Check Windows Device Detection
```powershell
Get-PnpDevice -Class Camera | Select-Object Status, FriendlyName
```
* **`Status`:** Must show `OK` for both external USB cameras (confirms Windows loaded the built-in UVC driver).
* **`FriendlyName`:** Lists the connected webcams alongside the built-in laptop webcam (commonly index `0`).

### 3.2 Capture OpenCV Index Snapshots
```powershell
python -m lerobot.scripts.lerobot_find_cameras opencv
```
* **`opencv` (positional filter):** Scans only standard OpenCV/UVC cameras (skipping Intel RealSense checks).
* Inspect the test images saved under `.\outputs\captured_images\` (created relative to your current directory) to confirm which numeric index corresponds to `top` (overhead) and which corresponds to `wrist`.

### 3.3 Live Side-by-Side Camera Alignment (`utilities\preview_camera.py`)
```powershell
python utilities\preview_camera.py
```
* Opens `TOP_INDEX` (default `2`) and `WRIST_INDEX` (default `1`) side-by-side at `640x480 @ 30 FPS` with green center crosshairs, using DirectShow (`CAP_DSHOW`) + `MJPG` compression and a Tkinter window (compatible with `lerobot`'s headless OpenCV).
* If the feeds are swapped or show `No Signal`, edit `TOP_INDEX` and `WRIST_INDEX` at the top of `utilities\preview_camera.py`.
* Verify that the overhead camera covers the full workspace and target zone, and the wrist camera clearly views the gripper jaws.
* Press **`q`**, **`ESC`**, or close the window completely before starting `lerobot_record` so both camera handles are released.

### 3.4 (Optional) Verify Servo Power & Teleop Tracking (`utilities\debug_teleop.py`)
```powershell
python utilities\debug_teleop.py
```
* Prints `Present_Voltage`, torque status, and live joint tracking between the leader (`COM7`) and follower (`COM6`) arms. Press **`Ctrl+C`** to stop.

---

## 4. Record Imitation Learning Episodes

Ensure both arms are calibrated (`my_so101_follower` and `my_so101_leader`), powered on, and clamped to the desk.

```powershell
python -m lerobot.scripts.lerobot_record `
  --robot.type=so101_follower `
  --robot.port=COM6 `
  --robot.id=my_so101_follower `
  --robot.num_read_retries=40 `
  --robot.max_relative_target=10 `
  --robot.position_p_coefficient=12 `
  --robot.cameras='{ top: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: DSHOW}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: DSHOW} }' `
  --teleop.type=so101_leader `
  --teleop.port=COM7 `
  --teleop.id=my_so101_leader `
  --teleop.num_read_retries=20 `
  --display_data=false `
  --dataset.repo_id=local/so101_pick_place_task1 `
  --dataset.num_episodes=10 `
  --dataset.episode_time_s=60 `
  --dataset.reset_time_s=15 `
  --dataset.single_task="Pick up the cube and place it in the green box" `
  --dataset.push_to_hub=false `
  --play_sounds=false
```

### Resume Adding Episodes to an Existing Dataset (`--resume=true`)
When resuming, `--dataset.root` must point to the **exact dataset subfolder** containing `meta\info.json` (include `\local\<dataset_name>` and omit any trailing backslash `\`, **not** the parent `.cache\huggingface\lerobot` folder):

```powershell
python -m lerobot.scripts.lerobot_record `
  --robot.type=so101_follower `
  --robot.port=COM6 `
  --robot.id=my_so101_follower `
  --robot.num_read_retries=40 `
  --robot.max_relative_target=25 `
  --robot.position_p_coefficient=12 `
  --robot.cameras='{ top: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: DSHOW}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: DSHOW} }' `
  --teleop.type=so101_leader `
  --teleop.port=COM7 `
  --teleop.id=my_so101_leader `
  --teleop.num_read_retries=20 `
  --display_data=false `
  --dataset.repo_id=local/so101_pick_place_task1 `
  --dataset.root="$env:USERPROFILE\.cache\huggingface\lerobot\local\so101_pick_place_task1_20261208_153157" `
  --dataset.num_episodes=10 `
  --dataset.episode_time_s=60 `
  --dataset.reset_time_s=15 `
  --dataset.single_task="Pick up the cube and place it in the green box" `
  --dataset.push_to_hub=false `
  --play_sounds=false `
  --resume=true
```

### `lerobot_record` Argument Reference

| Argument | Purpose |
|---|---|
| `--robot.type=so101_follower` | Selects the SO-101 follower robot driver. |
| `--robot.port=COM6` | Serial `COM` port connected to the follower arm. |
| `--robot.id=my_so101_follower` | Loads the follower calibration file (`my_so101_follower.json`). |
| `--robot.num_read_retries=40` | Expands the serial `sync_read` retry window (~2 s instead of the default 2 retries) so brief ~0.8 s servo-bus or USB-hub glitches do not abort an episode mid-recording. |
| `--robot.max_relative_target=10` | Caps per-frame joint step jumps (`10°` on arm joints; `10%` on the `0–100` gripper) to prevent high stall-current spikes from tripping the DC power brick. Raise to `25` if gripper clamping warnings (`Relative goal position magnitude had to be clamped to be safe`) feel too conservative. |
| `--robot.position_p_coefficient=12` | Slightly softens servo proportional gain (from default `16` to `12`) to reduce peak current draw during rapid lifts while maintaining accurate tracking. |
| `--robot.cameras='{ ... }'` | YAML dictionary defining `top` and `wrist` camera streams (`observation.images.top` / `observation.images.wrist`). Always include `fourcc: MJPG, backend: DSHOW` on Windows so DirectShow enables hardware MJPEG compression on shared USB hubs (the default `ANY`/`MSMF` backend ignores `MJPG`). Wrap in **single quotes (`'...'`)** in PowerShell. |
| `--teleop.type=so101_leader` | Selects the SO-101 leader teleoperator driver. |
| `--teleop.port=COM7` | Serial `COM` port connected to the leader arm. |
| `--teleop.id=my_so101_leader` | Loads the leader calibration file (`my_so101_leader.json`). |
| `--teleop.num_read_retries=20` | Increases serial read retries on the leader arm over shared USB hubs. |
| `--display_data=false` | Disables launching the `rerun.exe` GUI viewer (prevents AppLocker `Access is denied` errors). |
| `--dataset.repo_id=local/so101_pick_place_v1` | Dataset identifier in `<namespace>/<name>` format. Saved locally under `%USERPROFILE%\.cache\huggingface\lerobot\local\so101_pick_place_v1` unless `--dataset.root` is set. |
| `--dataset.num_episodes=50` | Total number of episodes to record in this session. |
| `--dataset.episode_time_s=60` | Maximum duration (seconds) of each episode before automatically entering the reset phase. |
| `--dataset.reset_time_s=15` | Countdown duration (seconds) between episodes to reset the arm and object. |
| `--dataset.single_task="..."` | Natural-language task prompt saved into `meta/tasks.parquet` for every recorded episode. |
| `--dataset.push_to_hub=false` | Keeps the dataset local instead of uploading to Hugging Face Hub when recording finishes. |
| `--dataset.root=<path>` *(optional; **required** with `--resume=true`)* | Full path to the dataset folder (e.g., `--dataset.root="$env:USERPROFILE\.cache\huggingface\lerobot\local\so101_pick_place_v1"`). Required whenever `--resume=true` is used. |
| `--dataset.no_stamp=true` *(optional)* | Prevents LeRobot from automatically appending a `_YYYYMMDD_HHMMSS` timestamp suffix to `--dataset.repo_id`. |
| `--play_sounds=false` *(optional)* | Disables spoken/audio TTS announcements during recording and reset phases. |
| `--resume=true` *(optional)* | Appends `--dataset.num_episodes` **additional** episodes to an existing local dataset. Requires `pip install lerobot[deepdiff-dep]` and must be paired with `--dataset.root="<full_path_to_existing_dataset>"` (matching the exact timestamped folder name on disk). |

> **PowerShell Multiline Tip:** Ensure there is **no trailing space** after each backtick (`` ` ``) at the end of a line.

### Recording & Reset Controls
Keep the **PowerShell window focused** so `pynput` captures keystrokes:
* **Finish episode early (`→` Right Arrow):** Press as soon as the task succeeds to end the current episode immediately and enter the reset phase.
* **Reset environment:** Guide the **leader arm** back to the starting pose (never force the powered follower arm by hand) and place the object back at its starting position. Press **Right Arrow (`→`)** again to skip the remaining reset countdown and start the next episode.
* **Discard & re-record current episode (`←` Left Arrow):** Cancels a failed attempt and restarts the same episode index.
* **Stop session early (`ESC`):** Ends the session early, encodes all completed episodes, and writes dataset metadata.

---

## 5. Inspect, Prune, and Merge Recorded Datasets

By default, recorded datasets live under `%USERPROFILE%\.cache\huggingface\lerobot\<repo_id>`.

### 5.1 Extract & View a Single Episode (`utilities\view_episode.py`)
LeRobot v3 packs multiple episodes into chunked AV1 `.mp4` files (`videos\<camera_key>\chunk-000\file-000.mp4`) and stores each episode's exact start/end timestamps in `meta\episodes\chunk-000\file-000.parquet`. Use `utilities\view_episode.py` to slice out a single episode via PyAV (`av`) into `<dataset_dir>\extracted_episodes\` and open it in **VLC Media Player**:

```powershell
# 1. View overhead ('top') camera for episode 2 (default camera)
python utilities\view_episode.py "$env:USERPROFILE\.cache\huggingface\lerobot\local\so101_pick_place_v1" 2

# 2. View wrist camera for episode 2
python utilities\view_episode.py "$env:USERPROFILE\.cache\huggingface\lerobot\local\so101_pick_place_v1" 2 --camera wrist

# 3. View both overhead + wrist cameras side-by-side for episode 2
python utilities\view_episode.py "$env:USERPROFILE\.cache\huggingface\lerobot\local\so101_pick_place_v1" 2 --camera both

# 4. Extract clip to extracted_episodes\ without launching VLC
python utilities\view_episode.py "$env:USERPROFILE\.cache\huggingface\lerobot\local\so101_pick_place_v1" 2 --camera both --no-play
```

*(If your terminal is already inside `utilities\`, use `python view_episode.py ...` instead of `python utilities\view_episode.py ...`.)*

**`view_episode.py` Arguments:**
* **`dataset_dir` (positional):** Path to the recorded LeRobot dataset folder (containing `meta\` and `videos\`).
* **`episode` (positional):** Zero-based episode index (`0` = first episode, `1` = second episode, `2` = third episode, etc.).
* **`--camera`:** Camera stream to extract — `top` (or `observation.images.top`, default), `wrist` (or `observation.images.wrist`), or `both` (horizontally stacks `top` and `wrist` into one clip).
* **`--no-play`:** Saves the extracted `.mp4` under `<dataset_dir>\extracted_episodes\` without opening VLC.

---

### 5.2 Delete Bad Episodes (`delete_episodes`)
Remove failed or corrupted episodes by their zero-based indices. Pass `--new_repo_id` to write a clean copy while leaving the original dataset untouched:

```powershell
python -m lerobot.scripts.lerobot_edit_dataset `
  --repo_id=local/so101_pick_place_v1 `
  --new_repo_id=local/so101_pick_place_v1_clean `
  --operation.type=delete_episodes `
  --operation.episode_indices="[2, 5]"
```

* **`--repo_id`:** Source dataset identifier to read from (use forward slash `/`, e.g., `local/so101_pick_place_v1`).
* **`--new_repo_id`:** Destination dataset identifier for the filtered output (if omitted, episodes are deleted **in-place** inside `--repo_id`).
* **`--operation.type=delete_episodes`:** Selects the episode deletion operation.
* **`--operation.episode_indices="[2, 5]"`:** List of zero-based episode indices to remove; surviving episodes are automatically re-indexed starting from `0`.
* **`--root=<dataset_dir>` / `--new_root=<new_dataset_dir>` *(optional)*:** Full dataset folder paths **only** if your dataset was saved outside the default `%USERPROFILE%\.cache\huggingface\lerobot` cache (note: `lerobot_edit_dataset` uses `--root`, **not** `--dataset.root`; omit `--root` completely when using the default cache).

---

### 5.3 Merge Multiple Clean Datasets (`merge`)
Combine separate recording sessions (recorded with identical camera keys, resolution, FPS, and robot features) into one unified training dataset. Ensure `pip install lerobot[deepdiff-dep]` is installed first so LeRobot can validate feature schemas across batches:

```powershell
python -m lerobot.scripts.lerobot_edit_dataset `
  --new_repo_id=local/so101_merged `
  --operation.type=merge `
  --operation.repo_ids="['local/so101_batch1_clean', 'local/so101_batch2_clean']"
```

* **`--new_repo_id`:** Target dataset identifier using a forward slash `/` (e.g., `local/so101_merged`). Required for `merge` (`--repo_id` and `--dataset.root` are not accepted here; omit `--new_root` / `--operation.roots` when datasets live in the default `%USERPROFILE%\.cache\huggingface\lerobot` cache).
* **`--operation.type=merge`:** Concatenates all datasets in `--operation.repo_ids` and recomputes episode indices and dataset statistics.
* **`--operation.repo_ids="['...', '...']"`:** Ordered list of source dataset IDs to merge. Use **outer double quotes (`"..."`) and inner single quotes (`'...'`)** so Windows PowerShell 5.1 does not strip inner quotation marks.
* **`--operation.concatenate_videos=false` *(optional)*:** Keeps each source batch's video files separate (`file-000.mp4`, `file-001.mp4`, ...) instead of restitching MP4 streams — useful if merging edited and unedited batches produces video timestamp warnings.

Verify frame and episode counts across the merged dataset before training:

```powershell
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; ds = LeRobotDataset('local/so101_merged'); print('Total frames:', len(ds), 'Episodes:', ds.num_episodes)"
```

### 5.4 Fix Swapped Cameras (`utilities\fix_swapped_cameras.py`)
If Windows exchanged the camera indices between sessions, some episodes have the wrist view stored as `top` and the overhead view as `wrist`. This script finds those episodes (the overhead camera does not move) and writes a corrected copy, without re-encoding. The original dataset is only read:

```powershell
# 1. Only report the swapped episodes
python utilities\fix_swapped_cameras.py "<dataset_dir>" "<new_dataset_dir>" --dry-run

# 2. Write the corrected copy
python utilities\fix_swapped_cameras.py "<dataset_dir>" "<new_dataset_dir>"
```

To only check a dataset, use `--check` instead of the new folder (exit code 3 if episodes are swapped); `h5\record_h5_v2.ps1` does this after every block.

It stops with an error, and leaves no finished copy, if it cannot tell the cameras apart or if one video file holds both correct and swapped episodes. `camera_fix.json` in the new folder lists what was changed. Clips in `extracted_episodes\` are not copied, because they show the old camera names.

### 5.5 Worked Example: Correct and Upload the 100-Episode Dataset
In `swagatk/so101_pick_place_task1_100ep` the cameras are swapped in episodes 19–99, and episode 26 starts with the cube already gripped. These steps create `swagatk/so101_pick_place_task1_99ep_fixed`, the dataset used by the Kaggle notebook. The original is only read. Run all steps in the same PowerShell window, from the repository folder, with `(lerobot)` active.

```powershell
# 1. Folders
$BASE  = "$HOME\.cache\huggingface\lerobot\swagatk"
$SRC   = "$BASE\so101_pick_place_task1_100ep_original"
$FIXED = "$BASE\so101_pick_place_task1_100ep_fixed"
$FINAL = "$BASE\so101_pick_place_task1_99ep_fixed"

# 2. Download the original (about 380 MB)
python -c "from huggingface_hub import snapshot_download; snapshot_download('swagatk/so101_pick_place_task1_100ep', repo_type='dataset', local_dir=r'$SRC')"

# 3. Fix the swapped cameras (the dry run should list episodes 19-99)
python utilities\fix_swapped_cameras.py "$SRC" "$FIXED" --dry-run
python utilities\fix_swapped_cameras.py "$SRC" "$FIXED"

# 4. Remove episode 26 (should end with "Episodes: 99, Frames: 45481")
python -m lerobot.scripts.lerobot_edit_dataset `
  --repo_id swagatk/so101_pick_place_task1_100ep --root "$FIXED" `
  --new_repo_id swagatk/so101_pick_place_task1_99ep_fixed --new_root "$FINAL" `
  --operation.type delete_episodes --operation.episode_indices "[26]"

# 5. Check: continue only if it says "Cameras correct in all 99 episodes checked."
python utilities\fix_swapped_cameras.py "$FINAL" --check

# 6. Upload (log in first with a Write token, see 6.1)
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('swagatk/so101_pick_place_task1_99ep_fixed', root=r'$FINAL').push_to_hub(private=False)"

# 7. Confirm the upload (prints a commit ID and a file count)
python -c "from huggingface_hub import HfApi; i = HfApi().dataset_info('swagatk/so101_pick_place_task1_99ep_fixed', revision='v3.0'); print(i.sha, len(i.siblings), 'files')"
```

If step 3 or 4 fails partway, delete only the folder it was creating (`$FIXED` or `$FINAL`) and run it again.

---

## 6. Upload Datasets to Hugging Face Hub

Because Windows AppLocker can block `huggingface-cli.exe` / `hf.exe` wrappers and `local/...` is only a local placeholder namespace (Hugging Face Hub requires `<YOUR_HF_USERNAME>/<dataset_name>`), authenticate and upload directly through `python`.

### 6.1 Log In with a Hugging Face Write Token
1. Create an access token with **Write** permissions at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
2. With `(lerobot)` active in PowerShell, log in via Python:
   ```powershell
   python -c "from huggingface_hub import login; login()"
   ```
   Paste your `hf_...` token when prompted (answer `n` if asked to add it as a Git credential).
3. *(Optional)* Verify your active Hugging Face username:
   ```powershell
   python -c "from huggingface_hub import whoami; print(whoami()['name'])"
   ```

### 6.2 Push an Existing `local/...` Dataset to the Hub
Point `root` to your local dataset folder while setting `repo_id` to `<YOUR_HF_USERNAME>/<dataset_name>`, then call `ds.push_to_hub()` (which uploads `data/`, `meta/`, and `videos/`, generates the dataset card, and creates the required LeRobot `v3.0` version tag):

```powershell
python -c "from pathlib import Path; from lerobot.datasets.lerobot_dataset import LeRobotDataset; ds = LeRobotDataset(repo_id='<YOUR_HF_USERNAME>/so101_pick_place_generic', root=Path.home() / '.cache/huggingface/lerobot/local/so101_pick_place_generic'); ds.push_to_hub(private=False)"
```

* **`repo_id='<YOUR_HF_USERNAME>/<dataset_name>'`:** Target dataset repository under your Hugging Face account or organization.
* **`root=Path.home() / '...'`:** Local folder path of the existing dataset (e.g., `.cache/huggingface/lerobot/local/so101_pick_place_generic`).
* **`private=False`:** Creates a public dataset repository (set `private=True` for a private dataset).
* **`upload_large_folder=True` *(optional)*:** Pass `ds.push_to_hub(private=False, upload_large_folder=True)` for large multi-batch datasets or unstable Wi-Fi connections to enable resumable multi-worker uploads.

### 6.3 Push Automatically During Merging or Recording (Optional)
Once logged in, if you use `<YOUR_HF_USERNAME>/<dataset_name>` instead of `local/<dataset_name>`, LeRobot can upload automatically as soon as an operation finishes:
* **During `lerobot_edit_dataset` (`merge` or `delete_episodes`):** Use `--new_repo_id=<YOUR_HF_USERNAME>/so101_merged --push_to_hub=true`.
* **During `lerobot_record`:** Use `--dataset.repo_id=<YOUR_HF_USERNAME>/so101_pick_place_v1 --dataset.push_to_hub=true`.

### 6.4 Verify & Visualize Online
* **Dataset repository page:** `https://huggingface.co/datasets/<YOUR_HF_USERNAME>/so101_pick_place_generic`
* **Interactive browser visualizer:** Open [https://huggingface.co/spaces/lerobot/visualize_dataset](https://huggingface.co/spaces/lerobot/visualize_dataset) and enter `<YOUR_HF_USERNAME>/so101_pick_place_generic` to scrub through synchronized camera feeds and joint trajectories.

---

## 7. Quick Troubleshooting Checklist

| Symptom | Likely Cause | Fix |
|---|---|---|
| `Access is denied (os error 5)` | Running `.exe` wrapper (`lerobot-*.exe`, `huggingface-cli.exe`) or `--display_data=true` (`rerun.exe`) | Use `python -m lerobot.scripts.*`, `python -c "from huggingface_hub import login; login()"`, and `--display_data=false` |
| Follower is stiff (`Present_Voltage` ~`4.9V`) and does not track | Leader/follower power bricks swapped, or DC barrel plug unpowered | Connect the follower's dedicated power supply (`12V` on Pro) and verify voltage with `python utilities\debug_teleop.py` |
| Camera fails to open in LeRobot | Windows Camera app or `utilities\preview_camera.py` is still open, or camera index shifted | Close all preview apps and re-run `python -m lerobot.scripts.lerobot_find_cameras opencv` |
| Right Arrow (`→`) does not end episodes early | PowerShell window lacks focus or `pynput` is missing | Click inside the PowerShell window during recording and confirm `pynput` is installed |
| `ffmpeg` crashes with exit code `3221225785` (`0xC0000139`) or Windows Media Player cannot open AV1 chunks | Conda `ffmpeg.exe` DLL mismatch and missing Windows AV1 Store codec | Use `python utilities\view_episode.py`, which extracts clips via Python's `av` (PyAV) package and opens them in VLC |
| `403 Forbidden` when calling `push_to_hub()` | Pushing under the `local/...` namespace or using a Read-only Hugging Face token | Set `repo_id='<YOUR_HF_USERNAME>/<dataset_name>'` and authenticate with a **Write** token |
| Missing `deepdiff` error when resuming or merging datasets | Optional `deepdiff-dep` extra not installed in `lerobot` | Run `pip install lerobot[deepdiff-dep]` in the `(lerobot)` environment |
| Follower disconnects mid-episode (`Failed to sync read 'Present_Position' ... Operation timed out`) | Transient ~0.8 s servo-bus brownout (current spike or loose 3-pin wire at Motor 1) + uncompressed USB hub camera traffic | Reseat the 3-pin cable at Motor 1/controller board, add `fourcc: MJPG, backend: DSHOW` to `--robot.cameras`, and pass `--robot.num_read_retries=40 --robot.max_relative_target=10 --robot.position_p_coefficient=12 --teleop.num_read_retries=20` |
| `WARNING ... Relative goal position magnitude had to be clamped to be safe` on `gripper` | Normal `0–100%` gripper step-limiting from `--robot.max_relative_target=10` during fast squeezes or while holding a solid object | Safe to ignore; raise `--robot.max_relative_target=25` if you want faster gripper snaps and fewer warnings |
| PowerShell prompt hangs after a recording error and ignores `Ctrl+C` | Background camera / `pynput` threads stay alive if `robot.disconnect()` fails, holding `COM` ports and cameras locked | Open a new PowerShell tab (`+`) and run `Stop-Process -Name python -Force -ErrorAction SilentlyContinue`, then close the stuck tab |