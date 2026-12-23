# Testing a Trained SmolVLA Policy on the SO-101 Arm (Windows)

These instructions run a fine-tuned SmolVLA policy on the real SO-101 follower arm with LeRobot 0.7.1 (`lerobot_rollout`). There are two ways:

- **[Option A](#4-option-a-run-without-recording):** the arm runs the policy for a fixed time; nothing is saved.
- **[Option B](#5-option-b-run-and-record-video-from-both-cameras):** the arm runs a number of attempts, and each is saved with video from both cameras, so failures can be studied afterwards.

Policies trained with the notebooks in this repository:

| Notebook | Model repo (`--policy.path`) |
|---|---|
| `finetune_smolvla_so101_colab.ipynb` (first run, batch 8) | `swagatk/smolvla_so101_pick_place_task1` |
| `finetune_smolvla_so101_kaggle.ipynb` (batch 32, 100 episodes) | `swagatk/smolvla_so101_task1_100ep_bs32` |

---

## 1. The laptop needs an NVIDIA GPU with CUDA PyTorch

On a CPU the policy takes about 20–24 s per prediction, so the arm moves for under 2 s and then stands still for 20 s: it cannot do the task. With an RTX 2050 (4 GB) we measured 1.73 GiB of GPU memory in use and 0.5–1.0 s per prediction.

In the `(lerobot)` Conda environment:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If this prints `+cpu` or `False`:
1. Update the NVIDIA driver.
2. Note the installed versions with `pip show torch torchvision`.
3. Install the CUDA build of **the same versions**, using the `--index-url` given by the selector on [pytorch.org](https://pytorch.org/get-started/locally/) (Windows, Pip, CUDA):
   ```powershell
   pip install --force-reinstall torch==<same version> torchvision==<same version> --index-url <url from pytorch.org>
   ```
4. Check again; it must print `True`.

Use the **same LeRobot version as for training** (0.7.1): `pip show lerobot`.

## 2. Check the hardware settings

- **`--robot.port`** (`COM6` below): see [README.md, Step 4](README.md#step-4-find-the-usb-com-ports-for-follower-and-leader). Ports can change after reconnecting.
- **Camera indices** (`top` = 2, `wrist` = 1 below): check with `utilities\preview_camera.py` (see [camera_setup.md](camera_setup.md)). The top camera must be in the same place and at the same angle as during recording, and the lighting similar.
- **Calibration:** `--robot.id=my_so101_follower` must match the calibration file on this laptop.
- **Safety:** clamp the arm to the desk, keep the workspace clear and keep a hand near the power switch, especially on the first run.

## 3. `max_relative_target`

`--robot.max_relative_target` limits how far each joint may move per control step (10 = 10° on the arm joints, 10 % on the gripper). It protects the power supply from current spikes. Separating the cameras and the motor controller onto different USB hubs does not change that risk; it fixes serial read errors, which `--robot.num_read_retries=40` handles.

- With `10`, the log shows many `Relative goal position magnitude had to be clamped to be safe` warnings: the arm moves more slowly than in the demonstrations. Some of the training episodes were recorded with `25`.
- If the power supply copes with `25` during recording, use `25` for testing too.
- **Effect on the dataset:** in LeRobot 0.7.1 the SO-101 follower records the **leader arm's position** as the action, not the limited command. The limit only changes how closely the follower keeps up (joint positions and camera images). New episodes recorded with a different value can be added to the same dataset.

---

## 4. Option A: run without recording

```powershell
python -m lerobot.scripts.lerobot_rollout `
  --strategy.type=base `
  --policy.path="swagatk/smolvla_so101_pick_place_task1" `
  --device=cuda `
  --inference.type=rtc `
  --inference.rtc.mode=guided `
  --inference.rtc.execution_horizon=10 `
  --inference.rtc.max_guidance_weight=10.0 `
  --inference.queue_threshold=45 `
  --inference.action_starvation_grace_s=5.0 `
  --robot.type=so101_follower `
  --robot.port=COM6 `
  --robot.id=my_so101_follower `
  --robot.num_read_retries=40 `
  --robot.max_relative_target=10 `
  --robot.position_p_coefficient=12 `
  --robot.cameras='{ top: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: DSHOW}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: DSHOW} }' `
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' `
  --task="Pick up the cube and place it in the green box" `
  --duration=60 `
  --display_data=false `
  --play_sounds=false
```

- **`--rename_map`** maps the cameras to the names the policy was trained with. Keep it exactly as in training.
- **`--task`** must be the same instruction as in the dataset.
- **`--duration`**: seconds the policy runs. Afterwards the arm returns to its starting position.
- **RTC (`--inference.*` lines):** without them, the arm stops for 0.5–1.0 s every time the policy makes a new prediction (about every 1.7 s). With `--inference.type=rtc` the next prediction is computed while the arm keeps moving; `--inference.queue_threshold=45` refills earlier and `--inference.action_starvation_grace_s=5.0` prevents laptop GPU spikes (>1 s) from aborting the rollout. If RTC gives an error or feels sluggish, remove all 6 `--inference.*` lines to fall back to `--inference.type=sync`.

## 5. Option B: run and record video from both cameras

The `episodic` strategy runs a fixed number of attempts and saves each one as an episode of a LeRobot dataset: video from both cameras, joint positions and the policy's commands.

```powershell
python -m lerobot.scripts.lerobot_rollout `
  --strategy.type=episodic `
  --policy.path="swagatk/smolvla_so101_task1_100ep_bs32" `
  --device=cuda `
  --inference.type=rtc `
  --inference.rtc.mode=guided `
  --inference.rtc.execution_horizon=10 `
  --inference.rtc.max_guidance_weight=10.0 `
  --inference.queue_threshold=45 `
  --inference.action_starvation_grace_s=5.0 `
  --robot.type=so101_follower `
  --robot.port=COM6 `
  --robot.id=my_so101_follower `
  --robot.num_read_retries=40 `
  --robot.max_relative_target=25 `
  --robot.position_p_coefficient=12 `
  --robot.cameras='{ top: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: DSHOW}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: DSHOW} }' `
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' `
  --dataset.repo_id=local/rollout_smolvla_so101_task1 `
  --dataset.single_task="Pick up the cube and place it in the green box" `
  --dataset.num_episodes=10 `
  --dataset.episode_time_s=45 `
  --dataset.reset_time_s=20 `
  --dataset.streaming_encoding=true `
  --dataset.encoder_threads=2 `
  --dataset.push_to_hub=false `
  --display_data=false `
  --play_sounds=true
```

- **Start pose:** place the follower arm in its resting start pose before launching — LeRobot captures that initial pose on connect and returns to it automatically between episodes and on exit.
- **Attempts:** `--dataset.num_episodes=10` attempts of up to `--dataset.episode_time_s=45` seconds each.
- **Between attempts:** the arm returns to its starting position, and you have `--dataset.reset_time_s=20` seconds to put the cube somewhere new. `--dataset.streaming_encoding=true` encodes camera frames into MP4 in real time during each attempt so episode saves are near-instant without writing temporary PNGs.
- **Keyboard (captured globally on Windows — do not type `n`, `r`, or `q` in other apps during a rollout):**

  | Key | Action |
  |---|---|
  | **→** (right arrow) or **`n`** | end the current attempt or the reset time early |
  | **←** (left arrow) or **`r`** | discard the current attempt and record it again |
  | **Esc** or **`q`** | stop the session |

- **Where it is saved:** `%USERPROFILE%\.cache\huggingface\lerobot\local\rollout_smolvla_so101_task1_<date>_<time>` (LeRobot adds the date and time to the name).
- **Watch an attempt** (zero-based episode number) with VLC:
  ```powershell
  python utilities\view_episode.py "$env:USERPROFILE\.cache\huggingface\lerobot\local\rollout_smolvla_so101_task1_<date>_<time>" 0
  ```
  You can also upload it (see [camera_setup.md](camera_setup.md)) and watch both cameras side by side in the [LeRobot dataset visualizer](https://huggingface.co/spaces/lerobot/visualize_dataset).
- **Keep evaluation data separate:** never merge these episodes into the training dataset. They contain the policy's behaviour, not demonstrations.

---

## 6. Check the log

| Log line | Good | Problem |
|---|---|---|
| `Policy loaded: type=smolvla, device=` | `cuda` | `cpu`: the GPU is not used (see section 1) |
| `Rollout: loop ... Hz` | close to 30 Hz | much lower: the arm keeps stopping |
| `Rollout: ... infer ... ms` | well under 1,700 ms on average | the first prediction is slower while the GPU warms up |
| `Rollout: ... GPU x/4.0 GiB` | below the GPU's memory | `CUDA out of memory`: close other programs that use the GPU |
| `Control loop is running slower (... Hz)` | absent with RTC | without RTC it appears once per prediction |
| `had to be clamped to be safe` | occasional | many: the limit slows the arm (see section 3) |

## 7. Evaluate a policy fairly

1. Run 10 or more attempts with Option B, and vary the cube's position and colour the way the training data does.
2. For each attempt, note where it failed: **reaching**, **grasping**, **carrying** or **placing**, or success.
3. Compare policies or checkpoints with the same number of attempts and similar cube positions.
4. Use the failure pattern to decide what to do next:

   | Where it fails | What to do |
   |---|---|
   | Reaches the cube but misses or drops it | Train longer or with batch 32 first |
   | Fails mostly for certain colours or positions | Record about 20–30 more episodes of those cases |
   | Does not head towards the cube at all | Check camera positions and lighting against the recording, then record more data |
