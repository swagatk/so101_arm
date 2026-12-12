"""Tests for the checkpoint helpers in finetune_smolvla_so101_colab.ipynb (no GPU, torch or Colab needed)."""

import ast
import json
import shutil
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).parents[1] / "finetune_smolvla_so101_colab.ipynb"
CELLS = {c["id"]: c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]}
WEIGHTS = "pretrained_model/model.safetensors"


def write_safetensors(path, n_bytes=64):
    header = json.dumps({"w": {"dtype": "U8", "shape": [n_bytes], "data_offsets": [0, n_bytes]}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"\1" * n_bytes)


def make_checkpoint(root, step):
    ckpt = root / f"{step:06d}"
    for rel in HELPERS["REQUIRED_CHECKPOINT_FILES"]:
        path = ckpt / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".safetensors":
            write_safetensors(path)
        else:
            path.write_text(json.dumps({"step": step, "steps": [{"state_file": "stats.safetensors"}]}))
    write_safetensors(ckpt / "pretrained_model/stats.safetensors")
    return ckpt


def load_helpers():
    namespace = {}
    exec("".join(CELLS["cell-06b-checkpoint-helpers"]["source"]), namespace)
    return namespace


HELPERS = load_helpers()


@pytest.fixture
def env(tmp_path):
    h = load_helpers()
    h["require_drive_mounted"] = lambda: None
    return h, tmp_path / "local", tmp_path / "drive"


def names(root):
    return sorted(p.name for p in root.iterdir())


def test_all_code_cells_parse():
    for cell in CELLS.values():
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))


def test_pruned_checkpoints_are_never_copied_again(env, capsys):
    """Regression: pruned checkpoints used to be re-copied to Drive on every watcher tick."""
    h, local, drive = env
    for step in range(1000, 9000, 1000):
        make_checkpoint(local, step)
        for _ in range(3):
            h["sync_checkpoints"](local, drive, step, keep_drive=4)
    copied = [line for line in capsys.readouterr().out.splitlines() if "Copying" in line]
    assert len(copied) == 8
    assert names(drive) == ["005000", "006000", "007000", "008000"]
    assert names(local) == ["007000", "008000"]


def test_keep_all_on_drive(env):
    h, local, drive = env
    for step in (1, 2, 3):
        make_checkpoint(local, step)
        h["sync_checkpoints"](local, drive, step, keep_drive=None)
    assert len(names(drive)) == 3


def test_unfinished_step_is_not_copied(env):
    h, local, drive = env
    make_checkpoint(local, 1000)
    make_checkpoint(local, 2000)
    h["sync_checkpoints"](local, drive, finished_step=1000, keep_drive=4)
    assert names(drive) == ["001000"]


@pytest.mark.parametrize("rel", [*HELPERS["REQUIRED_CHECKPOINT_FILES"], "pretrained_model/stats.safetensors"])
@pytest.mark.parametrize("damage", ["missing", "empty", "truncated"])
def test_damaged_checkpoint_is_rejected(tmp_path, rel, damage):
    ckpt = make_checkpoint(tmp_path, 1000)
    assert HELPERS["checkpoint_problem"](ckpt) is None
    path = ckpt / rel
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"" if damage == "empty" else path.read_bytes()[:-1])
    assert HELPERS["checkpoint_problem"](ckpt) is not None


def test_failed_copy_deletes_nothing(env):
    h, local, drive = env
    for step in (1, 2):
        make_checkpoint(local, step)
        h["sync_checkpoints"](local, drive, step, keep_drive=2)
    make_checkpoint(local, 3)

    def full_drive(*args):
        raise OSError("No space left on device")

    h["copy_checkpoint"] = full_drive
    with pytest.raises(OSError):
        h["sync_checkpoints"](local, drive, 3, keep_drive=2)
    assert names(drive) == ["000001", "000002"]
    assert names(local) == ["000001", "000002", "000003"]


def test_resume_falls_back_to_previous_good_checkpoint(env):
    h, local, drive = env
    make_checkpoint(drive, 1000)
    (make_checkpoint(drive, 2000) / WEIGHTS).write_bytes(b"")
    assert h["find_resume_checkpoint"](local, drive) == local / "001000"
    assert h["checkpoint_problem"](local / "001000") is None


def test_resume_uses_newest_of_local_and_drive(env):
    h, local, drive = env
    make_checkpoint(local, 1000)
    make_checkpoint(drive, 2000)
    assert h["find_resume_checkpoint"](local, drive).name == "002000"
    make_checkpoint(local, 3000)
    assert h["find_resume_checkpoint"](local, drive).name == "003000"


def test_damaged_drive_copy_is_replaced(env):
    h, local, drive = env
    make_checkpoint(local, 1000)
    shutil.copytree(local / "001000", drive / "001000")
    (drive / "001000" / WEIGHTS).write_bytes(b"")
    h["sync_checkpoints"](local, drive, 1000, keep_drive=4)
    assert h["checkpoint_problem"](drive / "001000") is None


def test_no_silent_restart_when_all_drive_checkpoints_are_damaged(env):
    h, local, drive = env
    assert h["find_resume_checkpoint"](local, drive) is None
    (make_checkpoint(drive, 1000) / WEIGHTS).unlink()
    with pytest.raises(RuntimeError, match="none is usable"):
        h["find_resume_checkpoint"](local, drive)


def test_unmounted_drive_is_an_error(tmp_path):
    h = load_helpers()
    h["DRIVE_MOUNT"] = tmp_path
    with pytest.raises(RuntimeError, match="not mounted"):
        h["sync_checkpoints"](tmp_path / "l", tmp_path / "d", 1, 4)


def test_resume_batch_size():
    choose = HELPERS["choose_resume_batch_size"]
    assert choose(64, 32, None) == 32  # A100 -> T4
    assert choose(32, 32, None) == 32  # L4 -> T4: fits, unchanged
    assert choose(16, 48, None) == 16  # T4 -> L4: unchanged
    assert choose(32, 48, 8) == 8  # explicit setting wins
