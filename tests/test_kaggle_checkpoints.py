"""Tests for the Hub checkpoint helpers in finetune_smolvla_so101_kaggle.ipynb (no GPU or network needed)."""

import ast
import json
import shutil
from pathlib import Path

import sys
import types

import pytest


class RepositoryNotFoundError(Exception):
    pass


# Stand-in for huggingface_hub, so these tests need neither the package nor a network connection
_errors = types.ModuleType("huggingface_hub.errors")
_errors.RepositoryNotFoundError = RepositoryNotFoundError
_hub = types.ModuleType("huggingface_hub")
_hub.HfApi = _hub.snapshot_download = None
_hub.errors = _errors

NOTEBOOK = Path(__file__).parents[1] / "finetune_smolvla_so101_kaggle.ipynb"
CELLS = {c["id"]: "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]}
REPO = "user/repo"


def write_safetensors(path, n_bytes=64):
    header = json.dumps({"w": {"dtype": "U8", "shape": [n_bytes], "data_offsets": [0, n_bytes]}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"\1" * n_bytes)


class FakeHub:
    """Stands in for HfApi and snapshot_download: repo files live in a local folder."""

    def __init__(self, root):
        self.root = root
        self.deleted = []

    def list_repo_files(self, repo_id, **kwargs):
        if not (self.root / repo_id).exists():
            raise RepositoryNotFoundError("missing")
        base = self.root / repo_id
        return [str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()]

    def delete_folder(self, path_in_repo, *, repo_id, **kwargs):
        self.deleted.append(path_in_repo)
        shutil.rmtree(self.root / repo_id / path_in_repo)

    def snapshot_download(self, repo_id, *, allow_patterns, local_dir, **kwargs):
        prefix = allow_patterns.rstrip("*")
        base = self.root / repo_id
        for p in base.rglob("*"):
            rel = str(p.relative_to(base))
            if p.is_file() and rel.startswith(prefix):
                dest = Path(local_dir) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(p, dest)


@pytest.fixture
def env(tmp_path):
    hub = FakeHub(tmp_path / "hub")
    ns = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "huggingface_hub", _hub)
        mp.setitem(sys.modules, "huggingface_hub.errors", _errors)
        exec(CELLS["k5-helpers"], ns)
    ns["snapshot_download"] = hub.snapshot_download
    return ns, hub, tmp_path / "out"


def make_checkpoint(ns, root, step):
    ckpt = root / f"{step:06d}"
    for rel in ns["REQUIRED_CHECKPOINT_FILES"]:
        path = ckpt / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".safetensors":
            write_safetensors(path)
        else:
            path.write_text(json.dumps({"step": step, "steps": [{"state_file": "stats.safetensors"}]}))
    write_safetensors(ckpt / "pretrained_model/stats.safetensors")
    return ckpt


def hub_ckpts(hub):
    return hub.root / REPO / "checkpoints"


def test_all_code_cells_parse():
    for cell_id, source in CELLS.items():
        if not cell_id.endswith(("intro", "after")):
            ast.parse(source)


def test_fresh_start_when_repo_missing_or_empty(env):
    ns, hub, out = env
    assert ns["download_resume_checkpoint"](hub, REPO, out) is None
    (hub.root / REPO).mkdir(parents=True)
    assert ns["download_resume_checkpoint"](hub, REPO, out) is None


def test_resume_downloads_newest_checkpoint(env):
    ns, hub, out = env
    for step in (1000, 2000, 10000):
        make_checkpoint(ns, hub_ckpts(hub), step)
    ckpt = ns["download_resume_checkpoint"](hub, REPO, out)
    assert ckpt == out / "checkpoints" / "010000"
    assert ns["checkpoint_problem"](ckpt) is None


def test_resume_skips_damaged_checkpoint(env):
    ns, hub, out = env
    make_checkpoint(ns, hub_ckpts(hub), 1000)
    (make_checkpoint(ns, hub_ckpts(hub), 2000) / "training_state/optimizer_state.safetensors").write_bytes(b"x")
    assert ns["download_resume_checkpoint"](hub, REPO, out).name == "001000"
    assert not (out / "checkpoints" / "002000").exists()


def test_no_silent_restart_when_all_hub_checkpoints_are_damaged(env):
    ns, hub, out = env
    (make_checkpoint(ns, hub_ckpts(hub), 1000) / "pretrained_model/model.safetensors").unlink()
    with pytest.raises(RuntimeError, match="none is complete"):
        ns["download_resume_checkpoint"](hub, REPO, out)


def test_prune_hub_keeps_newest(env):
    ns, hub, _ = env
    for step in range(1000, 7000, 1000):
        make_checkpoint(ns, hub_ckpts(hub), step)
    (hub.root / REPO / "logs").mkdir()
    (hub.root / REPO / "logs" / "a.log").write_text("x")
    ns["prune_hub_checkpoints"](hub, REPO, keep=4)
    assert ns["hub_checkpoint_names"](hub, REPO) == ["003000", "004000", "005000", "006000"]
    ns["prune_hub_checkpoints"](hub, REPO, keep=4)
    assert len(hub.deleted) == 2
    assert (hub.root / REPO / "logs" / "a.log").exists()


def test_prune_local_keeps_newest_complete(env, tmp_path):
    ns, _, _ = env
    root = tmp_path / "local"
    for step in (1, 2, 3):
        make_checkpoint(ns, root, step)
    (make_checkpoint(ns, root, 4) / "pretrained_model/model.safetensors").write_bytes(b"")  # being written
    (root / "last").symlink_to("000003")
    ns["prune_local_checkpoints"](root)
    assert sorted(p.name for p in root.iterdir()) == ["000002", "000003", "000004", "last"]


@pytest.fixture
def fp32_make_policy(env, tmp_path):
    """make_policy as patched by the notebook, on top of a loader that rounds to bfloat16 as LeRobot does for SmolVLA."""
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    def make_policy(cfg=None, pretrained_path=None):
        policy = torch.nn.Linear(3, 2).to(torch.bfloat16)
        if pretrained_path is not None:
            policy.load_state_dict(safetensors_torch.load_file(pretrained_path / "model.safetensors"))
        return policy

    lerobot, scripts, train = (types.ModuleType(n) for n in ("lerobot", "lerobot.scripts", "lerobot.scripts.lerobot_train"))
    lerobot.scripts, scripts.lerobot_train = scripts, train
    train.make_policy = make_policy
    train.main = lambda: pytest.fail("importing the script must not start training")
    with pytest.MonkeyPatch.context() as mp:
        for module in (lerobot, scripts, train):
            mp.setitem(sys.modules, module.__name__, module)
        exec(env[0]["FP32_TRAIN_SCRIPT"], {"__name__": "__mp_main__"})  # as in a data loading worker
    return train.make_policy, torch, safetensors_torch.save_file


def test_fp32_script_converts_a_fresh_policy(fp32_make_policy):
    make_policy, torch, _ = fp32_make_policy
    assert {p.dtype for p in make_policy(cfg=None).parameters()} == {torch.float32}


def test_fp32_script_restores_exact_weights_on_resume(fp32_make_policy, tmp_path):
    make_policy, torch, save_file = fp32_make_policy
    saved = {"weight": torch.full((2, 3), 0.1234567), "bias": torch.tensor([1.0001, -3.0003])}
    save_file(saved, tmp_path / "model.safetensors")
    assert not torch.equal(saved["weight"], saved["weight"].bfloat16().float())  # rounding would be visible
    policy = make_policy(cfg=None, pretrained_path=tmp_path)
    for name, value in saved.items():
        assert torch.equal(policy.state_dict()[name], value)
    assert all(p.requires_grad for p in policy.parameters())
