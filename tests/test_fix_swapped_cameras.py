"""Tests for utilities/fix_swapped_cameras.py on small synthetic datasets (no LeRobot, GPU or network needed)."""

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parents[1] / "utilities"))
import fix_swapped_cameras as fix

TOP, WRIST = "observation.images.top", "observation.images.wrist"
FPS, LENGTH = 10, 20
SCENE = np.kron(np.random.default_rng(0).integers(0, 255, (12, 40), dtype=np.uint8), np.ones((8, 8), np.uint8))


def write_video(path, moving_flags):
    """One file holding an episode per flag: a shifting scene (wrist) or a still one (top)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)
        stream.width, stream.height, stream.pix_fmt, stream.time_base = 128, 96, "yuv420p", Fraction(1, FPS)
        stream.bit_rate = 2_000_000
        for moving in moving_flags:
            for i in range(LENGTH):
                x = i * 9 if moving else 0
                image = np.repeat(SCENE[:, x:x + 128, None], 3, axis=2)
                out.mux(stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")))
        out.mux(stream.encode())


def make_dataset(root, files, wrist_offset=0.0):
    """files: for each video file, a list with True for every swapped episode."""
    rows = []
    for f, flags in enumerate(files):
        write_video(root / f"videos/{TOP}/chunk-000/file-{f:03d}.mp4", flags)
        write_video(root / f"videos/{WRIST}/chunk-000/file-{f:03d}.mp4", [not s for s in flags])
        for i, swapped in enumerate(flags):
            row = {"episode_index": len(rows), "length": LENGTH}
            for key in (TOP, WRIST):
                shows_top = (key == TOP) != swapped
                start = i * LENGTH / FPS + (wrist_offset if key == WRIST else 0)
                row |= {f"videos/{key}/chunk_index": 0, f"videos/{key}/file_index": f,
                        f"videos/{key}/from_timestamp": start}
                value = (0.2 if shows_top else 0.7) + 0.01 * len(rows)
                for name in ("min", "max", "mean", "std", "q01", "q99"):
                    row[f"stats/{key}/{name}"] = [[[value]]] * 3
                row[f"stats/{key}/count"] = [LENGTH + len(rows)]
            rows.append(row)
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "meta/episodes/chunk-000/file-000.parquet")
    feature = {"dtype": "video", "shape": [96, 128, 3]}
    info = {"codebase_version": "v3.0", "fps": FPS, "total_episodes": len(rows),
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": {TOP: feature, WRIST: feature}}
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/stats.json").write_text(json.dumps({"action": {"mean": [1.5]}, TOP: {}, WRIST: {}}))
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000/file-000.parquet").write_bytes(b"joint data")
    (root / "extracted_episodes").mkdir()
    (root / "extracted_episodes/old.mp4").write_bytes(b"old clip")
    return root


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def swapped_dataset(tmp_path):
    return make_dataset(tmp_path / "src", [[False, False], [True, True], [True]])


def test_corrects_only_the_swapped_files(swapped_dataset, tmp_path):
    before = hashes(swapped_dataset)
    assert fix.fix_dataset(swapped_dataset, tmp_path / "new", TOP, WRIST) == [2, 3, 4]
    after = hashes(tmp_path / "new")
    assert hashes(swapped_dataset) == before  # source untouched
    name = "videos/{}/chunk-000/file-{:03d}.mp4".format
    assert after[name(TOP, 0)] == before[name(TOP, 0)] and after[name(WRIST, 0)] == before[name(WRIST, 0)]
    for f in (1, 2):
        assert after[name(TOP, f)] == before[name(WRIST, f)] and after[name(WRIST, f)] == before[name(TOP, f)]
    assert after["data/chunk-000/file-000.parquet"] == before["data/chunk-000/file-000.parquet"]
    assert not any(p.startswith("extracted_episodes") for p in after)
    assert not (tmp_path / "new.partial").exists()
    assert json.loads((tmp_path / "new/camera_fix.json").read_text())["swapped_episodes"] == [2, 3, 4]


def test_statistics_follow_the_videos(swapped_dataset, tmp_path):
    fix.fix_dataset(swapped_dataset, tmp_path / "new", TOP, WRIST)
    rel = "meta/episodes/chunk-000/file-000.parquet"
    old, new = pq.read_table(swapped_dataset / rel), pq.read_table(tmp_path / "new" / rel)
    assert new.schema == old.schema
    values = [v[0][0][0] for v in new[f"stats/{TOP}/mean"].to_pylist()]
    np.testing.assert_allclose(values, [0.2, 0.21, 0.22, 0.23, 0.24])
    stats = json.loads((tmp_path / "new/meta/stats.json").read_text())
    counts = np.arange(LENGTH, LENGTH + 5)
    mean = (np.array(values) * counts).sum() / counts.sum()
    std = np.sqrt(((np.array(values) ** 2 + (values - mean) ** 2) * counts).sum() / counts.sum())
    np.testing.assert_allclose(stats[TOP]["mean"], np.full((3, 1, 1), mean))
    np.testing.assert_allclose(stats[TOP]["std"], np.full((3, 1, 1), std))
    assert stats[TOP]["count"] == [int(counts.sum())]
    np.testing.assert_allclose([stats[TOP]["q01"][0][0][0], stats[TOP]["q99"][0][0][0]], [0.2, 0.24])
    assert stats["action"] == {"mean": [1.5]}


def test_correct_dataset_is_left_alone(tmp_path):
    src = make_dataset(tmp_path / "src", [[False, False]])
    assert fix.fix_dataset(src, tmp_path / "new", TOP, WRIST) == []
    assert not (tmp_path / "new").exists()


def test_dry_run_writes_nothing(swapped_dataset, tmp_path):
    assert fix.fix_dataset(swapped_dataset, tmp_path / "new", TOP, WRIST, dry_run=True) == [2, 3, 4]
    assert [p.name for p in tmp_path.iterdir()] == ["src"]


def test_refuses_file_with_correct_and_swapped_episodes(tmp_path):
    src = make_dataset(tmp_path / "src", [[False, True]])
    with pytest.raises(fix.DatasetError, match="both correct and swapped"):
        fix.fix_dataset(src, tmp_path / "new", TOP, WRIST)
    assert not (tmp_path / "new").exists()


def test_refuses_different_timestamps(tmp_path):
    src = make_dataset(tmp_path / "src", [[True, True]], wrist_offset=-0.1)
    with pytest.raises(fix.DatasetError, match="different from_timestamp"):
        fix.fix_dataset(src, tmp_path / "new", TOP, WRIST)


def test_refuses_unclear_episodes(tmp_path):
    src = make_dataset(tmp_path / "src", [[False]])
    write_video(src / f"videos/{WRIST}/chunk-000/file-000.mp4", [False])  # two still cameras
    with pytest.raises(fix.DatasetError, match="Cannot tell"):
        fix.fix_dataset(src, tmp_path / "new", TOP, WRIST)


def test_refuses_existing_or_nested_target(swapped_dataset, tmp_path):
    (tmp_path / "new").mkdir()
    with pytest.raises(fix.DatasetError, match="already exists"):
        fix.fix_dataset(swapped_dataset, tmp_path / "new", TOP, WRIST)
    with pytest.raises(fix.DatasetError, match="outside"):
        fix.fix_dataset(swapped_dataset, swapped_dataset / "new", TOP, WRIST)


def test_kaggle_notebook_check_finds_swapped_cameras(swapped_dataset):
    """Step 4 of the Kaggle notebook reports the same episodes as this script."""
    notebook = json.loads((Path(__file__).parents[1] / "finetune_smolvla_so101_kaggle.ipynb").read_text("utf-8"))
    cell = next("".join(c["source"]) for c in notebook["cells"] if c["id"] == "k4-dataset")
    ns = {}
    exec(cell.split("camera_check = '''")[1].split("'''")[0], ns)
    rows = pq.read_table(swapped_dataset / "meta/episodes/chunk-000/file-000.parquet").to_pydict()
    meta = SimpleNamespace(
        episodes=rows,
        get_video_file_path=lambda e, key: f"videos/{key}/chunk-000/file-{rows[f'videos/{key}/file_index'][e]:03d}.mp4",
    )
    assert ns["swapped_episodes"](SimpleNamespace(root=swapped_dataset, fps=FPS, meta=meta)) == [2, 3, 4]


@pytest.mark.parametrize("args, code", [([], 3), (["--from-episode", "2"], 3), (["--from-episode", "9"], 1)])
def test_check_exit_codes(swapped_dataset, monkeypatch, args, code):
    before = hashes(swapped_dataset)
    monkeypatch.setattr(sys, "argv", ["fix", str(swapped_dataset), "--check", *args])
    assert fix.main() == code
    assert hashes(swapped_dataset) == before


def test_check_passes_on_correct_dataset(tmp_path, monkeypatch):
    src = make_dataset(tmp_path / "src", [[False, False]])
    monkeypatch.setattr(sys, "argv", ["fix", str(src), "--check"])
    assert fix.main() == 0
