"""Make a corrected copy of a LeRobot v3 dataset in which some episodes have the top and wrist cameras swapped.

    python utilities/fix_swapped_cameras.py <dataset_dir> <new_dataset_dir> [--dry-run]
    python utilities/fix_swapped_cameras.py <dataset_dir> --check [--from-episode N]

The overhead (top) camera does not move, the wrist camera does. The script samples frames from both videos of every
episode, finds the episodes whose fixed view is stored under "wrist", and exchanges their videos and image statistics.
Whole video files are exchanged without re-encoding, so there is no quality loss. The source is only read. The copy is
checked in the same way before it gets its final name.

With --check nothing is written. Exit code: 0 = cameras correct, 3 = swapped episodes found, 1 = could not check.

Needs av, numpy and pyarrow, which are part of the lerobot environment.
"""

import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SAMPLE_POINTS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.99)  # Fractions of the episode
PIXEL_TOLERANCE = 12  # Grey levels (0-255) within which a pixel counts as unchanged
MIN_MARGIN = 0.1  # Smallest difference in unchanged-pixel share that decides which camera is fixed
EXIT_SWAPPED = 3
SKIP_DIRS = {"extracted_episodes", ".cache"}  # Clips made from the old videos; download cache


class DatasetError(RuntimeError):
    """The dataset cannot be corrected safely."""


def episode_files(root: Path) -> list[Path]:
    files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    if not files:
        raise DatasetError(f"No episode metadata in {root / 'meta' / 'episodes'}: is this a LeRobot v3 dataset?")
    return files


def load_episodes(root: Path, top: str, wrist: str) -> list[dict]:
    """Episode number, length and video location of each camera, sorted by episode."""
    fields = ("chunk_index", "file_index", "from_timestamp")
    columns = ["episode_index", "length"] + [f"videos/{key}/{f}" for key in (top, wrist) for f in fields]
    rows = []
    for path in episode_files(root):
        rows += pq.read_table(path, columns=columns).to_pylist()
    return sorted(rows, key=lambda r: r["episode_index"])


def video_file(root: Path, info: dict, key: str, episode: dict) -> Path:
    return root / info["video_path"].format(
        video_key=key,
        chunk_index=episode[f"videos/{key}/chunk_index"],
        file_index=episode[f"videos/{key}/file_index"],
    )


def static_share(path: Path, start: float, length: int, fps: float) -> float:
    """Share of pixels that stay close to their median over the episode: high for a fixed camera."""
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for point in SAMPLE_POINTS:
            t = start + int(point * (length - 1)) / fps
            container.seek(int(t / stream.time_base), stream=stream)
            frame = next((f for f in container.decode(stream) if f.time >= t - 0.5 / fps), None)
            if frame is None:
                raise DatasetError(f"{path} has no frame at {t:.2f} s")
            frames.append(frame.reformat(width=160, height=120, format="gray").to_ndarray())
    stack = np.stack(frames).astype(np.float32)
    return float((np.abs(stack - np.median(stack, axis=0)) < PIXEL_TOLERANCE).mean())


def find_swapped(root: Path, info: dict, episodes: list[dict], top: str, wrist: str) -> tuple[list[int], float]:
    """Episodes whose fixed view is stored under the wrist key, and the smallest margin of all decisions."""

    def score(job):
        episode, key = job
        start = episode[f"videos/{key}/from_timestamp"]
        return static_share(video_file(root, info, key, episode), start, episode["length"], info["fps"])

    with ThreadPoolExecutor() as pool:
        scores = list(pool.map(score, [(e, key) for e in episodes for key in (top, wrist)]))
    margins = [t - w for t, w in zip(scores[::2], scores[1::2])]
    unclear = [e["episode_index"] for e, m in zip(episodes, margins) if abs(m) < MIN_MARGIN]
    if unclear:
        raise DatasetError(f"Cannot tell which camera is fixed in episodes {unclear}: check them by eye.")
    return [e["episode_index"] for e, m in zip(episodes, margins) if m < 0], min(map(abs, margins))


def files_to_exchange(root: Path, info: dict, episodes: list[dict], swapped: set[int], top: str, wrist: str) -> dict:
    """Map each video path (relative) to the source path whose content it must get."""
    exchange, wanted = {}, {}
    for e in episodes:
        number, is_swapped = e["episode_index"], e["episode_index"] in swapped
        paths = [video_file(root, info, key, e).relative_to(root) for key in (top, wrist)]
        for path in paths:
            if wanted.setdefault(path, is_swapped) != is_swapped:
                raise DatasetError(f"{path} holds both correct and swapped episodes: it would have to be re-encoded.")
        if is_swapped:
            for field in ("chunk_index", "file_index", "from_timestamp"):
                if e[f"videos/{top}/{field}"] != e[f"videos/{wrist}/{field}"]:
                    raise DatasetError(f"Episode {number}: the cameras have a different {field}; cannot exchange files.")
            exchange[paths[0]], exchange[paths[1]] = root / paths[1], root / paths[0]
    return exchange


def exchange_stats_columns(table: pa.Table, swapped: set[int], top: str, wrist: str) -> pa.Table:
    """Exchange the per-episode image statistics of the swapped episodes."""
    rows = [n in swapped for n in table["episode_index"].to_pylist()]
    for name in table.column_names:
        if not name.startswith(f"stats/{top}/"):
            continue
        other = name.replace(top, wrist)
        a, b = table[name].to_pylist(), table[other].to_pylist()
        for column, own, foreign in ((name, a, b), (other, b, a)):
            values = [f if s else o for s, o, f in zip(rows, own, foreign)]
            field = table.schema.field(column)
            index = table.schema.get_field_index(column)
            table = table.set_column(index, field, pa.array(values, type=field.type))
    return table


def aggregate_image_stats(tables: list[pa.Table], key: str) -> dict:
    """Dataset-level statistics from per-episode ones, as LeRobot 0.7.1's aggregate_feature_stats does it."""
    prefix = f"stats/{key}/"
    names = [n[len(prefix):] for n in tables[0].column_names if n.startswith(prefix)]
    s = {n: np.array([v for t in tables for v in t[prefix + n].to_pylist()]) for n in names}
    count = s["count"].reshape(-1, *[1] * (s["mean"].ndim - 1))
    mean = (s["mean"] * count).sum(0) / count.sum()
    variance = ((s["std"] ** 2 + (s["mean"] - mean) ** 2) * count).sum(0) / count.sum()
    out = {"min": s["min"].min(0), "max": s["max"].max(0), "mean": mean, "std": np.sqrt(variance),
           "count": s["count"].sum(0)}
    for n in names:
        if n.startswith("q") and n[1:].isdigit():
            out[n] = s[n].min(0) if int(n[1:]) <= 50 else s[n].max(0)
    return {n: v.tolist() for n, v in out.items()}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def write_corrected_copy(src: Path, dst: Path, swapped: set[int], exchange: dict, top: str, wrist: str) -> None:
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        if path.is_file() and rel.parts[0] not in SKIP_DIRS:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(exchange.get(rel, path), dst / rel)
    for rel, source in exchange.items():
        if sha256(dst / rel) != sha256(source):
            raise DatasetError(f"{rel} was not copied correctly")

    tables = []
    for path in episode_files(dst):
        tables.append(exchange_stats_columns(pq.read_table(path), swapped, top, wrist))
        pq.write_table(tables[-1], path, compression="snappy")
    stats_path = dst / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    for key in (top, wrist):
        stats[key] = aggregate_image_stats(tables, key)
    stats_path.write_text(json.dumps(stats, indent=4), encoding="utf-8")


def load_dataset(src: Path, top: str, wrist: str) -> tuple[dict, list[dict]]:
    """Read info.json and the episodes, and check that this script can handle them."""
    if not (src / "meta" / "info.json").is_file():
        raise DatasetError(f"No meta/info.json in {src}")
    info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    if not str(info.get("codebase_version", "")).startswith("v3"):
        raise DatasetError(f"Expected a LeRobot v3 dataset, found {info.get('codebase_version')}")
    for key in (top, wrist):
        if key not in info["features"]:
            raise DatasetError(f"No camera {key} in this dataset")
    episodes = load_episodes(src, top, wrist)
    if len(episodes) != info["total_episodes"]:
        raise DatasetError(f"info.json says {info['total_episodes']} episodes, the metadata has {len(episodes)}")
    return info, episodes


def check_dataset(src: Path, top: str, wrist: str, first: int = 0) -> list[int]:
    """Return the swapped episodes, looking only at episode `first` and later. Writes nothing."""
    info, episodes = load_dataset(src, top, wrist)
    episodes = [e for e in episodes if e["episode_index"] >= first]
    if not episodes:
        raise DatasetError(f"No episodes from {first} on")
    swapped, _ = find_swapped(src, info, episodes, top, wrist)
    if swapped:
        print(f"SWAPPED CAMERAS in {len(swapped)} of {len(episodes)} episodes checked: {swapped}")
    else:
        print(f"Cameras correct in all {len(episodes)} episodes checked.")
    return swapped


def fix_dataset(src: Path, dst: Path, top: str, wrist: str, dry_run: bool = False) -> list[int]:
    """Write a corrected copy of src to dst; return the episodes that were swapped."""
    src, dst = src.resolve(), dst.resolve()
    if dst.exists():
        raise DatasetError(f"{dst} already exists: choose a new folder.")
    if src == dst or src in dst.parents:
        raise DatasetError("The new folder must be outside the source dataset.")
    info, episodes = load_dataset(src, top, wrist)
    if info["features"][top] != info["features"][wrist]:
        raise DatasetError("The cameras have different video settings, so files cannot simply be exchanged.")
    print(f"Checking {len(episodes)} episodes...")
    swapped, margin = find_swapped(src, info, episodes, top, wrist)
    print(f"Swapped episodes ({len(swapped)}): {swapped}\nSmallest margin: {margin:.2f} (needs {MIN_MARGIN})")
    if not swapped:
        print("Nothing to correct; no copy written.")
        return []
    exchange = files_to_exchange(src, info, episodes, set(swapped), top, wrist)
    print(f"Video files to exchange: {len(exchange) // 2} per camera")
    if dry_run:
        print("Dry run: nothing written.")
        return swapped

    partial = dst.with_name(dst.name + ".partial")
    if partial.exists():
        raise DatasetError(f"{partial} is left from an interrupted run: delete it first.")
    write_corrected_copy(src, partial, set(swapped), exchange, top, wrist)
    print("Checking the corrected copy...")
    still_swapped, _ = find_swapped(partial, info, load_episodes(partial, top, wrist), top, wrist)
    if still_swapped:
        raise DatasetError(f"Episodes {still_swapped} are still swapped in {partial}")
    record = {"script": Path(__file__).name, "source": src.name, "swapped_episodes": swapped,
              "exchanged_files": sorted(p.as_posix() for p in exchange),
              "source_info_sha256": sha256(src / "meta" / "info.json")}
    (partial / "camera_fix.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    partial.rename(dst)
    print(f"Done: {top.rsplit('.', 1)[-1]} is the fixed view in all {len(episodes)} episodes of {dst}")
    return swapped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset_dir", type=Path, help="Dataset to correct (only read)")
    parser.add_argument("new_dataset_dir", type=Path, nargs="?", help="New folder for the corrected copy")
    parser.add_argument("--top", default="observation.images.top", help="Key of the fixed camera")
    parser.add_argument("--wrist", default="observation.images.wrist", help="Key of the moving camera")
    parser.add_argument("--dry-run", action="store_true", help="Only report the swapped episodes")
    parser.add_argument("--check", action="store_true", help="Only check; exit code 3 if episodes are swapped")
    parser.add_argument("--from-episode", type=int, default=0, help="With --check: first episode to check")
    args = parser.parse_args()
    if args.check == bool(args.new_dataset_dir):
        parser.error("give either a new_dataset_dir or --check")
    try:
        if args.check:
            return EXIT_SWAPPED if check_dataset(args.dataset_dir, args.top, args.wrist, args.from_episode) else 0
        fix_dataset(args.dataset_dir, args.new_dataset_dir, args.top, args.wrist, args.dry_run)
    except DatasetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
