import argparse
from fractions import Fraction
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import av
import numpy as np
import pandas as pd


def load_info(dataset_dir: Path) -> dict:
    info_path = dataset_dir / "meta" / "info.json"
    if info_path.exists():
        with info_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def list_video_keys(dataset_dir: Path, info: dict) -> list[str]:
    keys = [
        k for k, v in info.get("features", {}).items()
        if isinstance(v, dict) and v.get("dtype") == "video"
    ]
    if keys:
        return keys

    videos_dir = dataset_dir / "videos"
    if not videos_dir.exists():
        return []

    # LeRobot v3: videos/<camera_key>/chunk-000/file-000.mp4
    v3_keys = [
        p.name for p in sorted(videos_dir.iterdir())
        if p.is_dir() and not p.name.startswith("chunk-")
    ]
    if v3_keys:
        return v3_keys

    # LeRobot v2: videos/chunk-000/<camera_key>/*.mp4
    v2_keys = sorted({
        cam_dir.name
        for chunk_dir in videos_dir.glob("chunk-*")
        if chunk_dir.is_dir()
        for cam_dir in chunk_dir.iterdir()
        if cam_dir.is_dir()
    })
    return v2_keys


def resolve_camera_key(requested: str, available_keys: list[str]) -> str:
    if requested in available_keys or not available_keys:
        return requested
    # Match suffix like 'top' -> 'observation.images.top'
    suffix_matches = [k for k in available_keys if k.endswith(f".{requested}")]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    substr_matches = [k for k in available_keys if requested in k]
    if len(substr_matches) == 1:
        return substr_matches[0]
    raise ValueError(
        f"Camera '{requested}' not found. Available cameras: {available_keys}"
    )


def find_episode_window(dataset_dir: Path, episode_idx: int, camera_key: str, default_fps: float):
    meta_parquet_files = sorted(
        glob.glob(str(dataset_dir / "meta" / "episodes" / "**" / "*.parquet"), recursive=True)
    )
    if meta_parquet_files:
        df = pd.concat([pd.read_parquet(p) for p in meta_parquet_files], ignore_index=True)
        matches = df[df["episode_index"] == episode_idx]
        if matches.empty:
            available = sorted(int(x) for x in df["episode_index"].dropna().unique())
            raise ValueError(
                f"Episode {episode_idx} not found. Available episodes: {available}"
            )
        row = matches.iloc[0]

        # Look for camera-specific timestamp columns first, then generic ones
        start_candidates = [
            f"videos/{camera_key}/from_timestamp",
            f"videos/observation.images.{camera_key}/from_timestamp",
            "from_timestamp",
            "timestamp_from",
        ]
        end_candidates = [
            f"videos/{camera_key}/to_timestamp",
            f"videos/observation.images.{camera_key}/to_timestamp",
            "to_timestamp",
            "timestamp_to",
        ]

        start_s = next((float(row[c]) for c in start_candidates if c in row.index and pd.notna(row[c])), None)
        end_s = next((float(row[c]) for c in end_candidates if c in row.index and pd.notna(row[c])), None)

        if start_s is None or end_s is None:
            # Fallback to frame offsets/lengths if timestamps aren't directly named
            from_frame = None
            for col in [
                f"videos/{camera_key}/from_frame",
                f"videos/observation.images.{camera_key}/from_frame",
                "from_frame",
                "dataset_from_index",
            ]:
                if col in row.index and pd.notna(row[col]):
                    from_frame = float(row[col])
                    break

            length = None
            for col in [
                "length",
                "num_frames",
                f"videos/{camera_key}/num_frames",
                f"videos/observation.images.{camera_key}/num_frames",
            ]:
                if col in row.index and pd.notna(row[col]):
                    length = float(row[col])
                    break

            if from_frame is not None and length is not None:
                start_s = from_frame / default_fps
                end_s = (from_frame + length) / default_fps
            elif length is not None and "episode_index" in df.columns:
                prior = df[df["episode_index"] < episode_idx]
                prior_frames = float(prior["length"].sum()) if "length" in prior.columns else 0.0
                start_s = prior_frames / default_fps
                end_s = (prior_frames + length) / default_fps
            else:
                raise KeyError(
                    f"Could not find timestamp or frame columns for episode {episode_idx}. "
                    f"Available columns: {list(df.columns)}"
                )

        # Look for explicit chunk/file index if present
        chunk_idx = 0
        file_idx = 0
        for c in [
            f"videos/{camera_key}/chunk_index",
            f"videos/observation.images.{camera_key}/chunk_index",
            "data/chunk_index",
            "chunk_index",
        ]:
            if c in row.index and pd.notna(row[c]):
                chunk_idx = int(row[c])
                break
        for c in [
            f"videos/{camera_key}/file_index",
            f"videos/observation.images.{camera_key}/file_index",
            "data/file_index",
            "file_index",
        ]:
            if c in row.index and pd.notna(row[c]):
                file_idx = int(row[c])
                break

        return start_s, end_s, chunk_idx, file_idx

    # Fallback for older LeRobot datasets using meta/episodes.jsonl
    jsonl_path = dataset_dir / "meta" / "episodes.jsonl"
    if jsonl_path.exists():
        cum_frames = 0
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                idx = int(rec["episode_index"])
                length = int(rec.get("length", 0))
                if idx == episode_idx:
                    return cum_frames / default_fps, (cum_frames + length) / default_fps, 0, 0
                if idx < episode_idx:
                    cum_frames += length
        raise ValueError(f"Episode {episode_idx} not found in meta/episodes.jsonl.")

    raise FileNotFoundError(f"No episode metadata found under {dataset_dir / 'meta'}.")


def locate_source_video(
    dataset_dir: Path,
    info: dict,
    camera_key: str,
    chunk_idx: int,
    file_idx: int,
    episode_idx: int,
) -> Path:
    # 1. Try the exact template from meta/info.json (e.g. LeRobot v3: videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4)
    video_path_tpl = info.get("video_path")
    if isinstance(video_path_tpl, str):
        try:
            rel_path = video_path_tpl.format(
                video_key=camera_key,
                episode_chunk=chunk_idx,
                chunk_index=chunk_idx,
                file_index=file_idx,
                episode_index=episode_idx,
            )
            candidate = dataset_dir / rel_path
            if candidate.exists():
                return candidate
        except KeyError:
            pass

    # 2. Try both LeRobot v3 (videos/<cam>/chunk-XXX) and v2 (videos/chunk-XXX/<cam>) directory layouts
    candidate_dirs = [
        dataset_dir / "videos" / camera_key / f"chunk-{chunk_idx:03d}",
        dataset_dir / "videos" / f"chunk-{chunk_idx:03d}" / camera_key,
    ]
    cam_dir = next((d for d in candidate_dirs if d.exists()), None)

    if cam_dir is None:
        matches = (
            list((dataset_dir / "videos").glob(f"*{camera_key}*/chunk-{chunk_idx:03d}"))
            + list((dataset_dir / "videos").glob(f"chunk-{chunk_idx:03d}/*{camera_key}*"))
        )
        if matches:
            cam_dir = matches[0]
        else:
            raise FileNotFoundError(
                f"Camera video directory not found for '{camera_key}' (chunk {chunk_idx:03d}) under {dataset_dir / 'videos'}"
            )

    for name in (f"file-{file_idx:03d}.mp4", f"episode_{episode_idx:06d}.mp4"):
        preferred = cam_dir / name
        if preferred.exists():
            return preferred

    mp4s = sorted(cam_dir.glob("*.mp4"))
    if not mp4s:
        raise FileNotFoundError(f"No .mp4 files found in {cam_dir}")
    return mp4s[0]


def find_vlc() -> str | None:
    from_path = shutil.which("vlc")
    if from_path:
        return from_path
    for candidate in (
        Path(r"C:\Program Files\VideoLAN\VLC\vlc.exe"),
        Path(r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe"),
    ):
        if candidate.exists():
            return str(candidate)
    return None


def iter_clip_frames(video_path: Path, start_s: float, end_s: float, default_fps: float):
    """Stream RGB frames in [start_s, end_s] using PyAV (avoids broken conda ffmpeg.exe DLLs)."""
    eps = 1e-3
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if start_s > 0 and stream.time_base is not None:
            target_pts = max(0, int(start_s / float(stream.time_base)))
            container.seek(target_pts, stream=stream, backward=True, any_frame=False)

        yielded = 0
        for frame in container.decode(stream):
            if frame.pts is not None and stream.time_base is not None:
                t = float(frame.pts * stream.time_base)
            elif frame.time is not None:
                t = float(frame.time)
            else:
                t = start_s + (yielded / default_fps)

            if t + eps < start_s:
                continue
            if t - eps > end_s:
                break
            yielded += 1
            yield frame.to_ndarray(format="rgb24")


def select_pyav_encoder(width: int, height: int, rate: Fraction) -> tuple[str, dict[str, str]]:
    for codec_name, opts in (
        ("libx264", {"crf": "22", "preset": "fast"}),
        ("libopenh264", {}),
        ("mpeg4", {}),
    ):
        try:
            ctx = av.CodecContext.create(codec_name, "w")
            ctx.width = width
            ctx.height = height
            ctx.pix_fmt = "yuv420p"
            ctx.time_base = Fraction(1, 1) / rate
            if opts:
                ctx.options = dict(opts)
            ctx.open()
            return codec_name, opts
        except Exception:
            continue
    raise RuntimeError("PyAV could not open an MP4 video encoder (tried libx264, libopenh264, mpeg4).")


def encode_frames_to_mp4(frames_iter, out_video: Path, fps: float) -> int:
    frames_iter = iter(frames_iter)
    first_frame = next(frames_iter, None)
    if first_frame is None:
        raise RuntimeError("No video frames found in the requested episode time window.")

    h, w = first_frame.shape[:2]
    # yuv420p encoders require even width and height
    h -= h % 2
    w -= w % 2
    first_frame = first_frame[:h, :w]

    rate = Fraction(round(fps * 1000), 1000)
    codec_name, codec_opts = select_pyav_encoder(w, h, rate)

    def all_frames():
        yield first_frame
        yield from frames_iter

    count = 0
    with av.open(str(out_video), mode="w") as out_container:
        out_stream = out_container.add_stream(codec_name, rate=rate)
        out_stream.width = w
        out_stream.height = h
        out_stream.pix_fmt = "yuv420p"
        if codec_opts:
            out_stream.options = codec_opts

        for rgb in all_frames():
            if rgb.shape[0] != h or rgb.shape[1] != w:
                rgb = rgb[:h, :w]
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
            for packet in out_stream.encode(vf):
                out_container.mux(packet)
            count += 1

        for packet in out_stream.encode():
            out_container.mux(packet)

    return count


def play_video(video_path: Path, start_s: float | None = None, end_s: float | None = None) -> None:
    vlc_exe = find_vlc()
    if vlc_exe:
        cmd = [vlc_exe]
        if start_s is not None:
            cmd.append(f"--start-time={max(0.0, start_s):.3f}")
        if end_s is not None:
            cmd.append(f"--stop-time={max(0.0, end_s):.3f}")
        cmd.append(str(video_path))
        print(f"Opening in VLC   : {vlc_exe}")
        subprocess.Popen(cmd)
        return

    if sys.platform.startswith("win"):
        os.startfile(str(video_path))
    elif sys.platform == "darwin":
        subprocess.run(["open", str(video_path)], check=False)
    else:
        subprocess.run(["xdg-open", str(video_path)], check=False)


def main():
    parser = argparse.ArgumentParser(description="Extract and play a single episode from a LeRobot dataset.")
    parser.add_argument("dataset_dir", type=Path, help="Path to the LeRobot dataset folder")
    parser.add_argument("episode", type=int, help="Zero-based episode index to extract (e.g., 0, 1, 2)")
    parser.add_argument(
        "--camera",
        type=str,
        default="observation.images.top",
        help="Camera key ('top', 'wrist', 'both', or full key; default: observation.images.top)",
    )
    parser.add_argument("--no-play", action="store_true", help="Extract clip without opening VLC / video player")
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.expanduser().resolve()
    if not dataset_dir.exists():
        print(f"Error: Dataset folder does not exist: {dataset_dir}", file=sys.stderr)
        sys.exit(1)

    info = load_info(dataset_dir)
    fps = float(info.get("fps", 30.0))
    video_keys = list_video_keys(dataset_dir, info)
    if video_keys:
        print(f"Available cameras: {', '.join(video_keys)} (pass --camera wrist or --camera both)")

    out_dir = dataset_dir / "extracted_episodes"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.camera.lower() == "both":
        if len(video_keys) < 2:
            print(f"Error: --camera both requires at least 2 cameras, found: {video_keys}", file=sys.stderr)
            sys.exit(1)

        cam_a, cam_b = video_keys[0], video_keys[1]
        sa, ea, ca_idx, fa_idx = find_episode_window(dataset_dir, args.episode, cam_a, fps)
        sb, eb, cb_idx, fb_idx = find_episode_window(dataset_dir, args.episode, cam_b, fps)
        src_a = locate_source_video(dataset_dir, info, cam_a, ca_idx, fa_idx, args.episode)
        src_b = locate_source_video(dataset_dir, info, cam_b, cb_idx, fb_idx, args.episode)

        dur_a = max(0.0, ea - sa)
        dur_b = max(0.0, eb - sb)
        if min(dur_a, dur_b) <= 0:
            print(f"Error: Episode {args.episode} has zero duration.", file=sys.stderr)
            sys.exit(1)

        print(f"[{cam_a}] {src_a.name} | {sa:.3f}s -> {ea:.3f}s ({dur_a:.3f}s)")
        print(f"[{cam_b}] {src_b.name} | {sb:.3f}s -> {eb:.3f}s ({dur_b:.3f}s)")

        out_video = out_dir / f"both_cameras_episode_{args.episode:03d}.mp4"
        print(f"Output path      : {out_video}")

        def paired_frames():
            for frame_a, frame_b in zip(
                iter_clip_frames(src_a, sa, ea, fps),
                iter_clip_frames(src_b, sb, eb, fps),
            ):
                if frame_a.shape[0] != frame_b.shape[0]:
                    min_h = min(frame_a.shape[0], frame_b.shape[0])
                    frame_a, frame_b = frame_a[:min_h], frame_b[:min_h]
                yield np.hstack([frame_a, frame_b])

        num_frames = encode_frames_to_mp4(paired_frames(), out_video, fps)
        print(f"Extraction complete ({num_frames} frames).")
        if not args.no_play:
            play_video(out_video)
    else:
        camera_key = resolve_camera_key(args.camera, video_keys)
        start_s, end_s, chunk_idx, file_idx = find_episode_window(dataset_dir, args.episode, camera_key, fps)
        src_video = locate_source_video(dataset_dir, info, camera_key, chunk_idx, file_idx, args.episode)
        duration_s = max(0.0, end_s - start_s)
        if duration_s <= 0:
            print(f"Error: Episode {args.episode} has zero duration ({start_s:.3f}s -> {end_s:.3f}s).", file=sys.stderr)
            sys.exit(1)

        safe_cam = camera_key.replace("/", "_")
        out_video = out_dir / f"{safe_cam}_episode_{args.episode:03d}.mp4"

        print(f"Camera           : {camera_key}")
        print(f"Source video     : {src_video}")
        print(f"Episode index    : {args.episode}")
        print(f"Time window      : {start_s:.3f}s -> {end_s:.3f}s (duration: {duration_s:.3f}s)")
        print(f"Output path      : {out_video}")

        try:
            num_frames = encode_frames_to_mp4(
                iter_clip_frames(src_video, start_s, end_s, fps),
                out_video,
                fps,
            )
            print(f"Extraction complete ({num_frames} frames).")
            if not args.no_play:
                play_video(out_video)
        except Exception as exc:
            out_video.unlink(missing_ok=True)
            print(f"Warning: PyAV clip export failed ({exc}); opening chunk directly in VLC...", file=sys.stderr)
            if not args.no_play:
                play_video(src_video, start_s=start_s, end_s=end_s)


if __name__ == "__main__":
    main()