#!/usr/bin/env python3
import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, List, Optional


VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
SKIP_DIR_NAMES = {".cache"}
FFMPEG_BIN = "ffmpeg"
FFPROBE_BIN = "ffprobe"


def run_cmd(cmd: List[str]) -> None:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed:\n{' '.join(cmd)}\n\n{p.stderr}")


def check_ffmpeg() -> None:
    global FFMPEG_BIN, FFPROBE_BIN

    ffmpeg = shutil.which(FFMPEG_BIN) if FFMPEG_BIN == "ffmpeg" else FFMPEG_BIN
    ffprobe = shutil.which(FFPROBE_BIN) if FFPROBE_BIN == "ffprobe" else FFPROBE_BIN

    if ffmpeg is None:
        ffmpeg = discover_conda_binary("ffmpeg")
    if ffprobe is None:
        ffprobe = discover_conda_binary("ffprobe")

    if ffmpeg is None:
        raise RuntimeError("Cannot find ffmpeg. Please install ffmpeg first.")
    if ffprobe is None:
        raise RuntimeError("Cannot find ffprobe. Please install ffmpeg/ffprobe first.")

    FFMPEG_BIN = ffmpeg
    FFPROBE_BIN = ffprobe


def discover_conda_binary(name: str) -> Optional[str]:
    home = Path("/mnt/users/fengbailong-20250924")
    roots = [home / "conda" / "envs", home / "conda" / "pkgs"]
    for root in roots:
        if not root.exists():
            continue
        matches = sorted(root.glob(f"*/bin/{name}"))
        if matches:
            return str(matches[0])
    return None


def get_video_height(video_path: Path) -> int:
    cmd = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=height",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        return int(p.stdout.strip())
    except Exception:
        return 1080


def add_relative_timestamp(
    input_video: Path,
    output_video: Path,
    fontfile: str = "",
    crf: int = 18,
    preset: str = "veryfast",
) -> None:
    output_video.parent.mkdir(parents=True, exist_ok=True)

    height = get_video_height(input_video)
    fontsize = max(24, int(height * 0.035))
    margin = max(18, int(height * 0.022))

    font_part = f"fontfile='{fontfile}':" if fontfile else ""

    vf = (
        "setpts=PTS-STARTPTS,"
        f"drawtext={font_part}"
        "text='Time\\: %{pts\\:hms}':"
        f"x=w-tw-{margin}:"
        f"y=h-th-{margin}:"
        f"fontsize={fontsize}:"
        "fontcolor=white:"
        "box=1:"
        "boxcolor=black@0.55:"
        "boxborderw=8"
    )

    tmp_video = output_video.with_name(
        f".{output_video.stem}.timestamping.tmp{output_video.suffix}"
    )
    if tmp_video.exists():
        tmp_video.unlink()

    cmd = [
        FFMPEG_BIN,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_video),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-c:a",
        "copy",
    ]

    if output_video.suffix.lower() in {".mp4", ".mov", ".m4v"}:
        cmd.extend(["-movflags", "+faststart"])

    cmd.append(str(tmp_video))
    run_cmd(cmd)
    tmp_video.replace(output_video)


def iter_files(root: Path) -> Iterable[Path]:
    for p in root.rglob("*"):
        if SKIP_DIR_NAMES.intersection(p.relative_to(root).parts):
            continue
        if p.is_file():
            yield p


def copy_non_video_file(src: Path, dst: Path, overwrite: bool) -> str:
    if dst.exists() and not overwrite:
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return "copy"


def process_video(
    src: Path,
    dst: Path,
    fontfile: str,
    crf: int,
    preset: str,
    overwrite: bool,
) -> str:
    if dst.exists() and not overwrite:
        return "skip"
    add_relative_timestamp(src, dst, fontfile=fontfile, crf=crf, preset=preset)
    return "timestamp"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Add relative timestamps to every video under llm-service while "
            "mirroring the directory tree into llm_service_timestamp. Non-video "
            "files, including qa files, are copied unchanged."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/mnt/users/fengbailong-20250924/llm-service"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/mnt/users/fengbailong-20250924/llm_service_timestamp"),
    )
    parser.add_argument("--fontfile", default="", help="Optional font file path for drawtext.")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="Path to ffmpeg binary.")
    parser.add_argument("--ffprobe", default="ffprobe", help="Path to ffprobe binary.")
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    global FFMPEG_BIN, FFPROBE_BIN
    FFMPEG_BIN = args.ffmpeg
    FFPROBE_BIN = args.ffprobe
    check_ffmpeg()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not input_dir.exists():
        raise RuntimeError(f"Input directory does not exist: {input_dir}")
    if input_dir == output_dir or input_dir in output_dir.parents:
        raise RuntimeError("Output directory must not be the input directory or inside it.")

    files = sorted(iter_files(input_dir))
    videos = [p for p in files if p.suffix.lower() in VIDEO_EXTS]
    non_videos = [p for p in files if p.suffix.lower() not in VIDEO_EXTS]

    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Videos to timestamp: {len(videos)}")
    print(f"Non-video files to copy unchanged: {len(non_videos)}")
    print(f"Workers: {args.workers}")

    copied = skipped_non_video = 0
    for src in non_videos:
        rel = src.relative_to(input_dir)
        status = copy_non_video_file(src, output_dir / rel, overwrite=args.overwrite)
        if status == "copy":
            copied += 1
        else:
            skipped_non_video += 1

    print(f"Copied unchanged: {copied}; skipped existing non-video files: {skipped_non_video}")

    done = skipped_video = failed = 0

    def submit_one(src: Path):
        rel = src.relative_to(input_dir)
        dst = output_dir / rel
        return process_video(
            src,
            dst,
            fontfile=args.fontfile,
            crf=args.crf,
            preset=args.preset,
            overwrite=args.overwrite,
        )

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        future_to_video = {executor.submit(submit_one, video): video for video in videos}
        total = len(future_to_video)
        for idx, future in enumerate(as_completed(future_to_video), 1):
            video = future_to_video[future]
            try:
                status = future.result()
                if status == "timestamp":
                    done += 1
                else:
                    skipped_video += 1
                print(f"[{idx}/{total}] {status}: {video.relative_to(input_dir)}", flush=True)
            except Exception as exc:
                failed += 1
                print(
                    f"[{idx}/{total}] failed: {video.relative_to(input_dir)}\n{exc}",
                    file=sys.stderr,
                    flush=True,
                )

    print("\nDone.")
    print(f"Timestamped videos: {done}")
    print(f"Skipped existing videos: {skipped_video}")
    print(f"Failed videos: {failed}")
    print(f"Output directory: {output_dir}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
