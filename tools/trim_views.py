"""Remove the same half-open playback intervals from silent, constant-rate review videos."""

import argparse
import json
import subprocess
import tempfile
from fractions import Fraction
from math import ceil
from pathlib import Path


def probe(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,nb_frames,r_frame_rate,avg_frame_rate,start_time",
            "-of",
            "json",
            str(path),
        ]
    )
    tracks = json.loads(raw)["streams"]
    if len(tracks) != 1 or tracks[0]["codec_type"] != "video":
        raise ValueError(f"{path}: expected a single video track without audio")
    track = tracks[0]
    fps = Fraction(track["r_frame_rate"])
    if not fps or fps != Fraction(track["avg_frame_rate"]) or Fraction(track["start_time"]) != 0:
        raise ValueError(f"{path}: expected a constant-rate recording starting at zero")
    return fps, int(track["nb_frames"])


def cuts(intervals, fps, frames):
    merged = []
    for begin, end in sorted((Fraction(a), Fraction(b)) for a, b in intervals):
        if not 0 <= begin < end <= frames / fps:
            raise ValueError(f"Invalid interval {begin} to {end}")
        a, b = ceil(begin * fps), ceil(end * fps)
        if a == b:
            raise ValueError("Cut contains no frames")
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if not merged or merged == [[0, frames]]:
        raise ValueError("Both kept and removed frames are required")
    return merged


def trim(paths, target, intervals):
    if len(paths) < 2 or len(set(paths)) != len(paths) or target.exists():
        raise ValueError("Supply distinct views and a new destination directory")
    fps, frames = probe(paths[0])
    if any(probe(p) != (fps, frames) for p in paths[1:]):
        raise ValueError("View timelines differ")
    spans = cuts(intervals, fps, frames)
    expected = frames - sum(b - a for a, b in spans)
    remove = "+".join(f"between(n,{a},{b - 1})" for a, b in spans)
    manifest = dict(
        fps=str(fps),
        source_frames=frames,
        output_frames=expected,
        remove_frames_half_open=spans,
        sources=[str(p) for p in paths],
    )
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        for i, source in enumerate(paths):
            out = Path(work) / f"view-{i + 1}.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-threads",
                    "2",
                    "-i",
                    str(source),
                    "-filter_threads",
                    "1",
                    "-vf",
                    f"select='not({remove})',setpts=N/FRAME_RATE/TB",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "16",
                    "-threads",
                    "3",
                    "-movflags",
                    "+faststart",
                    str(out),
                ],
                check=True,
            )
            if probe(out) != (fps, expected):
                raise ValueError("Output timeline differs from the shared edit")
        (Path(work) / "timeline.json").write_text(json.dumps(manifest, indent=2) + "\n")
        Path(work).rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("views", nargs="+", type=Path)
    parser.add_argument("--remove", nargs=2, action="append", required=True, metavar=("START_S", "END_S"))
    args = parser.parse_args()
    trim(args.views, args.dest, args.remove)
