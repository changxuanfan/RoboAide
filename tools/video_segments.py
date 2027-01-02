"""Crash-resumable offline encoder. One renderer per clip, one FFmpeg process per segment."""

import contextlib
import fcntl
import hashlib
import json
import os
import subprocess
import time


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify(exe, path, frames):
    """Decode the complete movie, including the last GOP. Do not keep decoded frames."""
    result = subprocess.run(
        [
            exe,
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-progress",
            "pipe:1",
            "-nostats",
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.PIPE,
        check=True,
        text=True,
    )
    counts = [int(line[6:]) for line in result.stdout.splitlines() if line.startswith("frame=")]
    if not counts or counts[-1] != frames:
        raise ValueError(f"Expected {frames} video frames, decoded {counts[-1:]}")


class Segments:
    """Only committed, hashed segments belong to the recoverable prefix."""

    def __init__(self, exe, root, size, fps, seconds):
        self.exe, self.root = exe, root
        self.size, self.fps, self.seconds = size, fps, seconds
        self.parts = []
        self.frames = self.count = 0
        self.proc = None
        self.progress = root / "progress.json"
        if self.progress.is_symlink():
            raise ValueError("Linked video progress")
        if self.progress.exists():
            progress = json.loads(self.progress.read_bytes())
            if (
                not isinstance(progress, dict)
                or not isinstance(progress.get("parts"), list)
                or progress.get("sha256") != self._checksum(progress["parts"])
            ):
                raise ValueError("Corrupt video progress")
            for row in progress["parts"]:
                file = self.path(len(self.parts))
                if (
                    not isinstance(row, dict)
                    or type(row.get("frames")) is not int
                    or row["frames"] <= 0
                    or file.is_symlink()
                    or not file.is_file()
                    or digest(file) != row.get("sha256")
                ):
                    raise ValueError(f"Changed or missing video segment {file}")
                self.parts.append(row)
                self.frames += row["frames"]
        self.resume = self.frames

    def _checksum(self, parts):
        # Bind the prefix to this request and to the actual frame dimensions.
        return fingerprint([self.root.name, self.size, self.fps, parts])

    def path(self, index):
        return self.root / f"{index:08d}.mp4"

    def write(self, rgb):
        w, h = self.size
        if len(rgb) != w * h * 3:
            raise ValueError("Unexpected frame size")
        if self.proc is None:
            # A killed worker can leave an encoder finishing its old inode.
            (self.root / "writing.mp4").unlink(missing_ok=True)
            self.started = time.monotonic()
            self.proc = subprocess.Popen(
                [
                    self.exe,
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{w}x{h}",
                    "-framerate",
                    str(self.fps),
                    "-i",
                    "pipe:0",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-crf",
                    "17",
                    "-pix_fmt",
                    "yuv420p",
                    str(self.root / "writing.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        self.proc.stdin.write(rgb)
        self.count += 1
        if time.monotonic() - self.started >= self.seconds:
            self.commit()

    def commit(self):
        if not self.proc:
            return
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError("Video segment encoding failed")
        self.proc = None
        file = self.path(len(self.parts))
        part = self.root / "writing.mp4"
        with part.open("rb") as f:
            os.fsync(f.fileno())
        part.replace(file)
        self.parts.append(dict(frames=self.count, sha256=digest(file)))
        self.frames += self.count
        self.count = 0
        temp = self.root / "progress.tmp"
        temp.unlink(missing_ok=True)
        with temp.open("x") as f:
            json.dump(dict(parts=self.parts, sha256=self._checksum(self.parts)), f)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(self.progress)
        fd = os.open(self.root, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def finish(self, output, total):
        self.commit()
        if not total or total != self.frames:
            raise ValueError("Incomplete video timeline")
        playlist = self.root / "parts.txt"
        playlist.unlink(missing_ok=True)
        playlist.write_text("".join(f"file '{self.path(i).name}'\n" for i in range(len(self.parts))))
        subprocess.run(
            [
                self.exe,
                "-nostdin",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                str(playlist),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )
        verify(self.exe, output, self.frames)

    def close(self):
        if self.proc is not None:
            self.proc.terminate()
            with contextlib.suppress(BrokenPipeError):
                self.proc.stdin.close()
            self.proc.wait()
            self.proc = None
            (self.root / "writing.mp4").unlink(missing_ok=True)

    def cleanup(self):
        for index in range(len(self.parts)):
            self.path(index).unlink(missing_ok=True)
        for name in ("progress.json", "writing.mp4", "parts.txt", "progress.tmp"):
            (self.root / name).unlink(missing_ok=True)
        self.root.rmdir()


@contextlib.contextmanager
def journal(destination, identity):
    key = fingerprint(identity)[:24]
    root = destination.parent / f".{destination.name}.{key}.segments"
    root.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        try:
            yield root
        finally:
            # A failed preflight or a first-segment interruption has no prefix.
            with contextlib.suppress(OSError):
                root.rmdir()
    finally:
        os.close(fd)
