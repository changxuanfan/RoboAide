# Keep a separate depth archive

Use [depth_archive.py](../tools/depth_archive.py) on a **copy** of one depth frame, outside the run directory.
The tool uses NumPy and `zstandard` from the full project installation. It never removes the source or replaces an
existing file. It does not change observations, logs, replay, or how a run is sealed. Keep camera calibration,
timestamps and the original run separately; the archive contains only one array, not the observation metadata.

```sh
python tools/depth_archive.py pack frame.npy frame.rad
python tools/depth_archive.py restore frame.rad restored.npy
```

The default (also `--lossless`) restores the original NPY **byte for byte**. For a smaller, approximate copy:

```sh
python tools/depth_archive.py pack frame.npy head.rad --quantize --role head
python tools/depth_archive.py pack close.npy wrist.rad --quantize --role wrist
```

Specify the actual camera; the tool does not infer it from a filename. The head grid is **1 cm** and the wrist
grid is **1 mm**. Rounding adds up to 5 mm for the head or 0.5 mm for the wrist, plus float32 roundoff.
Do not use approximate copies as sensor inputs or for exact replay.

A missing or unknown role, infinity, or a finite value outside the selected grid (codes 1 through 65535) keeps
**the entire frame lossless**. Check `lossless` and `spacing_mm` in the JSON output. Zero represents NaN only in
quantized data. The head grid covers 0.01–655.35 m and the wrist grid 0.001–65.535 m. No values are clipped.

Inputs are 2D little-endian float32 NPY v1/v2 files up to 16 MiB, with optical-axis depth in metres. The `RAD1`
format applies byte shuffling and Zstd level 3 after reversible word XOR (exact) or horizontal uint16 deltas
(quantized). Restore checks the archive SHA-256, dimensions, NaN count and mask digest before writing.
