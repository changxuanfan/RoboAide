# Archive depth frames

**Choose `dev.depth_archive: raw` explicitly to retain original sensor values in a debug batch.** Quantization rounds head depth to **1 cm** and wrist depth to **1 mm**. It does not change live observations or RGB images.

## Opt in for a new development batch

Merge this into the batch YAML before the first run. Use a fresh batch name and the full project environment, including `zstandard`.

```yaml
dev:
  depth_archive: quantized
```

Omit `dev.depth_archive` for the default minimal archive. Live NPYs are removed after verification. The only values are `raw` and `quantized`; either explicit setting makes the batch a development run. The setting is frozen on first use. Missing `zstandard` stops a quantized batch before the model probe. Quantization is unavailable for formal runs and [offline v2 recordings](offline.md). It does not convert or delete historical runs.

Sealing selects successful depth calls by their log entries and recorded hashes, not by filename. In the tar, `depth_archive/index.json` maps each original `source` to its `member`, camera, call and scale. Each selected NPY becomes a `.rad` member **instead of** a raw file in the tar. Other workspace files stay as they are. Use the original log for calibration and timing.

Missing, changed or duplicate depth sources, invalid receipts and linked files stop sealing. If verification or index writing fails, keep the episode directory for diagnosis. The batch worker removes a newly sealed quantized episode directory only after checking the archive against its source and syncing the [batch index](recordings.md#measure-storage). Without the source, integrity checks cannot establish the original rounding error.

## Restore one batch frame

From the checkout root, set `episode` to a trusted quantized tar. Compare its SHA-256 with `index.jsonl`, then inspect the depth inventory:

```bash
sha256sum -- "$episode"
tar -xOf "$episode" depth_archive/index.json | python -m json.tool
```

Use the exact `member` from `files`, not the original NPY path or a matching RGB number. For example:

```bash
member='depth_archive/depth_0001_head_depth.rad'
work=$(mktemp -d) &&
  tar -xOf "$episode" -- "$member" > "$work/frame.rad" &&
  python tools/depth_archive.py restore "$work/frame.rad" "$work/frame.npy"
```

`units_per_m` is 100 for head, 1000 for wrist or 0 for a lossless fallback. A quantized restore is an approximation, not the original file.

## Make a separate copy by hand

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

Specify the actual camera; the tool does not infer it from a filename. A missing or unknown role stays lossless.

## Precision and limits

Rounding adds up to 5 mm for the head or 0.5 mm for the wrist, plus float32 roundoff.
Do not use approximate copies as sensor inputs or for exact replay.

Infinity or a finite value outside the selected grid (codes 1 through 65535) keeps
**the entire frame lossless**. Check `lossless` and `spacing_mm` in the JSON output. Zero represents NaN only in
quantized data. The head grid covers 0.01–655.35 m and the wrist grid 0.001–65.535 m. No values are clipped.

Per episode, batch sealing allows up to 16,384 depth frames (1 MiB each) and a 16 MiB depth index. The standalone tool accepts 2D little-endian
float32 NPY v1/v2 files up to 16 MiB, with optical-axis depth in metres. The `RAD1`
format applies byte shuffling and Zstd level 3 after reversible word XOR (exact) or horizontal uint16 deltas
(quantized). Restore checks the archive SHA-256, dimensions, NaN count and mask digest before writing.
