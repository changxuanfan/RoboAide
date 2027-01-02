# Recover a batch after an interruption

A depth frame still ends in `.npy` after a restart. Did compression fail? **Not necessarily.** In a development batch started with `dev.depth_archive: quantized`, the workspace keeps the original NPY files during the run. The batch converts eligible frames only when it seals a finished episode, including one that resumed. Production discards temporary depth files on completion. Debug keeps raw depth unless you select quantization. You cannot switch an existing batch to quantized storage.

## Find the last completed step

Stop other writers first. Keep the whole batch on persistent storage, including `batch.json`, `index.jsonl`, the workspace, logs, motion and the latest `resume.bin` if present. Leave room for the working directory and the new archive at the same time. Back up the stopped batch before recovery.

For a trusted agent batch, repeat the original command, for example `python -m robocare.harness run my-batch.yaml`. Use the same checkout, inputs and batch name. This can make paid model calls. Resuming a single episode alone does not run the batch sealer. The [standalone action-file recorder](../../../docs/offline.md) uses a fresh run ID each time.

| What you find | What the batch does next |
| --- | --- |
| Interrupted episode, no result | Both modes restore the latest valid snapshot and replay the remaining completed calls. If no snapshot works, replay begins at the opening. |
| `result.json`, not yet archived | Seals the finished episode without repeating its actions. |
| Tar, no complete index row | Checks the archive and compares it with the source if present. Rebuilds the index without converting again. |
| Indexed tar and leftover directory | Rechecks the working directory against the archive. Recovery removes a verified `minimal-batch` directory after syncing the rebuilt index. If verification fails, keep both for diagnosis. |

The call journal in `log.jsonl` records the byte length of `motion.bin` at each completed call. A torn last line or a missing motion tail can change what is recoverable. Don't trim files or edit an index to force a match. A missing indexed archive, conflicting index entries or a malformed complete line stops recovery before a model probe. An incomplete trailing line can be rebuilt from a verified archive. For a newly sealed episode, the worker checks the source against the archive, writes and syncs the index row, then removes the working directory.

## Know what a checksum proves

Compare the tar's size and SHA-256 with the trusted batch index. A match identifies the archived bytes. Inspect the reconstructed video to judge the task. For quantized Debug captures, the [depth inventory](../../../docs/depth-archive.md) links each source to its `.rad` member.

Try a scale check. A reading of 1.234 m restores as 1.23 m on the 10 mm head grid and 1.234 m on the 1 mm wrist grid. Missing pixels stay missing. For a converted frame, only the lossless fallback (`units_per_m: 0`) guarantees the exact original NPY bytes. If you need that precision for every frame, choose raw before starting.
