# Compare Claude Code and Codex

The two example batches run S01-01 with the assigned RB-Y1 in the connected home. Each uses one worker on GPU 0, four physics threads including the caller, RM physics, on-demand Lumen images, the standard tool profile and Debug recording. The public requests have `formal: false` in their manifests.

## Check the clients

Follow the [installation guide](install.md), including Unreal. Install both clients and sign in separately. The examples use `machine.model_home: user`. Keep credentials out of YAML and Git. If GPU 0 is unavailable, set the same visible physical GPU in both files.

| Input | [Claude example](../examples/paired-claude.yaml) | [Codex example](../examples/paired-codex.yaml) |
| --- | --- | --- |
| Requested model | claude-fable-5-2 | gpt-6.3-astra |
| Effort | medium | medium |
| Context profile | paired_244800 | paired_244800 |

From the checkout root, inspect the selection offline with `plan`. The optional `check` commands also check the installation, GPU allocation and client login. Neither command sends a task to a model.

```bash
./robocare plan --config examples/paired-claude.yaml
./robocare plan --config examples/paired-codex.yaml
./robocare check --config examples/paired-claude.yaml
./robocare check --config examples/paired-codex.yaml
```

Confirm that both accounts support the requested models. A successful check cannot establish actual context compaction, successful rendering or free GPU memory under load.

## Run a pair

Full setup prepares the [native library](lumen.md#shared-native-library) for both batches. **These commands use model credits.** Run them sequentially to give both clients the same machine resources.

```bash
./robocare run --config examples/paired-claude.yaml --live
./robocare run --config examples/paired-codex.yaml --live
```

Repeat the same `run` command to continue an interrupted batch. Use a fresh batch name for a new trial or changed model settings. These are per-scene batch files. They support `plan`, `check` and `run` through `./robocare`. For the simpler suite configuration, see [run settings](running.md#public-run-settings).

To compare all 120 requests with this profile, make seven copies of each client's batch file. Give each a distinct name, set `scene` to one of `s01` through `s06` or `home`, and remove `select.primary_ids`. Verify six groups of 15 and one of 30 per client. All groups use the connected home by default.

## What the profile controls

- Both clients request medium effort. The profile targets automatic summarization near 244,800 tokens. Codex receives a 272,000-token window and a compaction limit of 244,800. Claude Code receives `--autocompact 277800`, allowing for a 33,000-token reserve. The launcher applies these settings on initial launch and resume.
- The four-hour deadline starts at first handoff after scene and camera preparation. Both clients receive the same task instructions without a countdown. Physics can advance during inference. With this profile, reported API retry waits count toward model time and appear as `model_retry_charged`.
- Record client versions with `claude --version` and `codex --version`. Verify observed compaction events when changing clients or models. A shared target cannot equalize tokenizers, image encoding, summarization or tool transport. Omit `context_profile` to use each client's default compaction and retry accounting.
- For Claude, divide cache reads by the sum of reads, writes and uncached input. For Codex usage that includes cached tokens in total input, divide cached input by total input. Sum counts before dividing. Report missing or partial usage separately and leave the rate undefined when the denominator is zero.

## Review evidence

Review the [request and safety criteria](benchmark.md#reviewing-a-trial) from video. An archive can be complete even if the task failed. Record the run ID, evidence timestamps, unresolved conditions and any safety violation. Consult a second angle for ambiguous contacts. Report full success, partial completion and unresolved cases separately for single-room and cross-room tasks.
