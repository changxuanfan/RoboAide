# Why did a recorded condition fail?

Use this developer tool to check the task formulas against the predicate samples in a **finished Debug run**. It does not start a simulator, replay actions or issue a grade. For production runs, use [offline scoring](recordings.md#score-a-production-recording).

Use Python 3.13 and PyYAML in the matching source checkout. Use only trusted private inputs. Supply the SHA-256 saved separately when the batch archive was sealed. Keep the report private too. A checksum detects changes, not authorship. Set `TAR_SHA256` to the trusted 64-digit hexadecimal digest, not the filename or a freshly calculated hash of unverified input. No account or network is needed.

```bash
python -IB tools/audit_rules.py run.tar --sha256 "$TAR_SHA256"
```

## Read the diagnosis

- `stage.first_completion` is the first sample satisfying the completion formula, or `null`. `stage.condition` is the stage test at `stage.judged_at`: state predicates use the `done` sample, or the final sample without `done`. A duration test such as `holds_for` uses the whole window.
- `stage.unmet` lists unsatisfied clauses. For example, a stage may complete at sample 1 and fail at sample 2 because `@service.complete` is false again at `done`. The samples may even have the same timestamp. A failed `not` includes the condition that was true. `milestones` and `milestone_score` describe progress, not task success.
- `first_trigger` identifies the first enabled failure rule to fire, or `null`. `triggered` lists all such rules in definition order, not time order. `disabled_would_trigger` is informational. A failure can first appear in the final sample **after** the `done` sample without changing the recorded end reason.
- Each location gives the zero-based `sample`, `elapsed_s` since the first sample and `counted_calls` up to that sample. A valid `done` and an external stop are uncounted. `stage.end_s` and formula `first_true_t` use the simulation clock, which can include settling.
- `rule_condition` needs the required stage, no enabled failure and a `done` ending. A false condition with no trigger can mean an unmet requirement or a different ending. This explains recorded inputs, not the physical cause.

## Compare to an independent index (optional)

```bash
python -IB tools/audit_rules.py run.tar --sha256 "$TAR_SHA256" \
  --index index.jsonl --index-sha256 "$INDEX_SHA256"
```

Use the original batch index snapshot or one unchanged row including its newline, with the digest of those exact bytes. Do not rebuild the reference from the archive. The tool computes the report **before** opening the index. It checks the task, calibration, robot, opening, run name including model alias, archive name, size, mode and digest. The indexed row must be finished and valid; validity and model identity are not independently established.

The comparison covers `success` against `rule_condition`, `milestone_score` (four decimals), `premise_ok`, `terminated`, `efficiency.robot_calls` and `efficiency.sim_time_s` (three decimals). Current tasks have no separate premise test. The index does not contain the stage diagnosis or trigger times. End reasons come from the log. For an action ending on `budget_time`, the tool checks that the last step could cross the limit given rounded model time. It cannot verify model billing, external timeouts or their causes.

Exit **0** means `match` or, without an index, `not_compared`. A match can describe a failed task. **1** means `mismatch` (see `different_fields`). **2** means refusal or invalid arguments, not a report.

## Evidence limits

- Only fresh, nonformal, single-stage public development requests with the standard tool profile, assigned robot and primary opening ordinal, matching runtime and task hashes, 1 ms steps, 100 Hz safety and 10 Hz predicate clocks. The ordinal check does not verify the seed, persona or actual random draw. Extra samples and repeated instants matter. Checkpoint resumes, marked interruptions, unsupported endings and missing terminal calls are refused. A budget stop before a new call is logged may leave no terminal call.
- The tool hashes the entire tar, then parses `manifest.json`, `log.jsonl.gz` and, for quantized depth, `depth_archive/index.json`. It checks constants, record checksums, predicate channels, calls, stage transitions and failure markers. It never uses `result.json` as a score, loads checkpoints or follows paths from the log. A coherent rewrite, missing unobservable events or a regenerated index cannot be ruled out.
- For quantized depth, only declarations are cross-checked: member names, receipt metadata and inventory, not sensor dimensions against hardware, pixels, payload digests or quantization accuracy. Raw images, motion and sensor data are not verified. Keep the normal sealing checks.
- `graded: false` is intentional. Physics, safety and attribution are **not assessed** by re-evaluating predicates already measured online. [Offline v2 recordings](offline.md) lack this history. See [what to keep](recordings.md).
- Limits: 8,192 regular tar members, 1 MiB manifest, 17 MiB compressed / 16 MiB decoded log, 16 MiB depth inventory, 4,096 samples and 2 MiB index.
