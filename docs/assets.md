# Scene assets and robot inputs

The catalog and [grading examples](install.md#check-the-development-grader) do not use the scene pack. The repository contains room layouts, contact data and selected model corrections, not the entire house. Check [NOTICE](../NOTICE) before obtaining or redistributing data. A code license is not a license for model weights or media.

The [asset descriptor](../roboaide/data/asset_release.json) in this checkout lists no downloadable archives. Its retained file-check reference is not a compatible release of the complete 240-task simulator. A different download URL cannot supply the missing manifest and shard checksums. Do not mix the [earlier pack](install.md#earlier-simulator) with this application.

For an already prepared, authorized local pack and a developer environment with the file-check dependencies, inspect a directory without downloading anything:

```bash
: "${ASSET_DIR:?Set ASSET_DIR to an existing local pack directory}"
python -m roboaide.harness fetch --assets-only --check --assets-dir "$ASSET_DIR"
```

`--assets-dir` selects the directory for this check, not a runtime override. Inspect the entire output, including the [crib mobile check](crib-mobile.md). Missing inputs, checksum failures, `INCOMPATIBLE`, or a structural check reported as unavailable are not clearance to build a room. A match alone cannot establish scene compatibility.

The [vendor list](../roboaide/robots/sources.json) identifies the robot files separately. Upstream bodies and controller weights are not included. The command `fetch` without `--check` can contact external repositories. Do not use it as an offline smoke test. The [workshop pack example](../workshop/README.md) uses invented inputs and does not replace the application's checks.
