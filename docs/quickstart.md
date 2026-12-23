# Explore the 120 requests

Start at the root of the **120-request checkout**, not an earlier 20-task revision. Use Python 3.11 or newer. A downloaded source archive works; you don't need Git history, a model account, a GPU, a dataset download or even pip. The commands below use a Linux shell.

## Read a request now

```sh
python3 -m roboaide.catalog --check
python3 -m roboaide.catalog --show S02-10
python3 -m roboaide.catalog --show H03-03
```

Expect 90 single-room requests and 30 cross-room requests, with 40 assigned to each robot. S02-10 concerns a refrigerator. H03-03 starts in the living room.

To find requests for one robot, pipe the JSON into Python:

```sh
python3 -m roboaide.catalog --json | python3 -c '
import json, sys
rows = [r for r in json.load(sys.stdin) if r["robot"] == "g1"]
print(len(rows), "requests for g1")
for row in rows[:3]:
    print(row["id"], row["instruction"])
'
```

## Optional: install just the catalog

Use this if you want the `roboaide-catalog` command outside the checkout. It builds a small wheel locally from the request index, its 120 original public YAML files, the reader and the notices. It does **not** install the main `roboaide` project or its simulator dependencies. The builder prints the wheel checksum and will not overwrite an existing wheel.

With standard Python `venv` and pip, start with an unused `.venv-catalog` directory name:

```sh
python3 -m venv .venv-catalog
python3 -IBS tools/build_catalog.py .venv-catalog/dist
.venv-catalog/bin/python -Im pip install --no-index --no-deps .venv-catalog/dist/roboaide_catalog-*.whl
.venv-catalog/bin/roboaide-catalog --show S02-10
.venv-catalog/bin/python -IB tools/smoke_catalog.py --installed
```

If your Python has no `ensurepip` but you already have `uv`, use this **instead** with a fresh directory:

```sh
python3 -m venv --without-pip .venv-requests
python3 -IBS tools/build_catalog.py .venv-requests/dist
uv --offline --no-config --no-cache pip install --no-index --no-deps --no-build --link-mode copy \
  --python .venv-requests/bin/python .venv-requests/dist/roboaide_catalog-*.whl
.venv-requests/bin/python -IB tools/smoke_catalog.py --installed
```

To test the source without installing anything, run `python3 -IBS tools/smoke_catalog.py`. It checks the JSON export, both examples and rejection of an unknown ID. The installed test also verifies the package version and runs the console command outside the checkout. A checksum mismatch means the index and source files do not form the expected set.

### Upgrade an installed catalog

Use the fresh environment above or build into a new directory and install the new wheel in your existing catalog environment. For a pip-based environment named `.venv-catalog`, run these commands from the new checkout with the correct path to that environment.

```sh
dist=$(mktemp -d)
python3 -IBS tools/build_catalog.py "$dist"
.venv-catalog/bin/python -Im pip install --no-index --no-deps --upgrade "$dist"/roboaide_catalog-*.whl
.venv-catalog/bin/python -IB tools/smoke_catalog.py --installed
```

Some earlier checkouts shared the package version `0.3.1`. When installing a different build with the same version, pip can report success and keep the old files. Check the wheel digest and use a fresh environment in that case. Keep old wheels in separate directories.

## What this verifies

The catalog checks request integrity. It does not run a scene, test a robot, connect to a service or produce a benchmark score. Installing the full project is a different operation. The public request catalog does not include a compatible simulator asset pack, robot models or controller weights. An earlier asset release is not a substitute.

[Validate request files](install.md#validate-the-request-files) · [Back to RoboAide](../README.md)
