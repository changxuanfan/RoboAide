# Contributing

Bug reports, questions and pull requests are welcome on GitHub: https://github.com/changxuanfan/RoboAide/issues.
Please write in English.

Before you open a pull request:

- Install the project with `pip install -e ".[render,dev]"` and fetch the asset pack (`python -m roboaide.harness fetch`).
- Run `ruff check .` and `pytest -n 16`; run `pytest -m render` too when you change anything that is drawn.
- Add a test for new behaviour (`tests/unit` for one module, `tests/system` for the whole tree, `tests/scenes` for a built
  scene). [docs/testing.md](../docs/testing.md) explains the layout.
- Keep code, comments and documents in English, and do not commit machine paths, credentials or generated files.

Code is contributed under the MIT License; data under the licence named for it in `NOTICE`.
