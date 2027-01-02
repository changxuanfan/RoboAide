# Contributing to RoboCare

For a bug report include the Git revision, platform, task ID, engine, expected behavior, actual behavior and a minimal reproduction. Remove credentials, account and host details, model transcripts and private recordings. See [security reporting](SECURITY.md) for sensitive issues.

The [repository map](codebase.md) traces one episode from launch to review and lists the test directory for each component.

## Before a pull request

1. Keep a change focused. Describe any effect on observations, timeouts, episode recovery or comparability with earlier results.
2. Follow [the source checks](running.md#run-the-repository-tests) and add a regression test. With the development dependencies installed run `ruff check .` and `ruff format --check` on edited Python modules. For simulation changes use `./robocare.sh verify` in a fully provisioned checkout. State which checks you ran.
3. Keep task setups outside the model environment. Changes to public requests require a rebuilt index, matching review guidance and clear release notes. Preserve earlier run fingerprints.
4. Give the source and redistribution terms for new material. Preserve upstream notices and identify modifications. See [NOTICE](../NOTICE) and [media credits](media/credits.md).

GitHub runs the source checks on every pull request. They need no scene pack, so run the full tests yourself when a change touches a scene or an asset. Follow the [code of conduct](CODE_OF_CONDUCT.md).

Keep generated assets, native builds, credentials and run archives out of commits. The [validation guide](../tools/validation/README.md) includes checks for collisions, observations and recordings.
