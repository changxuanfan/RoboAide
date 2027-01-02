# RoboCare 2027-01-02

This is the reference release for new evaluations. Use [the dated scene pack](docs/assets.md) with the matching [source](https://github.com/changxuanfan/RoboCare/tree/2027-01-02). Keep each run with its Git commit and asset manifest digest.

- The benchmark includes 120 fixed requests, one starting state per request and 40 assignments per robot. All requests use the connected home by default. The 90 room-scoped requests also support standalone rooms.
- Residents ask for household assistance involving handoffs, occupied spaces, device states and safe access. Reviewers evaluate recordings against the request and observable evidence.
- The simulator uses MuJoCo 4.2.0 with a 1 ms step. Each episode has a four-hour wall-clock limit by default. The installer verifies scene files and prepares the Lumen cameras.

Start a fresh batch for this release. Earlier recordings cannot be counted toward its score.
