# Security and sensitive reports

Keep model credentials, run archives, raw tool logs, local paths and machine configuration private. Use an unprivileged account on a dedicated Linux host. Review [installation requirements](docs/install.md) and keep simulator inputs and model workspaces separate.

For suspected credential exposure, sandbox escapes or cross-run data access, contact the maintainer privately. Use [GitHub private reporting](https://github.com/changxuanfan/RoboCare/security/advisories/new) if available. If you have no private channel, open a public issue requesting one and omit the vulnerability details. Share the affected revision, platform and a minimal redacted reproduction only over the private channel.

If a credential was exposed, revoke it at the provider and replace it before resuming affected runs.
