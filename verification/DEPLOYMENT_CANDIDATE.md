# Deployment candidate (2026-12-31)

The unified 1,000,000-instruction executable was compiled and run locally. Results:

- 4,000,000 instruction bytes, 62 codec blocks, 124 codec checks.
- Exact decoded-byte equality and final register `10469318036826752937`.
- 12 swarm steps, 11 commits, one deliberately injected rollback.

The complete 38 MB generated source and Docker/API candidate are distributed in the separate `JARVIS_X_Production_Candidate.zip` artifact. **They are not included in this GitHub pull request**. Therefore this PR does not yet build or deploy the integrated executable.

The deployment candidate includes a Docker build that runs both C++ self-tests, a bounded Bearer-authenticated Python HTTP codec wrapper and a Render Blueprint. The HTTP API provides encode/decode, **not remote million-instruction execution**. No production deployment or cloud smoke test has been performed. The local socket smoke test was inconclusive in the execution environment; do not treat it as a pass.

Before deployment: commit the source package to a deploy branch, configure a Render account/workspace and secret `JX_API_KEY`, confirm image build and `/healthz`, exercise authenticated codec round-trip, configure rate limiting and observability, and review threat model. Never put API keys in the repository.
