# DM-MMSC-SIVM Ω³ — private cloud VM staging release

This package builds the previous sparse C++17 engine and adds automatic TLS provisioning, eight-worker supervision, process-group timeout handling, a private Docker Compose configuration generator and a verified client. The C++ engine remains the authoritative runtime. This is trusted private staging, not a hardened public service.

## Native Linux (tested)

Install g++, libssl-dev, libsqlite3-dev, openssl, python3. From this directory:

```sh
./build.sh
python3 test.py
python3 test_network.py
python3 test_gateway.py
python3 test_cloud.py
python3 cloud.py init "$HOME/dm-vm-private" --port 8765
python3 cloud.py serve "$HOME/dm-vm-private"
```

In another shell:

```sh
python3 client.py "$HOME/dm-vm-private" job0 0 --output "$HOME/dm-job0"
python3 client.py "$HOME/dm-vm-private" job1 1 --output "$HOME/dm-job1"
```

Use a new output directory per invocation. For uncertain outcomes retry the same id, expected version and input, not a new id. Output includes native 64² RGBA tile, PPM, PCM WAV, state and media receipts. Optional `--rgb` takes 32×32 packed RGB8 and `--pcm` takes raw little-endian PCM16. The client verifies the media digest. No arbitrary executable uploads.

## Private cloud Linux host (Compose recipe generated; Docker execution untested)

Use a non-root service user on a Linux host with Docker Engine and Compose v2 installed, a private local disk, and administrator-controlled SSH access. Provision once, never overwrite keys or state. Choose port 8765 or another available port. The gateway is bound only to host loopback. The workers have no published ports and use an internal network. The same CPU image is used by all nine services.

```sh
python3 cloud.py init "$HOME/dm-vm-private" --mode compose --port 8765
# Build the one shared image first.
docker compose -f "$HOME/dm-vm-private/compose.json" build gateway
docker compose -f "$HOME/dm-vm-private/compose.json" up -d --no-build --pull never
python3 client.py "$HOME/dm-vm-private" job0 0 --output "$HOME/dm-job0"
```

Use SSH to access the host; run the client there or use an SSH tunnel and securely provision only the client CA certificate and bearer token. Do not copy the state key or CA private key to clients. Docker health checks are TCP readiness probes, not semantic readiness; run a real authenticated job to check the stack. Containers use restart policies, read-only root filesystem, dropped capabilities, memory and PID limits, and private config bind mounts. Config and state directory ownership must match the non-root service UID. Do not mount the SQLite database on a network filesystem. Docker execution, remote host deployment, backups, TLS renewal and container security audits are not validated. TLS leaf certs expire after 90 days; administrator must renew before expiration. Protect provisioning directory and its CA key; never publish it or include it in build context. Use dedicated host storage and off-host encrypted backups. The local supervisor is bounded to ten starts per service per run, not an infinite self-healing guarantee.

## Acceptance evidence

`cloud_receipt.json` documents the tested TLS cluster on one host, eight workers, CPU agreement, media digest verification, rejection of bad bearer token/untrusted CA, worker failure rollback and automatic worker/gateway restarts. `cloud_core_receipt.json`, `cloud_network_receipt.json`, and `cloud_gateway_receipt.json` are fresh inherited regression tests. The supervisor test kills idle gateway and worker processes; it does not certify recovery from arbitrary in-flight failures. The coordinator validates all worker outputs and never commits a partial result. State is capped at 256 commits/session and 100,000 frontier positions. Full history deletion is not independently detectable without external anchoring. Each job runs one recursive epoch; no automatic uncontrolled execution or arbitrary code generation. No remote resources were created. Native CUDA, eight separate physical hosts, sustained 8K60, semantic AI, formal verification and independent audit remain open. Read the original README for additional boundaries.

References: https://docs.docker.com/compose/how-tos/startup-order/ ; https://docs.docker.com/compose/how-tos/networking/ ; https://docs.docker.com/compose/how-tos/use-secrets/ ; https://sqlite.org/wal.html .
