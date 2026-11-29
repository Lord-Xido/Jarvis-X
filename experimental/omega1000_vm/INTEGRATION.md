# Repository integration

This directory preserves the 2026-11-29 canonical restricted bytecode VM and the original geometric rendering kernel. The recorded CSV and receipts are historical execution evidence, not a new GitHub CI result.

The 1,000-page PDF, PNG preview and build script are not committed here. The extractor accepts the original separately distributed cartridge and never executes attachments. The embedded hash manifest is not a signature; use only trusted cartridges, do not run the extractor with Python optimizations (its original assertions are disabled by -O), and inspect extracted source before compiling. The repository ships the exact final 184-byte binary program and both source files so PDF extraction is optional for replay.

Run from this directory:
    bash smoke_test.sh

The smoke test compiles the VM, checks the assembled bytecode against the committed binary, checks the final PPM against the historical SHA-256, and reruns the full 1,000-iteration benchmark. It needs GCC or Clang with unsigned __int128, Python only for optional PDF extraction, and a POSIX environment with sha256sum. Allow disk space for two full 8K PPM outputs and memory for the full-frame reference verification. Timing and winning kernel may differ by host; correctness must not.

Historical benchmark: 66.1091x raster stage, 1.82313x single-tile VM (200 held-out requests), four full frames, no observed differences. Neither ratio is a full-video playback speedup. Fixed affine predictor, transient residuals, no general-purpose VM, no trained ANN swarm, no real-time 300 FPS claim. Trace output samples instruction execution; it is not a full dynamic instruction log.
