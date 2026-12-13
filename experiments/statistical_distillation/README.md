# Autonomous statistical distillation — experimental integration candidate

Related issue: #541. This isolated research package does not alter the canonical runtime, existing DeepDistiller, or authorization/CTR interfaces.

Objective: minimize serialized model-table plus residual/entropy-coded data size, subject to exact byte reconstruction. Search coarse mutual information over candidate causal lags, then phase periods 1, 2, 3, 4, 8. Select on validation, test with a raw fallback. Stage 1 compares raw, DEFLATE, bzip2, XZ, modal and ANN prediction tables with reversible modulo-256 residuals. Stage 2 compares integer frequency tables obtained by count smoothing and ANN training, using rANS. Decoder uses compiled tables rather than neural weights. No automatic discovery outside the bounded hypothesis space is claimed.

## Reproduce

From this directory, in a dedicated Python virtual environment:
    
    python -m pip install -r requirements.txt
    python check_roundtrip.py
    python jarvis_distill.py
    python jarvis_probabilistic.py

Keep Python optimization disabled: assertions are research checks. Use only self-generated, trusted encoded data; these prototype decoders are not hardened against malformed input or decompression bombs. The scripts are not public services. Dependencies are deliberately isolated; pin versions for exact benchmarking. The source-text corpus depends on the Python installation. The clinical tabular example is the public scikit-learn diabetes benchmark, not private records.

## Protocol and limitations

20/20/60 contiguous split; training selects hypotheses and fits models, validation selects the codec. Test raw fallback compares sizes, with equality checks for candidate reconstructions. The second pass is exploratory because its test split was reused after the first pass. Benchmark receipts include per-dataset hashes, sizes and selected models; generated locally, not committed as independently certified results.

Prior session reported 64 candidate round trips across eight datasets and an adaptive aggregate of 1,826,332 bytes against DEFLATE at 1,968,768 bytes. These are historical exploratory figures, not verified GitHub CI results. A separate local smoke check of 30 round trips on three short inputs passed before submission; the check does not train an ANN or reproduce the corpus benchmark.

Not implemented: synthetic augmentation, general 3D geometric mapping, full system-wide integration, production input/resource limits, external integrity authentication, blind-corpus evaluation or state-of-the-art comparisons. SHA-256 in the receipts identifies the test bytes; it is not embedded authentication. The rANS tag is accounted for in comparison sizes but not emitted as a unified container. Future work: harden the format and decoder, add a standalone fresh evaluation corpus, record dependency versions and resource/latency metrics, and integrate via an explicit authorized adapter.
