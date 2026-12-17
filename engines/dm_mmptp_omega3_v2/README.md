# DM-MMPTP Omega3 v2.0
Bounded local research prototype for a PDF-carried, lossless multimodal message.

## Run
Python 3.10+; install `pip install -r requirements.txt`. Run `python mmptp.py` to reproduce the 1,000-candidate experiment and local HTTP round trip. This regenerates the example PDFs and demonstration key. The private signing key is ephemeral and not saved. Use the bundled public key only for these example files; establish a separate trusted key distribution mechanism in real deployments.

Verify and extract the locally generated example (use a new output directory):
```
python mmptp.py --verify request.pdf --key demo_public_key.hex --extract output
python mmptp.py --verify response.pdf --key demo_public_key.hex --kind response
```

Each candidate packs seven synthetic assets into a Morton-indexed tile volume, applies an axis permutation and optional XOR differencing, compresses with zlib, signs a deterministic manifest using Ed25519, writes a real PDF with three associated attachments, parses it and reconstructs each byte. Select the smallest complete PDF among passing candidates. The 1,000 trials are distinct configurations chosen deterministically from 1,200 possibilities, including an intentionally uncompressed reference. Ordinary linear zlib is separately tested as a control; it is three bytes smaller than the best geometric blob for this dataset. No claim of universal compression advantage.

The local HTTP server verifies the body digest and signed request, then reconstructs and re-encodes the incoming payload in a signed response. Only verify-only operations are allowed; bytecode is inert. The request and response share a demo signing key. The signature covers the manifest, which binds the encoded and original payload hashes, not the visible PDF page. Content-Digest covers the entire HTTP body but is not independently authenticated. The demo is not an implementation of RFC 9421 signatures, TLS, replay protection, distributed trust, or a hardened PDF parser. The PDF is generated with a PDF 2.0 header and associated file entries; formal conformance has not been validated. Do not expose the prototype to untrusted PDFs or networks. Payload cap 1 MiB, PDF input cap 4 MiB; parser resource usage is not fully bounded. There is no ANN or VIP360 execution in this prototype. Timing covers 1,000 local encode/decode trials, not network throughput. The CSV records all configurations.

Standards: https://pdfa.org/files-inside-pdf/ ; https://www.rfc-editor.org/rfc/rfc9530.html ; https://www.rfc-editor.org/rfc/rfc9421.html (future integration).

## Repository integration
This isolated engine does not change the existing Jarvis-X runtime. Generated PDFs, ephemeral demo artifacts and the iteration CSV are not checked in. The historical benchmark snapshot is in `reference_results.json`; rerunning the experiment generates `results.json` and `iterations.csv`. No user data or private key is included. The demo listens only on loopback and must not be exposed publicly. VIP360 bytecode is transferred as inert data, not executed.
