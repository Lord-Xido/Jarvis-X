# ADR-040 · Keep the JXPDF001 document and raster cache separate

**Proposed** · [Issue #589](https://github.com/Lord-Xido/Jarvis-X/issues/589)

## Context

A raster cannot recover PDF fonts, annotations, vector commands or metadata.
The existing Ω³ PDF experiment must preserve those bytes while studying
prediction across neighbouring pages. A large logical address domain alone
gives no evidence of physical storage capacity or speed.

## Decision

Keep the [C++17 codec](../../experimental/omega3_pdf_codec/) isolated from
the VM and JX3D formats. Store an authoritative byte stream alongside a
bounded, derived RGB cache in a versioned JXPDF001 envelope. Interleave
base-1000 digits for virtual document addresses. Use physical page order
within each 32 × 32 × 4 brick so the decoder has a causal neighbourhood.

The candidate must reconstruct the entire document and every cached page
before a rename can replace the output. A failed candidate has no authority
to overwrite the previous file. This applies the reconstruction and promotion
steps of [ADR-017](0017-dr-moagi-operational-autoencoding-equation.md) to
one file. It leaves the canonical runtime and its persistent state unchanged.

## Consequences

The independent cache can increase archive size. It gives bounded CPU-side
access to the first 16 raster pages, with full archive validation on every
extraction. Predictors have fixed weights. Stored checksums detect corruption
but give no guarantee of provenance. Poppler is an encoding dependency.
The command-line tool provides no network service or hostile-input sandbox.

The [wire format and tests](../../experimental/omega3_pdf_codec/README.md)
define the supported scope. Run `make -C experimental/omega3_pdf_codec test`
to check replay, reconstruction, bounds, malformed data and rollback.
