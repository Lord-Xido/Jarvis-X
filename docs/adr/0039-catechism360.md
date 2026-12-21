# ADR-039 · Isolate the 360D catechistic ANN experiment

**Proposed** · [Issue #579](https://github.com/Lord-Xido/Jarvis-X/issues/579)

## Context

The [optimizer](../../experimental/catechism360/) adjusts the learning rate
and scheduling weights for a 6D tutor. Its score depends on synthetic learner
behavior. Replaying one address cannot reconstruct a tutor's neural weights
or establish a learner's understanding.

## Alternatives and decision

Embedding the simulator in the canonical VM would introduce curriculum and
grading assumptions into a general runtime. Keeping separate copies of the
ANN transition in the quiz and the simulator could let the two diverge.
Share one integer update in the experimental module. Keep two separate
verification implementations and an immutable fixture from the v2 export.

The optimizer checks each complete candidate through a reversible 3D byte
permutation, structural validation and canonical reserialization. A failed
check aborts the step before the cursor or winner changes. A valid tie or
worse score advances the cursor only. A strictly lower score also replaces
the winner and increments the acceptance count. The quiz applies the
round trip per answer. The simulator applies it per evaluated policy.
File output has no multi-file atomicity guarantee.

## Persistent format and compatibility

Integers are little-endian signed 32-bit values. Field order is part of
the format. All offsets and lengths below are in bytes.

| Record | Layout |
|---|---|
| 6D learner v1 | Version 1, tick, 20 input weights in row order, four hidden biases, four output weights, output bias, then 12 tuples of mastery, recall, error, visits, correct and last tick. Total 412. |
| Lane | Ability, gain, forgetting rate, retention, prediction, loss, correct, then 12 memory values and a v1 learner. Total 488. |
| Evaluation v2 | Tag 360, learning rate, prediction and age weights, objective, retention sum, loss sum, correct count, lane count. Follow the 36-byte header with 60 lanes and a 450-byte address (29,766 total) or 20 holdout lanes with no address (9,796 total). |
| Terminal | Cursor, acceptance count, winning evaluation. Total 29,774. |
| 3D representation | Pad the last 64-byte tile with zeros. For offset i within each tile use x=i%4, y=(i/4)%4 and z=i/16 with integer division. Interleave the two bits of each axis in XYZ order, least significant first. |

Morton360 places bit b of coordinate j at bit 360b+j, least significant bit
first within each byte. Each axis accepts 0 through 999. Values from 1,000
through 1,023 are invalid. The 6D learner and v2 evaluation formats remain
compatible with the source packages. No canonical Jarvis-X state migrates.

## Consequences and validation

Only the experimental process owns the winner, cursor and learner history.
The terminal cursor makes future calls identities. Holding an unchanged
checkpoint for a symbolic horizon does not produce new training evidence.
The simulator's holdout loss fell, its retention sum fell slightly and the
correct count stayed constant. Educational validation remains open.

Run `sh experimental/catechism360/run_tests.sh` for address boundaries,
fault injection, retry, malformed snapshots, resumed sessions, independent
replay of all grid scores and byte comparisons with the v2 fixture.
