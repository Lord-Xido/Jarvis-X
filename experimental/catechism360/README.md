# JARVIS-X Ω³ · 360D catechistic ANN optimizer v2

This C++17 experiment runs an adaptive question-and-answer tutor and searches
a fixed grid of scheduling and learning-rate settings. Run the replay first to
check that your build produces the reference results.

## Verify the experiment

From the repository root, use a POSIX shell, a C++17 compiler and Python 3.

```sh
sh experimental/catechism360/run_tests.sh
```

The script builds in a temporary directory and removes it on exit. Set
`CXX` to select a compiler. A successful run checks every policy with a
second C++ implementation and compares 13 deterministic outputs against
[the v2 fixture](expected.json). It also tests a corrupted improving candidate,
an unchanged parent followed by a successful retry, and malformed profiles.

## Run the tutor

To keep the generated reports and checkpoints, run these commands from
the repository root in a new working directory.

```sh
mkdir -p build/catechism360
g++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror \
  experimental/catechism360/catechism360.cpp -o build/catechism360/engine
cd build/catechism360
./engine
python3 ../../experimental/catechism360/verify360.py
./engine --quiz 20 compute winner.bin lesson
```

The first computation question asks for a reversible encoding. The answer
`an encoding with an exact inverse` is accepted. Choose `faith` for six
illustrative Christian questions or `all` for both topics. Enter `:quit`
to save early. Each card accepts two curated English strings after ASCII
case and punctuation normalization. The ANN predicts recall. The card
determines correctness, so an unlisted valid paraphrase can be rejected.

The optimized quiz replays the supplied profile against the simulator
before applying its three policy settings to a fresh learner. It accepts any
reproducible grid profile. The full ledger establishes which profile won.
The quiz writes `lesson.state.bin` and `lesson.3d.bin`. Use a distinct
prefix for each session. Generated files with the same names are overwritten.
A failed file write can leave partial output, so use a clean directory for
a retry. No answer text is saved in the binary state.

The original 6D mode also supports resuming its learner snapshot.

```sh
./engine --base --selftest
./engine --base --demo 60 all first
./engine --base --demo 60 all second first.state.bin
./engine --base --quiz 10 faith third second.state.bin
```

The base mode writes a CSV trace and `.state.bin` and `.omega3.bin`
files. Its demo deliberately misses every fifth question starting with the
first. The cumulative session limit is 100,000 ticks. A base-mode snapshot
has structural checks only. Use snapshots from a trusted source.

## How the search works

Each card pairs three curated coordinates (topic, progression, difficulty)
with three learner coordinates (mastery, latest recall estimate, smoothed
prediction error). A 5 → 4 → 1 integer network uses mastery, success ratio,
time since practice, prerequisite mastery and difficulty. A prerequisite
unlocks at mastery 500. Priority ties select the lowest card index.

All candidates start from the same weight initialization. Each simulated
learner has its own adaptive weights and a separate memory value per card.
Every tick decays memory, samples correctness against memory, updates the
network and strengthens the practiced memory even after a wrong answer.
The optimizer can change only the following three parameters, scaled by 1,000.

| Parameter | Grid | Original | Selected |
|---|---|---:|---:|
| Learning rate | 25 to 250 by 25 | 100 | 25 |
| Prediction priority | 0 to 2,250 by 250 | 1,000 | 750 |
| Recency priority | 0 to 2,250 by 250 | 1,000 | 1,750 |

The 360D projection concatenates 60 six-coordinate summaries. Each contains
ability, learning gain, 50 times the forgetting rate, mean terminal memory,
mean prediction and mean squared prediction error in integer units. They
share a global policy and objective. Learners update independently within
each simulation. The 120 triples describe coordinates, with no dense
allocation over the logical address space.

For each learner, retention is the integer mean of final memory over the 12
cards. Prediction loss is the integer mean of
`floor((999 * correct - prediction)^2 / 999)` over 72 answers. The optimizer
minimizes `2 * (999 * learners - sum_retention) + sum_loss`. The simulated
memory, draw sequence and scoring rule are fixed across policies, so writing
a higher mastery value alone cannot increase measured retention.

| Cohort | Objective | Retention sum | Prediction loss sum | Correct |
|---|---:|---:|---:|---:|
| Search, original | 55,360 | 40,137 | 15,754 | 2,375 / 4,320 |
| Search, selected | 53,812 | 40,288 | 14,508 | 2,423 / 4,320 |
| Holdout, original | 19,985 | 12,679 | 5,383 | 763 / 1,440 |
| Holdout, selected | 19,587 | 12,657 | 4,941 | 763 / 1,440 |

The 60 search seeds start at 1,234,567 and the 20 holdout seeds start at
85,234,567. Both advance by 7,919. The search evaluates 1,000 policies
over 4,320,000 learner transitions, accepting four strict improvements.
Only after selection does the engine run the holdout comparisons. The lower
holdout loss outweighed a small drop in memory. The correct count stayed
unchanged. These results establish behavior in this simulator only.
There are no human learning data.

The cursor stops at 1,000. Subsequent calls return immediately and the
self-check confirms unchanged bytes over 1,000 extra calls. The requested
`1000^1000 = 10^3000` horizon is symbolic. It adds zero learning updates.

## Replay and provenance

- `verify_all.cpp` independently reconstructs all 1,000 rows of
  `optimizer_trace.csv`, including parent, candidate and accepted scores.
- `verify360.py` checks every decision and independently reconstructs
  11,520 learner transitions across the four reported evaluations. It compares
  the 360D address, canonical little-endian snapshots and 3D permutations.
  It checks every field in `native_report.json` except elapsed milliseconds.
- The fixture records the deterministic data from the original v2 package
  (SHA-256 `42c080c3529b784f4b2f9cf22e689708f0e6ea4aa1ed984e5048bd8cfbec74dd`).
  The fixture contains checksums. The test run regenerates all binary outputs.

See [ADR-039](../../docs/adr/0039-catechism360.md) for binary layouts and
transaction boundaries. This Dr Moagi experiment follows the
[repository attribution policy](../../docs/attribution/PERMEATION_MANIFEST.md).
