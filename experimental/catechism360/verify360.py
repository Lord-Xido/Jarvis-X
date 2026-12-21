"""Check every acceptance decision and independently reproduce four evaluations."""

import csv
import hashlib
import json
import struct
from pathlib import Path

N = 12
STEPS = 72
MASK = (1 << 32) - 1
TRAIN = 1234567
HOLDOUT = 85234567


def check(condition, label):
    if not condition:
        raise ValueError(f"Verification failed for {label}")


def mix(x):
    x &= MASK
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & MASK
    x = ((x ^ (x >> 15)) * 0x846CA68B) & MASK
    return (x ^ (x >> 16)) & MASK


def clamp(x, lo=0, hi=999):
    return max(lo, min(hi, x))


def mul(a, b):
    x = a * b
    return (abs(x) // 1000) * (1 if x >= 0 else -1)


def integers(values):
    return struct.pack(f"<{len(values)}i", *values)


def morton360(values):
    check(len(values) == 360 and all(0 <= x < 1000 for x in values), "coordinate bounds")
    address = sum(((x >> b) & 1) << (360 * b + j) for j, x in enumerate(values) for b in range(10))
    return address.to_bytes(450, "little")


def lift(raw):
    out = bytearray(((len(raw) + 63) // 64) * 64)
    for i, byte in enumerate(raw):
        xyz = (i % 4, (i // 4) % 4, (i // 16) % 4)
        slot = sum(((x >> b) & 1) << (3 * b + j) for j, x in enumerate(xyz) for b in range(2))
        out[i // 64 * 64 + slot] = byte
    return bytes(out)


def simulate(policy, seed):
    rate, pred_weight, age_weight = policy
    ability = 180 + mix(seed + 1) % 420
    gain = 150 + mix(seed + 2) % 300
    forget = 2 + mix(seed + 3) % 13
    z = [150 + 100 * (i % 6) for i in range(N)]
    memory = [clamp(ability - z[i] // 3 + mix(seed + 100 + i) % 101 - 50, 40) for i in range(N)]
    weights = [
        [400, 200, -150, 250, -200],
        [200, 100, 300, 150, -100],
        [100, 400, -100, 200, -250],
        [250, 100, 100, 100, -150],
    ]
    biases = [100, 150, 50, 150]
    output = [300, 250, 200, 150]
    intercept = 250
    table = [[100, 500, 500, 0, 0, 0] for _ in range(N)]
    sum_pred = sum_loss = correct = 0

    def features(i, tick):
        m, _, _, n, c, last = table[i]
        pre = 999 if i % 6 == 0 else table[i - 1][0]
        return [m, c * 999 // n if n else 500, clamp((tick - last) * 75), pre, z[i]]

    def forward(x):
        raw = [b + sum(mul(w, a) for w, a in zip(row, x)) for b, row in zip(biases, weights)]
        h = list(map(clamp, raw))
        y = intercept + sum(mul(v, a) for v, a in zip(output, h))
        return raw, h, clamp(y, 1, 998)

    for t in range(STEPS):
        memory = [max(40, m - forget) for m in memory]
        options = []
        for i, (m, _, e, n, _, last) in enumerate(table):
            if i % 6 and table[i - 1][0] < 500:
                continue
            pred = forward(features(i, t))[2]
            score = (
                2 * (999 - m)
                + mul(pred_weight, 999 - pred)
                + mul(age_weight, clamp((t - last) * 70))
                + e // 2
                + (400 if not n else 0)
            )
            options.append((-score, i))
        i = min(options)[1]
        x = features(i, t)
        raw, h, pred = forward(x)
        ok = int(mix(seed + 10000 + t * 131 + i * 17) % 1000 < memory[i])
        delta = 999 * ok - pred
        sum_pred += pred
        sum_loss += delta * delta // 999
        correct += ok
        memory[i] += (999 - memory[i]) * gain // 1000
        intercept = clamp(intercept + mul(rate, delta), -2000, 2000)
        for j in range(4):
            old = output[j]
            output[j] = clamp(old + mul(mul(rate, delta), h[j]), -2000, 2000)
            g = mul(rate, mul(delta, old)) if 0 < raw[j] < 999 else 0
            biases[j] = clamp(biases[j] + g, -2000, 2000)
            weights[j] = [clamp(w + mul(g, a), -2000, 2000) for w, a in zip(weights[j], x)]
        m, r, e, n, c, _ = table[i]
        m = clamp(m + ((999 - m) * 35 // 100 if ok else -(m * 20 // 100)))
        table[i] = [m, r, (3 * e + abs(delta)) // 4, n + 1, c + ok, t + 1]
        table[i][1] = forward(features(i, t + 1))[2]

    ret, pred, brier = sum(memory) // N, sum_pred // STEPS, sum_loss // STEPS
    metrics = [ability, gain, forget, ret, pred, brier, correct]
    state = [1, STEPS] + sum(weights, []) + biases + output + [intercept] + sum(table, [])
    coordinates = [ability, gain, forget * 50, ret, pred, brier]
    return metrics, coordinates, integers(metrics + memory + state)


def policy_of(result):
    return result["lr"], result["prediction_weight"], result["age_weight"]


def check_ledger(report):
    best = report["baseline"]["objective"]
    chosen = policy_of(report["baseline"])
    accepts = 0
    with open("optimizer_trace.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    check(len(rows) == 1000, "ledger length")
    for index, row in enumerate(rows):
        r = {k: int(v) for k, v in row.items()}
        policy = (25 + 25 * (index // 100), 250 * ((index // 10) % 10), 250 * (index % 10))
        check(r["cursor"] == index and (r["lr"], r["pred"], r["age"]) == policy, "grid order")
        check(r["objective"] == 2 * (60 * 999 - r["retention"]) + r["brier"], "objective")
        check(r["parent_objective"] == best, "parent")
        check(r["accepted"] == int(r["objective"] < best), "strict improvement")
        if r["accepted"]:
            accepts += 1
            best = r["objective"]
            chosen = policy
        check(r["best_objective"] == best, "commit")
    check(accepts == report["accepted"] and best == report["winner"]["objective"], "optimum")
    check(chosen == policy_of(report["winner"]) == policy_of(report["test_winner"]), "policy")


def verify_evaluation(name, report, count, offset):
    result = report[name]
    policy = policy_of(result)
    lanes = [simulate(policy, offset + j * 7919) for j in range(count)]
    ret, brier, correct = (sum(lane[0][k] for lane in lanes) for k in (3, 5, 6))
    obj = 2 * (count * 999 - ret) + brier
    for key, value in zip(
        ("objective", "retention_sum", "brier_sum", "correct"), (obj, ret, brier, correct)
    ):
        check(result[key] == value, f"{name} {key}")
    raw = integers([360, *policy, obj, ret, brier, correct, count])
    raw += b"".join(lane[2] for lane in lanes)
    coordinates = sum([lane[1] for lane in lanes], [])
    if count == 60:
        raw += morton360(coordinates)
    check(Path(name + ".bin").read_bytes() == raw, name)
    check(Path(name + ".3d.bin").read_bytes() == lift(raw), name + " lift")
    return raw, coordinates


def main():
    expected = json.loads(Path(__file__).with_name("expected.json").read_text())
    report = json.loads(Path("native_report.json").read_text())
    report.pop("milliseconds")
    check(report == expected["report"], "v2 metrics")
    check_ledger(report)
    verify_evaluation("baseline", report, 60, TRAIN)
    winner, coords = verify_evaluation("winner", report, 60, TRAIN)
    verify_evaluation("test_baseline", report, 20, HOLDOUT)
    verify_evaluation("test_winner", report, 20, HOLDOUT)
    check(Path("morton360.bin").read_bytes() == morton360(coords), "Morton360 address")
    with open("coordinates360.csv", newline="") as file:
        rows = list(csv.reader(file))[1:]
    check([int(r[0]) for r in rows] == list(range(60)), "lane order")
    check([int(x) for r in rows for x in r[1:]] == coords, "coordinate projection")
    terminal = integers([1000, report["accepted"]]) + winner
    check(Path("terminal.bin").read_bytes() == terminal, "terminal state")
    check(Path("terminal.3d.bin").read_bytes() == lift(terminal), "terminal lift")
    for name, digest in expected["sha256"].items():
        check(hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name + " SHA-256")
    receipt = {
        "result": "PASS",
        "independent_learner_cycles": 2 * (60 + 20) * STEPS,
        "acceptance_rules_checked": 1000,
        "v2_outputs_matched": len(expected["sha256"]),
        "terminal_sha256": hashlib.sha256(terminal).hexdigest(),
    }
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
