"""Exercise the compiled CLI from the isolated run_tests.sh working directory."""

import hashlib
import struct
import subprocess
from pathlib import Path


def run(*args, answer="", error=None):
    process = subprocess.run(args, input=answer, text=True, capture_output=True, timeout=60)
    if error is None:
        process.check_returncode()
    elif process.returncode != 1 or error not in process.stderr:
        raise RuntimeError(f"Unexpected result for {args!r} {process!r}")
    return process.stdout


def main():
    # A saved v1 run can be resumed under the original policy.
    run("./engine", "--base", "--demo", "60", "all", "first")
    run("./engine", "--base", "--demo", "60", "all", "second", "first.state.bin")
    expected = "f86cc85114c91536cd79281febdc2eee9894ba8e11dbb415dda362a4d9f3e9b7"
    actual = hashlib.sha256(Path("second.state.bin").read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("The resumed run differs from the original 120-cycle state")

    args = ("./engine", "--quiz", "10", "faith", "winner.bin", "session")
    output = run(*args, answer="wrong\ninstruction by questions and answers\n:quit\n")
    if not all(token in output for token in ("Correction:", "Correct:", "Committed 2 cycles")):
        raise ValueError("Expected one correction and one accepted alternative")
    session = Path("session.state.bin").read_bytes()
    if len(session) != 412 or struct.unpack_from("<ii", session) != (1, 2):
        raise ValueError("Unexpected quiz state")
    run("./engine", "--quiz", "1", "compute", answer="an encoding with an exact inverse\n")
    run("./engine", "--quiz", "1", "unknown", error="unknown topic")
    for invalid in ("0", "-2", "12x", "100001", "999999999999999"):
        run("./engine", "--quiz", invalid, error="steps must be")

    # Invalid profiles must be rejected before a quiz can touch a prior session.
    winner = Path("winner.bin").read_bytes()
    cases = [
        (winner[:-1], "snapshot length"),
        (winner + b"\0", "snapshot length"),
        (b"\0" + winner[1:], "evaluation version"),
        (winner[:4] + struct.pack("<i", 26) + winner[8:], "policy outside grid"),
        (winner[:44] + struct.pack("<i", 2**31 - 1) + winner[48:], "scenario bounds"),
        (winner[:112] + bytes(4) + winner[116:], "snapshot version"),
        (winner[:-450] + bytes([255]) * 450, "360D hole"),
        (winner[:-1] + bytes([winner[-1] ^ 1]), "embedded 360D address"),
        # Structurally valid learning rate paired with a different simulation.
        (winner[:4] + struct.pack("<i", 50) + winner[8:], "profile replay failed"),
    ]
    for data, message in cases:
        Path("corrupt.bin").write_bytes(data)
        run("./engine", "--quiz", "1", "compute", "corrupt.bin", "session", error=message)
        if Path("session.state.bin").read_bytes() != session:
            raise ValueError("Rejected profile changed the learner snapshot")

    trace = Path("optimizer_trace.csv")
    original = trace.read_bytes()
    try:
        header, rest = original.split(b"\n", 1)
        trace.write_bytes(header + b"\n9" + rest[1:])
        run("./verify_all", error="independent score mismatch at 0")
    finally:
        trace.write_bytes(original)
    print("PASS v1 resume, optimized quiz, input bounds, nine invalid profiles and ledger tamper")


if __name__ == "__main__":
    main()
