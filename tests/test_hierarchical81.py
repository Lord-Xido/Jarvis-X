from pathlib import Path

import pytest

from jarvisx import hierarchical81, operationalize, runtime_fabric


def transcript():
    rows = ["address_tests=100001 truth_tests=2048"]
    rows.extend(f"step={i} flips={n}" for i, n in enumerate(hierarchical81.FLIPS, 1))
    rows.extend([
        "fault_at=0 type=ciphertext rollback=PASS",
        "fault_at=1 type=authenticated_invalid_residual rollback=PASS",
        "active_positions=268435456 updates=1073741824 tile_records=32768 "
        "scalar_mismatches=0 total_flips=205450470",
        f"final_sha256={hierarchical81.ROOT}",
        "wrong_key=PASS tamper=PASS truncated=PASS trailing=PASS program_reject=PASS",
    ])
    replay = f"verified_steps=4 flips=205450470 final_sha256={hierarchical81.ROOT}"
    return "\n".join(rows), replay


def test_golden_evidence():
    hierarchical81.check_transcript(*transcript())


@pytest.mark.parametrize("original,replacement", [
    ("step=4", "step=3"),
    ("scalar_mismatches=0", "scalar_mismatches=1"),
    ("rollback=PASS", "rollback=FAIL"),
    ("program_reject=PASS", "program_reject=FAIL"),
    ("updates=1073741824", "updates=1"),
    ("address_tests=100001", "address_tests=1"),
])
def test_reject_inconsistent_evidence(original, replacement):
    emission, replay = transcript()
    with pytest.raises(ValueError):
        hierarchical81.check_transcript(emission.replace(original, replacement), replay)


def test_reject_wrong_replay():
    emission, replay = transcript()
    with pytest.raises(ValueError):
        hierarchical81.check_transcript(emission, replay.replace(hierarchical81.ROOT, "0"*64))


def test_reject_duplicate_fields():
    with pytest.raises(ValueError):
        hierarchical81.fields("step=1 step=2")


def test_missing_executable(tmp_path):
    with pytest.raises(FileNotFoundError):
        hierarchical81.conformance(tmp_path / "missing")


@pytest.mark.parametrize("failure", ["none", "control", "native", "hierarchical"])
def test_unified_requires_every_gate(monkeypatch, failure):
    monkeypatch.setattr(operationalize, "run_smoke", lambda: operationalize.OperationalReport(
        mode="smoke",
        checks=(operationalize.OperationalCheck("control", failure != "control", "fixture"),),
    ))

    def old(path):
        if failure == "native":
            raise ValueError("native rejected")
        return {"authority": "conformance_only"}

    def new(path):
        if failure == "hierarchical":
            raise ValueError("hierarchical rejected")
        return {"authority": "conformance_only"}

    monkeypatch.setattr(runtime_fabric, "conformance", old)
    monkeypatch.setattr(hierarchical81, "conformance", new)
    report = operationalize.run_unified(Path("old"), Path("new"))
    assert report.mode == "unified"
    assert len(report.checks) == 3
    assert report.healthy == (failure == "none")
