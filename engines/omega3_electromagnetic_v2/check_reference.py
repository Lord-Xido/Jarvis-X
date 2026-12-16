"""Bounded acceptance checks for the electromagnetic research reference."""
from pathlib import Path
import runpy
import numpy as np

def main():
    state = runpy.run_path(str(Path(__file__).with_name("jarvis_x_em_verification.py")))
    def require(condition, message):
        if not condition:
            raise RuntimeError(message)
    require(state["checks"] == 60, "permutation checks")
    require(state["accepted"] == 50, "optimization acceptance")
    require(state["loss"](state["th"]) < 1e-4, "normalized task loss")
    require(np.all(np.isfinite(state["W"])), "finite transfer map")
    require(np.linalg.matrix_rank(state["W"]) == 4, "mode rank")
    require(np.max(np.abs(state["direct"] - state["pred"])) < 1e-12, "superposition")
    require(max(state["de"], state["dh"], state["er"]) < 1e-12, "field invariants")
    require(np.array_equal(state["decoded"], np.arange(16)), "phase decoding")
    target = state["ref"] @ state["a"].T
    require(np.linalg.norm(state["direct"] - target) / np.linalg.norm(target) < 0.01,
            "holdout target error")
    print("Electromagnetic reference acceptance: PASS")

if __name__ == "__main__":
    main()
