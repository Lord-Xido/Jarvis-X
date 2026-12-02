"""Repository-wide operational preflight, smoke verification, and service launcher."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Callable, Sequence


@dataclass(frozen=True)
class OperationalCheck:
    """One bounded operational verification result."""

    name: str
    ok: bool
    detail: str

    def as_dict(self) -> dict[str, object]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail}


@dataclass(frozen=True)
class OperationalReport:
    """Aggregate operational verification receipt."""

    mode: str
    checks: tuple[OperationalCheck, ...]

    @property
    def healthy(self) -> bool:
        return all(check.ok for check in self.checks)

    def as_dict(self) -> dict[str, object]:
        return {
            "system": "Jarvis-X",
            "mode": self.mode,
            "healthy": self.healthy,
            "checks": [check.as_dict() for check in self.checks],
        }


def _capture(name: str, operation: Callable[[], str]) -> OperationalCheck:
    try:
        detail = operation()
    except Exception as exc:
        return OperationalCheck(name=name, ok=False, detail=f"{type(exc).__name__}: {exc}")
    return OperationalCheck(name=name, ok=True, detail=detail)


def run_preflight() -> OperationalReport:
    """Verify that the canonical Python operational surfaces are importable."""

    modules = (
        "jarvisx.core",
        "jarvisx.system_runtime",
        "jarvisx.dr_moagi_os",
        "jarvisx.dr_moagi_meta_optimizer",
        "jarvisx.dr_moagi_system_evolution",
        "jarvisx.dr_moagi_os_api",
        "jarvisx.nexus3d_api",
        "jarvisx.hyper3d_api",
    )

    checks: list[OperationalCheck] = []
    for module_name in modules:
        try:
            imported_name = import_module(module_name).__name__
        except Exception as exc:
            checks.append(
                OperationalCheck(
                    name=f"import:{module_name}",
                    ok=False,
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
        else:
            checks.append(
                OperationalCheck(
                    name=f"import:{module_name}",
                    ok=True,
                    detail=imported_name + " importable",
                )
            )
    return OperationalReport(mode="doctor", checks=tuple(checks))


def _transaction_smoke() -> str:
    from .assembler import Assembler
    from .parser import Parser
    from .system_runtime import CAP_VM_EXECUTE, ExecutionRequest, ResourceBudget, SystemRuntime

    program = tuple(
        Assembler().assemble(
            Parser().parse(
                "SET A 19\n"
                "SET B 23\n"
                "ADD Ψ A B\n"
                "HALT"
            )
        )
    )
    runtime = SystemRuntime()
    receipt = runtime.execute(
        ExecutionRequest(
            request_id="jarvisx-operational-smoke-v1",
            program=program,
            granted_capabilities=frozenset({CAP_VM_EXECUTE}),
            budget=ResourceBudget(max_cycles=128, max_program_words=64, max_candidates=4),
        )
    )
    if not receipt.committed:
        raise RuntimeError(f"transaction was not committed: {receipt.error_message}")
    if receipt.state_dict().get("Ψ") != 42:
        raise RuntimeError("transactional VM returned an unexpected state")
    if not runtime.verify():
        raise RuntimeError("transactional runtime verification failed")
    return f"commit={receipt.state_hash} cycles={receipt.cycles}"


def _os_smoke() -> str:
    from .dr_moagi_os import DrMoagiOSConfig, DrMoagiOSKernel, demo_field

    kernel = DrMoagiOSKernel(
        DrMoagiOSConfig(
            side=8,
            max_active_cells=512,
            deep_distiller_max_latent_cells=256,
            fixed_point_passes=1,
            state_dir=None,
        )
    )
    kernel.boot(restore=False)
    kernel.load(demo_field(8))
    report = kernel.step()
    if not report.committed:
        raise RuntimeError(report.rejection_reason or "Dr Moagi OS cycle rejected")
    status = kernel.status()
    if status.get("journal_valid") is not True:
        raise RuntimeError("Dr Moagi OS journal verification failed")
    return (
        f"cycle={status.get('cycle')} active={status.get('active_cells')} "
        f"state={status.get('state_hash')}"
    )


def _torus_smoke(*, steps: int = 16, batch: int = 8) -> str:
    """Execute a bounded toroidal feedback cycle with invariant checks."""

    if steps < 1:
        raise ValueError("steps must be >= 1")
    if batch < 1:
        raise ValueError("batch must be >= 1")

    from .toroidal_feedback import TorusConfig, ToroidalFeedbackEngine, make_state

    config = TorusConfig()
    engine = ToroidalFeedbackEngine(make_state(batch=batch), config)
    initial_core_distance = engine.core_distance()
    result = engine.run(steps)

    if not result.telemetry:
        raise RuntimeError("toroidal feedback produced no telemetry")
    if engine.core_distance() >= initial_core_distance:
        raise RuntimeError("toroidal permeation did not contract toward the core")

    expected_sigma = config.lambda_permeation ** (config.dt * steps)
    if abs(result.final_state.sigma - expected_sigma) > 1.0e-12:
        raise RuntimeError("toroidal permeation diverged from its closed-form law")

    last = result.telemetry[-1]
    return (
        f"steps={steps} batch={batch} sigma={last.sigma:.8f} "
        f"energy={last.energy:.6f} q={last.winding} "
        f"core_distance={last.core_distance:.6f}"
    )


def _api_smoke() -> str:
    from .dr_moagi_os_api import app

    required = {
        "/healthz",
        "/v1/os/capabilities",
        "/v1/os/boot",
        "/v1/os/load",
        "/v1/os/step",
        "/v1/os/run",
        "/v1/os/status",
        "/metrics",
    }
    available = {getattr(route, "path", "") for route in app.routes}
    missing = sorted(required - available)
    if missing:
        raise RuntimeError("missing control-plane routes: " + ", ".join(missing))
    return f"{len(required)} required control-plane routes present"


def _hyper3d_smoke() -> str:
    from .hyper3d_runtime import DEFAULT_PROGRAM, Hyper3DRuntime, Modality

    runtime = Hyper3DRuntime(max_active_nodes=32)
    runtime.ingest(Modality.TEXT, "Jarvis X operational Hyper3D smoke", "smoke.txt")
    runtime.ingest(Modality.GENERIC, bytes(range(64)), "smoke.bin")
    result = runtime.execute(DEFAULT_PROGRAM)
    telemetry = result["telemetry"]
    if telemetry["active_nodes"] < 2:
        raise RuntimeError("Hyper3D did not materialize the expected active set")
    if not result["trace"] or result["architecture"]["instruction_bits"] != 64:
        raise RuntimeError("Hyper3D bytecode execution trace is incomplete")
    return (
        f"nodes={telemetry['active_nodes']} folds={telemetry['fold_iterations']} "
        f"residual={telemetry['mean_residual_energy']:.6g} "
        f"state={telemetry['state_sha256'][:16]}"
    )


def _dm3d_rom_smoke() -> str:
    """Reuse the canonical evidence protocol instead of maintaining a second oracle."""
    from .empirical_validation import dm3d_rom_conformance_check

    check = dm3d_rom_conformance_check()
    if not check.passed:
        raise RuntimeError("DM3D ROM reconstruction or transactional rollback failed")
    return (
        f"exact={check.metrics['full_byte_reconstruction']} "
        f"rollback={check.metrics['incumbent_state_preserved']} "
        f"active_tiles={check.metrics['resident_tiles']} "
        f"source_sha256={check.metrics['source_sha256']}"
    )


def run_smoke() -> OperationalReport:
    """Execute bounded end-to-end checks without external network dependencies."""

    preflight = run_preflight()
    checks = list(preflight.checks)
    checks.extend(
        (
            _capture("transactional-runtime", _transaction_smoke),
            _capture("dr-moagi-os-cycle", _os_smoke),
            _capture("control-plane-api", _api_smoke),
            _capture("hyper3d-runtime", _hyper3d_smoke),
            _capture("dm3d-rom-evidence", _dm3d_rom_smoke),
        )
    )
    return OperationalReport(mode="smoke", checks=tuple(checks))


def run_fabric(native: Path) -> OperationalReport:
    """Require the existing control plane and native temporal interoperability."""
    from jarvisx.runtime_fabric import conformance

    checks = list(run_smoke().checks)
    checks.append(
        _capture(
            "native-temporal-fabric",
            lambda: json.dumps(conformance(native), sort_keys=True),
        )
    )
    return OperationalReport(mode="fabric", checks=tuple(checks))


def run_unified(native: Path, hierarchical: Path) -> OperationalReport:
    """Require both distinct native profiles and canonical control-plane smoke."""
    from jarvisx.hierarchical81 import conformance

    checks = list(run_fabric(native).checks)
    checks.append(
        _capture(
            "hierarchical81-fabric",
            lambda: json.dumps(conformance(hierarchical), sort_keys=True),
        )
    )
    return OperationalReport(mode="unified", checks=tuple(checks))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jarvisx-operationalize",
        description="Prove and launch the bounded Jarvis-X operational control plane.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="verify canonical runtime imports")
    doctor.add_argument("--json", action="store_true", dest="as_json")

    smoke = sub.add_parser("smoke", help="run deterministic end-to-end smoke verification")
    smoke.add_argument("--json", action="store_true", dest="as_json")

    fabric = sub.add_parser("fabric", help="require native and Python runtime conformance")
    fabric.add_argument("--native", type=Path, required=True)
    fabric.add_argument("--json", action="store_true", dest="as_json")

    unified = sub.add_parser("unified", help="verify control plane and both native ROM profiles")
    unified.add_argument("--native", type=Path, required=True)
    unified.add_argument("--hierarchical81", type=Path, required=True)
    unified.add_argument("--json", action="store_true", dest="as_json")

    torus = sub.add_parser(
        "torus3d",
        help="run the bounded 3D toroidal spectral-feedback permeation check",
    )
    torus.add_argument("--steps", type=int, default=16)
    torus.add_argument("--batch", type=int, default=8)
    torus.add_argument("--json", action="store_true", dest="as_json")

    serve = sub.add_parser("serve", help="serve the authoritative Dr Moagi OS control plane")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=10000)
    return parser


def _print_report(report: OperationalReport, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report.as_dict(), sort_keys=True))
        return

    verdict = "HEALTHY" if report.healthy else "FAILED"
    print(f"Jarvis-X {report.mode}: {verdict}")
    for check in report.checks:
        marker = "PASS" if check.ok else "FAIL"
        print(f"[{marker}] {check.name}: {check.detail}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    if args.command == "torus3d":
        report = OperationalReport(
            mode="torus3d",
            checks=(
                _capture(
                    "toroidal-feedback",
                    lambda: _torus_smoke(steps=args.steps, batch=args.batch),
                ),
            ),
        )
        _print_report(report, as_json=bool(args.as_json))
        return 0 if report.healthy else 1

    if args.command == "serve":
        if args.port <= 0 or args.port > 65535:
            raise SystemExit("--port must be in [1, 65535]")
        import uvicorn

        uvicorn.run(
            "jarvisx.dr_moagi_os_api:app",
            host=str(args.host),
            port=int(args.port),
            log_level="info",
        )
        return 0

    if args.command == "unified":
        report = run_unified(args.native, args.hierarchical81)
    elif args.command == "fabric":
        report = run_fabric(args.native)
    else:
        report = run_preflight() if args.command == "doctor" else run_smoke()
    _print_report(report, as_json=bool(args.as_json))
    return 0 if report.healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
