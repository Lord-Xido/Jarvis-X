from __future__ import annotations

from jarvisx.operationalize import _torus_smoke, main, run_preflight, run_smoke


def test_operational_preflight_is_healthy() -> None:
    report = run_preflight()

    assert report.healthy
    assert report.mode == "doctor"
    assert all(check.ok for check in report.checks)


def test_operational_smoke_executes_transaction_os_and_api() -> None:
    report = run_smoke()
    by_name = {check.name: check for check in report.checks}

    assert report.healthy
    assert by_name["transactional-runtime"].ok
    assert by_name["dr-moagi-os-cycle"].ok
    assert by_name["control-plane-api"].ok
    assert by_name["dm3d-rom-evidence"].ok
    assert "rollback=True" in by_name["dm3d-rom-evidence"].detail


def test_operational_cli_returns_zero_for_healthy_smoke(capsys) -> None:
    exit_code = main(["smoke", "--json"])
    payload = capsys.readouterr().out

    assert exit_code == 0
    assert '"healthy": true' in payload


def test_toroidal_operational_smoke_contracts_to_core() -> None:
    detail = _torus_smoke(steps=4, batch=4)

    assert "steps=4" in detail
    assert "core_distance=" in detail


def test_toroidal_operational_cli_returns_zero(capsys) -> None:
    exit_code = main(["torus3d", "--steps", "4", "--batch", "4", "--json"])
    payload = capsys.readouterr().out

    assert exit_code == 0
    assert '"mode": "torus3d"' in payload
    assert '"healthy": true' in payload


def test_control_plane_launchers_default_to_loopback() -> None:
    from jarvisx.dr_moagi_os_cli import _parser as os_parser
    from jarvisx.operationalize import _parser as operational_parser

    for parser in (os_parser(), operational_parser()):
        args = parser.parse_args(["serve"])
        assert args.host == "127.0.0.1"
        assert args.port == 10000


def test_compose_port_is_published_to_loopback_only() -> None:
    from pathlib import Path

    compose = Path(__file__).resolve().parents[1] / "compose.dr-moagi-os.yml"
    config = compose.read_text(encoding="utf-8")
    assert '127.0.0.1:10000:10000' in config
    assert '"10000:10000"' not in config


def test_fabric_cli_requires_control_plane_and_native_evidence(monkeypatch, capsys) -> None:
    import json

    from jarvisx import operationalize, runtime_fabric

    def healthy_smoke():
        return operationalize.OperationalReport(
            mode="smoke",
            checks=(operationalize.OperationalCheck("vm", True, "ok"),),
        )

    monkeypatch.setattr(operationalize, "run_smoke", healthy_smoke)
    monkeypatch.setattr(
        runtime_fabric, "conformance", lambda path: {"authority": "conformance_only"}
    )
    assert main(["fabric", "--native", "local-binary", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "fabric"
    assert payload["healthy"] is True
    assert [item["name"] for item in payload["checks"]] == ["vm", "native-temporal-fabric"]

    def rejected(path):
        raise ValueError("native evidence rejected")

    monkeypatch.setattr(runtime_fabric, "conformance", rejected)
    assert main(["fabric", "--native", "local-binary", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["healthy"] is False
    assert payload["checks"][-1]["ok"] is False
    assert "native evidence rejected" in payload["checks"][-1]["detail"]

    def unhealthy_smoke():
        return operationalize.OperationalReport(
            mode="smoke",
            checks=(operationalize.OperationalCheck("vm", False, "rejected"),),
        )

    monkeypatch.setattr(operationalize, "run_smoke", unhealthy_smoke)
    monkeypatch.setattr(
        runtime_fabric, "conformance", lambda path: {"authority": "conformance_only"}
    )
    assert main(["fabric", "--native", "local-binary", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["healthy"] is False
    assert payload["checks"][0]["ok"] is False
