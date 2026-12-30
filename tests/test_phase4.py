"""Offline unit tests for Phase 4 (non-blocking tracing, regression checks, smoke guard)."""

from pathlib import Path

from eval.check_regression import check_regression
from eval.run_smoke import run_smoke
from src.tracing import safe_update, trace_observation


def test_tracing_noop_when_keys_missing(monkeypatch):
    monkeypatch.setattr("src.tracing.settings.langfuse_public_key", "")
    monkeypatch.setattr("src.tracing.settings.langfuse_secret_key", "")
    with trace_observation("test_span", input_data={"q": "hi"}) as obs:
        safe_update(obs, output="ok")


def test_tracing_never_breaks_app_when_client_crashes(monkeypatch):
    class BrokenClient:
        def start_as_current_observation(self, **kwargs):
            raise RuntimeError("langfuse down")

    monkeypatch.setattr("src.tracing.get_langfuse_client", lambda: BrokenClient())
    with trace_observation("test_span") as obs:
        safe_update(obs, output="still works")
        result = 2 + 2
    assert result == 4


def test_regression_passes_within_smoke_tolerance():
    base = {
        "deterministic": {
            "schema_valid_rate": 1.0,
            "citation_present_rate": 1.0,
            "cited_ids_retrieved_rate": 1.0,
            "refusal_correct_rate": 0.9333,
            "retrieval_hit_any_rate": 0.8889,
        }
    }
    cand = {
        "status": "completed",
        "deterministic": {
            "schema_valid_rate": 1.0,
            "citation_present_rate": 1.0,
            "cited_ids_retrieved_rate": 1.0,
            "refusal_correct_rate": 0.8667,  # 1/15 flip = -0.0666, inside 0.07
            "retrieval_hit_any_rate": 0.8889,
        },
    }
    status, failures = check_regression(base, cand, mode="smoke")
    assert status == "passed"
    assert failures == []


def test_regression_fails_on_real_drop():
    base = {
        "deterministic": {
            "schema_valid_rate": 1.0,
            "citation_present_rate": 1.0,
            "cited_ids_retrieved_rate": 1.0,
            "refusal_correct_rate": 0.9333,
            "retrieval_hit_any_rate": 0.8889,
        }
    }
    cand = {
        "status": "completed",
        "deterministic": {
            "schema_valid_rate": 0.8667,  # hard contract violated!
            "citation_present_rate": 1.0,
            "cited_ids_retrieved_rate": 0.80,  # hard contract violated!
            "refusal_correct_rate": 0.60,
            "retrieval_hit_any_rate": 0.8889,
        },
    }
    status, failures = check_regression(base, cand, mode="smoke")
    assert status == "regressed"
    assert len(failures) == 3


def test_regression_reports_could_not_run_on_quota_error():
    base = {"deterministic": {"schema_valid_rate": 1.0}}
    cand = {"status": "could_not_run", "reason": "429 RPD Limit 100"}
    status, messages = check_regression(base, cand, mode="smoke")
    assert status == "could_not_run"
    assert "429" in messages[0]


def test_regression_cli_exit_codes(tmp_path: Path):
    import json
    import subprocess
    import sys

    base_p = tmp_path / "base.json"
    pass_p = tmp_path / "pass.json"
    fail_p = tmp_path / "fail.json"
    cnr_p = tmp_path / "cnr.json"

    base = {
        "deterministic": {
            "schema_valid_rate": 1.0,
            "citation_present_rate": 1.0,
            "cited_ids_retrieved_rate": 1.0,
            "refusal_correct_rate": 0.9333,
            "retrieval_hit_any_rate": 0.8889,
        }
    }
    fail = json.loads(json.dumps(base))
    fail["status"] = "completed"
    fail["deterministic"]["schema_valid_rate"] = 0.6
    pass_obj = json.loads(json.dumps(base))
    pass_obj["status"] = "completed"

    base_p.write_text(json.dumps(base), encoding="utf-8")
    pass_p.write_text(json.dumps(pass_obj), encoding="utf-8")
    fail_p.write_text(json.dumps(fail), encoding="utf-8")
    cnr_p.write_text(json.dumps({"status": "could_not_run", "reason": "429 quota"}), encoding="utf-8")

    def run(cand: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "eval.check_regression", "--baseline", str(base_p), "--candidate", str(cand), "--mode", "smoke"],
            capture_output=True,
            text=True,
        )

    assert run(pass_p).returncode == 0
    r_fail = run(fail_p)
    assert r_fail.returncode == 1
    assert "regression" in (r_fail.stdout + r_fail.stderr).lower()
    r_cnr = run(cnr_p)
    assert r_cnr.returncode == 2
    assert "not a quality regression" in (r_cnr.stdout + r_cnr.stderr).lower()


def test_smoke_without_gemini_key_marks_could_not_run(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("eval.run_smoke.settings.gemini_api_key", "")
    out = tmp_path / "smoke_summary.json"
    summary = run_smoke(out)
    assert summary["status"] == "could_not_run"
    assert out.exists()


def test_settings_reads_env_without_dotenv_file(monkeypatch):
    from config.settings import Settings

    monkeypatch.setenv("GEMINI_API_KEY", "ci_dummy_key_not_real")
    s = Settings(_env_file=None)
    assert s.gemini_api_key == "ci_dummy_key_not_real"
