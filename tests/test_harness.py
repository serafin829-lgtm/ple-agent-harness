"""Offline tests for the deterministic parts of the harness (no model, no Docker)."""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import harness  # noqa: E402


def run_program(program, stdin=""):
    p = subprocess.run(
        [sys.executable, "-I", "-c", program],
        input=stdin, capture_output=True, text=True, timeout=120,
    )
    return p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr


def units(spec):
    return json.loads(run_program(harness.UNITS_PROGRAM, json.dumps(spec)))


def test_equation_consistent_and_equal():
    out = units({
        "mode": "equation", "lhs": "0.5*q*L**2", "rhs": "M",
        "variables": {
            "q": {"value": 10, "unit": "kN/m"},
            "L": {"value": 6, "unit": "m"},
            "M": {"value": 180, "unit": "kN*m"},
        },
        "report_value": "kN*m",
    })
    assert out["ok"] and out["dimensionally_consistent"] and out["numerically_equal"]
    assert abs(out["lhs_in_kN*m"] - 180.0) < 1e-9


def test_equation_dimension_mismatch_detected():
    out = units({
        "mode": "equation", "lhs": "q*L", "rhs": "M",
        "variables": {
            "q": {"value": 10, "unit": "kN/m"},
            "L": {"value": 6, "unit": "m"},
            "M": {"value": 180, "unit": "kN*m"},
        },
    })
    assert out["ok"] and out["dimensionally_consistent"] is False


def test_imperial_conversions():
    assert abs(units({"mode": "convert", "quantity": {"value": 5, "unit": "ksi"}, "to": "MPa"})["value"] - 34.4738) < 1e-3
    assert abs(units({"mode": "convert", "quantity": {"value": 3, "unit": "kip"}, "to": "kN"})["value"] - 13.3447) < 1e-3
    assert abs(units({"mode": "convert", "quantity": {"value": 1000, "unit": "cfm"}, "to": "m3/s"})["value"] - 0.4719) < 1e-3


def test_incompatible_conversion_reported():
    out = units({"mode": "convert", "quantity": {"value": 1, "unit": "m"}, "to": "kg"})
    assert out["ok"] is False


def test_audit_flags_missing_empty_placeholder(tmp_path):
    good = tmp_path / "good.md"
    good.write_text("Result: 180 kN*m\n")
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    todo = tmp_path / "todo.txt"
    todo.write_text("TODO finish")
    missing = tmp_path / "missing.docx"
    report = json.loads(run_program(harness.AUDIT_PROGRAM, json.dumps({
        "paths": [str(good), str(empty), str(todo), str(missing)], "before": {},
    })))
    by = {os.path.basename(r["path"]): r for r in report}
    assert "problem" not in by["good.md"]
    assert by["empty.csv"]["problem"] == "empty file"
    assert "placeholder" in by["todo.txt"]["warning"]
    assert by["missing.docx"]["problem"] == "missing"


def test_deliverable_paths_from_smoke_and_mcp_prompts():
    smoke = (
        "Create a file named `hello.txt` in the current working directory (`/app`)"
        " whose entire content is the single line:\n\nHELLO\n\nDo not create any other files."
    )
    assert harness.deliverable_paths(smoke, "/app") == ["/app/hello.txt"]
    mcp = (
        "The task's MCP server `apps` has a tool named `secret_word`. Call it, then"
        " create a file named `mcp.txt` in the current working directory (`/app`)."
    )
    assert harness.deliverable_paths(mcp, "/app") == ["/app/mcp.txt"]


def test_compaction_stubs_old_tool_output_only():
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    for i in range(20):
        messages.append({"role": "tool", "tool_call_id": str(i), "content": "x" * 5000})
    n = harness.compact(messages, budget_tokens=5000)
    assert n > 0
    assert messages[1]["content"] == "task"
    assert len(messages[-1]["content"]) == 5000
    assert "compacted" in messages[2]["content"]


def test_effort_routing():
    assert harness.effort_for("worker", "gemini-helium") == "xhigh"
    assert harness.effort_for("verifier", "gemini-helium") == "high"
    assert harness.effort_for("worker", "claude-opus-5-5") == "max"
    assert harness.effort_for("worker", "gemma-4-26b") is None


def test_pass_detection():
    assert harness.passed("**PASS**.")
    assert not harness.passed("1. memo.md is missing the load table")


def test_units_stdlib_fallback_without_sympy():
    spec = {"mode": "convert", "quantity": {"value": 5, "unit": "ksi"}, "to": "MPa"}
    p = subprocess.run(
        [sys.executable, "-I", "-S", "-c", harness.UNITS_PROGRAM],
        input=json.dumps(spec), capture_output=True, text=True, timeout=60,
    )
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["engine"] == "stdlib" and abs(out["value"] - 34.4738) < 1e-3
    bad = {"mode": "equation", "lhs": "q*L", "rhs": "M", "variables": {
        "q": {"value": 10, "unit": "kN/m"}, "L": {"value": 6, "unit": "m"},
        "M": {"value": 180, "unit": "kN*m"}}}
    p = subprocess.run(
        [sys.executable, "-I", "-S", "-c", harness.UNITS_PROGRAM],
        input=json.dumps(bad), capture_output=True, text=True, timeout=60,
    )
    assert json.loads(p.stdout.strip().splitlines()[-1])["dimensionally_consistent"] is False
