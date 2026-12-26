# PLE Plan-Verify-Solve Harness v2 (`ple-plan-verify-hydrogen`)

MIT-licensed physical-engineering agent harness for **Google Agent Harness — Physical Engineering's Last Exam (PLE-Bench)**, targeting `google-cloud/gemini-4-hydrogen` with zero external egress (`egress: none`).

![Architecture Pipeline](docs/figures/fig1_architecture_pipeline.png)

## Core Design Principles

Physical engineering tasks fail differently from generic coding benchmarks: a single sign error, imperial-to-SI unit mismatch, stale template file, or hallucinated calculation can invalidate an otherwise plausible engineering deliverable. This harness addresses those failure modes through **six structured stages** driven by a single declared `google-cloud` model:

1. **Deterministic Recon (0 tokens):** Enumerates the container workspace tree, probes installed scientific Python libraries (`sympy`, `numpy`, `scipy`, `pandas`, `ifcopenshell`, `ezdxf`, `openpyxl`, `python-docx`, `pypdf`), and snapshots pre-existing file hashes so the audit stage can detect untouched templates.
2. **Read-Only Planner (`effort: high`, ≤10% time budget, ≤4 turns):** Inspects specifications, governing codes, and templates without mutating files, producing a concise execution plan with exact deliverable paths, governing equations, units, and quantitative verification checks.
3. **Worker with Deterministic Engineering Tools (`effort: xhigh`, 65% time budget):** Executes the plan using bash, file I/O, task MCP servers, and two built-in verification tools running inside the task container:
   - `verify_python`: executes self-contained numerical checks inside a sandboxed Python subprocess with a strict timeout.
   - `check_units`: performs dimensional analysis and engineering unit conversions (imperial/SI), using SymPy when installed and a zero-dependency standard-library dimensional algebra fallback when SymPy is absent.
4. **Deterministic Deliverable Audit (0 tokens):** Scans all expected deliverable paths for missing, empty, unchanged, symlinked, or corrupted files (`.docx`, `.xlsx`, `.pdf`, `.json`, `.ifc`, `.py`, `.zip`) and flags leftover placeholder strings (`TODO`, `TBD`, `XXX`, `[insert ...]`).
5. **Independent Read-Only Verifier (`effort: high`, fresh context, ≤4 turns):** Starts from a clean context containing only the task prompt, deterministic audit report, and workspace files; recomputes critical engineering values and outputs either `PASS` or a numbered list of concrete gaps.
6. **Fix Rounds with Failure-Recovery Branching (≤2 rounds):** Routes concrete gaps back to the worker. If the same gap recurs or on the final round, the harness branches into a **fresh solver conversation** seeded only with the task, plan, prior summary, and gap list—preventing context anchoring on a failed trajectory.

## Cost, Context, and Clock Guardrails

- **Clock safety:** Enforces explicit time shares across the 6-hour PLE task window (`PLAN_SHARE=0.10`, `CHECK_SHARE=0.25`, `WRAP_UP_SEC=240`) so every stage wraps up cleanly and always emits `done`.
- **Context control:** `CONTEXT_BUDGET_TOKENS=160000`, middle-out clipping of verbose tool outputs at `TOOL_RESULT_CHARS=16000`, and automatic stubbing of stale tool outputs while preserving the task, plan, and recent turns.
- **Per-role reasoning effort:** Maps planning/verification to `high` and primary engineering synthesis to `xhigh` on `gemini-4-hydrogen`, avoiding wasted reasoning tokens on read-only steps.

## Verification & Real Harbor Telemetry

![Verification Matrix](docs/figures/fig3_verification_matrix.png)

| Check | Status | Details |
| :--- | :--- | :--- |
| `pytest -v tests/` | **10 / 10 PASSED** | Dimensional analysis (SymPy + stdlib fallback), imperial/SI conversions, deliverable audit, placeholder detection, context compaction, effort routing, verdict detection (2.73 s) |
| `python -m kit validate` | **PASS** | `ple-plan-verify-hydrogen`, `google-cloud/gemini-4-hydrogen`, `egress: none` |
| `python -m kit check` | **READY (0 FAIL)** | 115 MiB bundle build, egress proxy check, WebSocket listen (1 s), smoke task (`hello.txt`, 12 reqs, 2 s), MCP task (`mcp.txt`, 16 reqs, 2 s) |

### Live Harbor Evaluation Telemetry (Dec 26, 2026)

![Live Harbor Telemetry](docs/figures/fig2_live_harbor_telemetry.png)

We executed real Harbor + TaskBridge + Docker egress-sidecar runs against Google AI Studio via a local OpenAI-compatible proxy (`gemini-4-hydrogen` and `gemini-helium`) across deterministic `checks` tasks (`data-hall-mep-routing`, `wind-diaphragm-shear`, `roof-deck-design`, `mv-conveyance-study`):

- **`google-cloud/gemini-4-hydrogen`:** **24 real HTTP 200 OK calls** processed (**326,310** prompt tokens, **14,335** completion tokens, **345,891** total tokens; mean latency **80.1 s**, range 3.0–215.0 s), advancing `data-hall-mep-routing` cleanly through 21 conversation turns (context growing from 8.1k to 47.2k prompt tokens) before the free-tier AI Studio API key hit its daily `HTTP 429` quota cap (8 subsequent 429s).
- **`google-cloud/gemini-helium`:** **13 real HTTP 200 OK calls** processed (**75,695** prompt tokens, **8,628** completion tokens, **86,638** total tokens; mean latency **91.1 s**) on `data-hall-mep-routing` before hitting free-tier `HTTP 429` quota (2 subsequent 429s).
- **Honest scope note:** Because our local evaluation key operated on Google AI Studio's free tier (daily RPD cap), none of the full multi-hour dev-set tasks reached final verifier scoring locally, and **zero dev scores are fabricated or extrapolated**. Raw sanitized telemetry is archived in [`docs/telemetry/real_runs_summary.json`](docs/telemetry/real_runs_summary.json).

## Reproducing Locally & Running the Full 29-Task Dev Sweep

```bash
# 1. Run unit tests (no API key required)
uv run --with pytest --with openai --with websockets pytest -v tests/

# 2. Validate & smoke-test the submission container with ple-kit
cd /path/to/ple-kit
uv run python -m kit validate /path/to/ple-agent-harness
uv run python -m kit check --env-file /path/to/eval.env /path/to/ple-agent-harness

# 3. Run the full 29-task PLE-Bench dev sweep (requires paid/sponsored MODEL_PROXY_URL & JUDGE_*)
uv run python eval/run.py /path/to/ple-agent-harness --env-file /path/to/eval.env
uv run python -m kit artifacts /path/to/ple-agent-harness
```

## License

Released under the [MIT License](LICENSE).
