"""Plan-verify-solve harness for Physical-Engineering's Last Exam.

One declared google-cloud model drives the roles over the task container:

1. Recon (deterministic, no model call): list the project tree, detect which
   Python scientific libraries the task container has, and snapshot the files
   so later checks can tell which deliverables were written.
2. Planner (read-only tools): writes a structured plan with deliverables,
   paths, governing documents, calculation steps with units, and checks.
3. Worker: executes the plan with bash, file tools, task MCP servers, and two
   deterministic verification tools that run inside the task container:
   verify_python (sandboxed Python with a timeout) and check_units
   (dimensional analysis of an equation or a conversion).
4. Deterministic audit (no model call) plus an independent verifier: the audit
   lists missing, empty, unreadable or unchanged deliverables and placeholders;
   the verifier recomputes key numbers and answers PASS or a list of gaps.
5. Fix rounds with failure-recovery branching: a repeated gap or the last
   round starts a fresh solver conversation that gets only the task, the plan
   and the gaps, instead of continuing a context that already failed.

Cost control: per-role reasoning effort, prompt caching (explicit breakpoints
on Claude), middle-out clipping of tool results, and token-budget compaction
that replaces old tool output with short stubs while keeping the task, the
plan and the latest turns intact. Every step respects the task clock and the
harness always ends with done.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shlex
import time

import openai

import taskbridge

MODEL = os.environ.get("MODEL_NAME", "")
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
CONTEXT_BUDGET_TOKENS = int(os.environ.get("CONTEXT_BUDGET_TOKENS", "160000"))
TOOL_RESULT_CHARS = int(os.environ.get("TOOL_RESULT_CHARS", "16000"))
CHARS_PER_TOKEN = 3.6  # conservative estimate for mixed prose, code and tables

WRAP_UP_SEC = 240
MIN_STEP_SEC = 120
PLAN_SHARE = 0.10  # planner wraps up after this share of the task time
CHECK_SHARE = 0.25  # worker wraps up when this share of the time is left
MAX_FIX_ROUNDS = 2
MAX_PLAN_TURNS = 4
MAX_VERIFY_TURNS = 4
MAX_NUDGES = 3
CUT_KEEP = 1000
RETRY_WAITS = (5, 15, 30, 60, 120)
VERIFY_TIMEOUT_SEC = 300

IS_CLAUDE = "claude" in MODEL.lower()

# Reasoning effort per role. Planning and verification need less deliberation
# than solving, and lower effort means fewer billed reasoning tokens.
EFFORT_LADDER = {
    "claude": ["low", "medium", "high", "max"],
    "glm": ["low", "medium", "high", "max"],
    "gemini-4-neon": ["low", "medium", "high", "xhigh"],
    "gemini-4-hydrogen": ["low", "medium", "high", "xhigh"],
    "gemini-helium": ["minimal", "low", "medium", "high", "xhigh"],
    "gemini": ["low", "medium", "high"],
    "gpt-oss": ["low", "medium", "high"],
}


def effort_for(role: str, model: str = MODEL):
    """Returns the reasoning effort for a role on a model, or None to omit it."""
    override = os.environ.get("EFFORT_" + role.upper())
    if override:
        return override
    name = model.lower()
    ladder = None
    for key, values in EFFORT_LADDER.items():
        if key in name:
            ladder = values
            break
    if ladder is None:
        return None  # models without a reasoning setting (Gemma, Llama)
    top = ladder[-1]
    if role in ("planner", "verifier"):
        return "high" if "high" in ladder else top
    return top


CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
WRAP_UP = {
    "role": "user",
    "content": (
        "Time is up for this step. Stop calling tools and reply now with your"
        " answer, based on what you have."
    ),
}

# --------------------------------------------------------------------------
# Deterministic verification programs shipped into the task container
# --------------------------------------------------------------------------

UNITS_PROGRAM = r'''
import importlib.util
if importlib.util.find_spec("sympy") is not None:
    _src = 'import json, sys\nspec = json.loads(sys.stdin.read())\ntry:\n    import sympy\n    from sympy.physics import units as u\n    from sympy.physics.units.systems.si import SI\nexcept Exception as exc:\n    print(json.dumps({"ok": False, "error": "sympy unavailable: %s" % exc}))\n    sys.exit(0)\n\nALIASES = {\n    "mm": "millimeter", "cm": "centimeter", "m": "meter", "km": "kilometer",\n    "inch": "inch", "in": "inch", "ft": "foot", "feet": "foot",\n    "mm2": "millimeter**2", "cm2": "centimeter**2", "m2": "meter**2",\n    "mm3": "millimeter**3", "cm3": "centimeter**3", "m3": "meter**3",\n    "mm4": "millimeter**4", "cm4": "centimeter**4", "m4": "meter**4",\n    "g": "gram", "kg": "kilogram", "t": "metric_ton", "tonne": "metric_ton",\n    "lb": "pound", "lbs": "pound", "kip": "1000*force_pound", "kips": "1000*force_pound",\n    "lbf": "force_pound", "kipft": "1000*force_pound*foot",\n    "s": "second", "sec": "second", "min": "minute", "h": "hour", "hr": "hour",\n    "N": "newton", "kN": "kilonewton", "MN": "meganewton",\n    "Pa": "pascal", "kPa": "kilopascal", "MPa": "megapascal", "GPa": "gigapascal",\n    "J": "joule", "kJ": "kilojoule", "MJ": "megajoule",\n    "W": "watt", "kW": "kilowatt", "MW": "megawatt",\n    "Wh": "watt*hour", "kWh": "kilowatt*hour",\n    "BTU": "btu", "Btu": "btu", "Hz": "hertz", "V": "volt", "kV": "kilovolt",\n    "A": "ampere", "kA": "kiloampere", "L": "liter", "l": "liter",\n    "K": "kelvin", "percent": "1/100", "pct": "1/100",\n}\nCOMPOUND = {\n    "psi": lambda ns: ns["force_pound"] / ns["inch"] ** 2,\n    "ksi": lambda ns: 1000 * ns["force_pound"] / ns["inch"] ** 2,\n    "psf": lambda ns: ns["force_pound"] / ns["foot"] ** 2,\n    "ksf": lambda ns: 1000 * ns["force_pound"] / ns["foot"] ** 2,\n    "pcf": lambda ns: ns["force_pound"] / ns["foot"] ** 3,\n    "plf": lambda ns: ns["force_pound"] / ns["foot"],\n    "klf": lambda ns: 1000 * ns["force_pound"] / ns["foot"],\n    "cfm": lambda ns: ns["foot"] ** 3 / ns["minute"],\n    "gpm": lambda ns: ns.get("gallon", 3.785411784 * ns["liter"]) / ns["minute"],\n    "VA": lambda ns: ns["volt"] * ns["ampere"],\n    "kVA": lambda ns: 1000 * ns["volt"] * ns["ampere"],\n    "MVA": lambda ns: 10 ** 6 * ns["volt"] * ns["ampere"],\n    "TR": lambda ns: 12000 * ns.get("btu", 1055.05585262 * ns["joule"]) / ns["hour"],\n}\n\ndef namespace():\n    ns = {"__builtins__": {}}\n    for name in dir(u):\n        if not name.startswith("_"):\n            ns[name] = getattr(u, name)\n    ns["force_pound"] = getattr(u, "force_pound", None) or u.pound * u.acceleration_due_to_gravity\n    prefixes = {"kilo": 10 ** 3, "mega": 10 ** 6, "giga": 10 ** 9,\n                "milli": 10 ** -3, "centi": 10 ** -2}\n    for alias, target in ALIASES.items():\n        try:\n            ns[alias] = eval(target, {"__builtins__": {}}, ns)\n        except NameError:\n            # older SymPy lacks prefixed names such as kilonewton\n            for pre, factor in prefixes.items():\n                if target.startswith(pre) and target[len(pre):] in ns:\n                    ns[alias] = factor * ns[target[len(pre):]]\n                    break\n    for alias, fn in COMPOUND.items():\n        ns[alias] = fn(ns)\n    return ns\n\nNS = namespace()\n\ndef unit_expr(text):\n    text = (text or "1").strip()\n    if text in ("", "1", "-", "dimensionless"):\n        return sympy.Integer(1)\n    return sympy.sympify(text.replace("^", "**"), locals=NS)\n\ndef quantity(item):\n    value = sympy.sympify(str(item.get("value", 1)))\n    return value * unit_expr(item.get("unit", "1"))\n\ndef dim_of(expr):\n    try:\n        return SI.get_dimensional_expr(expr)\n    except Exception:\n        return None\n\ndef as_float(expr):\n    try:\n        expr = sympy.simplify(u.convert_to(expr, SI._base_units))\n        if expr.free_symbols:\n            return None\n        return float(expr)\n    except Exception:\n        return None\n\nout = {"ok": True}\ntry:\n    symbols = {}\n    for name, item in (spec.get("variables") or {}).items():\n        symbols[name] = quantity(item)\n    local = dict(NS)\n    local.update({"sqrt": sympy.sqrt, "pi": sympy.pi, "sin": sympy.sin,\n                  "cos": sympy.cos, "tan": sympy.tan, "exp": sympy.exp,\n                  "log": sympy.log, "Abs": sympy.Abs})\n    local.update(symbols)\n    mode = spec.get("mode", "equation")\n    if mode == "convert":\n        q = quantity(spec["quantity"])\n        target = unit_expr(spec["to"])\n        res = sympy.simplify(q / target)\n        val = as_float(res)\n        if val is None:\n            out.update(ok=False, error="incompatible units: %s to %s" % (\n                spec["quantity"].get("unit"), spec["to"]))\n        else:\n            out.update(value=val, unit=spec["to"])\n    else:\n        lhs = sympy.sympify(str(spec["lhs"]).replace("^", "**"), locals=local)\n        rhs = sympy.sympify(str(spec["rhs"]).replace("^", "**"), locals=local)\n        dl, dr = dim_of(lhs), dim_of(rhs)\n        out["lhs_dimension"] = str(dl)\n        out["rhs_dimension"] = str(dr)\n        out["dimensionally_consistent"] = bool(dl is not None and dl == dr)\n        if rhs != 0:\n            ratio = as_float(sympy.simplify(lhs / rhs))\n            if ratio is not None:\n                out["lhs_over_rhs"] = ratio\n                out["relative_difference"] = abs(ratio - 1)\n                out["numerically_equal"] = abs(ratio - 1) < 1e-6\n        if spec.get("report_value"):\n            val = as_float(sympy.simplify(lhs / unit_expr(spec["report_value"])))\n            if val is not None:\n                out["lhs_in_" + spec["report_value"]] = val\nexcept Exception as exc:\n    out = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}\nprint(json.dumps(out))\n'
else:
    _src = '\n# Stdlib fallback when the task container has no SymPy: a small unit algebra\n# over the seven SI base dimensions (m, kg, s, A, K, mol, cd).\nimport ast, json, math, sys\nspec = json.loads(sys.stdin.read())\n\ndef D(m=0, kg=0, s=0, A=0, K=0, mol=0, cd=0):\n    return (m, kg, s, A, K, mol, cd)\n\ndef mul(a, b):\n    return (a[0] * b[0], tuple(x + y for x, y in zip(a[1], b[1])))\n\ndef div(a, b):\n    return (a[0] / b[0], tuple(x - y for x, y in zip(a[1], b[1])))\n\ndef pw(a, n):\n    return (a[0] ** n, tuple(x * n for x in a[1]))\n\nONE = (1.0, D())\nLBF = 0.45359237 * 9.80665\nU = {\n    "m": (1.0, D(m=1)), "meter": (1.0, D(m=1)), "mm": (1e-3, D(m=1)),\n    "millimeter": (1e-3, D(m=1)), "cm": (1e-2, D(m=1)), "centimeter": (1e-2, D(m=1)),\n    "km": (1e3, D(m=1)), "kilometer": (1e3, D(m=1)),\n    "inch": (0.0254, D(m=1)), "in": (0.0254, D(m=1)), "ft": (0.3048, D(m=1)),\n    "foot": (0.3048, D(m=1)), "feet": (0.3048, D(m=1)),\n    "g": (1e-3, D(kg=1)), "gram": (1e-3, D(kg=1)), "kg": (1.0, D(kg=1)),\n    "kilogram": (1.0, D(kg=1)), "t": (1e3, D(kg=1)), "tonne": (1e3, D(kg=1)),\n    "metric_ton": (1e3, D(kg=1)), "lb": (0.45359237, D(kg=1)), "lbs": (0.45359237, D(kg=1)),\n    "pound": (0.45359237, D(kg=1)),\n    "s": (1.0, D(s=1)), "sec": (1.0, D(s=1)), "second": (1.0, D(s=1)),\n    "min": (60.0, D(s=1)), "minute": (60.0, D(s=1)), "h": (3600.0, D(s=1)),\n    "hr": (3600.0, D(s=1)), "hour": (3600.0, D(s=1)),\n    "N": (1.0, D(kg=1, m=1, s=-2)), "newton": (1.0, D(kg=1, m=1, s=-2)),\n    "kN": (1e3, D(kg=1, m=1, s=-2)), "kilonewton": (1e3, D(kg=1, m=1, s=-2)),\n    "MN": (1e6, D(kg=1, m=1, s=-2)), "meganewton": (1e6, D(kg=1, m=1, s=-2)),\n    "lbf": (LBF, D(kg=1, m=1, s=-2)), "kip": (1e3 * LBF, D(kg=1, m=1, s=-2)),\n    "kips": (1e3 * LBF, D(kg=1, m=1, s=-2)),\n    "Pa": (1.0, D(kg=1, m=-1, s=-2)), "pascal": (1.0, D(kg=1, m=-1, s=-2)),\n    "kPa": (1e3, D(kg=1, m=-1, s=-2)), "kilopascal": (1e3, D(kg=1, m=-1, s=-2)),\n    "MPa": (1e6, D(kg=1, m=-1, s=-2)), "megapascal": (1e6, D(kg=1, m=-1, s=-2)),\n    "GPa": (1e9, D(kg=1, m=-1, s=-2)), "gigapascal": (1e9, D(kg=1, m=-1, s=-2)),\n    "J": (1.0, D(kg=1, m=2, s=-2)), "joule": (1.0, D(kg=1, m=2, s=-2)),\n    "kJ": (1e3, D(kg=1, m=2, s=-2)), "kilojoule": (1e3, D(kg=1, m=2, s=-2)),\n    "MJ": (1e6, D(kg=1, m=2, s=-2)), "megajoule": (1e6, D(kg=1, m=2, s=-2)),\n    "W": (1.0, D(kg=1, m=2, s=-3)), "watt": (1.0, D(kg=1, m=2, s=-3)),\n    "kW": (1e3, D(kg=1, m=2, s=-3)), "kilowatt": (1e3, D(kg=1, m=2, s=-3)),\n    "MW": (1e6, D(kg=1, m=2, s=-3)), "megawatt": (1e6, D(kg=1, m=2, s=-3)),\n    "BTU": (1055.05585262, D(kg=1, m=2, s=-2)), "Btu": (1055.05585262, D(kg=1, m=2, s=-2)),\n    "btu": (1055.05585262, D(kg=1, m=2, s=-2)),\n    "Hz": (1.0, D(s=-1)), "hertz": (1.0, D(s=-1)),\n    "A": (1.0, D(A=1)), "ampere": (1.0, D(A=1)), "kA": (1e3, D(A=1)),\n    "V": (1.0, D(kg=1, m=2, s=-3, A=-1)), "volt": (1.0, D(kg=1, m=2, s=-3, A=-1)),\n    "kV": (1e3, D(kg=1, m=2, s=-3, A=-1)), "kilovolt": (1e3, D(kg=1, m=2, s=-3, A=-1)),\n    "ohm": (1.0, D(kg=1, m=2, s=-3, A=-2)),\n    "L": (1e-3, D(m=3)), "l": (1e-3, D(m=3)), "liter": (1e-3, D(m=3)),\n    "gallon": (3.785411784e-3, D(m=3)),\n    "K": (1.0, D(K=1)), "kelvin": (1.0, D(K=1)),\n    "percent": (0.01, D()), "pct": (0.01, D()),\n}\nU["psi"] = div(U["lbf"], pw(U["inch"], 2))\nU["ksi"] = mul((1000.0, D()), U["psi"])\nU["psf"] = div(U["lbf"], pw(U["foot"], 2))\nU["ksf"] = mul((1000.0, D()), U["psf"])\nU["pcf"] = div(U["lbf"], pw(U["foot"], 3))\nU["plf"] = div(U["lbf"], U["foot"])\nU["klf"] = mul((1000.0, D()), U["plf"])\nU["cfm"] = div(pw(U["foot"], 3), U["minute"])\nU["gpm"] = div(U["gallon"], U["minute"])\nU["Wh"] = mul(U["W"], U["hour"])\nU["kWh"] = mul(U["kW"], U["hour"])\nU["VA"] = mul(U["V"], U["A"])\nU["kVA"] = mul((1000.0, D()), U["VA"])\nU["MVA"] = mul((1e6, D()), U["VA"])\nU["TR"] = div(mul((12000.0, D()), U["btu"]), U["hour"])\nU["kipft"] = mul(U["kip"], U["foot"])\nfor _b, _n in (("mm", "millimeter"), ("cm", "centimeter"), ("m", "meter")):\n    for _p in (2, 3, 4):\n        U[f"{_b}{_p}"] = pw(U[_b], _p)\n        U[f"{_n}**{_p}"] = pw(U[_b], _p)\nFUNCS = {"sqrt": lambda a: pw(a, 0.5), "pi": None}\n\ndef ev(node, env):\n    if isinstance(node, ast.Expression):\n        return ev(node.body, env)\n    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):\n        return (float(node.value), D())\n    if isinstance(node, ast.Name):\n        if node.id in env:\n            return env[node.id]\n        if node.id == "pi":\n            return (math.pi, D())\n        if node.id in U:\n            return U[node.id]\n        raise ValueError("unknown name %s" % node.id)\n    if isinstance(node, ast.UnaryOp):\n        v = ev(node.operand, env)\n        return (-v[0], v[1]) if isinstance(node.op, ast.USub) else v\n    if isinstance(node, ast.BinOp):\n        a, b = ev(node.left, env), ev(node.right, env)\n        if isinstance(node.op, ast.Mult):\n            return mul(a, b)\n        if isinstance(node.op, ast.Div):\n            return div(a, b)\n        if isinstance(node.op, ast.Pow):\n            if b[1] != D():\n                raise ValueError("exponent must be dimensionless")\n            return pw(a, b[0])\n        if isinstance(node.op, (ast.Add, ast.Sub)):\n            if a[1] != b[1]:\n                raise ValueError("cannot add quantities of different dimensions")\n            return ((a[0] + b[0]) if isinstance(node.op, ast.Add) else (a[0] - b[0]), a[1])\n    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("sqrt", "Abs", "abs"):\n        a = ev(node.args[0], env)\n        return pw(a, 0.5) if node.func.id == "sqrt" else (abs(a[0]), a[1])\n    raise ValueError("unsupported expression element %s" % type(node).__name__)\n\ndef parse(text, env):\n    text = str(text if text is not None else "1").strip().replace("^", "**")\n    if text in ("", "1", "-", "dimensionless"):\n        return ONE\n    return ev(ast.parse(text, mode="eval"), env)\n\ndef unit_expr(text):\n    return parse(text, {})\n\ndef quantity(item):\n    return mul((float(item.get("value", 1)), D()), unit_expr(item.get("unit", "1")))\n\ndef close(a, b):\n    return all(abs(x - y) < 1e-9 for x, y in zip(a, b))\n\nout = {"ok": True, "engine": "stdlib"}\ntry:\n    env = {k: quantity(v) for k, v in (spec.get("variables") or {}).items()}\n    if spec.get("mode", "equation") == "convert":\n        q = quantity(spec["quantity"])\n        t = unit_expr(spec["to"])\n        if not close(q[1], t[1]):\n            out.update(ok=False, error="incompatible units: %s to %s" % (\n                spec["quantity"].get("unit"), spec["to"]))\n        else:\n            out.update(value=q[0] / t[0], unit=spec["to"])\n    else:\n        lhs, rhs = parse(spec["lhs"], env), parse(spec["rhs"], env)\n        out["lhs_dimension"] = str(lhs[1])\n        out["rhs_dimension"] = str(rhs[1])\n        out["dimensionally_consistent"] = close(lhs[1], rhs[1])\n        if out["dimensionally_consistent"] and rhs[0] != 0:\n            ratio = lhs[0] / rhs[0]\n            out["lhs_over_rhs"] = ratio\n            out["relative_difference"] = abs(ratio - 1)\n            out["numerically_equal"] = abs(ratio - 1) < 1e-6\n        if spec.get("report_value"):\n            t = unit_expr(spec["report_value"])\n            if close(lhs[1], t[1]):\n                out["lhs_in_" + spec["report_value"]] = lhs[0] / t[0]\nexcept Exception as exc:\n    out = {"ok": False, "engine": "stdlib", "error": "%s: %s" % (type(exc).__name__, exc)}\nprint(json.dumps(out))\n'
exec(compile(_src, "check_units", "exec"))
'''

AUDIT_PROGRAM = r'''
import json, os, sys, zipfile
spec = json.loads(sys.stdin.read())
before = spec.get("before", {})
paths = spec.get("paths", [])
PLACEHOLDER = ("todo", "tbd", "fixme", "lorem ipsum", "<insert", "[insert")

def snapshot_one(p):
    try:
        st = os.stat(p)
        return [st.st_size, int(st.st_mtime)]
    except OSError:
        return None

def check_format(p):
    low = p.lower()
    try:
        if low.endswith((".docx", ".xlsx", ".xlsm", ".pptx")):
            with zipfile.ZipFile(p) as z:
                bad = z.testzip()
                return None if bad is None else "corrupt zip member %s" % bad
        if low.endswith(".pdf"):
            with open(p, "rb") as f:
                head = f.read(5)
            return None if head == b"%PDF-" else "not a PDF header"
        if low.endswith(".json"):
            with open(p, encoding="utf-8", errors="replace") as f:
                json.load(f)
        if low.endswith(".ifc"):
            with open(p, encoding="utf-8", errors="replace") as f:
                head = f.read(200)
            return None if "ISO-10303-21" in head else "not an IFC STEP file"
    except Exception as exc:
        return "%s: %s" % (type(exc).__name__, str(exc)[:200])
    return None

report = []
for p in paths:
    item = {"path": p}
    if os.path.isdir(p):
        files = []
        for root, _, names in os.walk(p):
            for n in names:
                files.append(os.path.join(root, n))
        changed = [f for f in files if before.get(f) != snapshot_one(f)]
        item["kind"] = "directory"
        item["files_now"] = len(files)
        item["files_new_or_changed"] = len(changed)
        if not changed:
            item["problem"] = "no file in this deliverable folder is new or changed"
        report.append(item)
        continue
    now = snapshot_one(p)
    if now is None:
        item["problem"] = "missing"
    elif os.path.islink(p):
        item["problem"] = "symlink: graders read regular files only"
    elif now[0] == 0:
        item["problem"] = "empty file"
    elif before.get(p) == now:
        item["problem"] = "unchanged since the task started"
    else:
        err = check_format(p)
        if err:
            item["problem"] = err
        elif p.lower().endswith((".md", ".txt", ".csv", ".json", ".py")):
            with open(p, encoding="utf-8", errors="replace") as f:
                text = f.read(2000000).lower()
            hits = [w for w in PLACEHOLDER if w in text]
            if hits:
                item["warning"] = "placeholder text found: %s" % ", ".join(hits)
    item["size"] = now[0] if now else 0
    report.append(item)
print(json.dumps(report))
'''

SNAPSHOT_COMMAND = (
    "find {wd} /tmp -xdev -type f -size -2G -printf '%p\\t%s\\t%T@\\n' 2>/dev/null"
    " | head -c 4000000"
)
RECON_COMMAND = (
    "echo '## tree'; find {wd} -maxdepth 4 \\( -name .git -o -name node_modules \\)"
    " -prune -o -printf '%y %10s %p\\n' 2>/dev/null | sort -k3 | head -400;"
    " echo '## tools'; for t in python3 python node pdftotext"
    " libreoffice soffice octave 7z unzip; do command -v $t >/dev/null"
    " && echo \"$t: yes\"; done;"
    " python3 -c \"import importlib.util as u;print('python libs:',"
    " ', '.join(m for m in ['numpy','scipy','sympy','pandas','openpyxl',"
    " 'docx','ifcopenshell','ezdxf','matplotlib','shapely','pint']"
    " if u.find_spec(m)))\" 2>/dev/null; true"
)

# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

ENGINEER_RULES = """Rules that decide engineering grades:
- Read the governing documents in the project folder (specifications, codes, drawings, emails, revisions) before \
choosing a method or a code clause. Cite the document and clause you rely on. A later revision or addendum overrides \
an earlier one.
- Compute with code, never by hand. Keep units explicit and convert them deliberately (kip vs kN, psi vs MPa, ft vs m, \
cfm vs m3/s). Use check_units to confirm an equation is dimensionally consistent and to convert results.
- Use verify_python to run independent checks: recompute a result a second way, check equilibrium/conservation, sign \
conventions, order-of-magnitude sanity, boundary or limit cases, and confirm every hard safety or feasibility \
constraint. On design tasks a single failed hard constraint caps the score, so satisfy every hard constraint before \
optimizing cost or performance.
- Be turn-efficient: batch related file reads, inspections, or multi-check Python scripts into one call where natural.
- Deliver exactly the files, paths, formats, sheets, columns and naming the task asks for. Reopen every deliverable \
after writing it. Do not leave TODO, TBD or placeholder text. Do not stop early: finish every requested part.
- Drawings and CAD: read title blocks, scales, notes, legends and revision clouds; do not guess a callout you can read.
- If the task exposes MCP servers (documents, spreadsheets, email, CAD), use mcp_list and mcp_call to read and act \
through them."""

PLANNER = """You are the lead engineer planning a real project task for another engineer. You work in a Linux \
container with no internet; your tools act inside it and bash starts in {workdir}. Inspect the project files, but do \
not create or change any file.

Reply with a structured plan:
1. Deliverables: each exact path, format, and required contents.
2. Governing sources: which files, drawings, codes and revisions control the answer.
3. Method: the engineering steps, formulas and code checks, with units.
4. Assumptions & boundary conditions checklist: load cases, support/boundary conditions, material grades, safety factors, tolerances, coordinate systems, and unit systems.
5. Hard constraints and acceptance criteria, and how each will be verified.
6. Risks: likely traps (unit conversions, superseded revisions, ambiguous callouts, missing data).

Be turn-efficient: batch related inspections into 1-2 bash commands rather than many tiny calls.

Project inventory gathered before you started:
{recon}"""

WORKER = """You are an expert licensed engineer completing a real project task in a Linux container with no internet \
access. Your tools act inside it, and bash starts in {workdir}. A plan follows the task; follow it, and correct it \
where the files show it is wrong.

""" + ENGINEER_RULES + """

When finished, reply without calling a tool: a short summary of each deliverable, its path, the key results with \
units, and the checks you ran."""

VERIFIER = """You are an independent senior reviewer checking another engineer's deliverables in a Linux container \
(bash starts in {workdir}). You get the task, the plan and the engineer's summary. Do not modify any file.

Open every deliverable. Check the path, format, and every part the task asks for. Recompute the key numbers yourself \
with verify_python, confirm units with check_units, confirm the governing code clause or revision used is the right \
one, and confirm every hard constraint holds. Check that the deliverable is consistent with the project files.

If everything holds, reply with the single word PASS and nothing else. Otherwise reply with a numbered list of \
concrete gaps, each stating what is wrong, where, and what the correct result or action is."""

RECOVERY = """A previous attempt left these gaps. Solve them from the project files, recomputing independently \
rather than trusting earlier numbers. Then reply with your updated summary."""


# --------------------------------------------------------------------------
# Tool definitions
# --------------------------------------------------------------------------

def tool(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


S = {"type": "string"}
I = {"type": "integer"}
TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. timeout_sec defaults to 120 (max 600).",
        {"command": S, "timeout_sec": I},
        ["command"],
    ),
    tool("read_file", "Read a text file from the task container.", {"path": S}, ["path"]),
    tool(
        "write_file",
        "Create or overwrite a text file in the task container; parent folders"
        " are created.",
        {"path": S, "content": S},
        ["path", "content"],
    ),
    tool(
        "verify_python",
        "Run Python code in a deterministic sandbox inside the task container"
        " (separate process, time limit, no network) and return stdout, stderr"
        " and exit code. Use it to compute, recompute independently and check"
        " constraints with numpy/scipy/sympy when installed.",
        {"code": S, "timeout_sec": I},
        ["code"],
    ),
    tool(
        "check_units",
        "Dimensional analysis with SymPy inside the task container. Pass a JSON"
        " spec. Equation mode: {\"mode\":\"equation\",\"lhs\":\"0.5*q*L**2\","
        "\"rhs\":\"M\",\"variables\":{\"q\":{\"value\":10,\"unit\":\"kN/m\"},"
        "\"L\":{\"value\":6,\"unit\":\"m\"},\"M\":{\"value\":180,\"unit\":\"kN*m\"}},"
        "\"report_value\":\"kN*m\"}. Convert mode:"
        " {\"mode\":\"convert\",\"quantity\":{\"value\":5,\"unit\":\"ksi\"},\"to\":\"MPa\"}."
        " Units accept symbols such as kN, MPa, ksi, psf, kip, ft, cfm, kW.",
        {"spec_json": S},
        ["spec_json"],
    ),
    tool(
        "mcp_list",
        "List the tools of the task's MCP servers (documents, spreadsheets,"
        " email, CAD). Optional server name.",
        {"server": S},
        [],
    ),
    tool(
        "mcp_call",
        "Call a tool on one of the task's MCP servers. arguments_json is a JSON"
        " object. Optional server name when the task has several.",
        {"tool": S, "arguments_json": S, "server": S},
        ["tool"],
    ),
]
READ_ONLY_NAMES = {"bash", "read_file", "verify_python", "check_units", "mcp_list", "mcp_call"}
READ_ONLY = [t for t in TOOLS if t["function"]["name"] in READ_ONLY_NAMES]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return (
        f"{text[:half]}\n[... {len(text) - limit} characters cut; rerun with a"
        f" narrower command if needed ...]\n{text[-half:]}"
    )


def estimate_tokens(messages) -> int:
    chars = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif c is not None:
            chars += len(json.dumps(c))
        for call in m.get("tool_calls") or []:
            chars += len(json.dumps(call))
    return int(chars / CHARS_PER_TOKEN)


def compact(messages, budget_tokens: int = CONTEXT_BUDGET_TOKENS) -> int:
    """Stubs old tool results, oldest first, until under budget.

    Keeps the system prompt, the task, and the most recent 8 messages intact.
    Returns the number of messages stubbed.
    """
    if estimate_tokens(messages) <= budget_tokens:
        return 0
    stubbed = 0
    protected_tail = 8
    for i in range(2, max(2, len(messages) - protected_tail)):
        if estimate_tokens(messages) <= budget_tokens * 0.8:
            break
        m = messages[i]
        if (
            m.get("role") == "tool"
            and isinstance(m.get("content"), str)
            and len(m["content"]) > 600
        ):
            m["content"] = (
                m["content"][:400]
                + "\n[... older tool output compacted to save context; rerun the tool if needed]"
            )
            stubbed += 1
    return stubbed


def marked(messages):
    """Claude caches only marked prefixes: mark system prompt and newest message."""
    if not IS_CLAUDE:
        return messages
    out = list(messages)
    for i in {0, len(out) - 1}:
        m, content = out[i], out[i].get("content")
        if isinstance(content, str) and content:
            out[i] = {**m, "content": [{
                "type": "text",
                "text": content,
                "cache_control": {"type": "ephemeral"},
            }]}
    return out

# --------------------------------------------------------------------------
# Task-container helpers
# --------------------------------------------------------------------------

class Toolbox:
    """Executes harness tools against one task session."""

    def __init__(self, session):
        self.session = session
        self.mcp = {}
        self.python = None
        self.counter = 0

    async def detect_python(self):
        if self.python is None:
            self.python = ""
            for candidate in ("python3", "python"):
                r = await self.session.exec(f"command -v {candidate}", timeout_sec=30)
                if r["exit_code"] == 0 and r["output"].strip():
                    self.python = candidate
                    break
        return self.python or None

    async def run_program(self, program: str, stdin: str, timeout: int) -> str:
        py = await self.detect_python()
        if not py:
            return "error: no Python interpreter in the task container"
        self.counter += 1
        path = f"/tmp/.ple_harness_{os.getpid()}_{self.counter}.py"
        await self.session.write_file(path, program)
        q = shlex.quote(path)
        if stdin:
            encoded = base64.b64encode(stdin.encode()).decode()
            feed = f"echo {encoded} | base64 -d | "
        else:
            feed = ""
        runner = f"timeout {int(timeout)} {py} -I {q}"
        if not stdin:
            runner = f"timeout {int(timeout)} {py} -I {q} < /dev/null"
        cmd = f"{feed}{runner} 2>&1; rc=$?; rm -f {q}; exit $rc"
        r = await self.session.exec(cmd, timeout_sec=min(timeout + 15, 600))
        return f"exit code {r['exit_code']}\n{r['output']}"

    async def mcp_client(self, name):
        servers = list(self.session.mcp_servers or [])
        if not servers:
            return None, "error: this task exposes no MCP servers"
        chosen = None
        for s in servers:
            if not name or s.get("name") == name:
                chosen = s
                break
        if chosen is None:
            names = ", ".join(s.get("name", "?") for s in servers)
            return None, f"error: no MCP server named {name}; available: {names}"
        key = chosen.get("name")
        if key not in self.mcp:
            client_ = taskbridge.MCPClient(self.session, chosen["url"])
            await client_.initialize()
            self.mcp[key] = client_
        return self.mcp[key], ""

    async def snapshot(self) -> dict:
        wd = shlex.quote(self.session.workdir or "/app")
        r = await self.session.exec(SNAPSHOT_COMMAND.format(wd=wd), timeout_sec=120)
        snap = {}
        for line in r["output"].splitlines():
            parts = line.rsplit("\t", 2)
            if len(parts) == 3:
                try:
                    snap[parts[0]] = [int(parts[1]), int(float(parts[2]))]
                except ValueError:
                    pass
        return snap

    async def recon(self) -> str:
        wd = shlex.quote(self.session.workdir or "/app")
        r = await self.session.exec(RECON_COMMAND.format(wd=wd), timeout_sec=120)
        servers = [s.get("name", "?") for s in (self.session.mcp_servers or [])]
        text = r["output"]
        text += f"\n## MCP servers: {', '.join(servers) if servers else 'none'}"
        return clip(text, 12000)

    async def audit(self, paths, before) -> list:
        if not paths:
            return []
        out = await self.run_program(
            AUDIT_PROGRAM, json.dumps({"paths": paths, "before": before}), 120
        )
        try:
            data = json.loads(out.strip().splitlines()[-1])
            return data if isinstance(data, list) else []
        except (ValueError, IndexError):
            return []


PATH_RE = re.compile(
    r"(?<![\w/])(/?(?:[\w.\-]+/)*[\w.\-]+\.(?:md|docx|doc|xlsx|xlsm|xls|csv|pdf|ifc|"
    r"json|txt|dxf|dwg|pptx|py|png|svg|xml|yaml|yml|html))\b",
    re.I,
)
OUTPUT_HINT = re.compile(
    r"\b(write|create|save|produce|deliver|output|submit|generate|export|store|place|named|called|into|as)\b",
    re.I,
)


def deliverable_paths(instruction: str, workdir: str) -> list:
    """Best-effort list of output paths the instruction asks to produce.

    Only paths in a sentence that asks for an output are kept, so input files
    named in the task are not audited as deliverables.
    """
    found = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", instruction or ""):
        if not OUTPUT_HINT.search(sentence):
            continue
        for m in PATH_RE.finditer(sentence):
            p = m.group(1)
            if p not in found:
                found.append(p)
    resolved = []
    for p in found:
        if not p.startswith("/"):
            p = (workdir or "/app").rstrip("/") + "/" + p
        resolved.append(p)
    return resolved[:40]


def audit_problems(report: list) -> list:
    problems = []
    for item in report:
        if item.get("problem"):
            problems.append(f"{item['path']}: {item['problem']}")
        elif item.get("warning"):
            problems.append(f"{item['path']}: {item['warning']}")
    return problems


def similar(a: str, b: str) -> float:
    sa = {w for w in re.findall(r"[a-z]{4,}", (a or "").lower())}
    sb = {w for w in re.findall(r"[a-z]{4,}", (b or "").lower())}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

# --------------------------------------------------------------------------
# Model loop
# --------------------------------------------------------------------------

_client = None


def get_client():
    global _client
    if _client is None:
        _client = openai.AsyncOpenAI(max_retries=4, timeout=1800)
    return _client


async def run_tool(box: Toolbox, fn) -> str:
    session = box.session
    name = fn.get("name", "")
    try:
        args = json.loads(fn.get("arguments") or "{}")
        if not isinstance(args, dict):
            raise TypeError("not a JSON object")
        fn["arguments"] = json.dumps(args, allow_nan=False)
    except (TypeError, ValueError) as exc:
        fn["arguments"] = "{}"
        return f"error: the arguments are not a JSON object ({exc}); send the call again"
    try:
        if name == "bash":
            timeout = max(1, min(int(args.get("timeout_sec") or 120), 600))
            r = await session.exec(args["command"], timeout_sec=timeout)
            flag = " (timed out)" if r.get("timed_out") else ""
            return clip(f"exit code {r['exit_code']}{flag}\n{r['output']}")
        if name == "read_file":
            return clip((await session.read_file(args["path"])).decode("utf-8", "replace"))
        if name == "write_file":
            n = await session.write_file(args["path"], args["content"])
            return f"wrote {n} bytes to {args['path']}"
        if name == "verify_python":
            timeout = max(1, min(int(args.get("timeout_sec") or VERIFY_TIMEOUT_SEC), 600))
            return clip(await box.run_program(args["code"], "", timeout))
        if name == "check_units":
            spec = json.loads(args["spec_json"])
            return clip(await box.run_program(UNITS_PROGRAM, json.dumps(spec), 120))
        if name in ("mcp_list", "mcp_call"):
            mcp, err = await box.mcp_client(args.get("server") or None)
            if mcp is None:
                return err
            if name == "mcp_list":
                tools = await mcp.list_tools()
                return clip(json.dumps([
                    {"name": t["name"], "description": t["description"][:600],
                     "inputSchema": t["inputSchema"]} for t in tools
                ]))
            raw = args.get("arguments_json") or "{}"
            arguments = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(arguments, dict):
                arguments = {}
            result = await mcp.call_tool(args["tool"], arguments)
            return clip(json.dumps(result, ensure_ascii=False))
        return f"error: there is no tool named {name}"
    except taskbridge.Cancelled:
        raise
    except Exception as exc:  # tool errors go back to the model, never crash the task
        return f"error: {type(exc).__name__}: {exc}"


async def shorten(session, messages) -> bool:
    long = [
        n for n, m in enumerate(messages)
        if m.get("role") == "tool" and isinstance(m.get("content"), str)
        and len(m["content"]) > 2 * CUT_KEEP
    ]
    if not long:
        return False
    cut = long[: max(1, len(long) // 2)]
    for n in cut:
        messages[n]["content"] = (
            messages[n]["content"][:CUT_KEEP]
            + "\n[... cut to save context; run the tool again if needed]"
        )
    await session.log(f"context full: cut {len(cut)} old tool results")
    return True


async def recover(session, messages, exc, waits, until) -> bool:
    status = getattr(exc, "status_code", None)
    if status == 400 and CONTEXT_FULL.search(str(exc)):
        return await shorten(session, messages)
    wait = next(waits, None)
    if wait is None or not (status is None or status in (408, 409, 429) or status >= 500):
        return False
    left = session.time_left()
    if left is not None and left > until:
        wait = min(wait, max(0, left - until))
    await session.log(f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s")
    await asyncio.sleep(wait)
    return True


async def agent(session, box, messages, tools, until, role, final=False, max_turns=None) -> str:
    """Tool-calling loop until the model answers or the step's time/turn cap runs out."""
    nudges, head, waits = 0, "", iter(RETRY_WAITS)
    effort = effort_for(role)
    turns = 0
    while True:
        left = session.time_left()
        wrap_up = (left is not None and left < until) or (max_turns is not None and turns >= max_turns)
        if wrap_up and messages[-1:] != [WRAP_UP]:
            messages.append(dict(WRAP_UP))
        if left is None:
            timeout = None
        elif wrap_up:
            timeout = max(1, min(WRAP_UP_SEC, left - 5))
        else:
            timeout = max(1, left - until)
        if compact(messages):
            await session.log("context budget: compacted old tool output")
        kwargs = {}
        if effort:
            kwargs["reasoning_effort"] = effort
        try:
            reply = await asyncio.wait_for(
                get_client().chat.completions.create(
                    model=MODEL,
                    messages=marked(messages),
                    tools=tools,
                    tool_choice="none" if wrap_up else "auto",
                    max_completion_tokens=MAX_OUTPUT_TOKENS,
                    **kwargs,
                ),
                timeout,
            )
        except asyncio.TimeoutError:
            if wrap_up:
                return head
            continue
        except openai.APIError as exc:
            if await recover(session, messages, exc, waits, until):
                continue
            raise
        waits = iter(RETRY_WAITS)
        if not getattr(reply, "choices", None):
            continue
        if reply.usage:
            details = getattr(reply.usage, "prompt_tokens_details", None)
            try:
                await session.usage(
                    MODEL,
                    reply.usage.prompt_tokens or 0,
                    reply.usage.completion_tokens or 0,
                    getattr(details, "cached_tokens", 0) or 0,
                )
            except Exception:
                pass
        message = reply.choices[0].message
        cut = reply.choices[0].finish_reason == "length"
        text = head + (message.content or "")
        if final and text:
            session.final_message = text
        # sent back as returned: Gemini refuses a tool call without its thought signature
        turn = message.model_dump(exclude_none=True)
        turn["role"] = "assistant"
        if wrap_up or not message.tool_calls:
            turn.pop("tool_calls", None)
            if message.content:
                messages.append(turn)
            if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
                return text
            nudges, head = nudges + 1, text
            messages.append({
                "role": "user",
                "content": (
                    "Your reply was cut off; continue where it stopped."
                    if cut else "Continue, and finish with your answer."
                ),
            })
            continue
        nudges, head = 0, ""
        turns += 1
        messages.append(turn)
        for call in turn.get("tool_calls") or []:
            fn = call.get("function") or {}
            await session.log(f"{role}: {fn.get('name')} {str(fn.get('arguments'))[:200]}")
            content = await run_tool(box, fn)
            messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": content})
        if left is not None and messages[-1].get("role") == "tool":
            remaining = session.time_left()
            if remaining is not None:
                messages[-1]["content"] += (
                    f"\n[{max(0, int((remaining - until) // 60))} minutes left for this step]"
                )


def conversation(system: str, session, prompt: str, **fmt) -> list:
    return [
        {"role": "system", "content": system.format(workdir=session.workdir, **fmt)},
        {"role": "user", "content": prompt},
    ]


def passed(verdict: str) -> bool:
    return (verdict or "").strip("*_. \r\n\t`").upper() in ("", "PASS")


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

async def solve(session):
    started = time.monotonic()
    total = session.time_left()
    box = Toolbox(session)

    def until(share):
        return 0 if total is None else total * share

    def time_for(wrap_up):
        left = session.time_left()
        return left is None or left - wrap_up >= MIN_STEP_SEC

    task = session.instruction
    try:
        before = await box.snapshot()
    except Exception:
        before = {}
    try:
        recon = await box.recon()
    except Exception as exc:
        recon = f"(inventory unavailable: {exc})"
    expected = deliverable_paths(task, session.workdir)

    summary = ""
    try:
        plan = await agent(
            session, box,
            conversation(PLANNER, session, task, recon=recon),
            READ_ONLY, until(1 - PLAN_SHARE), "planner", max_turns=MAX_PLAN_TURNS,
        )
        await session.log(f"plan: {plan[:1500]}")

        work = conversation(WORKER, session, f"{task}\n\n## Plan\n{plan}")
        summary = await agent(session, box, work, TOOLS, until(CHECK_SHARE), "worker", final=True)

        previous_gaps = ""
        for rnd in range(MAX_FIX_ROUNDS):
            if not time_for(until(CHECK_SHARE / 2)):
                break
            try:
                problems = audit_problems(await box.audit(expected, before))
            except Exception:
                problems = []
            review = (
                f"## Task\n{task}\n\n## Plan\n{plan}\n\n## The engineer's summary\n{summary}"
            )
            if problems:
                review += "\n\n## Deterministic deliverable audit\n- " + "\n- ".join(problems)
            verdict = await agent(
                session, box,
                conversation(VERIFIER, session, review),
                READ_ONLY, until(CHECK_SHARE / 2), "verifier", max_turns=MAX_VERIFY_TURNS,
            )
            await session.log(f"verifier round {rnd + 1}: {verdict[:1500]}")
            if passed(verdict) and not problems:
                break
            if not time_for(WRAP_UP_SEC):
                break
            gaps = "" if passed(verdict) else verdict
            if problems:
                gaps = (gaps + "\n\nDeliverable audit:\n- " + "\n- ".join(problems)).strip()
            stalled = similar(gaps, previous_gaps) > 0.6 or rnd == MAX_FIX_ROUNDS - 1
            previous_gaps = gaps
            if stalled:
                await session.log("recovery branch: fresh solver conversation")
                fresh = conversation(
                    WORKER, session,
                    f"{task}\n\n## Plan\n{plan}\n\n## Previous summary\n{summary}\n\n"
                    f"{RECOVERY}\n\n{gaps}",
                )
                summary = await agent(
                    session, box, fresh, TOOLS, WRAP_UP_SEC + 60, "worker", final=True
                ) or summary
            else:
                work.append({
                    "role": "user",
                    "content": (
                        "A reviewer checked your files and found these gaps:\n"
                        f"{gaps}\n\nFix them, reopen each deliverable to confirm, then"
                        " reply with your updated summary."
                    ),
                })
                summary = await agent(
                    session, box, work, TOOLS, WRAP_UP_SEC, "worker", final=True
                ) or summary
    except taskbridge.Cancelled:
        raise
    except Exception as exc:
        await session.log(f"harness error: {type(exc).__name__}: {exc}")
    await session.log(f"task finished in {time.monotonic() - started:.0f} s")
    return summary or session.final_message or "Task ended; see the deliverable files."
