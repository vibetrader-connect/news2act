"""
local_agent_controlResp.py
==========================
Local Ollama agent (standard library only - no LLM SDKs) with two tools:

  1. get_current_time : returns the system date/time
  2. run_python_code  : the LLM writes Python code that solves a math problem,
                        this script validates and runs it in a SEPARATE process,
                        shows the code + result, and the LLM summarises it.

Pattern: "Program-Aided Language Model" (PAL) - the LLM writes the program,
the Python interpreter does the arithmetic.
  Paper: Gao et al., ICML 2023, https://arxiv.org/abs/2211.10435

SAFETY NOTE (read this)
-----------------------
The protections below (import allow-list, blocked built-ins, separate process,
temp working folder, minimal environment, time/output/memory limits) stop
ACCIDENTS made by a small LLM. They are NOT a security sandbox against a
determined attacker. For untrusted input, run this script inside a container /
a throw-away EC2 instance with no IAM role, or use a managed sandbox such as
Amazon Bedrock AgentCore Code Interpreter.

Run:      python local_agent_controlResp.py
Self-test: python local_agent_controlResp.py --selftest      (no Ollama needed)
Requires: Python 3.9+ (3.10+ recommended), Ollama running locally.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime
from typing import Optional
from pathlib import Path


# ============================== CONFIGURATION ==============================
## OLLAMA configuration
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3:4b-instruct"
REQUEST_TIMEOUT_SEC = 300      # max wait for one model reply
TEMPERATURE = 0.2              # low = more repeatable code
MAX_TOOL_ROUNDS = 5            # model may fix its own code up to this many times

## Code-execution limits
CODE_TIMEOUT_SEC = 10          # wall-clock limit per snippet
MAX_OUTPUT_CHARS = 4000        # stdout / stderr are cut to this size
MEMORY_LIMIT_MB = 1024         # enforced on Linux/macOS only (see resource module)
CONFIRM_BEFORE_RUN = False     # True = ask "Run this code? [y/N]" every time
ALLOW_THIRD_PARTY_MATH = True  # numpy / scipy / sympy / mpmath (if installed)

DEBUG = False                  # True = print raw requests/responses

# Modules the generated code may import
STDLIB_MATH_IMPORTS = {
    "math", "cmath", "statistics", "fractions", "decimal", "itertools",
    "functools", "collections", "random", "numbers", "heapq", "bisect",
}
THIRD_PARTY_MATH_IMPORTS = {"numpy", "scipy", "sympy", "mpmath"}
ALLOWED_IMPORTS = set(STDLIB_MATH_IMPORTS)
if ALLOW_THIRD_PARTY_MATH:
    ALLOWED_IMPORTS |= THIRD_PARTY_MATH_IMPORTS

# Built-ins that let code read files, run strings as code or reach into objects
BLOCKED_NAMES = {
    "exec", "eval", "compile", "open", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "help",
    "memoryview",
}


# ================================== TOOLS ==================================
def get_current_time() -> str: return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _strip_code_fences(code: str) -> str:
    """Small models sometimes wrap code in ```python ... ``` - remove it."""
    code = code.strip()
    if code.startswith("```"):
        code = code.split("\n", 1)[1] if "\n" in code else ""
        if code.rstrip().endswith("```"):
            code = code.rstrip()[:-3]
    return code.strip("\n")

'''
def validate_code(code: str) -> Optional[str]:
    """Static check (AST = Abstract Syntax Tree, the parsed structure of code).
    Returns an error message if a rule is broken, otherwise None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"
    except Exception as exc:  # e.g. ValueError for null bytes
        return f"Could not parse code: {exc}"

    allowed = ", ".join(sorted(ALLOWED_IMPORTS))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"import '{alias.name}' is not allowed. Allowed modules: {allowed}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in ALLOWED_IMPORTS:
                return f"import from '{node.module}' is not allowed. Allowed modules: {allowed}"
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES or (_is_dunder(node.id) and node.id != "__name__"):
                return f"use of '{node.id}' is not allowed."
        elif isinstance(node, ast.Attribute):
            if _is_dunder(node.attr):
                return f"attribute '{node.attr}' is not allowed."
    return None
'''


def validate_code(
    code: str, filename: str = "validated_code.py"
) -> Optional[str]:
    """Static check (AST = Abstract Syntax Tree, the parsed structure of code).

    Writes/appends code to a .py file in the same directory if valid.
    Returns an error message if a rule is broken, otherwise None.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"
    except Exception as exc:  # e.g. ValueError for null bytes
        return f"Could not parse code: {exc}"

    allowed = ", ".join(sorted(ALLOWED_IMPORTS))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"import '{alias.name}' is not allowed. Allowed modules: {allowed}"

        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in ALLOWED_IMPORTS:
                return f"import from '{node.module}' is not allowed. Allowed modules: {allowed}"

        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES or (
                _is_dunder(node.id) and node.id != "__name__"
            ):
                return f"use of '{node.id}' is not allowed."

        elif isinstance(node, ast.Attribute):
            if _is_dunder(node.attr):
                return f"attribute '{node.attr}' is not allowed."

    # Resolve path in the exact same directory as this script
    target_file = Path(__file__).resolve().parent / filename

    # Check if file exists and is non-empty to ensure clean spacing
    needs_newline = target_file.exists() and target_file.stat().st_size > 0

    try:
        with target_file.open("a", encoding="utf-8") as f:
            if needs_newline:
                f.write("\n\n")
            f.write(code.strip() + "\n")
    except OSError as exc:
        return f"Code is valid, but failed to write to file: {exc}"

    return None


def _clip(text: str, limit: int = MAX_OUTPUT_CHARS, keep_tail: bool = False) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = len(text) - limit
    if keep_tail:  # for tracebacks the LAST lines matter most
        return f"...[{cut} chars cut]...\n" + text[-limit:]
    return text[:limit] + f"\n...[{cut} chars cut]..."


def _clean_env() -> dict:
    """Child process gets a minimal environment, so API keys / AWS credentials /
    broker tokens stored in your environment variables are NOT visible to it."""
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    return env


def _limit_resources() -> None:  # runs in the child process, Linux/macOS only
    import resource
    cpu = CODE_TIMEOUT_SEC + 1
    mem = MEMORY_LIMIT_MB * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))


def _run_snippet(code: str) -> str:
    """Validate and execute code; return a text report for the LLM (no printing)."""
    problem = validate_code(code)
    if problem:
        return f"status: rejected\nreason: {problem}\nFix the code and call run_python_code again."

    tmp_kwargs = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
    with tempfile.TemporaryDirectory(prefix="llm_math_", **tmp_kwargs) as workdir:
        with open(os.path.join(workdir, "snippet.py"), "w", encoding="utf-8") as fh:
            fh.write(code)
        try:
            # -I = isolated mode (ignores PYTHON* env vars and user site-packages)
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-X", "utf8", "snippet.py"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=CODE_TIMEOUT_SEC, cwd=workdir, env=_clean_env(),
                stdin=subprocess.DEVNULL,
                preexec_fn=_limit_resources if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            return (f"status: timeout\nreason: code did not finish within {CODE_TIMEOUT_SEC} s. "
                    "Use a faster method and call run_python_code again.")
        except OSError as exc:
            return f"status: error\nreason: could not start Python: {exc}"

    out = _clip(proc.stdout)
    err = _clip(proc.stderr, keep_tail=True)
    lines = [f"status: {'ok' if proc.returncode == 0 else 'error'}", f"exit_code: {proc.returncode}"]
    lines.append(f"stdout:\n{out}" if out else "stdout: (empty - the code must print() the final answer)")
    if err:
        lines.append(f"stderr:\n{err}")
    return "\n".join(lines)


def run_python_code(code: str) -> str:
    """Tool called by the LLM: show the code, run it, show the result."""
    if not isinstance(code, str):
        return "status: error\nreason: 'code' must be a string."
    code = _strip_code_fences(code)
    print("\n" + "-" * 30 + " Generated Python code " + "-" * 27)
    print(code)
    if CONFIRM_BEFORE_RUN and input("Run this code? [y/N]: ").strip().lower() != "y":
        return "status: cancelled\nreason: the user declined to run the code."
    result = _run_snippet(code)
    print("-" * 30 + " Execution result " + "-" * 32)
    print(result)
    print("-" * 80)
    return result


TOOL_MAP = {"get_current_time": get_current_time, "run_python_code": run_python_code}

tool_schema = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Return the current system time in YYYY-MM-DD HH:MM:SS format.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python_code",
            "description": (
                "Solve any mathematical or numerical problem by running Python code. "
                "Pass a complete, self-contained Python program that uses print() to output "
                "the final answer. Returns the printed output or an error message."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Complete Python source code. Must print() the result.",
                    }
                },
                "required": ["code"],
            },
        },
    },
]


# ============================== SYSTEM PROMPT ==============================
SYSTEM_PROMPT = f"""You are a helpful local assistant with two tools.

Tools:
- get_current_time: returns the current system date and time.
- run_python_code: runs Python code and returns what the code printed.

Rules for any math, calculation, algebra, calculus, probability, statistics, geometry or number question:
1. Do NOT calculate in your head. Write a short, complete Python program and call run_python_code.
2. The program must print() the final answer and key intermediate values. Only printed text is returned.
3. Allowed imports: {", ".join(sorted(ALLOWED_IMPORTS))} (third-party ones only if installed). No files, network, os, sys or subprocess.
4. Prefer fractions, decimal or sympy when an exact answer is needed. Print units and rounding clearly.
5. If the tool returns status rejected, error or timeout, read the message, fix the code and call the tool again.
6. After a successful result, reply in 1-3 clear sentences using ONLY numbers that were printed. Never invent a result.

For other questions answer normally. Use get_current_time for the current time.
Always confirm clearly what you did. If you encounter an error, give a clear error message."""

messages = [{"role": "system", "content": SYSTEM_PROMPT}]


# ============================== AGENT LOGIC ================================
#== run agent (one HTTP call to Ollama)
def run_agent(messages: list) -> Optional[dict]:
    """Send the conversation to the Ollama model and return the parsed JSON reply."""
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "tools": tool_schema,  # JSON representation of the tools
        "stream": False,       # Disable streaming to receive a single JSON response
        "options": {"temperature": TEMPERATURE},
    }
    data = json.dumps(payload).encode("utf-8")
    if DEBUG:
        print(f"Sending request to Ollama API: {payload}")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as response:
            result = json.loads(response.read().decode("utf-8"))
            if DEBUG:
                print(f"Raw response from Ollama API: {result}")
            return result
    except Exception as e:
        print(f"Error communicating with Ollama API: {e}")
        return None


def execute_tool(func_name: str, func_args) -> str:
    """Look up the Python function in TOOL_MAP and call it with unpacked **kwargs."""
    func = TOOL_MAP.get(func_name)
    if func is None:
        return f"Error: Tool '{func_name}' not found."
    if isinstance(func_args, str):  # some models send arguments as a JSON string
        try:
            func_args = json.loads(func_args)
        except json.JSONDecodeError:
            return "Error: tool arguments are not valid JSON."
    try:
        return str(func(**(func_args or {})))
    except TypeError as exc:
        return f"Error: wrong arguments for '{func_name}': {exc}"
    except Exception as exc:
        return f"Error while running '{func_name}': {exc}"


def agent_turn(messages: list) -> str:
    """Loop: model -> tool call(s) -> tool result(s) -> model ... until it answers in text."""
    for _ in range(MAX_TOOL_ROUNDS):
        response = run_agent(messages)
        if response is None:
            return "Error: could not get a reply from Ollama. Is it running (ollama serve)?"
        assistant_message = response.get("message", {})
        messages.append(assistant_message)  # keep tool_calls in history (Ollama docs pattern)

        tool_calls = assistant_message.get("tool_calls") or []
        if not tool_calls:
            return assistant_message.get("content", "")

        for call in tool_calls:  # the model may request several tools at once
            fn = call.get("function", {})
            func_name = fn.get("name", "")
            print(f"Tool call detected: {func_name}")
            tool_output = execute_tool(func_name, fn.get("arguments", {}))
            messages.append({"role": "tool", "tool_name": func_name, "content": tool_output})

    return f"Stopped after {MAX_TOOL_ROUNDS} tool rounds without a final answer. Try rephrasing the problem."


# ================================ SELF-TEST ================================
def selftest() -> int:
    """Checks the code runner without Ollama. Returns 0 if all tests pass."""
    cases = [
        ("arithmetic", "print(2**10 + 3)", "1027"),
        ("exact fraction", "from fractions import Fraction\nprint(Fraction(1, 3) + Fraction(1, 6))", "1/2"),
        ("fenced code", "```python\nprint(6*7)\n```", "42"),
        ("blocked import", "import os\nprint(os.getcwd())", "not allowed"),
        ("blocked open()", "print(open('x.txt', 'w'))", "not allowed"),
        ("blocked dunder", "print(().__class__)", "not allowed"),
        ("runtime error", "print(1/0)", "ZeroDivisionError"),
        ("infinite loop", "while True:\n    pass", "timeout"),
        ("math import", "import math\nprint(math.pi > 3)", "True"),
    ]
    if importlib.util.find_spec("sympy") and ALLOW_THIRD_PARTY_MATH:
        cases.append(("sympy integral", "import sympy as sp\nx = sp.symbols('x')\nprint(sp.integrate(x**2, x))", "x**3/3"))
    if os.name == "posix":  # a memory bomb would hurt on Windows, so test it on Linux/macOS only
        cases.append(("memory limit", "x = [0] * (10**9)\nprint(len(x))", "MemoryError"))

    failed = 0
    for name, code, expected in cases:
        result = _run_snippet(_strip_code_fences(code))
        ok = expected in result
        failed += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            print(result)
    os.environ["FAKE_BROKER_TOKEN"] = "secret"  # must NOT reach the child process
    env_ok = "FAKE_BROKER_TOKEN" not in _clean_env()
    failed += not env_ok
    print(f"[{'PASS' if env_ok else 'FAIL'}] secrets hidden from child environment")
    total = len(cases) + 1
    print(f"{total - failed}/{total} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(selftest())

    while True:
        try:
            user_input = input("Enter your command (or 'exit' to quit): ")
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.strip().lower() == "exit":
            break
        if not user_input.strip():
            continue
        messages.append({"role": "user", "content": user_input})
        answer = agent_turn(messages)
        print("=" * 80)
        print(f"Agent Response: {answer}")
        print("=" * 80)
