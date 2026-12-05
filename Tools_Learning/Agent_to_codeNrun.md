I've written the script and am now testing it: first the code runner, then the full tool loop against a fake Ollama server.

# Math-solving tool added to `local_agent_controlResp.py`

## 1. Big picture

Your script now has a second tool, `run_python_code`. The LLM writes Python for a math problem, your script runs it in a separate process, shows the code and result, and the LLM summarises the printed output.

```
You ─► Qwen3 (Ollama) ─► tool call: run_python_code(code)
                              │
      validate (AST) ─► subprocess (timeout, no secrets) ─► printed output
                              │
      result ─► Qwen3 ─► 1–3 line answer   (if error: fix and retry, max 5 rounds)
```

This is the **PAL pattern** (Program-Aided Language Models: the LLM writes the program, Python does the arithmetic). The paper says LLMs often make logical and arithmetic mistakes in the solution step even when they decompose the problem correctly. A control experiment suggests the interpreter is what helps: when the model had to "execute" the code itself without an interpreter, GSM8K solve rate was 23.2 versus 72.0 for PAL. Paper: [Gao et al., ICML 2023](https://arxiv.org/abs/2211.10435).

**Caveat for your 4B model:** the same paper found that when a base model's code ability was weak, chain-of-thought beat PAL; once code ability was high enough, PAL won. I could not test this with real Qwen3, so check it on your own problems.

## 2. Summary of changes

- **New tool `run_python_code`:** the model passes `code`, and the script prints the code, the execution result, then the final answer.
- **Validator** (checks the **AST**, the parsed structure of the code, before running):
  - Allows only math-type imports (`math`, `fractions`, `decimal`, `statistics`, `itertools`, `numpy`, `scipy`, `sympy`, `mpmath`, etc.).
  - Blocks `open`, `eval`, `exec`, `getattr` and dunder attributes such as `__class__`.
- **Runner:**
  - Runs the code in a separate **subprocess** (its own Python process) with `-I` (isolated mode).
  - Uses a temp working folder and a minimal environment, so env-var secrets such as broker tokens or AWS keys are not passed to the child.
  - Enforces a 10 s timeout and a 4000-character output cap.
  - On Linux/macOS it also enforces a memory cap and CPU limit via **rlimit** (OS-level resource limits).
- **Self-repair loop:** if the code errors, the error goes back to the model and it retries, up to 5 rounds. Execution feedback is the mechanism behind [Self-Debugging](https://arxiv.org/abs/2304.05128), which lets the model find its mistakes by examining execution results.
- **Optional switches:** `CONFIRM_BEFORE_RUN` asks "Run this code? [y/N]", and `ALLOW_THIRD_PARTY_MATH` turns numpy/scipy/sympy off.
- **Bugs fixed in your original:**
  - The assistant message lost its `tool_calls` when added to history. It is now kept, as the [Ollama docs](https://docs.ollama.com/capabilities/tool-calling) show (they append the whole response message to the history).
  - The tool message used `"name"`. Ollama's docs use `tool_name`.
  - A failed HTTP call returned `None` and then crashed on `.get`. It now returns a clear error message.
  - Only the first tool call was handled, and only once. It now loops over all tool calls.
  - The system prompt was missing spaces between its joined strings.
  - The unused `"nothing": None` entry is removed.
- **Still standard library only:** there are no SDKs, only `urllib` as before.

## 3. How to run it (step by step)

1. Save the file in your project folder.
2. Test the code runner without Ollama: `python local_agent_controlResp.py --selftest`. All 12 checks should pass.
3. Start Ollama and make sure the model exists: `ollama pull qwen3:4b-instruct`.
4. Run `python local_agent_controlResp.py` and try:
   - `What is the sum of squares of 1 to 10, and 17!/15! exactly?`
   - `Solve x^2 - 5x + 6 = 0 and integrate x^2 from 0 to 3`
5. Save to GitHub (beginner steps), from the project folder:
   - `git add local_agent_controlResp.py`
   - `git commit -m "Add LLM math tool via Python code execution"`
   - `git push`

## 4. What I tested, and what I could not

- **Passed here (Linux, Python 3.12, sympy installed):**
  - The 12 self-tests: arithmetic, exact fractions, blocked imports/`open`/dunders, runtime errors, infinite-loop timeout, memory cap, sympy integral, and secrets hidden from the child process.
  - A full loop against a fake Ollama server: buggy code, then the error, then fixed code, then the final answer, with the history format matching the Ollama docs.
- **Not tested:** real Qwen3 behaviour (whether it reliably emits tool calls), and Windows. On Windows there is no memory cap, only the timeout.

## 5. AWS / AI-infra path

The protections here stop **accidents** by a small model. They are not a **sandbox** (an isolated environment) against a determined attacker.

- **Tier 1, local (now):** as above.
- **Tier 2, EC2 + container (next):**
  - Keep Ollama on `localhost` and attach no IAM role to the instance.
  - Open inbound SSH from your IP only.
  - Run the generated code in a container with no network, a read-only filesystem and memory/CPU limits (for example `docker run --network none --read-only --memory 512m --cpus 1`). I have not tested this part.
- **Tier 3, managed sandbox:** [Amazon Bedrock AgentCore Code Interpreter](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html) lets agents run Python, JavaScript and TypeScript in secure, managed sandboxes for calculations and data analysis. It also sets maximum memory and CPU limits per session. Its IAM actions are `StartCodeInterpreterSession`, `InvokeCodeInterpreter`, `StopCodeInterpreterSession` and related actions.

## 6. Risks (FMEA)

**FMEA** (Failure Mode and Effects Analysis) rates each risk by Severity (S), Occurrence (O) and Detection difficulty (D), each 1–10. **RPN** (Risk Priority Number) = S×O×D. These scores are my qualitative estimates before mitigation, not measured data.

| # | Failure mode | Effect | S | O | D | RPN | Mitigation | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | Model skips the tool and answers from its head | Unverified, possibly wrong arithmetic | 7 | 5 | 6 | **210** | System-prompt rule. Next, add a fallback that runs code the model writes in a fenced block, or use a larger model on EC2 GPU. | Partly in code |
| 2 | Code is valid but answers the wrong question | Confident wrong answer | 8 | 5 | 5 | **200** | Code is always displayed. Next, add a second-method cross-check. | Partly in code |
| 3 | Validator bypass (numpy/sympy can evaluate strings) | File or secret access | 9 | 2 | 6 | **108** | Temp folder, clean env, container on EC2. Set `ALLOW_THIRD_PARTY_MATH = False` for untrusted input. | Partly in code |
| 4 | Env-var secrets (broker tokens, AWS keys) reach the code | Credential leak | 9 | 2 | 3 | **54** | Minimal child environment | In code |
| 5 | Memory bomb on Windows (no rlimit) | PC slowdown or freeze | 6 | 2 | 4 | **48** | Run on Linux/EC2/container | Recommended |
| 6 | Infinite loop or huge output | Hang | 5 | 4 | 2 | **40** | 10 s timeout, output cap, CPU limit | In code |

Rows 1 and 2 carry the highest RPN, so verification matters more than sandbox hardening for personal use.

## 7. Three questions (iteration 1 of 2–3)

1. **Where will you run it first:** local Windows only, or an EC2 instance (CPU or GPU)? This decides whether memory limits and container isolation come next.
2. **What kind of math will it handle most:** numeric (probability, statistics, trading calculations) or symbolic (algebra, calculus)? This decides whether to keep numpy/scipy/sympy and whether to add the second-method cross-check from risk #2.
3. **Should code run automatically or ask you first?** The default is auto-run. Setting `CONFIRM_BEFORE_RUN = True` adds a y/N prompt before every run.

Reply with your answers and I'll refine in the next iteration.