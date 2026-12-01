"""Minimal stand-in for the `anthropic` SDK that routes messages.create through the Claude Code CLI.

Used only by the model x topic-set experiment (scripts/exp_run_models.sh), where no API key is
available. Put this directory first on PYTHONPATH and the unchanged pipeline scripts run against
the same model versions (Haiku 4.5, Sonnet 4.6, Opus 4.7). Differences from the API runs: a short
neutral system prompt instead of none, and max_tokens / temperature are not settable (the API
default temperature, 1.0, was also what the original runs used; outputs are therefore never
truncated). Extended thinking, which the CLI enables by default for some models, is turned off
(MAX_THINKING_TOKENS=0) to match the API runs, which used none. Every call is appended to
$EXP_CLI_LOG (model actually used, tokens, errors) so the runs can be audited.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from types import SimpleNamespace

SYSTEM = "You are a careful assistant. Follow the user's instructions exactly."
_CWD = tempfile.mkdtemp(prefix="exp_cli_")
_ALIASES = {"claude-haiku-4-5-20251001": "claude-haiku-4-5"}


class APIError(RuntimeError):
    pass


class RateLimitError(APIError):
    pass


APIStatusError = APIConnectionError = InternalServerError = APIError


def _log(rec):
    path = os.environ.get("EXP_CLI_LOG")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")


class _Messages:
    def create(self, model, messages, max_tokens=None, temperature=None, **_):
        prompt = "\n\n".join(m["content"] if isinstance(m["content"], str)
                             else "".join(b.get("text", "") for b in m["content"])
                             for m in messages if m["role"] == "user")
        want = _ALIASES.get(model, model)
        cmd = ["claude", "-p", "--model", want, "--system-prompt", SYSTEM, "--tools", "",
               "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
               "--output-format", "json"]
        t0 = time.time()
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=_CWD, timeout=600,
                           env={**os.environ, "MAX_THINKING_TOKENS": "0"})
        try:
            j = json.loads(p.stdout)
        except json.JSONDecodeError:
            _log({"model": want, "error": "bad json", "stderr": p.stderr[-300:], "stdout": p.stdout[-300:]})
            raise APIError(f"CLI returned no JSON: {p.stderr[-200:] or p.stdout[-200:]}")
        used = list((j.get("modelUsage") or {}).keys())
        rec = {"model": want, "used": used, "secs": round(time.time() - t0, 1),
               "in": (j.get("usage") or {}).get("input_tokens"),
               "out": (j.get("usage") or {}).get("output_tokens"), "is_error": j.get("is_error")}
        if j.get("is_error") or j.get("subtype") != "success":
            rec["error"] = str(j.get("result"))[:300]
            _log(rec)
            msg = str(j.get("result"))
            raise (RateLimitError if "limit" in msg.lower() else APIError)(msg[:300])
        if used and not any(u.startswith(want) for u in used):
            rec["error"] = "model mismatch"
            _log(rec)
            raise APIError(f"asked for {want}, CLI used {used}")
        _log(rec)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=j.get("result") or "")],
                               usage=SimpleNamespace(input_tokens=rec["in"], output_tokens=rec["out"]))


class Anthropic:
    def __init__(self, *_, **__):
        self.messages = _Messages()
