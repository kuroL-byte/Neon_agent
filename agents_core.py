"""
Shared core for the Vercel FastAPI app (app.py) and background worker (worker.py).
Includes personal context caching, Gemini streaming + E2B code execution, and Email/WhatsApp delivery.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.message import EmailMessage
import os
from pathlib import Path
import re
import smtplib
import threading
import time
from typing import Any, Iterator, Optional

from google import genai
from google.genai import types
import httpx
from supabase import Client, create_client


def _load_local_env() -> None:
    """Populate os.environ from a local .env file if present without overriding existing vars."""
    env_path = Path(__file__).with_name(".env")
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


_load_local_env()

DAILY_RUN_LIMIT = int(os.getenv("DAILY_RUN_LIMIT", "50"))
WARN_THRESHOLD = float(os.getenv("WARN_THRESHOLD", "0.8"))
SESSION_TURN_LIMIT = int(os.getenv("SESSION_TURN_LIMIT", "10"))
MEMORIES_CACHE_TTL = int(os.getenv("MEMORIES_CACHE_TTL", "60"))
USAGE_CACHE_TTL = int(os.getenv("USAGE_CACHE_TTL", "30"))

_LOCK = threading.Lock()
_SUPABASE_CLIENT: Optional[Client] = None
_SUPABASE_KEY_SIG: Optional[tuple[str, str]] = None
_GENAI_CLIENTS: dict[str, genai.Client] = {}

_FALLBACK_DAILY_RUNS: dict[str, int] = {}
_USAGE_CACHE: dict[str, Any] = {"date": None, "count": 0, "expires_at": 0.0}
_MEMORIES_CACHE: dict[str, Any] = {"rows": [], "context": "", "expires_at": 0.0, "populated": False}
_RESET_AFTER_ISO: Optional[str] = None


def get_supabase() -> Optional[Client]:
    """Return a cached Supabase client if credentials are configured."""
    global _SUPABASE_CLIENT, _SUPABASE_KEY_SIG
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_KEY")
    if not url or not key:
        return None
    sig = (url, key)
    with _LOCK:
        if _SUPABASE_CLIENT is None or _SUPABASE_KEY_SIG != sig:
            _SUPABASE_CLIENT = create_client(url, key)
            _SUPABASE_KEY_SIG = sig
        return _SUPABASE_CLIENT


def _build_usage_payload(daily_runs: int) -> dict[str, Any]:
    warn_at = max(1, int(DAILY_RUN_LIMIT * WARN_THRESHOLD))
    return {
        "daily_runs": daily_runs,
        "daily_limit": DAILY_RUN_LIMIT,
        "remaining": max(0, DAILY_RUN_LIMIT - daily_runs),
        "warn": daily_runs >= warn_at,
        "limit_reached": daily_runs >= DAILY_RUN_LIMIT,
        "session_turn_limit": SESSION_TURN_LIMIT,
    }


def get_usage_status(sb: Optional[Client], force_refresh: bool = False) -> dict[str, Any]:
    """Return daily quota usage using a short in-memory TTL cache to avoid blocking requests."""
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    now = time.monotonic()

    with _LOCK:
        if (
            not force_refresh
            and _USAGE_CACHE["date"] == today_str
            and now < _USAGE_CACHE["expires_at"]
        ):
            return _build_usage_payload(_USAGE_CACHE["count"])

    daily_runs = _FALLBACK_DAILY_RUNS.get(today_str, 0)
    if sb is not None:
        try:
            start_of_day = f"{today_str}T00:00:00+00:00"
            res = (
                sb.table("agent_runs")
                .select("id", count="exact")
                .gte("created_at", start_of_day)
                .execute()
            )
            if res.count is not None:
                daily_runs = max(res.count, daily_runs)
        except Exception:
            pass

    with _LOCK:
        _USAGE_CACHE["date"] = today_str
        _USAGE_CACHE["count"] = daily_runs
        _USAGE_CACHE["expires_at"] = time.monotonic() + USAGE_CACHE_TTL

    return _build_usage_payload(daily_runs)


def increment_fallback_runs() -> dict[str, Any]:
    """Increment both fallback and cached daily run counts immediately after a run."""
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _LOCK:
        _FALLBACK_DAILY_RUNS[today_str] = _FALLBACK_DAILY_RUNS.get(today_str, 0) + 1
        if _USAGE_CACHE["date"] == today_str:
            _USAGE_CACHE["count"] = max(_USAGE_CACHE["count"] + 1, _FALLBACK_DAILY_RUNS[today_str])
        else:
            _USAGE_CACHE["date"] = today_str
            _USAGE_CACHE["count"] = _FALLBACK_DAILY_RUNS[today_str]
            _USAGE_CACHE["expires_at"] = time.monotonic() + USAGE_CACHE_TTL
        return _build_usage_payload(_USAGE_CACHE["count"])


def _format_memories_context(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    lines = ["\n\n[Personal Context & Project Memory]"]
    for row in rows:
        lines.append(f"- {row['title']}: {row['content']}")
    return "\n".join(lines)


def get_cached_memories(sb: Optional[Client], force_refresh: bool = False) -> list[dict[str, Any]]:
    """Fetch active agent_memories with a 60s in-memory TTL cache."""
    if sb is None:
        return []
    now = time.monotonic()
    with _LOCK:
        if not force_refresh and _MEMORIES_CACHE["populated"] and now < _MEMORIES_CACHE["expires_at"]:
            return list(_MEMORIES_CACHE["rows"])

    try:
        res = (
            sb.table("agent_memories")
            .select("id, title, content, active, created_at")
            .eq("active", True)
            .order("created_at", desc=False)
            .limit(20)
            .execute()
        )
        rows = res.data or []
    except Exception:
        with _LOCK:
            if _MEMORIES_CACHE["populated"]:
                return list(_MEMORIES_CACHE["rows"])
        return []

    context = _format_memories_context(rows)
    with _LOCK:
        _MEMORIES_CACHE["rows"] = rows
        _MEMORIES_CACHE["context"] = context
        _MEMORIES_CACHE["expires_at"] = time.monotonic() + MEMORIES_CACHE_TTL
        _MEMORIES_CACHE["populated"] = True
    return list(rows)


def invalidate_memories_cache() -> None:
    """Clear the cached agent_memories immediately after mutations."""
    with _LOCK:
        _MEMORIES_CACHE["rows"] = []
        _MEMORIES_CACHE["context"] = ""
        _MEMORIES_CACHE["expires_at"] = 0.0
        _MEMORIES_CACHE["populated"] = False


def get_memories_cache_info() -> dict[str, Any]:
    with _LOCK:
        ttl_remaining = max(0, int(_MEMORIES_CACHE["expires_at"] - time.monotonic())) if _MEMORIES_CACHE["populated"] else 0
        return {
            "cached": _MEMORIES_CACHE["populated"] and ttl_remaining > 0,
            "count": len(_MEMORIES_CACHE["rows"]),
            "ttl_seconds": MEMORIES_CACHE_TTL,
            "ttl_remaining": ttl_remaining,
        }


def load_personal_context(sb: Optional[Client]) -> str:
    """Return formatted personal context using the 60s in-memory TTL cache."""
    if sb is None:
        return ""
    now = time.monotonic()
    with _LOCK:
        if _MEMORIES_CACHE["populated"] and now < _MEMORIES_CACHE["expires_at"]:
            return _MEMORIES_CACHE["context"]
    get_cached_memories(sb)
    with _LOCK:
        return _MEMORIES_CACHE["context"]


def run_in_e2b(code: str) -> str:
    """Executes Python code in an E2B cloud micro-VM if E2B_API_KEY is configured."""
    from e2b_code_interpreter import Sandbox  # lazy import

    with Sandbox.create() as sbx:
        execution = sbx.run_code(code)
        parts: list[str] = []
        if execution.logs.stdout:
            parts.append("STDOUT:\n" + "".join(execution.logs.stdout))
        if execution.logs.stderr:
            parts.append("STDERR:\n" + "".join(execution.logs.stderr))
        if execution.error:
            parts.append(f"ERROR: {execution.error.name}: {execution.error.value}")
        return "\n".join(parts).strip() or "(Executed with no stdout output)"


def extract_python_block(text: str) -> Optional[str]:
    match = re.search(r"```python\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def _extract_response_parts(response: Any) -> tuple[str, list[str], Optional[int]]:
    """Extract non-thought text, code execution logs, and token usage from a Gemini response/chunk."""
    text_parts: list[str] = []
    code_logs: list[str] = []
    candidates = getattr(response, "candidates", None) or []

    for cand in candidates:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "thought", False):
                continue
            part_text = getattr(part, "text", None)
            if part_text:
                text_parts.append(part_text)
            exec_code = getattr(part, "executable_code", None)
            if exec_code and getattr(exec_code, "code", None):
                code_logs.append(f"```python\n{exec_code.code}\n```")
            exec_res = getattr(part, "code_execution_result", None)
            if exec_res:
                code_logs.append(f"Output ({exec_res.outcome}):\n{exec_res.output}")

    text = "".join(text_parts)
    if not text and not candidates:
        text = getattr(response, "text", None) or ""
    tokens = getattr(getattr(response, "usage_metadata", None), "total_token_count", None)
    return text, code_logs, tokens


@dataclass
class AgentConfig:
    id: str
    name: str
    role: str
    model: str
    system_instruction: str
    temperature: float = 0.4
    thinking_level: str = "low"
    api_key_env: str = "GEMINI_API_KEY"
    _fallback_history: list[dict[str, str]] = field(default_factory=list, init=False)
    _history_cache: list[dict[str, str]] = field(default_factory=list, init=False)
    _history_hydrated: bool = field(default=False, init=False)

    def has_key(self) -> bool:
        return bool(os.getenv(self.api_key_env) or os.getenv("GEMINI_API_KEY"))

    def get_client(self) -> genai.Client:
        api_key = os.getenv(self.api_key_env) or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(f"Missing API key. Set {self.api_key_env} or GEMINI_API_KEY.")
        with _LOCK:
            client = _GENAI_CLIENTS.get(api_key)
            if client is None:
                client = genai.Client(api_key=api_key)
                _GENAI_CLIENTS[api_key] = client
            return client

    def clear_history(self) -> None:
        self._fallback_history.clear()
        self._history_cache.clear()
        self._history_hydrated = True

    def record_turn(self, task: str, output: str, sb: Optional[Client]) -> None:
        turn = {"task": task, "output": output}
        self._history_cache.append(turn)
        self._history_cache = self._history_cache[-4:]
        self._history_hydrated = True
        if sb is None:
            self._fallback_history.append(turn)
            self._fallback_history = self._fallback_history[-4:]

    def get_history(self, sb: Optional[Client]) -> list[dict[str, str]]:
        if self._history_hydrated:
            return list(self._history_cache[-4:])

        if sb is not None:
            try:
                query = (
                    sb.table("agent_runs")
                    .select("task_or_goal, output")
                    .eq("agent_id", self.id)
                    .eq("run_type", "single")
                )
                if _RESET_AFTER_ISO:
                    query = query.gte("created_at", _RESET_AFTER_ISO)
                res = query.order("created_at", desc=True).limit(4).execute()
                rows = list(reversed(res.data or []))
                self._history_cache = [
                    {"task": r["task_or_goal"], "output": r["output"]}
                    for r in rows
                    if r.get("output")
                ]
                self._history_hydrated = True
                return list(self._history_cache)
            except Exception:
                return list(self._history_cache[-4:])

        self._history_hydrated = True
        self._history_cache = list(self._fallback_history[-4:])
        return list(self._history_cache)

    def _prepare_invocation(
        self,
        task: str,
        keep_memory: bool,
        run_code: bool,
        sb: Optional[Client],
    ) -> tuple[genai.Client, list[Any], types.GenerateContentConfig, bool]:
        client = self.get_client()
        contents: list[Any] = []

        if keep_memory:
            for turn in self.get_history(sb):
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=turn["task"])]))
                contents.append(types.Content(role="model", parts=[types.Part.from_text(text=turn["output"])]))

        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=task)]))

        use_e2b = run_code and bool(os.getenv("E2B_API_KEY"))
        tools = [types.Tool(code_execution=types.CodeExecution())] if (run_code and not use_e2b) else None

        sys_prompt = self.system_instruction + load_personal_context(sb)
        if use_e2b:
            sys_prompt += "\nWhen asked to run code, include a single clean ```python ... ``` block to execute."

        config = types.GenerateContentConfig(
            system_instruction=sys_prompt,
            temperature=self.temperature,
            max_output_tokens=2048,
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
            tools=tools,
        )
        return client, contents, config, use_e2b

    def run_stream(
        self,
        task: str,
        keep_memory: bool = True,
        run_code: bool = False,
        sb: Optional[Client] = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream incremental text/code chunks from Gemini and yield a final summary payload."""
        client, contents, config, use_e2b = self._prepare_invocation(task, keep_memory, run_code, sb)
        text_chunks: list[str] = []
        code_logs: list[str] = []
        tokens: Optional[int] = None

        stream = client.models.generate_content_stream(
            model=self.model,
            contents=contents,
            config=config,
        )

        for chunk in stream:
            delta_text, chunk_code_logs, chunk_tokens = _extract_response_parts(chunk)
            if chunk_tokens is not None:
                tokens = chunk_tokens
            if delta_text:
                text_chunks.append(delta_text)
                yield {"type": "delta", "text": delta_text}
            if chunk_code_logs:
                code_logs.extend(chunk_code_logs)
                yield {"type": "code", "code_output": "\n\n".join(code_logs).strip()}

        full_text = "".join(text_chunks).strip()
        code_output = "\n\n".join(code_logs).strip() if code_logs else None

        if use_e2b:
            py_code = extract_python_block(full_text)
            if py_code:
                code_output = run_in_e2b(py_code)
                yield {"type": "code", "code_output": code_output}

        if keep_memory and full_text:
            self.record_turn(task, full_text, sb)

        yield {
            "type": "done",
            "output": full_text,
            "code_output": code_output,
            "tokens_used": tokens,
        }

    def run(
        self,
        task: str,
        keep_memory: bool = True,
        run_code: bool = False,
        sb: Optional[Client] = None,
    ) -> dict[str, Any]:
        """Non-streaming execution used by worker.py and stream=False calls."""
        client, contents, config, use_e2b = self._prepare_invocation(task, keep_memory, run_code, sb)
        response = client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )

        text, code_logs, tokens = _extract_response_parts(response)
        text = text.strip() or (getattr(response, "text", None) or "").strip()
        code_output = "\n\n".join(code_logs).strip() if code_logs else None

        if use_e2b:
            py_code = extract_python_block(text)
            if py_code:
                code_output = run_in_e2b(py_code)

        if keep_memory and text:
            self.record_turn(task, text, sb)

        return {
            "output": text,
            "code_output": code_output,
            "tokens_used": tokens,
        }


TEAM: dict[str, AgentConfig] = {
    "intern": AgentConfig(
        id="intern",
        name="Intern",
        role="Research, Triage & First Drafts",
        model="gemini-3.5-flash-lite",
        api_key_env="GEMINI_API_KEY_INTERN",
        temperature=0.5,
        thinking_level="low",
        system_instruction=(
            "You are Anagh's proactive AI Intern. Your tone is warm, sharp, and concise—like a "
            "trusted junior teammate. You handle fast research synthesis, summaries, triage, and "
            "ready-to-send drafts (emails, WhatsApp notes, checklists). Always flag missing info clearly."
        ),
    ),
    "coworker": AgentConfig(
        id="coworker",
        name="Co-worker",
        role="Engineering, Scripting & Execution",
        model="gemini-3.8-flash",
        api_key_env="GEMINI_API_KEY_COWORKER",
        temperature=0.3,
        thinking_level="low",
        system_instruction=(
            "You are Anagh's reliable AI Co-worker and senior engineering peer. You write clean, "
            "production-ready code, run Python scripts to verify calculations or data, debug issues, "
            "and turn rough ideas into working deliverables. Keep explanations practical and direct."
        ),
    ),
    "employee": AgentConfig(
        id="employee",
        name="Employee",
        role="Chief-of-Staff, Architecture & QA",
        model="gemini-4-hydrogen",
        api_key_env="GEMINI_API_KEY_EMPLOYEE",
        temperature=0.2,
        thinking_level="low",
        system_instruction=(
            "You are Anagh's senior AI Employee and Chief-of-Staff. You own architecture decisions, "
            "risk/edge-case audits, strategic planning, and final QA sign-off. Be candid, thorough, "
            "and action-oriented."
        ),
    ),
}


def reset_all_sessions() -> None:
    """Clear all in-memory turn histories and mark a reset watermark for Supabase history."""
    global _RESET_AFTER_ISO
    _RESET_AFTER_ISO = datetime.now(timezone.utc).isoformat()
    for agent in TEAM.values():
        agent.clear_history()


def route_task(task: str) -> tuple[str, str]:
    """Zero-latency deterministic task router."""
    t = task.lower()
    if any(k in t for k in ("architect", "audit", "security", "review", "qa", "risk", "strategy", "r&d", "lifecycle")):
        return "employee", "Routed to Employee (architecture / strategy / QA)."
    if any(k in t for k in ("code", "script", "python", "sql", "api", "debug", "fix", "build", "fastapi", "json", "calculate")):
        return "coworker", "Routed to Co-worker (engineering / execution)."
    return "intern", "Routed to Intern (research / drafting / triage)."


def send_email_message(subject: str, body: str, to_addr: Optional[str] = None) -> dict[str, str]:
    recipient = to_addr or os.getenv("EMAIL_TO")
    if not recipient:
        raise RuntimeError("No recipient email configured (set EMAIL_TO).")

    resend_key = os.getenv("RESEND_API_KEY")
    if resend_key:
        sender = os.getenv("EMAIL_FROM", "onboarding@resend.dev")
        res = httpx.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {resend_key}"},
            json={"from": sender, "to": [recipient], "subject": subject, "text": body},
            timeout=15,
        )
        res.raise_for_status()
        return {"provider": "resend", "status": "sent"}

    smtp_host = os.getenv("SMTP_HOST")
    smtp_user = os.getenv("SMTP_USER")
    smtp_pass = os.getenv("SMTP_PASS")
    smtp_port = int(os.getenv("SMTP_PORT", "465"))
    if smtp_host and smtp_user and smtp_pass:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = smtp_user
        msg["To"] = recipient
        msg.set_content(body)
        with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=15) as server:
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return {"provider": "smtp", "status": "sent"}

    raise RuntimeError("Configure RESEND_API_KEY or SMTP_HOST/SMTP_USER/SMTP_PASS in environment variables.")


def send_whatsapp_message(text: str, to_number: Optional[str] = None) -> dict[str, str]:
    token = os.getenv("WHATSAPP_TOKEN")
    phone_id = os.getenv("WHATSAPP_PHONE_ID")
    recipient = to_number or os.getenv("WHATSAPP_TO")
    if not (token and phone_id and recipient):
        raise RuntimeError("Configure WHATSAPP_TOKEN, WHATSAPP_PHONE_ID, and WHATSAPP_TO.")

    url = f"https://graph.facebook.com/v21.0/{phone_id}/messages"
    res = httpx.post(
        url,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json={
            "messaging_product": "whatsapp",
            "to": recipient,
            "type": "text",
            "text": {"body": text[:4096]},
        },
        timeout=15,
    )
    res.raise_for_status()
    return {"provider": "meta_whatsapp_cloud", "status": "sent"}
