"""
Vercel-ready FastAPI backend + High-Craft Workspace UI for the 3-tier Gemini AI Agent Team v2.
Uses agents_core.py for shared agent logic, streaming, memory caching, code execution, and messaging.
"""

import json
import os
import time
from typing import Any, Literal, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from agents_core import (
    TEAM,
    get_cached_memories,
    get_memories_cache_info,
    get_supabase,
    get_usage_status,
    increment_fallback_runs,
    invalidate_memories_cache,
    reset_all_sessions,
    route_task,
    send_email_message,
    send_whatsapp_message,
)

app = FastAPI(title="Gemini AI Agent Team v2")


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc.detail)})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    details = "; ".join(
        f"{'.'.join(str(loc) for loc in err.get('loc', []))}: {err.get('msg', 'Invalid value')}"
        for err in exc.errors()
    )
    return JSONResponse(status_code=422, content={"detail": details or "Validation error"})


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {str(exc)}"},
    )


class RunRequest(BaseModel):
    mode: Literal["auto", "intern", "coworker", "employee"] = "auto"
    task: str
    keep_memory: bool = True
    run_code: bool = False
    stream: bool = True


class PipelineLogRequest(BaseModel):
    goal: str
    stages: list[dict[str, Any]]


class MemoryRequest(BaseModel):
    title: str
    content: str


class JobRequest(BaseModel):
    mode: Literal["auto", "pipeline", "intern", "coworker", "employee"] = "auto"
    task: str
    run_code: bool = False
    notify_email: bool = False
    notify_whatsapp: bool = False


class NotifyRequest(BaseModel):
    subject: str = "Gemini Agent Output"
    body: str


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _log_single_run(payload: dict[str, Any]) -> None:
    """Non-blocking Supabase run logger executed in FastAPI BackgroundTasks."""
    sb = get_supabase()
    if sb is None:
        return
    try:
        sb.table("agent_runs").insert(payload).execute()
    except Exception:
        # Graceful fallback if optional v2 columns (code_output / tokens_used) are not yet migrated
        fallback_payload = {
            k: v for k, v in payload.items() if k not in ("code_output", "tokens_used")
        }
        try:
            sb.table("agent_runs").insert(fallback_payload).execute()
        except Exception:
            pass


def _log_pipeline_run(goal: str, stages: list[dict[str, Any]]) -> None:
    """Non-blocking Supabase pipeline logger executed in FastAPI BackgroundTasks."""
    sb = get_supabase()
    if sb is None:
        return
    try:
        sb.table("agent_runs").insert(
            {
                "run_type": "pipeline",
                "mode": "pipeline",
                "task_or_goal": goal,
                "stages": stages,
            }
        ).execute()
    except Exception:
        pass


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/health")
def health() -> dict[str, Any]:
    sb = get_supabase()
    sb_ok = False
    if sb is not None:
        try:
            sb.table("agent_runs").select("id").limit(1).execute()
            sb_ok = True
        except Exception:
            sb_ok = False

    return {
        "status": "ok",
        "supabase_connected": sb_ok,
        "e2b_configured": bool(os.getenv("E2B_API_KEY")),
        "email_configured": bool(os.getenv("RESEND_API_KEY") or (os.getenv("SMTP_HOST") and os.getenv("SMTP_USER"))),
        "whatsapp_configured": bool(os.getenv("WHATSAPP_TOKEN") and os.getenv("WHATSAPP_PHONE_ID")),
        "memories_cache": get_memories_cache_info(),
        "usage": get_usage_status(sb if sb_ok else None, force_refresh=sb_ok),
        "agents": [
            {
                "id": a.id,
                "name": a.name,
                "role": a.role,
                "model": a.model,
                "thinking_level": a.thinking_level,
                "key_configured": a.has_key(),
            }
            for a in TEAM.values()
        ],
    }


@app.get("/api/history")
def get_history() -> dict[str, Any]:
    sb = get_supabase()
    if sb is None:
        return {"runs": []}
    try:
        res = (
            sb.table("agent_runs")
            .select("*")
            .order("created_at", desc=True)
            .limit(30)
            .execute()
        )
        return {"runs": res.data or []}
    except Exception as exc:
        return {"runs": [], "warning": str(exc)}


@app.get("/api/memories")
def list_memories() -> dict[str, Any]:
    sb = get_supabase()
    if sb is None:
        return {"memories": [], "cache": get_memories_cache_info()}
    rows = get_cached_memories(sb)
    return {"memories": rows, "cache": get_memories_cache_info()}


@app.post("/api/memories")
def add_memory(req: MemoryRequest) -> dict[str, Any]:
    sb = get_supabase()
    if sb is None:
        raise HTTPException(status_code=400, detail="Supabase must be connected to save personal context.")
    title = req.title.strip()
    content = req.content.strip()
    if not title or not content:
        raise HTTPException(status_code=400, detail="Both title and content are required.")
    res = sb.table("agent_memories").insert({"title": title, "content": content}).execute()
    invalidate_memories_cache()
    return {"memory": res.data[0] if res.data else None}


@app.delete("/api/memories/{memory_id}")
def delete_memory(memory_id: str) -> dict[str, str]:
    sb = get_supabase()
    if sb is None:
        raise HTTPException(status_code=400, detail="Supabase not connected.")
    sb.table("agent_memories").delete().eq("id", memory_id).execute()
    invalidate_memories_cache()
    return {"status": "deleted"}


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    sb = get_supabase()
    if sb is None:
        return {"jobs": []}
    try:
        res = sb.table("agent_jobs").select("*").order("created_at", desc=True).limit(15).execute()
        return {"jobs": res.data or []}
    except Exception:
        return {"jobs": []}


@app.post("/api/jobs")
def create_job(req: JobRequest) -> dict[str, Any]:
    sb = get_supabase()
    if sb is None:
        raise HTTPException(status_code=400, detail="Supabase must be connected to queue background jobs.")
    task = req.task.strip()
    if not task:
        raise HTTPException(status_code=400, detail="Task cannot be empty.")
    res = sb.table("agent_jobs").insert(
        {
            "mode": req.mode,
            "task": task,
            "run_code": req.run_code,
            "notify_email": req.notify_email,
            "notify_whatsapp": req.notify_whatsapp,
        }
    ).execute()
    return {"job": res.data[0] if res.data else None}


@app.post("/api/run")
def run_agent(req: RunRequest, background_tasks: BackgroundTasks):
    task = req.task.strip()
    if not task:
        raise HTTPException(status_code=400, detail="Task cannot be empty.")

    sb = get_supabase()
    usage = get_usage_status(sb)
    if usage["limit_reached"]:
        raise HTTPException(
            status_code=429,
            detail=f"Daily run limit reached ({usage['daily_runs']}/{usage['daily_limit']}). Raise DAILY_RUN_LIMIT in Vercel or wait until tomorrow.",
        )

    if req.mode == "auto":
        role_id, reason = route_task(task)
    else:
        role_id = req.mode
        reason = "Direct assignment"

    agent = TEAM[role_id]
    if not agent.has_key():
        raise HTTPException(
            status_code=503,
            detail=f"Missing API key for {agent.name}. Set {agent.api_key_env} or GEMINI_API_KEY.",
        )

    if not req.stream:
        started = time.perf_counter()
        try:
            result = agent.run(task, keep_memory=req.keep_memory, run_code=req.run_code, sb=sb)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {str(exc)}")

        updated_usage = increment_fallback_runs()
        latency_ms = int((time.perf_counter() - started) * 1000)

        if sb is not None and req.keep_memory:
            background_tasks.add_task(
                _log_single_run,
                {
                    "run_type": "single",
                    "mode": req.mode,
                    "task_or_goal": task,
                    "agent_id": agent.id,
                    "agent_name": agent.name,
                    "model": agent.model,
                    "routing_reason": reason,
                    "output": result["output"],
                    "code_output": result["code_output"],
                    "tokens_used": result["tokens_used"],
                },
            )

        return {
            "agent_id": agent.id,
            "agent_name": agent.name,
            "model": agent.model,
            "routing_reason": reason,
            "tokens_used": result["tokens_used"],
            "code_output": result["code_output"],
            "latency_ms": latency_ms,
            "usage": updated_usage,
            "output": result["output"],
        }

    def event_stream():
        started = time.perf_counter()
        yield _sse_event(
            "meta",
            {
                "agent_id": agent.id,
                "agent_name": agent.name,
                "model": agent.model,
                "routing_reason": reason,
            },
        )
        try:
            for item in agent.run_stream(
                task,
                keep_memory=req.keep_memory,
                run_code=req.run_code,
                sb=sb,
            ):
                item_type = item.get("type")
                if item_type == "delta":
                    yield _sse_event("delta", {"text": item["text"]})
                elif item_type == "code":
                    yield _sse_event("code", {"code_output": item["code_output"]})
                elif item_type == "done":
                    updated_usage = increment_fallback_runs()
                    latency_ms = int((time.perf_counter() - started) * 1000)
                    if sb is not None and req.keep_memory:
                        background_tasks.add_task(
                            _log_single_run,
                            {
                                "run_type": "single",
                                "mode": req.mode,
                                "task_or_goal": task,
                                "agent_id": agent.id,
                                "agent_name": agent.name,
                                "model": agent.model,
                                "routing_reason": reason,
                                "output": item["output"],
                                "code_output": item["code_output"],
                                "tokens_used": item["tokens_used"],
                            },
                        )
                    yield _sse_event(
                        "done",
                        {
                            "agent_id": agent.id,
                            "agent_name": agent.name,
                            "model": agent.model,
                            "routing_reason": reason,
                            "tokens_used": item["tokens_used"],
                            "code_output": item["code_output"],
                            "latency_ms": latency_ms,
                            "usage": updated_usage,
                            "output": item["output"],
                        },
                    )
        except Exception as exc:
            yield _sse_event("error", {"detail": f"{type(exc).__name__}: {str(exc)}"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
        background=background_tasks,
    )


@app.post("/api/pipeline/log")
def log_pipeline(req: PipelineLogRequest, background_tasks: BackgroundTasks) -> dict[str, str]:
    background_tasks.add_task(_log_pipeline_run, req.goal, req.stages)
    return {"status": "ok"}


@app.post("/api/notify/email")
def notify_email(req: NotifyRequest) -> dict[str, str]:
    try:
        return send_email_message(req.subject, req.body)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/notify/whatsapp")
def notify_whatsapp(req: NotifyRequest) -> dict[str, str]:
    try:
        return send_whatsapp_message(f"*{req.subject}*\n\n{req.body}")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/reset")
def reset_memory() -> dict[str, str]:
    reset_all_sessions()
    return {"status": "ok", "message": "In-memory session cleared."}


HTML_UI = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Anagh's AI Agent Team</title>
  <script>
    (function() {
      try {
        const saved = localStorage.getItem('agent_team_theme');
        const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
        document.documentElement.setAttribute('data-theme', saved || (prefersDark ? 'dark' : 'light'));
      } catch (e) {}
    })();
  </script>
  <style>
    :root {
      --font-sans: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
      --radius-sm: 6px;
      --radius-md: 10px;
      --radius-lg: 14px;
      --sidebar-w: 304px;
      --transition: 150ms cubic-bezier(0.16, 1, 0.3, 1);
    }

    [data-theme="dark"] {
      --bg: #09090b;
      --bg-elevated: #111114;
      --surface: #141418;
      --surface-hover: #1b1b21;
      --border: #23232a;
      --border-strong: #34343e;
      --text: #fafafa;
      --text-secondary: #a1a1aa;
      --muted: #71717a;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --accent-soft: rgba(59, 130, 246, 0.14);
      --ok: #10b981;
      --ok-soft: rgba(16, 185, 129, 0.12);
      --warn: #f59e0b;
      --warn-soft: rgba(245, 158, 11, 0.12);
      --danger: #ef4444;
      --danger-soft: rgba(239, 68, 68, 0.12);
      --code-bg: #0c0c0f;
      --code-header: #16161c;
      --code-border: #252530;
      --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35);
      --shadow-md: 0 8px 30px rgba(0, 0, 0, 0.45);
      --topbar-bg: rgba(9, 9, 11, 0.82);
    }

    [data-theme="light"] {
      --bg: #fafafa;
      --bg-elevated: #ffffff;
      --surface: #ffffff;
      --surface-hover: #f4f4f5;
      --border: #e4e4e7;
      --border-strong: #d4d4d8;
      --text: #09090b;
      --text-secondary: #52525b;
      --muted: #71717a;
      --accent: #2563eb;
      --accent-hover: #1d4ed8;
      --accent-soft: rgba(37, 99, 235, 0.08);
      --ok: #059669;
      --ok-soft: rgba(5, 150, 105, 0.1);
      --warn: #d97706;
      --warn-soft: rgba(217, 119, 6, 0.1);
      --danger: #dc2626;
      --danger-soft: rgba(220, 38, 38, 0.1);
      --code-bg: #0f1117;
      --code-header: #181b24;
      --code-border: #262b36;
      --shadow-sm: 0 1px 2px rgba(9, 9, 11, 0.05);
      --shadow-md: 0 8px 24px rgba(9, 9, 11, 0.08);
      --topbar-bg: rgba(250, 250, 250, 0.85);
    }

    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      margin: 0;
      font-family: var(--font-sans);
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      font-size: 14px;
      -webkit-font-smoothing: antialiased;
      overflow-x: hidden;
    }

    button, input, select, textarea { font: inherit; color: inherit; }
    button { cursor: pointer; }

    /* Shell & Sidebar */
    .app-shell {
      display: flex;
      min-height: 100vh;
      width: 100%;
    }

    .sidebar {
      width: var(--sidebar-w);
      flex-shrink: 0;
      background: var(--bg-elevated);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      height: 100vh;
      position: sticky;
      top: 0;
      z-index: 40;
      transition: width var(--transition), transform var(--transition), border-color var(--transition);
      overflow: hidden;
    }

    .sidebar.collapsed {
      width: 0;
      border-right-color: transparent;
    }

    .sidebar-inner {
      width: var(--sidebar-w);
      height: 100%;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    .sidebar-header {
      height: 54px;
      padding: 0 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid var(--border);
      flex-shrink: 0;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 9px;
      font-weight: 600;
      font-size: 0.92rem;
      letter-spacing: -0.01em;
    }

    .brand-icon {
      width: 24px;
      height: 24px;
      border-radius: 7px;
      background: linear-gradient(135deg, var(--accent), #6366f1);
      color: #fff;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 13px;
      box-shadow: 0 2px 8px rgba(59, 130, 246, 0.35);
    }

    .brand-ver {
      font-family: var(--font-mono);
      font-size: 0.68rem;
      padding: 1px 6px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 500;
    }

    .sidebar-scroll {
      flex: 1;
      overflow-y: auto;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .side-section {
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      background: var(--surface);
      overflow: hidden;
    }

    .side-section-head {
      padding: 9px 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 0.78rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-secondary);
      border-bottom: 1px solid var(--border);
      background: var(--bg-elevated);
      user-select: none;
    }

    .side-section-body {
      padding: 10px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .history-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-height: 280px;
      overflow-y: auto;
    }

    .history-item {
      text-align: left;
      width: 100%;
      background: transparent;
      border: 1px solid transparent;
      border-radius: var(--radius-sm);
      padding: 7px 9px;
      display: flex;
      flex-direction: column;
      gap: 3px;
      transition: background var(--transition), border-color var(--transition);
    }

    .history-item:hover {
      background: var(--surface-hover);
      border-color: var(--border);
    }

    .history-item.active {
      background: var(--accent-soft);
      border-color: rgba(59, 130, 246, 0.35);
    }

    .history-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: 0.72rem;
      color: var(--muted);
    }

    .history-agent {
      font-weight: 600;
      color: var(--accent);
      font-family: var(--font-mono);
    }

    .history-title {
      font-size: 0.8rem;
      color: var(--text);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .mem-form {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .input-sm {
      width: 100%;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 7px 9px;
      font-size: 0.8rem;
      color: var(--text);
      outline: none;
      transition: border-color var(--transition);
    }

    .input-sm:focus { border-color: var(--accent); }

    .mem-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-height: 220px;
      overflow-y: auto;
    }

    .mem-item {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 8px;
      padding: 7px 9px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--bg);
      font-size: 0.78rem;
    }

    .mem-item-text {
      min-width: 0;
      word-break: break-word;
    }

    .mem-item-title { font-weight: 600; color: var(--text); }
    .mem-item-content { color: var(--text-secondary); display: block; margin-top: 2px; }

    .icon-btn {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text-secondary);
      border-radius: var(--radius-sm);
      padding: 5px 8px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 5px;
      font-size: 0.78rem;
      transition: all var(--transition);
    }

    .icon-btn:hover {
      background: var(--surface-hover);
      color: var(--text);
      border-color: var(--border-strong);
    }

    .sidebar-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.5);
      backdrop-filter: blur(2px);
      z-index: 35;
    }

    /* Main workspace */
    .main-area {
      flex: 1;
      min-width: 0;
      display: flex;
      flex-direction: column;
    }

    .topbar {
      position: sticky;
      top: 0;
      z-index: 30;
      min-height: 54px;
      padding: 8px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      border-bottom: 1px solid var(--border);
      background: var(--topbar-bg);
      backdrop-filter: blur(12px);
    }

    .topbar-left, .topbar-right {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .workspace-title {
      font-weight: 600;
      font-size: 0.94rem;
      letter-spacing: -0.01em;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 0.74rem;
      font-family: var(--font-mono);
      padding: 4px 9px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-secondary);
      white-space: nowrap;
    }

    .pill.ok { border-color: rgba(16, 185, 129, 0.35); background: var(--ok-soft); color: var(--ok); }
    .pill.warn { border-color: rgba(245, 158, 11, 0.4); background: var(--warn-soft); color: var(--warn); }
    .pill.danger { border-color: rgba(239, 68, 68, 0.45); background: var(--danger-soft); color: var(--danger); }
    .pill.accent { border-color: rgba(59, 130, 246, 0.35); background: var(--accent-soft); color: var(--accent); }

    .dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: currentColor;
      display: inline-block;
    }

    .banner {
      display: none;
      margin: 14px auto 0;
      width: calc(100% - 40px);
      max-width: 960px;
      padding: 10px 14px;
      border-radius: var(--radius-md);
      font-size: 0.84rem;
      font-weight: 500;
      border: 1px solid rgba(245, 158, 11, 0.45);
      background: var(--warn-soft);
      color: var(--warn);
      align-items: center;
      gap: 10px;
    }

    .banner.show { display: flex; }
    .banner.danger {
      border-color: rgba(239, 68, 68, 0.45);
      background: var(--danger-soft);
      color: var(--danger);
    }

    .content-wrap {
      width: 100%;
      max-width: 960px;
      margin: 0 auto;
      padding: 20px 20px 72px;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }

    /* Agent Strip */
    .agents-strip {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
    }

    .agent-card {
      text-align: left;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 11px 13px;
      display: flex;
      flex-direction: column;
      gap: 4px;
      box-shadow: var(--shadow-sm);
      transition: all var(--transition);
    }

    .agent-card:hover {
      border-color: var(--border-strong);
      background: var(--surface-hover);
      transform: translateY(-1px);
    }

    .agent-card.selected {
      border-color: var(--accent);
      box-shadow: 0 0 0 1px var(--accent);
    }

    .agent-card-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }

    .agent-name {
      font-weight: 600;
      font-size: 0.88rem;
      display: flex;
      align-items: center;
      gap: 6px;
    }

    .status-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
    .dot-ok { background: var(--ok); box-shadow: 0 0 8px rgba(16, 185, 129, 0.6); }
    .dot-warn { background: var(--warn); }

    .model-tag {
      font-family: var(--font-mono);
      font-size: 0.68rem;
      padding: 2px 7px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 165px;
    }

    .agent-role {
      font-size: 0.77rem;
      color: var(--text-secondary);
    }

    /* Composer */
    .composer-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 14px;
      box-shadow: var(--shadow-sm);
      transition: border-color var(--transition), box-shadow var(--transition);
    }

    .composer-card:focus-within {
      border-color: var(--border-strong);
      box-shadow: var(--shadow-md);
    }

    .mode-bar {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
      margin-bottom: 10px;
    }

    .mode-pill {
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text-secondary);
      padding: 5px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 500;
      transition: all var(--transition);
    }

    .mode-pill:hover {
      color: var(--text);
      border-color: var(--border-strong);
    }

    .mode-pill.active {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent);
      font-weight: 600;
    }

    .composer-textarea {
      width: 100%;
      min-height: 92px;
      max-height: 320px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 11px 13px;
      color: var(--text);
      resize: vertical;
      outline: none;
      line-height: 1.5;
      transition: border-color var(--transition);
    }

    .composer-textarea:focus { border-color: var(--accent); }

    .composer-footer {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 10px;
    }

    .composer-opts {
      display: flex;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
    }

    .toggle-label {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.8rem;
      color: var(--text-secondary);
      cursor: pointer;
      user-select: none;
    }

    .toggle-label input[type="checkbox"] {
      accent-color: var(--accent);
      width: 14px;
      height: 14px;
      margin: 0;
    }

    .composer-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-left: auto;
    }

    .status-text {
      font-size: 0.77rem;
      color: var(--muted);
      font-family: var(--font-mono);
    }

    .btn-primary {
      background: var(--accent);
      color: #fff;
      border: 1px solid var(--accent);
      border-radius: var(--radius-sm);
      padding: 7px 14px;
      font-size: 0.83rem;
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: background var(--transition), opacity var(--transition);
    }

    .btn-primary:hover:not(:disabled) { background: var(--accent-hover); }
    .btn-primary:disabled { opacity: 0.55; cursor: not-allowed; }

    .btn-ghost {
      background: transparent;
      color: var(--text-secondary);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 6px 11px;
      font-size: 0.8rem;
      font-weight: 500;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      transition: all var(--transition);
    }

    .btn-ghost:hover:not(:disabled) {
      color: var(--text);
      background: var(--surface-hover);
      border-color: var(--border-strong);
    }

    .btn-ghost:disabled { opacity: 0.5; cursor: not-allowed; }

    .error-box {
      margin-top: 8px;
      font-size: 0.82rem;
      color: var(--danger);
      display: none;
    }

    .error-box.show { display: block; }

    /* Output Workspace */
    .output-workspace {
      display: flex;
      flex-direction: column;
      gap: 16px;
    }

    .empty-state {
      border: 1px dashed var(--border-strong);
      border-radius: var(--radius-lg);
      padding: 28px 20px;
      text-align: center;
      color: var(--text-secondary);
      background: var(--surface);
    }

    .empty-state h3 { margin: 0 0 6px; font-size: 0.96rem; color: var(--text); }
    .empty-state p { margin: 0 0 14px; font-size: 0.83rem; color: var(--muted); }
    .prompt-chips { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; }
    .prompt-chip {
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text-secondary);
      border-radius: 999px;
      padding: 5px 11px;
      font-size: 0.77rem;
      transition: all var(--transition);
    }
    .prompt-chip:hover { color: var(--text); border-color: var(--accent); background: var(--accent-soft); }

    .result-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 16px;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 12px;
      animation: fadeSlide 180ms ease-out;
    }

    @keyframes fadeSlide {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }

    .result-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
    }

    .result-meta {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .result-agent-name { font-weight: 600; font-size: 0.95rem; }

    .result-reason {
      font-size: 0.76rem;
      color: var(--muted);
    }

    .result-task {
      font-size: 0.82rem;
      color: var(--text-secondary);
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 8px 11px;
      word-break: break-word;
    }

    .streaming-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.72rem;
      font-family: var(--font-mono);
      padding: 2px 8px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
    }

    .pulse-dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--accent);
      animation: pulse 1s infinite ease-in-out;
    }

    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.35; transform: scale(0.75); }
    }

    /* Pipeline Stepper & Tabs */
    .pipeline-stepper {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
      padding: 10px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
    }

    .step-item {
      display: flex;
      align-items: center;
      gap: 9px;
      padding: 7px 9px;
      border-radius: var(--radius-sm);
      border: 1px solid transparent;
      transition: all var(--transition);
      min-width: 0;
    }

    .step-item.running {
      background: var(--accent-soft);
      border-color: rgba(59, 130, 246, 0.35);
    }

    .step-item.done {
      background: var(--ok-soft);
      border-color: rgba(16, 185, 129, 0.25);
    }

    .step-item.error {
      background: var(--danger-soft);
      border-color: rgba(239, 68, 68, 0.35);
    }

    .step-num {
      width: 22px;
      height: 22px;
      border-radius: 50%;
      flex-shrink: 0;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 0.74rem;
      font-weight: 600;
      font-family: var(--font-mono);
      border: 1px solid var(--border-strong);
      color: var(--muted);
    }

    .step-item.running .step-num { border-color: var(--accent); color: var(--accent); }
    .step-item.done .step-num { border-color: var(--ok); background: var(--ok); color: #fff; }
    .step-item.error .step-num { border-color: var(--danger); background: var(--danger); color: #fff; }

    .step-info { min-width: 0; }
    .step-title { font-size: 0.8rem; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .step-sub { font-size: 0.71rem; color: var(--muted); font-family: var(--font-mono); }

    .tabs-bar {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }

    .tab-btn {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text-secondary);
      padding: 6px 11px;
      border-radius: var(--radius-sm);
      font-size: 0.8rem;
      font-weight: 500;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all var(--transition);
    }

    .tab-btn:hover { color: var(--text); background: var(--surface-hover); }
    .tab-btn.active {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent);
      font-weight: 600;
    }

    /* Rendered Markdown Body */
    .md-body {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 14px 16px;
      font-size: 0.9rem;
      line-height: 1.65;
      overflow-x: auto;
      word-wrap: break-word;
    }

    .md-body > *:first-child { margin-top: 0; }
    .md-body > *:last-child { margin-bottom: 0; }
    .md-body h1, .md-body h2, .md-body h3, .md-body h4 {
      margin: 1.1em 0 0.45em;
      font-weight: 650;
      letter-spacing: -0.015em;
      line-height: 1.3;
    }
    .md-body h1 { font-size: 1.25rem; border-bottom: 1px solid var(--border); padding-bottom: 0.3em; }
    .md-body h2 { font-size: 1.1rem; }
    .md-body h3 { font-size: 0.98rem; }
    .md-body h4 { font-size: 0.9rem; color: var(--text-secondary); }
    .md-body p { margin: 0.55em 0; }
    .md-body ul, .md-body ol { margin: 0.5em 0; padding-left: 1.45em; }
    .md-body li { margin: 0.25em 0; }
    .md-body blockquote {
      margin: 0.7em 0;
      padding: 6px 12px;
      border-left: 3px solid var(--accent);
      background: var(--accent-soft);
      border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
      color: var(--text-secondary);
    }
    .md-body hr { border: 0; border-top: 1px solid var(--border); margin: 1em 0; }
    .md-body a { color: var(--accent); text-decoration: none; }
    .md-body a:hover { text-decoration: underline; }
    .md-body code.inline-code {
      font-family: var(--font-mono);
      font-size: 0.83em;
      padding: 1px 5px;
      border-radius: 4px;
      background: var(--surface-hover);
      border: 1px solid var(--border);
    }

    .table-wrap {
      width: 100%;
      overflow-x: auto;
      margin: 0.8em 0;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
    }

    .md-body table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
      text-align: left;
    }

    .md-body th, .md-body td {
      padding: 8px 11px;
      border-bottom: 1px solid var(--border);
      border-right: 1px solid var(--border);
    }

    .md-body th:last-child, .md-body td:last-child { border-right: none; }
    .md-body tr:last-child td { border-bottom: none; }
    .md-body th {
      background: var(--surface);
      font-weight: 600;
      color: var(--text);
    }

    /* Code blocks + syntax highlighting */
    .code-block {
      margin: 0.85em 0;
      border: 1px solid var(--code-border);
      border-radius: var(--radius-md);
      background: var(--code-bg);
      overflow: hidden;
    }

    .code-block-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 6px 11px;
      background: var(--code-header);
      border-bottom: 1px solid var(--code-border);
    }

    .code-lang {
      font-family: var(--font-mono);
      font-size: 0.72rem;
      color: #9ca3af;
      text-transform: lowercase;
    }

    .copy-code-btn {
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid rgba(255, 255, 255, 0.14);
      color: #d1d5db;
      font-size: 0.72rem;
      font-family: var(--font-mono);
      padding: 3px 9px;
      border-radius: 5px;
      transition: all var(--transition);
    }

    .copy-code-btn:hover { background: rgba(255, 255, 255, 0.14); color: #fff; }
    .copy-code-btn.copied { border-color: var(--ok); color: var(--ok); }

    .code-block pre {
      margin: 0;
      padding: 12px 14px;
      overflow-x: auto;
      font-family: var(--font-mono);
      font-size: 0.82rem;
      line-height: 1.55;
      color: #e5e7eb;
    }

    .tok-kw { color: #c084fc; font-weight: 500; }
    .tok-type { color: #38bdf8; }
    .tok-str { color: #34d399; }
    .tok-num { color: #fbbf24; }
    .tok-com { color: #6b7280; font-style: italic; }
    .tok-dec { color: #f472b6; }
    .tok-fn { color: #60a5fa; }

    .exec-box {
      background: var(--code-bg);
      border: 1px solid rgba(16, 185, 129, 0.35);
      border-radius: var(--radius-md);
      padding: 10px 12px;
      font-family: var(--font-mono);
      font-size: 0.8rem;
      color: #a7f3d0;
      white-space: pre-wrap;
      overflow-x: auto;
    }

    .exec-box-label {
      font-size: 0.7rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ok);
      margin-bottom: 5px;
      font-weight: 600;
    }

    .card-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      padding-top: 2px;
    }

    .hint-muted { color: var(--muted); font-size: 0.78rem; }

    /* Responsive Mobile Drawer & Stack */
    @media (max-width: 860px) {
      .sidebar {
        position: fixed;
        left: 0;
        top: 0;
        bottom: 0;
        transform: translateX(0);
        box-shadow: var(--shadow-md);
      }
      .sidebar.collapsed {
        width: var(--sidebar-w);
        transform: translateX(-100%);
      }
      .sidebar-backdrop.show { display: block; }
      .topbar { padding: 8px 14px; }
      .content-wrap { padding: 14px 14px 60px; }
      .banner { width: calc(100% - 28px); }
      .agents-strip { grid-template-columns: 1fr; }
      .pipeline-stepper { grid-template-columns: 1fr; }
      .hide-mobile { display: none; }
    }
  </style>
</head>
<body>
  <div class="sidebar-backdrop" id="sidebarBackdrop" onclick="toggleSidebar(false)"></div>

  <div class="app-shell">
    <aside class="sidebar" id="sidebar" aria-label="Workspace Sidebar">
      <div class="sidebar-inner">
        <div class="sidebar-header">
          <div class="brand">
            <span class="brand-icon">&#9889;</span>
            <span>Anagh Team</span>
            <span class="brand-ver">v2</span>
          </div>
          <button class="icon-btn" onclick="toggleSidebar(false)" title="Collapse sidebar" aria-label="Collapse sidebar">&#10005;</button>
        </div>

        <div class="sidebar-scroll">
          <!-- Run History -->
          <section class="side-section">
            <div class="side-section-head">
              <span>Run History</span>
              <button class="icon-btn" onclick="loadHistory()" title="Refresh history" style="padding:2px 6px;font-size:0.7rem;">Refresh</button>
            </div>
            <div class="side-section-body">
              <div class="history-list" id="historyList">
                <span class="hint-muted">Loading runs...</span>
              </div>
            </div>
          </section>

          <!-- Personal Context (agent_memories) -->
          <section class="side-section">
            <div class="side-section-head">
              <span>Personal Context</span>
              <span class="hint-muted" id="memCacheTag" style="text-transform:none;font-weight:500;">60s TTL</span>
            </div>
            <div class="side-section-body">
              <div class="mem-form">
                <input type="text" class="input-sm" id="memTitle" placeholder="Topic (e.g. Aalekh OS)" />
                <input type="text" class="input-sm" id="memContent" placeholder="Context (FastAPI + Supabase)" />
                <button class="btn-primary" onclick="addMemory()" style="justify-content:center;padding:6px 10px;font-size:0.78rem;">Save Context</button>
              </div>
              <div class="mem-list" id="memList">
                <span class="hint-muted">Loading context...</span>
              </div>
            </div>
          </section>

          <!-- Background Jobs -->
          <section class="side-section">
            <div class="side-section-head">
              <span>Worker Queue</span>
              <button class="icon-btn" onclick="loadJobs()" title="Refresh jobs" style="padding:2px 6px;font-size:0.7rem;">Refresh</button>
            </div>
            <div class="side-section-body">
              <div class="history-list" id="jobsList" style="max-height:150px;">
                <span class="hint-muted">No queued jobs.</span>
              </div>
            </div>
          </section>
        </div>
      </div>
    </aside>

    <div class="main-area">
      <header class="topbar">
        <div class="topbar-left">
          <button class="icon-btn" id="sidebarToggleBtn" onclick="toggleSidebar()" title="Toggle sidebar (Ctrl+B)" aria-label="Toggle sidebar">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="9" y1="3" x2="9" y2="21"/></svg>
          </button>
          <span class="workspace-title">AI Agent Workspace</span>
          <span class="pill hide-mobile" id="dbBadge"><span class="dot"></span>Supabase</span>
          <span class="pill hide-mobile" id="sandboxBadge"><span class="dot"></span>Sandbox</span>
        </div>

        <div class="topbar-right">
          <span class="pill ok" id="usageBadge" title="Daily run quota">Runs: --/--</span>
          <span class="pill" id="sessionCounter" title="Multi-turn conversation count">Turns: 0/10</span>
          <span class="pill accent" id="tokenBadge" title="Latest run / session tokens">Tokens: 0</span>
          <button class="icon-btn" onclick="resetMemory()" title="Clear conversation turn memory">Reset Memory</button>
          <button class="icon-btn" id="themeToggleBtn" onclick="toggleTheme()" title="Switch dark/light theme" aria-label="Switch theme">&#9728;&#65039;</button>
        </div>
      </header>

      <div class="banner" id="limitBanner" role="alert"></div>

      <div class="content-wrap">
        <div class="agents-strip" id="agentGrid"></div>

        <section class="composer-card" aria-label="Task Composer">
          <div class="mode-bar" id="modeBar">
            <button type="button" class="mode-pill active" data-mode="auto" onclick="setMode('auto')">Auto-Route</button>
            <button type="button" class="mode-pill" data-mode="pipeline" onclick="setMode('pipeline')">3-Step Pipeline</button>
            <button type="button" class="mode-pill" data-mode="intern" onclick="setMode('intern')">Intern</button>
            <button type="button" class="mode-pill" data-mode="coworker" onclick="setMode('coworker')">Co-worker</button>
            <button type="button" class="mode-pill" data-mode="employee" onclick="setMode('employee')">Employee</button>
          </div>
          <input type="hidden" id="mode" value="auto" />

          <textarea
            id="taskInput"
            class="composer-textarea"
            placeholder="Describe a task, ask for production code, or run a 3-stage pipeline... (Ctrl/Cmd + Enter to run)"
          ></textarea>

          <div class="composer-footer">
            <div class="composer-opts">
              <label class="toggle-label"><input type="checkbox" id="keepMemory" checked /> Multi-turn memory</label>
              <label class="toggle-label"><input type="checkbox" id="runCode" /> Run Python code</label>
            </div>
            <div class="composer-actions">
              <span class="status-text" id="statusText">Ready</span>
              <button type="button" class="btn-ghost" onclick="queueJob()">Queue Job</button>
              <button type="button" class="btn-primary" id="runBtn" onclick="submitTask()">Run Now</button>
            </div>
          </div>
          <div class="error-box" id="errorBox"></div>
        </section>

        <section class="output-workspace" id="outputSection" aria-live="polite">
          <div class="empty-state" id="emptyState">
            <h3>Ready when you are</h3>
            <p>Responses stream live in &lt;1s with Markdown tables, syntax-highlighted code blocks, and 1-click delivery.</p>
            <div class="prompt-chips">
              <button type="button" class="prompt-chip" onclick="usePrompt('Draft a concise investor update WhatsApp note with key milestones table.')">Draft investor update</button>
              <button type="button" class="prompt-chip" onclick="usePrompt('Write a clean Python FastAPI rate-limiter middleware using token bucket.')">FastAPI rate limiter</button>
              <button type="button" class="prompt-chip" onclick="usePrompt('Audit our Postgres + Vercel architecture for cold-start & security risks.')">Architecture QA audit</button>
            </div>
          </div>
        </section>
      </div>
    </div>
  </div>

  <script>
    let sessionTurns = 0;
    let sessionTurnLimit = 10;
    let sessionTokens = 0;
    let serverConfig = {};
    let codeBlockSeq = 0;
    const codeStore = Object.create(null);
    const cardOutputStore = Object.create(null);
    let historyRuns = [];

    // Mobile default collapse
    (function initSidebar() {
      const sb = document.getElementById('sidebar');
      if (window.innerWidth <= 860) {
        sb.classList.add('collapsed');
      }
      updateThemeIcon();
    })();

    function toggleTheme() {
      const html = document.documentElement;
      const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      html.setAttribute('data-theme', next);
      try { localStorage.setItem('agent_team_theme', next); } catch (e) {}
      updateThemeIcon();
    }

    function updateThemeIcon() {
      const btn = document.getElementById('themeToggleBtn');
      const current = document.documentElement.getAttribute('data-theme') || 'dark';
      btn.textContent = current === 'dark' ? '☀️' : '🌙';
    }

    function toggleSidebar(force) {
      const sb = document.getElementById('sidebar');
      const backdrop = document.getElementById('sidebarBackdrop');
      const willOpen = typeof force === 'boolean' ? force : sb.classList.contains('collapsed');
      if (willOpen) {
        sb.classList.remove('collapsed');
        if (window.innerWidth <= 860) backdrop.classList.add('show');
      } else {
        sb.classList.add('collapsed');
        backdrop.classList.remove('show');
      }
    }

    document.addEventListener('keydown', (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        toggleSidebar();
      }
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && document.activeElement === document.getElementById('taskInput')) {
        e.preventDefault();
        submitTask();
      }
    });

    function setMode(mode) {
      document.getElementById('mode').value = mode;
      document.querySelectorAll('.mode-pill').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.mode === mode);
      });
      document.querySelectorAll('.agent-card').forEach(card => {
        card.classList.toggle('selected', card.dataset.agentId === mode);
      });
    }

    function usePrompt(text) {
      const input = document.getElementById('taskInput');
      input.value = text;
      input.focus();
    }

    function escapeHtml(str) {
      return String(str ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    function sanitizeUrl(url) {
      const trimmed = String(url || '').trim();
      if (/^(https?:\/\/|mailto:)/i.test(trimmed)) return trimmed;
      return '#';
    }

    const KW_SET = new Set([
      'async','await','break','case','catch','class','const','continue','def','default','delete',
      'elif','else','enum','except','export','extends','false','finally','for','from','function',
      'if','import','in','interface','is','lambda','let','match','new','None','null','or','and',
      'not','pass','raise','return','self','static','super','switch','throw','true','True','False',
      'try','type','typeof','undefined','var','while','with','yield','SELECT','FROM','WHERE',
      'INSERT','INTO','VALUES','UPDATE','SET','DELETE','CREATE','TABLE','INDEX','ON','AS','JOIN',
      'LEFT','RIGHT','INNER','GROUP','BY','ORDER','LIMIT','DESC','ASC','NOT','NULL','DEFAULT',
      'PRIMARY','KEY','REFERENCES','CHECK','EXISTS','IF'
    ]);
    const TYPE_SET = new Set([
      'int','str','float','bool','list','dict','tuple','set','Optional','Any','Literal','Union',
      'Promise','Array','Record','String','Number','Boolean','Object','Error','FastAPI','BaseModel',
      'StreamingResponse','JSONResponse','HTTPException','BackgroundTasks','print','len','range',
      'console','fetch','Math','JSON','uuid','timestamptz','text','integer','jsonb','boolean'
    ]);

    function highlightCode(code, lang) {
      const tokenRe = /(#[^\n]*|\/\/[^\n]*|\/\*[\s\S]*?\*\/|--[^\n]*)|("{3}[\s\S]*?"{3}|'{3}[\s\S]*?'{3}|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(@[A-Za-z_]\w*)|(\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|(\b[A-Za-z_]\w*\b)/g;
      let out = '';
      let lastIndex = 0;
      let m;
      while ((m = tokenRe.exec(code)) !== null) {
        if (m.index > lastIndex) {
          out += escapeHtml(code.slice(lastIndex, m.index));
        }
        const [full, comment, str, dec, num, ident] = m;
        if (comment) out += `<span class="tok-com">${escapeHtml(comment)}</span>`;
        else if (str) out += `<span class="tok-str">${escapeHtml(str)}</span>`;
        else if (dec) out += `<span class="tok-dec">${escapeHtml(dec)}</span>`;
        else if (num) out += `<span class="tok-num">${escapeHtml(num)}</span>`;
        else if (ident) {
          if (KW_SET.has(ident)) out += `<span class="tok-kw">${escapeHtml(ident)}</span>`;
          else if (TYPE_SET.has(ident)) out += `<span class="tok-type">${escapeHtml(ident)}</span>`;
          else if (code[tokenRe.lastIndex] === '(') out += `<span class="tok-fn">${escapeHtml(ident)}</span>`;
          else out += escapeHtml(ident);
        } else {
          out += escapeHtml(full);
        }
        lastIndex = tokenRe.lastIndex;
      }
      if (lastIndex < code.length) {
        out += escapeHtml(code.slice(lastIndex));
      }
      return out;
    }

    function renderInline(text) {
      const codeSpans = [];
      let s = String(text || '').replace(/`([^`\n]+)`/g, (_, code) => {
        const idx = codeSpans.length;
        codeSpans.push(`<code class="inline-code">${escapeHtml(code)}</code>`);
        return `\x00IC${idx}\x00`;
      });

      s = escapeHtml(s);
      s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, url) => {
        return `<a href="${escapeHtml(sanitizeUrl(url))}" target="_blank" rel="noopener noreferrer">${label}</a>`;
      });
      s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
      s = s.replace(/__([^_]+)__/g, '<strong>$1</strong>');
      s = s.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
      s = s.replace(/~~([^~]+)~~/g, '<del>$1</del>');
      s = s.replace(/\x00IC(\d+)\x00/g, (_, idx) => codeSpans[Number(idx)] || '');
      return s;
    }

    function renderMarkdown(rawText) {
      let src = String(rawText || '').replace(/\r\n/g, '\n');
      if (!src.trim()) return '';

      // Handle unclosed code fence gracefully while streaming
      const fenceCount = (src.match(/```/g) || []).length;
      if (fenceCount % 2 === 1) src += '\n```';

      const codeBlocks = [];
      src = src.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
        const cleanCode = code.replace(/\n$/, '');
        const id = 'cb_' + (++codeBlockSeq);
        codeStore[id] = cleanCode;
        const html = `
          <div class="code-block">
            <div class="code-block-header">
              <span class="code-lang">${escapeHtml(lang || 'code')}</span>
              <button type="button" class="copy-code-btn" onclick="copyCodeBlock('${id}', this)">Copy Code</button>
            </div>
            <pre><code>${highlightCode(cleanCode, lang)}</code></pre>
          </div>`;
        const idx = codeBlocks.length;
        codeBlocks.push(html);
        return `\n\x00CB${idx}\x00\n`;
      });

      const lines = src.split('\n');
      const out = [];
      let i = 0;

      const isTableRow = (line) => line && line.includes('|') && /^\s*\|?.+\|.+\|?\s*$/.test(line);
      const isTableSep = (line) => line && /^\s*\|?(\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$/.test(line);
      const splitCells = (line) => line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim());

      while (i < lines.length) {
        const line = lines[i];
        const trimmed = line.trim();

        if (!trimmed) { i++; continue; }

        const cbMatch = trimmed.match(/^\x00CB(\d+)\x00$/);
        if (cbMatch) {
          out.push(codeBlocks[Number(cbMatch[1])] || '');
          i++;
          continue;
        }

        // Heading
        const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
        if (hMatch) {
          const level = hMatch[1].length;
          out.push(`<h${level}>${renderInline(hMatch[2])}</h${level}>`);
          i++;
          continue;
        }

        // Horizontal rule
        if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
          out.push('<hr />');
          i++;
          continue;
        }

        // Table
        if (i + 1 < lines.length && isTableRow(line) && isTableSep(lines[i + 1])) {
          const headers = splitCells(line);
          i += 2;
          const rows = [];
          while (i < lines.length && isTableRow(lines[i]) && !/^\x00CB/.test(lines[i].trim())) {
            rows.push(splitCells(lines[i]));
            i++;
          }
          const ths = headers.map(h => `<th>${renderInline(h)}</th>`).join('');
          const trs = rows.map(r => `<tr>${headers.map((_, idx) => `<td>${renderInline(r[idx] || '')}</td>`).join('')}</tr>`).join('');
          out.push(`<div class="table-wrap"><table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`);
          continue;
        }

        // Blockquote
        if (trimmed.startsWith('>')) {
          const bq = [];
          while (i < lines.length && lines[i].trim().startsWith('>')) {
            bq.push(lines[i].trim().replace(/^>\s?/, ''));
            i++;
          }
          out.push(`<blockquote>${bq.map(renderInline).join('<br />')}</blockquote>`);
          continue;
        }

        // Unordered list
        if (/^[-*+]\s+/.test(trimmed)) {
          const items = [];
          while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
            let content = lines[i].replace(/^\s*[-*+]\s+/, '');
            content = content.replace(/^\[(x|X| )\]\s+/, (_, chk) => (chk.trim() ? '&#9745; ' : '&#9744; '));
            items.push(`<li>${renderInline(content)}</li>`);
            i++;
          }
          out.push(`<ul>${items.join('')}</ul>`);
          continue;
        }

        // Ordered list
        if (/^\d+\.\s+/.test(trimmed)) {
          const items = [];
          while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
            const content = lines[i].replace(/^\s*\d+\.\s+/, '');
            items.push(`<li>${renderInline(content)}</li>`);
            i++;
          }
          out.push(`<ol>${items.join('')}</ol>`);
          continue;
        }

        // Paragraph
        const para = [];
        while (
          i < lines.length &&
          lines[i].trim() &&
          !/^\x00CB\d+\x00$/.test(lines[i].trim()) &&
          !/^(#{1,4})\s+/.test(lines[i].trim()) &&
          !/^(-{3,}|\*{3,}|_{3,})$/.test(lines[i].trim()) &&
          !lines[i].trim().startsWith('>') &&
          !/^\s*[-*+]\s+/.test(lines[i]) &&
          !/^\s*\d+\.\s+/.test(lines[i]) &&
          !(i + 1 < lines.length && isTableRow(lines[i]) && isTableSep(lines[i + 1]))
        ) {
          para.push(lines[i].trim());
          i++;
        }
        out.push(`<p>${para.map(renderInline).join('<br />')}</p>`);
      }

      return out.join('\n');
    }

    async function copyText(text, btn, defaultLabel) {
      try {
        await navigator.clipboard.writeText(text);
        const orig = defaultLabel || btn.textContent;
        btn.textContent = 'Copied!';
        btn.classList.add('copied');
        setTimeout(() => {
          btn.textContent = orig;
          btn.classList.remove('copied');
        }, 1600);
      } catch (e) {
        btn.textContent = 'Copy Failed';
      }
    }

    function copyCodeBlock(id, btn) {
      copyText(codeStore[id] || '', btn, 'Copy Code');
    }

    function copyCardOutput(cardId, btn) {
      const entry = cardOutputStore[cardId];
      if (!entry) return;
      const text = typeof entry.getText === 'function' ? entry.getText() : (entry.text || '');
      copyText(text, btn, 'Copy Output');
    }

    async function parseJsonSafe(res) {
      const text = await res.text();
      try { return JSON.parse(text); } catch { throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`); }
    }

    function updateTokenBadge(latestTokens) {
      if (typeof latestTokens === 'number' && latestTokens > 0) {
        sessionTokens += latestTokens;
      }
      const badge = document.getElementById('tokenBadge');
      badge.textContent = latestTokens ? `Tokens: ${latestTokens.toLocaleString()}` : `Tokens: ${sessionTokens.toLocaleString()}`;
      badge.title = `Latest run: ${latestTokens || 0} tokens | Session total: ${sessionTokens.toLocaleString()} tokens`;
    }

    function updateUsageUI(usage) {
      if (!usage) return;
      sessionTurnLimit = usage.session_turn_limit || 10;

      const turnPill = document.getElementById('sessionCounter');
      turnPill.textContent = `Turns: ${sessionTurns}/${sessionTurnLimit}`;
      turnPill.className = sessionTurns >= Math.floor(sessionTurnLimit * 0.8) ? 'pill warn' : 'pill';

      const badge = document.getElementById('usageBadge');
      badge.textContent = `Runs: ${usage.daily_runs}/${usage.daily_limit}`;
      badge.className = usage.limit_reached ? 'pill danger' : (usage.warn ? 'pill warn' : 'pill ok');

      const banner = document.getElementById('limitBanner');
      const btn = document.getElementById('runBtn');
      const warnings = [];

      if (usage.limit_reached) {
        warnings.push(`Daily quota reached (${usage.daily_runs}/${usage.daily_limit} runs). Raise DAILY_RUN_LIMIT in Vercel or wait until tomorrow.`);
        banner.className = 'banner show danger';
        btn.disabled = true;
      } else {
        banner.className = 'banner';
        btn.disabled = false;
        if (usage.warn) {
          warnings.push(`80% Quota Warning: ${usage.daily_runs}/${usage.daily_limit} daily runs used (${usage.remaining} remaining).`);
        }
      }

      if (sessionTurns >= Math.floor(sessionTurnLimit * 0.8)) {
        warnings.push(`Session turn limit approaching (${sessionTurns}/${sessionTurnLimit}) — click Reset Memory to keep prompts fast.`);
      }

      if (warnings.length > 0) {
        banner.textContent = warnings.join(' ');
        banner.classList.add('show');
      } else {
        banner.classList.remove('show');
      }
    }

    async function loadHealth() {
      try {
        const res = await fetch('/api/health');
        const data = await parseJsonSafe(res);
        serverConfig = data;

        const dbBadge = document.getElementById('dbBadge');
        dbBadge.innerHTML = `<span class="dot"></span>${data.supabase_connected ? 'Supabase' : 'Local Only'}`;
        dbBadge.className = data.supabase_connected ? 'pill ok hide-mobile' : 'pill hide-mobile';

        const sbBadge = document.getElementById('sandboxBadge');
        sbBadge.innerHTML = `<span class="dot"></span>${data.e2b_configured ? 'E2B Cloud' : 'Gemini Sandbox'}`;
        sbBadge.className = 'pill ok hide-mobile';

        if (data.memories_cache) {
          document.getElementById('memCacheTag').textContent = `60s TTL (${data.memories_cache.count})`;
        }

        updateUsageUI(data.usage);

        const currentMode = document.getElementById('mode').value;
        document.getElementById('agentGrid').innerHTML = (data.agents || []).map(a => `
          <button type="button" class="agent-card ${currentMode === a.id ? 'selected' : ''}" data-agent-id="${escapeHtml(a.id)}" onclick="setMode('${escapeHtml(a.id)}')">
            <div class="agent-card-top">
              <span class="agent-name"><span class="status-dot ${a.key_configured ? 'dot-ok' : 'dot-warn'}"></span>${escapeHtml(a.name)}</span>
              <span class="model-tag">${escapeHtml(a.model)}</span>
            </div>
            <div class="agent-role">${escapeHtml(a.role)}</div>
          </button>
        `).join('');
      } catch (e) {
        showError(e.message);
      }
    }

    async function loadMemories() {
      try {
        const res = await fetch('/api/memories');
        const data = await parseJsonSafe(res);
        const list = document.getElementById('memList');
        const rows = data.memories || [];
        if (data.cache) {
          document.getElementById('memCacheTag').textContent = `60s TTL (${rows.length})`;
        }
        list.innerHTML = rows.map(m => `
          <div class="mem-item">
            <div class="mem-item-text">
              <span class="mem-item-title">${escapeHtml(m.title)}</span>
              <span class="mem-item-content">${escapeHtml(m.content)}</span>
            </div>
            <button type="button" class="icon-btn" onclick="deleteMemory('${escapeHtml(m.id)}')" title="Remove context" style="padding:2px 6px;font-size:0.7rem;">&#10005;</button>
          </div>
        `).join('') || '<span class="hint-muted">No saved personal context yet.</span>';
      } catch (e) {
        document.getElementById('memList').innerHTML = '<span class="hint-muted">Could not load context.</span>';
      }
    }

    async function addMemory() {
      const titleEl = document.getElementById('memTitle');
      const contentEl = document.getElementById('memContent');
      const title = titleEl.value.trim();
      const content = contentEl.value.trim();
      if (!title || !content) return;
      try {
        const res = await fetch('/api/memories', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title, content })
        });
        const data = await parseJsonSafe(res);
        if (!res.ok) throw new Error(data.detail || 'Failed to save context');
        titleEl.value = '';
        contentEl.value = '';
        await loadMemories();
      } catch (e) {
        showError(e.message);
      }
    }

    async function deleteMemory(id) {
      try {
        await fetch(`/api/memories/${encodeURIComponent(id)}`, { method: 'DELETE' });
        await loadMemories();
      } catch (e) {
        showError(e.message);
      }
    }

    async function loadJobs() {
      try {
        const res = await fetch('/api/jobs');
        const data = await parseJsonSafe(res);
        const list = document.getElementById('jobsList');
        const jobs = data.jobs || [];
        list.innerHTML = jobs.map(j => `
          <div class="mem-item">
            <div class="mem-item-text">
              <span class="mem-item-title">[${escapeHtml(j.status)}] ${escapeHtml(j.mode)}</span>
              <span class="mem-item-content">${escapeHtml((j.task || '').slice(0, 70))}</span>
            </div>
          </div>
        `).join('') || '<span class="hint-muted">No queued jobs.</span>';
      } catch (e) {}
    }

    function renderSidebarHistory() {
      const list = document.getElementById('historyList');
      if (!historyRuns.length) {
        list.innerHTML = '<span class="hint-muted">No runs yet. Submit a task to start.</span>';
        return;
      }
      list.innerHTML = historyRuns.map((r, idx) => {
        const isPipe = r.run_type === 'pipeline';
        const label = isPipe ? 'Pipeline' : (r.agent_name || r.agent_id || 'Agent');
        const title = r.task_or_goal || 'Untitled task';
        return `
          <button type="button" class="history-item" onclick="focusHistoryRun(${idx})">
            <div class="history-top">
              <span class="history-agent">${escapeHtml(label)}</span>
              <span>${r.tokens_used ? escapeHtml(String(r.tokens_used)) + ' tok' : (isPipe ? '3 stages' : '')}</span>
            </div>
            <div class="history-title">${escapeHtml(title)}</div>
          </button>
        `;
      }).join('');
    }

    function focusHistoryRun(idx) {
      const r = historyRuns[idx];
      if (!r) return;
      if (r._domId) {
        const el = document.getElementById(r._domId);
        if (el) {
          el.scrollIntoView({ behavior: 'smooth', block: 'start' });
          if (window.innerWidth <= 860) toggleSidebar(false);
          return;
        }
      }
      if (r.run_type === 'pipeline' && r.stages) {
        r._domId = renderPipelineCard(r.task_or_goal, r.stages, false);
      } else {
        r._domId = renderSingleCard(r.task_or_goal, {
          agent_name: r.agent_name || 'Agent',
          model: r.model || '',
          routing_reason: r.routing_reason || '',
          tokens_used: r.tokens_used,
          code_output: r.code_output,
          output: r.output || ''
        }, false);
      }
      const el = document.getElementById(r._domId);
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      if (window.innerWidth <= 860) toggleSidebar(false);
    }

    async function loadHistory() {
      try {
        const res = await fetch('/api/history');
        const data = await parseJsonSafe(res);
        const runs = data.runs || [];
        historyRuns = runs;
        const out = document.getElementById('outputSection');
        if (runs.length > 0) {
          clearEmptyState();
          // Render most recent 6 runs into workspace without cluttering
          out.innerHTML = '';
          runs.slice(0, 6).reverse().forEach(r => {
            if (r.run_type === 'pipeline' && r.stages) {
              r._domId = renderPipelineCard(r.task_or_goal, r.stages, false);
            } else {
              r._domId = renderSingleCard(r.task_or_goal, {
                agent_name: r.agent_name || 'Agent',
                model: r.model || '',
                routing_reason: r.routing_reason || '',
                tokens_used: r.tokens_used,
                code_output: r.code_output,
                output: r.output || ''
              }, false);
            }
          });
        }
        renderSidebarHistory();
      } catch (e) {}
    }

    function clearEmptyState() {
      const empty = document.getElementById('emptyState');
      if (empty) empty.remove();
    }

    function showError(msg) {
      const box = document.getElementById('errorBox');
      if (!msg) {
        box.textContent = '';
        box.classList.remove('show');
      } else {
        box.textContent = msg;
        box.classList.add('show');
      }
    }

    async function resetMemory() {
      await fetch('/api/reset', { method: 'POST' });
      sessionTurns = 0;
      document.getElementById('statusText').textContent = 'Memory cleared';
      loadHealth();
    }

    async function queueJob() {
      const mode = document.getElementById('mode').value;
      const task = document.getElementById('taskInput').value.trim();
      const runCode = document.getElementById('runCode').checked;
      const status = document.getElementById('statusText');
      showError('');
      if (!task) { showError('Please enter a task first.'); return; }

      try {
        const res = await fetch('/api/jobs', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mode,
            task,
            run_code: runCode,
            notify_email: Boolean(serverConfig.email_configured),
            notify_whatsapp: Boolean(serverConfig.whatsapp_configured)
          })
        });
        const data = await parseJsonSafe(res);
        if (!res.ok) throw new Error(data.detail || 'Failed to queue job');
        status.textContent = `Queued job ${String(data.job?.id || '').slice(0, 8)}`;
        loadJobs();
      } catch (e) {
        showError(e.message);
      }
    }

    async function streamSingle(mode, task, keepMemory, runCode, callbacks = {}) {
      const res = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode, task, keep_memory: keepMemory, run_code: runCode, stream: true })
      });

      if (!res.ok) {
        const errData = await parseJsonSafe(res);
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }

      const contentType = res.headers.get('content-type') || '';
      if (contentType.includes('application/json')) {
        const data = await res.json();
        if (callbacks.onMeta) callbacks.onMeta(data);
        if (callbacks.onDelta && data.output) callbacks.onDelta(data.output, data.output);
        if (callbacks.onCode && data.code_output) callbacks.onCode(data.code_output);
        if (callbacks.onDone) callbacks.onDone(data);
        sessionTurns += 1;
        updateUsageUI(data.usage);
        updateTokenBadge(data.tokens_used);
        return data;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let fullText = '';
      let finalPayload = null;

      const handleEvent = (rawFrame) => {
        const lines = rawFrame.replace(/\r\n/g, '\n').split('\n');
        let eventType = 'message';
        const dataLines = [];
        for (const line of lines) {
          if (line.startsWith('event:')) eventType = line.slice(6).trim();
          else if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart());
        }
        if (!dataLines.length) return;
        const payload = JSON.parse(dataLines.join('\n'));
        if (eventType === 'meta') {
          if (callbacks.onMeta) callbacks.onMeta(payload);
        } else if (eventType === 'delta') {
          fullText += payload.text || '';
          if (callbacks.onDelta) callbacks.onDelta(payload.text || '', fullText);
        } else if (eventType === 'code') {
          if (callbacks.onCode) callbacks.onCode(payload.code_output || '');
        } else if (eventType === 'done') {
          finalPayload = payload;
          sessionTurns += 1;
          updateUsageUI(payload.usage);
          updateTokenBadge(payload.tokens_used);
          if (callbacks.onDone) callbacks.onDone(payload);
        } else if (eventType === 'error') {
          throw new Error(payload.detail || 'Streaming error');
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let sepIdx;
        while ((sepIdx = buffer.indexOf('\n\n')) !== -1) {
          const frame = buffer.slice(0, sepIdx).trim();
          buffer = buffer.slice(sepIdx + 2);
          if (frame) handleEvent(frame);
        }
      }
      if (buffer.trim()) handleEvent(buffer.trim());

      return finalPayload || { output: fullText };
    }

    function createStreamingSingleCard(task) {
      clearEmptyState();
      const out = document.getElementById('outputSection');
      const cardId = 'card_' + Math.random().toString(36).slice(2, 10);
      const card = document.createElement('div');
      card.className = 'result-card';
      card.id = cardId;

      card.innerHTML = `
        <div class="result-head">
          <div class="result-meta">
            <span class="result-agent-name" data-role="agent">Routing...</span>
            <span class="model-tag" data-role="model">...</span>
            <span class="pill" data-role="tokens" style="display:none;"></span>
            <span class="streaming-pill" data-role="stream-badge"><span class="pulse-dot"></span>Streaming</span>
          </div>
          <span class="result-reason" data-role="reason"></span>
        </div>
        <div class="result-task"><strong>Task:</strong> ${escapeHtml(task)}</div>
        <div class="md-body" data-role="body"><span class="hint-muted">Waiting for first token...</span></div>
        <div class="exec-box" data-role="exec" style="display:none;">
          <div class="exec-box-label">Code Execution Output</div>
          <div data-role="exec-content"></div>
        </div>
        <div class="card-actions">
          <button type="button" class="btn-ghost" data-role="copy-btn" disabled onclick="copyCardOutput('${cardId}', this)">Copy Output</button>
          <button type="button" class="btn-ghost" data-role="wa-btn" disabled>Send to WhatsApp</button>
          <button type="button" class="btn-ghost" data-role="mail-btn" disabled>Send to Email</button>
        </div>
      `;
      out.prepend(card);

      let rafPending = false;
      let latestText = '';
      let latestCode = '';

      const renderFrame = () => {
        rafPending = false;
        card.querySelector('[data-role="body"]').innerHTML = renderMarkdown(latestText) || '<span class="hint-muted">Thinking...</span>';
      };

      const bindDelivery = (fullText) => {
        cardOutputStore[cardId] = { text: fullText };
        const copyBtn = card.querySelector('[data-role="copy-btn"]');
        const waBtn = card.querySelector('[data-role="wa-btn"]');
        const mailBtn = card.querySelector('[data-role="mail-btn"]');
        copyBtn.disabled = false;
        waBtn.disabled = false;
        mailBtn.disabled = false;
        waBtn.onclick = () => sendWhatsApp(task.slice(0, 60), fullText, waBtn);
        mailBtn.onclick = () => sendEmail('Agent Output: ' + task.slice(0, 50), fullText, mailBtn);
      };

      return {
        cardId,
        onMeta(meta) {
          card.querySelector('[data-role="agent"]').textContent = meta.agent_name || 'Agent';
          card.querySelector('[data-role="model"]').textContent = meta.model || '';
          card.querySelector('[data-role="reason"]').textContent = meta.routing_reason || '';
        },
        onDelta(_, fullText) {
          latestText = fullText;
          if (!rafPending) {
            rafPending = true;
            requestAnimationFrame(renderFrame);
          }
        },
        onCode(codeOutput) {
          latestCode = codeOutput;
          const execEl = card.querySelector('[data-role="exec"]');
          execEl.style.display = 'block';
          card.querySelector('[data-role="exec-content"]').textContent = codeOutput;
        },
        onDone(done) {
          latestText = done.output || latestText;
          latestCode = done.code_output || latestCode;
          card.querySelector('[data-role="body"]').innerHTML = renderMarkdown(latestText);
          if (latestCode) {
            card.querySelector('[data-role="exec"]').style.display = 'block';
            card.querySelector('[data-role="exec-content"]').textContent = latestCode;
          }
          const badge = card.querySelector('[data-role="stream-badge"]');
          badge.className = 'pill ok';
          badge.textContent = done.latency_ms ? `${(done.latency_ms / 1000).toFixed(2)}s` : 'Done';
          if (done.tokens_used) {
            const tokEl = card.querySelector('[data-role="tokens"]');
            tokEl.style.display = 'inline-flex';
            tokEl.textContent = `${done.tokens_used.toLocaleString()} tok`;
          }
          const fullText = latestText + (latestCode ? '\n\n' + latestCode : '');
          bindDelivery(fullText);
        },
        onError(msg) {
          const badge = card.querySelector('[data-role="stream-badge"]');
          badge.className = 'pill danger';
          badge.textContent = 'Error';
          card.querySelector('[data-role="body"]').innerHTML = `<span style="color:var(--danger);">${escapeHtml(msg)}</span>`;
        }
      };
    }

    function createPipelineCard(goal) {
      clearEmptyState();
      const out = document.getElementById('outputSection');
      const cardId = 'pipe_' + Math.random().toString(36).slice(2, 10);
      const card = document.createElement('div');
      card.className = 'result-card';
      card.id = cardId;

      const stageConfigs = [
        { key: 'intern', title: 'Intern', label: '1. Draft' },
        { key: 'coworker', title: 'Co-worker', label: '2. Build' },
        { key: 'employee', title: 'Employee', label: '3. Final QA' },
      ];

      card.innerHTML = `
        <div class="result-head">
          <div class="result-meta">
            <span class="result-agent-name">3-Stage Pipeline</span>
            <span class="model-tag">Intern &rarr; Co-worker &rarr; Employee</span>
          </div>
          <span class="streaming-pill" data-role="pipe-status"><span class="pulse-dot"></span>Running Stage 1/3</span>
        </div>
        <div class="result-task"><strong>Goal:</strong> ${escapeHtml(goal)}</div>
        <div class="pipeline-stepper">
          ${stageConfigs.map((s, i) => `
            <div class="step-item" data-step="${i}">
              <span class="step-num">${i + 1}</span>
              <div class="step-info">
                <div class="step-title">${s.title} &middot; ${s.label.split('. ')[1]}</div>
                <div class="step-sub" data-step-sub="${i}">Pending</div>
              </div>
            </div>
          `).join('')}
        </div>
        <div class="tabs-bar">
          ${stageConfigs.map((s, i) => `
            <button type="button" class="tab-btn ${i === 0 ? 'active' : ''}" data-tab="${i}">${s.label} (${s.title})</button>
          `).join('')}
        </div>
        ${stageConfigs.map((_, i) => `
          <div class="md-body" data-panel="${i}" style="display:${i === 0 ? 'block' : 'none'};">
            <span class="hint-muted">Waiting for stage ${i + 1}...</span>
          </div>
        `).join('')}
        <div class="card-actions">
          <button type="button" class="btn-ghost" data-role="copy-btn" disabled onclick="copyCardOutput('${cardId}', this)">Copy Output</button>
          <button type="button" class="btn-ghost" data-role="wa-btn" disabled>Send to WhatsApp</button>
          <button type="button" class="btn-ghost" data-role="mail-btn" disabled>Send to Email</button>
        </div>
      `;
      out.prepend(card);

      let activeTab = 0;
      let userPinnedTab = false;
      const stageOutputs = ['', '', ''];
      const stageRaf = [false, false, false];

      const selectTab = (idx, byUser = false) => {
        if (byUser) userPinnedTab = true;
        activeTab = idx;
        card.querySelectorAll('.tab-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
        card.querySelectorAll('[data-panel]').forEach((p, i) => {
          p.style.display = i === idx ? 'block' : 'none';
        });
      };

      card.querySelectorAll('.tab-btn').forEach((btn, idx) => {
        btn.addEventListener('click', () => selectTab(idx, true));
      });

      const getExportText = () => stageOutputs[activeTab] || stageOutputs[2] || stageOutputs[1] || stageOutputs[0] || '';
      cardOutputStore[cardId] = { getText: getExportText };

      return {
        cardId,
        startStage(idx) {
          if (!userPinnedTab) selectTab(idx, false);
          const step = card.querySelector(`[data-step="${idx}"]`);
          step.classList.remove('done', 'error');
          step.classList.add('running');
          card.querySelector(`[data-step-sub="${idx}"]`).textContent = 'Streaming...';
          card.querySelector('[data-role="pipe-status"]').innerHTML = `<span class="pulse-dot"></span>Running Stage ${idx + 1}/3`;
        },
        updateStageText(idx, text) {
          stageOutputs[idx] = text;
          if (!stageRaf[idx]) {
            stageRaf[idx] = true;
            requestAnimationFrame(() => {
              stageRaf[idx] = false;
              card.querySelector(`[data-panel="${idx}"]`).innerHTML = renderMarkdown(stageOutputs[idx]);
            });
          }
        },
        finishStage(idx, done) {
          const full = (done.output || stageOutputs[idx]) + (done.code_output ? '\n\n' + done.code_output : '');
          stageOutputs[idx] = full;
          card.querySelector(`[data-panel="${idx}"]`).innerHTML = renderMarkdown(full);
          const step = card.querySelector(`[data-step="${idx}"]`);
          step.classList.remove('running');
          step.classList.add('done');
          card.querySelector(`[data-step="${idx}"] .step-num`).innerHTML = '&#10003;';
          const tokPart = done.tokens_used ? `${done.tokens_used} tok` : 'Done';
          const latPart = done.latency_ms ? ` · ${(done.latency_ms / 1000).toFixed(1)}s` : '';
          card.querySelector(`[data-step-sub="${idx}"]`).textContent = tokPart + latPart;
        },
        completeAll() {
          const status = card.querySelector('[data-role="pipe-status"]');
          status.className = 'pill ok';
          status.textContent = '3/3 Completed';
          if (!userPinnedTab) selectTab(2, false);
          const copyBtn = card.querySelector('[data-role="copy-btn"]');
          const waBtn = card.querySelector('[data-role="wa-btn"]');
          const mailBtn = card.querySelector('[data-role="mail-btn"]');
          copyBtn.disabled = false;
          waBtn.disabled = false;
          mailBtn.disabled = false;
          waBtn.onclick = () => sendWhatsApp(goal.slice(0, 60), getExportText(), waBtn);
          mailBtn.onclick = () => sendEmail('Pipeline Output: ' + goal.slice(0, 50), getExportText(), mailBtn);
        },
        failStage(idx, msg) {
          const step = card.querySelector(`[data-step="${idx}"]`);
          step.classList.remove('running');
          step.classList.add('error');
          card.querySelector(`[data-step-sub="${idx}"]`).textContent = 'Error';
          const status = card.querySelector('[data-role="pipe-status"]');
          status.className = 'pill danger';
          status.textContent = `Stage ${idx + 1} Failed`;
          card.querySelector(`[data-panel="${idx}"]`).innerHTML = `<span style="color:var(--danger);">${escapeHtml(msg)}</span>`;
        }
      };
    }

    async function submitTask() {
      const mode = document.getElementById('mode').value;
      const task = document.getElementById('taskInput').value.trim();
      const keepMemory = document.getElementById('keepMemory').checked;
      const runCode = document.getElementById('runCode').checked;
      const btn = document.getElementById('runBtn');
      const status = document.getElementById('statusText');
      showError('');

      if (!task) { showError('Please enter a task first.'); return; }
      btn.disabled = true;

      try {
        if (mode === 'pipeline') {
          const pipeUI = createPipelineCard(task);
          let currentStage = 0;
          try {
            pipeUI.startStage(0);
            status.textContent = 'Stage 1/3: Intern drafting...';
            const d1 = await streamSingle(
              'intern',
              `Create a concise first draft and checklist for this goal:\n${task}`,
              false,
              false,
              {
                onDelta: (_, full) => pipeUI.updateStageText(0, full),
                onDone: (d) => pipeUI.finishStage(0, d)
              }
            );

            currentStage = 1;
            pipeUI.startStage(1);
            status.textContent = 'Stage 2/3: Co-worker building...';
            const d2 = await streamSingle(
              'coworker',
              `Goal: ${task}\n\nIntern draft:\n${d1.output}\n\nRefine into a concrete implementation or action plan.`,
              false,
              runCode,
              {
                onDelta: (_, full) => pipeUI.updateStageText(1, full),
                onDone: (d) => pipeUI.finishStage(1, d)
              }
            );

            currentStage = 2;
            pipeUI.startStage(2);
            status.textContent = 'Stage 3/3: Employee QA...';
            const d3 = await streamSingle(
              'employee',
              `Goal: ${task}\n\nCo-worker output:\n${d2.output}\n\nPerform a final QA check: fix gaps or risks and present the final output.`,
              false,
              false,
              {
                onDelta: (_, full) => pipeUI.updateStageText(2, full),
                onDone: (d) => pipeUI.finishStage(2, d)
              }
            );

            pipeUI.completeAll();
            const stages = [
              { agent: 'Intern', model: d1.model, label: '1. Draft', output: d1.output },
              { agent: 'Co-worker', model: d2.model, label: '2. Build', output: d2.output + (d2.code_output ? '\n\n' + d2.code_output : '') },
              { agent: 'Employee', model: d3.model, label: '3. Final QA', output: d3.output }
            ];

            historyRuns.unshift({
              run_type: 'pipeline',
              mode: 'pipeline',
              task_or_goal: task,
              stages,
              _domId: pipeUI.cardId
            });
            renderSidebarHistory();

            fetch('/api/pipeline/log', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ goal: task, stages })
            }).catch(() => {});
          } catch (pipeErr) {
            pipeUI.failStage(currentStage, pipeErr.message);
            throw pipeErr;
          }
        } else {
          status.textContent = 'Streaming...';
          const cardUI = createStreamingSingleCard(task);
          try {
            const done = await streamSingle(mode, task, keepMemory, runCode, cardUI);
            historyRuns.unshift({
              run_type: 'single',
              mode,
              task_or_goal: task,
              agent_id: done.agent_id,
              agent_name: done.agent_name,
              model: done.model,
              routing_reason: done.routing_reason,
              tokens_used: done.tokens_used,
              code_output: done.code_output,
              output: done.output,
              _domId: cardUI.cardId
            });
            renderSidebarHistory();
          } catch (streamErr) {
            cardUI.onError(streamErr.message);
            throw streamErr;
          }
        }
        status.textContent = 'Completed';
      } catch (e) {
        showError(e.message);
        status.textContent = 'Error';
      } finally {
        btn.disabled = false;
      }
    }

    async function sendEmail(subject, body, btn) {
      if (!serverConfig.email_configured) {
        window.location.href = `mailto:?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
        return;
      }
      const orig = btn.textContent;
      btn.textContent = 'Sending...';
      try {
        const res = await fetch('/api/notify/email', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ subject, body })
        });
        btn.textContent = res.ok ? 'Email Sent' : 'Email Failed';
      } catch {
        btn.textContent = 'Email Failed';
      }
      setTimeout(() => { btn.textContent = orig; }, 2500);
    }

    async function sendWhatsApp(subject, body, btn) {
      if (!serverConfig.whatsapp_configured) {
        window.open(`https://wa.me/?text=${encodeURIComponent(subject + '\n\n' + body)}`, '_blank');
        return;
      }
      const orig = btn.textContent;
      btn.textContent = 'Sending...';
      try {
        const res = await fetch('/api/notify/whatsapp', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ subject, body })
        });
        btn.textContent = res.ok ? 'WhatsApp Sent' : 'WhatsApp Failed';
      } catch {
        btn.textContent = 'WhatsApp Failed';
      }
      setTimeout(() => { btn.textContent = orig; }, 2500);
    }

    function renderSingleCard(task, data, prepend = true) {
      clearEmptyState();
      const out = document.getElementById('outputSection');
      const cardId = 'card_' + Math.random().toString(36).slice(2, 10);
      const card = document.createElement('div');
      card.className = 'result-card';
      card.id = cardId;

      const tokenBadge = data.tokens_used ? `<span class="pill">${Number(data.tokens_used).toLocaleString()} tok</span>` : '';
      const codeHtml = data.code_output
        ? `<div class="exec-box"><div class="exec-box-label">Code Execution Output</div><div>${escapeHtml(data.code_output)}</div></div>`
        : '';
      const fullText = (data.output || '') + (data.code_output ? '\n\n' + data.code_output : '');
      cardOutputStore[cardId] = { text: fullText };

      card.innerHTML = `
        <div class="result-head">
          <div class="result-meta">
            <span class="result-agent-name">${escapeHtml(data.agent_name || 'Agent')}</span>
            <span class="model-tag">${escapeHtml(data.model || '')}</span>
            ${tokenBadge}
          </div>
          <span class="result-reason">${escapeHtml(data.routing_reason || '')}</span>
        </div>
        <div class="result-task"><strong>Task:</strong> ${escapeHtml(task)}</div>
        <div class="md-body">${renderMarkdown(data.output || '')}</div>
        ${codeHtml}
        <div class="card-actions">
          <button type="button" class="btn-ghost" onclick="copyCardOutput('${cardId}', this)">Copy Output</button>
          <button type="button" class="btn-ghost" data-role="wa-btn">Send to WhatsApp</button>
          <button type="button" class="btn-ghost" data-role="mail-btn">Send to Email</button>
        </div>
      `;
      card.querySelector('[data-role="wa-btn"]').onclick = function() {
        sendWhatsApp(String(task).slice(0, 60), fullText, this);
      };
      card.querySelector('[data-role="mail-btn"]').onclick = function() {
        sendEmail('Agent Output: ' + String(task).slice(0, 50), fullText, this);
      };
      if (prepend) out.prepend(card); else out.appendChild(card);
      return cardId;
    }

    function renderPipelineCard(goal, stages, prepend = true) {
      clearEmptyState();
      const out = document.getElementById('outputSection');
      const cardId = 'pipe_' + Math.random().toString(36).slice(2, 10);
      const card = document.createElement('div');
      card.className = 'result-card';
      card.id = cardId;
      let activeTab = Math.max(0, stages.length - 1);

      const getExportText = () => stages[activeTab]?.output || stages[stages.length - 1]?.output || '';
      cardOutputStore[cardId] = { getText: getExportText };

      card.innerHTML = `
        <div class="result-head">
          <div class="result-meta">
            <span class="result-agent-name">3-Stage Pipeline</span>
            <span class="model-tag">Intern &rarr; Co-worker &rarr; Employee</span>
          </div>
          <span class="pill ok">3/3 Completed</span>
        </div>
        <div class="result-task"><strong>Goal:</strong> ${escapeHtml(goal)}</div>
        <div class="tabs-bar">
          ${stages.map((s, i) => `
            <button type="button" class="tab-btn ${i === activeTab ? 'active' : ''}" data-tab="${i}">${escapeHtml(s.label || ('Stage ' + (i + 1)))} (${escapeHtml(s.agent || '')})</button>
          `).join('')}
        </div>
        ${stages.map((s, i) => `
          <div class="md-body" data-panel="${i}" style="display:${i === activeTab ? 'block' : 'none'};">${renderMarkdown(s.output || '')}</div>
        `).join('')}
        <div class="card-actions">
          <button type="button" class="btn-ghost" onclick="copyCardOutput('${cardId}', this)">Copy Output</button>
          <button type="button" class="btn-ghost" data-role="wa-btn">Send to WhatsApp</button>
          <button type="button" class="btn-ghost" data-role="mail-btn">Send to Email</button>
        </div>
      `;

      card.querySelectorAll('.tab-btn').forEach((btn, idx) => {
        btn.addEventListener('click', () => {
          activeTab = idx;
          card.querySelectorAll('.tab-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
          card.querySelectorAll('[data-panel]').forEach((p, i) => {
            p.style.display = i === idx ? 'block' : 'none';
          });
        });
      });

      card.querySelector('[data-role="wa-btn"]').onclick = function() {
        sendWhatsApp(String(goal).slice(0, 60), getExportText(), this);
      };
      card.querySelector('[data-role="mail-btn"]').onclick = function() {
        sendEmail('Pipeline Output: ' + String(goal).slice(0, 50), getExportText(), this);
      };

      if (prepend) out.prepend(card); else out.appendChild(card);
      return cardId;
    }

    loadHealth();
    loadMemories();
    loadHistory();
    loadJobs();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_UI


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
