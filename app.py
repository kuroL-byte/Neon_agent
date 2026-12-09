"""
Vercel-ready FastAPI backend + Supabase persistence + built-in Web UI
for the 3-tier Gemini AI Agent Team (optimized for Vercel serverless timeouts).

Roles:
  1. Intern    (gemini-3.5-flash-lite) - Research, triage & first drafts
  2. Co-worker (gemini-3.8-flash)      - Engineering, scripting & execution
  3. Employee  (gemini-4-hydrogen)        - Architecture, QA & sign-off
"""

from dataclasses import dataclass, field
import os
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel
from supabase import Client, create_client


def get_supabase() -> Optional[Client]:
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_KEY")
    if not url or not key:
        return None
    return create_client(url, key)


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

    def has_key(self) -> bool:
        return bool(os.getenv(self.api_key_env) or os.getenv("GEMINI_API_KEY"))

    def get_client(self) -> genai.Client:
        api_key = os.getenv(self.api_key_env) or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=500,
                detail=f"Missing API key. Set {self.api_key_env} or GEMINI_API_KEY.",
            )
        return genai.Client(api_key=api_key)

    def get_history(self, sb: Optional[Client]) -> list[dict[str, str]]:
        if sb is not None:
            try:
                res = (
                    sb.table("agent_runs")
                    .select("task_or_goal, output")
                    .eq("agent_id", self.id)
                    .eq("run_type", "single")
                    .order("created_at", desc=True)
                    .limit(4)
                    .execute()
                )
                rows = list(reversed(res.data or []))
                return [{"task": r["task_or_goal"], "output": r["output"]} for r in rows if r.get("output")]
            except Exception:
                return []
        return self._fallback_history[-4:]

    def run(self, task: str, keep_memory: bool = True, sb: Optional[Client] = None) -> str:
        client = self.get_client()
        contents: list[Any] = []

        if keep_memory:
            for turn in self.get_history(sb):
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=turn["task"])]))
                contents.append(types.Content(role="model", parts=[types.Part.from_text(text=turn["output"])]))

        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=task)]))

        response = client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=self.system_instruction,
                temperature=self.temperature,
                max_output_tokens=2048,
                thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
            ),
        )
        text = response.text or ""
        if keep_memory and sb is None:
            self._fallback_history.append({"task": task, "output": text})
        return text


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
            "You are an efficient AI Intern. Your job is fast research synthesis, "
            "summarizing notes, triaging incoming requests, and producing clean first drafts "
            "(emails, checklists, docs). Keep outputs concise, structured in bullet points, "
            "and flag any missing information clearly for review."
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
            "You are a reliable AI Co-worker and software/operations peer. You write clean, "
            "production-ready code, transform messy data into structured schemas, debug issues, "
            "and refine drafts into actionable deliverables. Always explain trade-offs briefly "
            "and include verification steps."
        ),
    ),
    "employee": AgentConfig(
        id="employee",
        name="Employee",
        role="Architecture, QA & Autonomous Ops",
        model="gemini-4-hydrogen",
        api_key_env="GEMINI_API_KEY_EMPLOYEE",
        temperature=0.2,
        thinking_level="low",
        system_instruction=(
            "You are a senior AI Employee responsible for architecture decisions, quality "
            "assurance, risk checks, and final deliverable sign-off. Review work critically "
            "for edge cases, security, and business impact before approving or revising."
        ),
    ),
}


def route_task(task: str) -> tuple[str, str]:
    """Zero-latency deterministic router so Auto-Route never burns an extra LLM call."""
    t = task.lower()
    if any(k in t for k in ("architect", "audit", "security", "review", "qa", "risk", "strategy", "r&d", "lifecycle")):
        return "employee", "Routed to Employee (architecture / strategy / QA)."
    if any(k in t for k in ("code", "script", "python", "sql", "api", "debug", "fix", "build", "fastapi", "json")):
        return "coworker", "Routed to Co-worker (engineering / execution)."
    return "intern", "Routed to Intern (research / drafting / triage)."


app = FastAPI(title="Gemini AI Agent Team")


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {str(exc)}"},
    )


class RunRequest(BaseModel):
    mode: Literal["auto", "intern", "coworker", "employee"] = "auto"
    task: str
    keep_memory: bool = True


class PipelineLogRequest(BaseModel):
    goal: str
    stages: list[dict[str, str]]


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    sb = get_supabase()
    sb_ok = False
    if sb is not None:
        try:
            sb.table("agent_runs").select("id").limit(1).execute()
            sb_ok = True
        except Exception:
            sb_ok = False

    return {
        "supabase_connected": sb_ok,
        "agents": [
            {
                "id": a.id,
                "name": a.name,
                "role": a.role,
                "model": a.model,
                "key_configured": a.has_key(),
            }
            for a in TEAM.values()
        ],
    }


@app.get("/api/history")
def get_history():
    sb = get_supabase()
    if sb is None:
        return {"runs": []}
    try:
        res = (
            sb.table("agent_runs")
            .select("*")
            .order("created_at", desc=True)
            .limit(25)
            .execute()
        )
        return {"runs": res.data or []}
    except Exception as exc:
        return {"runs": [], "warning": str(exc)}


@app.post("/api/run")
def run_agent(req: RunRequest):
    task = req.task.strip()
    if not task:
        raise HTTPException(status_code=400, detail="Task cannot be empty.")

    sb = get_supabase()
    reason = "Direct assignment"
    if req.mode == "auto":
        role_id, reason = route_task(task)
    else:
        role_id = req.mode

    agent = TEAM[role_id]
    output = agent.run(task, keep_memory=req.keep_memory, sb=sb)

    if sb is not None and req.keep_memory:
        try:
            sb.table("agent_runs").insert(
                {
                    "run_type": "single",
                    "mode": req.mode,
                    "task_or_goal": task,
                    "agent_id": agent.id,
                    "agent_name": agent.name,
                    "model": agent.model,
                    "routing_reason": reason,
                    "output": output,
                }
            ).execute()
        except Exception as exc:
            reason = f"{reason} (DB log skipped: {exc})"

    return {
        "agent_id": agent.id,
        "agent_name": agent.name,
        "model": agent.model,
        "routing_reason": reason,
        "output": output,
    }


@app.post("/api/pipeline/log")
def log_pipeline(req: PipelineLogRequest):
    sb = get_supabase()
    if sb is not None:
        try:
            sb.table("agent_runs").insert(
                {
                    "run_type": "pipeline",
                    "mode": "pipeline",
                    "task_or_goal": req.goal,
                    "stages": req.stages,
                }
            ).execute()
        except Exception:
            pass
    return {"status": "ok"}


@app.post("/api/reset")
def reset_memory():
    for agent in TEAM.values():
        agent._fallback_history.clear()
    return {"status": "ok", "message": "In-memory session cleared."}


HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Gemini AI Agent Team</title>
  <style>
    :root {
      --bg: #0f1117; --card: #171a23; --border: #282d3c;
      --text: #e6e8ef; --muted: #9aa0b2; --accent: #4f8cff;
      --accent-soft: rgba(79, 140, 255, 0.14); --ok: #3ddc97; --warn: #ffb84d;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
    .wrap { max-width: 1040px; margin: 0 auto; padding: 28px 20px 60px; }
    header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 20px; }
    h1 { font-size: 1.4rem; margin: 0; }
    .sub { color: var(--muted); font-size: 0.9rem; margin: 4px 0 0; }
    .header-actions { display: flex; gap: 10px; align-items: center; }
    .pill { font-size: 0.78rem; padding: 5px 10px; border-radius: 999px; border: 1px solid var(--border); color: var(--muted); }
    .pill.ok { border-color: rgba(61, 220, 151, 0.4); color: var(--ok); }
    .btn-ghost { background: transparent; color: var(--muted); border: 1px solid var(--border); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 0.85rem; }
    .btn-ghost:hover { color: var(--text); border-color: var(--muted); }
    .agents { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 20px; }
    .agent-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
    .agent-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }
    .agent-name { font-weight: 600; font-size: 1rem; }
    .badge { font-size: 0.72rem; padding: 2px 8px; border-radius: 999px; background: var(--accent-soft); color: var(--accent); font-family: ui-monospace, monospace; }
    .status-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; }
    .dot-ok { background: var(--ok); }
    .dot-warn { background: var(--warn); }
    .composer { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 24px; }
    .controls { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }
    select, button.primary { padding: 9px 14px; border-radius: 8px; font-size: 0.9rem; border: 1px solid var(--border); }
    select { background: var(--bg); color: var(--text); }
    button.primary { background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600; cursor: pointer; }
    button.primary:disabled { opacity: 0.55; cursor: not-allowed; }
    textarea { width: 100%; min-height: 92px; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 12px; font: inherit; resize: vertical; }
    .row-end { display: flex; justify-content: space-between; align-items: center; margin-top: 10px; gap: 10px; }
    .hint { color: var(--muted); font-size: 0.82rem; }
    .output-section { display: flex; flex-direction: column; gap: 14px; }
    .result-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
    .result-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; gap: 8px; flex-wrap: wrap; }
    .result-body { white-space: pre-wrap; font-size: 0.92rem; background: var(--bg); padding: 12px 14px; border-radius: 8px; border: 1px solid var(--border); overflow-x: auto; }
    .tabs { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
    .tab { background: var(--bg); color: var(--muted); border: 1px solid var(--border); padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 0.85rem; }
    .tab.active { background: var(--accent-soft); color: var(--accent); border-color: var(--accent); }
    .error { color: #ff6b6b; font-size: 0.9rem; margin-top: 8px; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Gemini AI Agent Team</h1>
        <p class="sub">Vercel + Supabase backed Intern &rarr; Co-worker &rarr; Employee workspace.</p>
      </div>
      <div class="header-actions">
        <span class="pill" id="dbBadge">Checking Supabase...</span>
        <button class="btn-ghost" onclick="resetMemory()">Reset Agent Memory</button>
      </div>
    </header>

    <div class="agents" id="agentGrid"></div>

    <div class="composer">
      <div class="controls">
        <label for="mode" class="hint">Dispatch mode:</label>
        <select id="mode">
          <option value="auto">Auto-Route (Instant)</option>
          <option value="pipeline">Full Pipeline (Intern &rarr; Co-worker &rarr; Employee)</option>
          <option value="intern">Direct: Intern (Draft &amp; Triage)</option>
          <option value="coworker">Direct: Co-worker (Code &amp; Ops)</option>
          <option value="employee">Direct: Employee (Architecture &amp; QA)</option>
        </select>
        <label class="hint"><input type="checkbox" id="keepMemory" checked /> Keep multi-turn memory</label>
      </div>
      <textarea id="taskInput" placeholder="Describe a task or goal..."></textarea>
      <div class="row-end">
        <span class="hint" id="statusText">Ready</span>
        <button class="primary" id="runBtn" onclick="submitTask()">Run Task</button>
      </div>
      <div class="error" id="errorBox"></div>
    </div>

    <div class="output-section" id="outputSection"></div>
  </div>

  <script>
    async function parseJsonSafe(res) {
      const text = await res.text();
      try {
        return JSON.parse(text);
      } catch {
        throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`);
      }
    }

    async function callSingle(mode, task, keepMemory) {
      const res = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode, task, keep_memory: keepMemory })
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) throw new Error(data.detail || 'Request failed');
      return data;
    }

    async function loadHealth() {
      const res = await fetch('/api/health');
      const data = await parseJsonSafe(res);
      const dbBadge = document.getElementById('dbBadge');
      dbBadge.textContent = data.supabase_connected ? 'Supabase: Connected' : 'Supabase: Not configured';
      dbBadge.className = data.supabase_connected ? 'pill ok' : 'pill';

      const grid = document.getElementById('agentGrid');
      grid.innerHTML = data.agents.map(a => `
        <div class="agent-card">
          <div class="agent-top">
            <span class="agent-name"><span class="status-dot ${a.key_configured ? 'dot-ok' : 'dot-warn'}"></span>${a.name}</span>
            <span class="badge">${a.model}</span>
          </div>
          <div class="hint">${a.role}</div>
        </div>
      `).join('');
    }

    async function loadHistory() {
      const res = await fetch('/api/history');
      const data = await parseJsonSafe(res);
      const out = document.getElementById('outputSection');
      out.innerHTML = '';
      (data.runs || []).slice().reverse().forEach(r => {
        if (r.run_type === 'pipeline' && r.stages) {
          renderPipeline(r.task_or_goal, r.stages);
        } else {
          renderSingle(r.task_or_goal, {
            agent_name: r.agent_name,
            model: r.model,
            routing_reason: r.routing_reason || '',
            output: r.output || ''
          });
        }
      });
    }

    async function resetMemory() {
      await fetch('/api/reset', { method: 'POST' });
      document.getElementById('statusText').textContent = 'Agent memory cleared.';
      loadHealth();
    }

    async function submitTask() {
      const mode = document.getElementById('mode').value;
      const task = document.getElementById('taskInput').value.trim();
      const keepMemory = document.getElementById('keepMemory').checked;
      const btn = document.getElementById('runBtn');
      const status = document.getElementById('statusText');
      const err = document.getElementById('errorBox');
      err.textContent = '';

      if (!task) { err.textContent = 'Please enter a task first.'; return; }

      btn.disabled = true;

      try {
        if (mode === 'pipeline') {
          status.textContent = 'Stage 1/3: Intern drafting...';
          const d1 = await callSingle('intern', `Create a concise first draft and checklist for this goal:\\n${task}`, false);

          status.textContent = 'Stage 2/3: Co-worker building...';
          const d2 = await callSingle('coworker', `Goal: ${task}\\n\\nIntern draft:\\n${d1.output}\\n\\nRefine into a concrete implementation or action plan.`, false);

          status.textContent = 'Stage 3/3: Employee QA...';
          const d3 = await callSingle('employee', `Goal: ${task}\\n\\nCo-worker output:\\n${d2.output}\\n\\nPerform a final QA check: fix gaps or risks and present the final output.`, false);

          const stages = [
            { agent: 'Intern', model: d1.model, label: '1. Draft', output: d1.output },
            { agent: 'Co-worker', model: d2.model, label: '2. Build', output: d2.output },
            { agent: 'Employee', model: d3.model, label: '3. Final QA', output: d3.output }
          ];
          renderPipeline(task, stages);
          await fetch('/api/pipeline/log', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ goal: task, stages })
          });
        } else {
          status.textContent = 'Running agent...';
          const data = await callSingle(mode, task, keepMemory);
          renderSingle(task, data);
        }
        status.textContent = 'Completed';
        loadHealth();
      } catch (e) {
        err.textContent = e.message;
        status.textContent = 'Error';
      } finally {
        btn.disabled = false;
      }
    }

    function escapeHtml(str) {
      return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }

    function renderSingle(task, data) {
      const out = document.getElementById('outputSection');
      const card = document.createElement('div');
      card.className = 'result-card';
      card.innerHTML = `
        <div class="result-head">
          <div><strong>${escapeHtml(data.agent_name)}</strong> <span class="badge">${escapeHtml(data.model)}</span></div>
          <span class="hint">${escapeHtml(data.routing_reason)}</span>
        </div>
        <div class="hint" style="margin-bottom:8px;">Task: ${escapeHtml(task)}</div>
        <div class="result-body">${escapeHtml(data.output)}</div>
      `;
      out.prepend(card);
    }

    function renderPipeline(goal, stages) {
      const out = document.getElementById('outputSection');
      const card = document.createElement('div');
      card.className = 'result-card';
      const id = 'pipe_' + Math.random().toString(36).slice(2);
      card.innerHTML = `
        <div class="result-head">
          <div><strong>3-Stage Pipeline</strong> <span class="badge">Intern &rarr; Co-worker &rarr; Employee</span></div>
        </div>
        <div class="hint" style="margin-bottom:10px;">Goal: ${escapeHtml(goal)}</div>
        <div class="tabs">
          ${stages.map((s, i) => `<button class="tab ${i === 2 ? 'active' : ''}" onclick="switchTab(${i}, this)">${escapeHtml(s.label)} (${escapeHtml(s.agent)})</button>`).join('')}
        </div>
        ${stages.map((s, i) => `<div id="${id}_${i}" class="result-body" style="display:${i === 2 ? 'block' : 'none'}">${escapeHtml(s.output)}</div>`).join('')}
      `;
      out.prepend(card);
    }

    function switchTab(idx, btn) {
      const parent = btn.closest('.result-card');
      parent.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      btn.classList.add('active');
      parent.querySelectorAll('.result-body').forEach((b, i) => {
        b.style.display = i === idx ? 'block' : 'none';
      });
    }

    loadHealth();
    loadHistory();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_UI


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)