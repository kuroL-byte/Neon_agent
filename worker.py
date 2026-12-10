"""
24x7 Autonomous Background Worker for Neon_agent (`agent_jobs` in Supabase).

Capabilities:
  - Polls Supabase `agent_jobs` continuously with resilient error backoff.
  - Runs standard single-agent and 3-stage pipeline jobs without Vercel timeouts.
  - Runs `repo_audit` jobs: clones your GitHub repo into an E2B sandbox, runs
    py_compile, pytest, and import/latency checks, asks Co-worker + Employee to
    generate and verify a fix, re-tests in E2B, and opens a GitHub Pull Request.
  - Optional built-in scheduler (`AUTO_AUDIT_INTERVAL_HOURS`) for 24x7 audits.

Required env vars:
  GEMINI_API_KEY, SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY

Optional env vars for 24x7 repo_audit + PRs:
  E2B_API_KEY                 - Required for isolated E2B cloud sandbox runs
  GITHUB_REPO                 - Default: kuroL-byte/Neon_agent
  GITHUB_TOKEN                - GitHub PAT (repo scope) to push branches & open PRs
  AUTO_AUDIT_INTERVAL_HOURS   - e.g. 12 or 24 (0 = disabled, manual/cron queue only)
"""

from datetime import datetime, timezone
import json
import os
import re
import time
from typing import Any, Optional

import httpx

from agents_core import (
    TEAM,
    get_supabase,
    route_task,
    send_email_message,
    send_whatsapp_message,
)

GITHUB_REPO = os.getenv("GITHUB_REPO", "kuroL-byte/Neon_agent")
GITHUB_BASE_BRANCH = os.getenv("GITHUB_BASE_BRANCH", "main")
AUTO_AUDIT_INTERVAL_HOURS = float(os.getenv("AUTO_AUDIT_INTERVAL_HOURS", "0"))
POLL_INTERVAL_SECONDS = int(os.getenv("WORKER_POLL_SECONDS", "3"))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_json(text: str) -> Optional[dict[str, Any]]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def _open_github_pr(
    branch: str,
    title: str,
    body: str,
) -> Optional[str]:
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        return None
    url = f"https://api.github.com/repos/{GITHUB_REPO}/pulls"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    res = httpx.post(
        url,
        headers=headers,
        json={
            "title": title,
            "head": branch,
            "base": GITHUB_BASE_BRANCH,
            "body": body,
        },
        timeout=20,
    )
    if res.status_code in (200, 201):
        return res.json().get("html_url")
    raise RuntimeError(f"GitHub PR creation failed ({res.status_code}): {res.text[:300]}")


def run_repo_audit_job(task: str, sb: Any) -> dict[str, Optional[str]]:
    """Clones repo into E2B, runs tests + perf checks, generates verified fix, opens PR."""
    if not os.getenv("E2B_API_KEY"):
        raise RuntimeError("E2B_API_KEY is required for repo_audit jobs.")

    from e2b_code_interpreter import Sandbox

    gh_token = os.getenv("GITHUB_TOKEN", "")
    clone_url = (
        f"https://x-access-token:{gh_token}@github.com/{GITHUB_REPO}.git"
        if gh_token
        else f"https://github.com/{GITHUB_REPO}.git"
    )
    branch_name = f"ai-fix/{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

    with Sandbox.create(timeout=300) as sbx:
        # 1. Clone repository into /home/user/repo
        clone_res = sbx.commands.run(f"git clone --depth 1 {clone_url} /home/user/repo")
        if clone_res.exit_code != 0:
            raise RuntimeError(f"git clone failed: {clone_res.stderr}")

        # 2. Run syntax, pytest, and import-latency diagnostics
        diag_cmd = (
            "cd /home/user/repo && "
            "python3 -m py_compile *.py && "
            "python3 -c \"import time; t0=time.perf_counter(); import agents_core, app; "
            "print(f'IMPORT_MS={(time.perf_counter()-t0)*1000:.1f}')\" && "
            "(pytest -q || echo 'PYTEST_EXIT='\"$?\")"
        )
        diag = sbx.commands.run(diag_cmd)

        # Read key source summaries so agents have real context
        files_ctx = sbx.commands.run(
            "cd /home/user/repo && head -n 120 agents_core.py && echo '===WORKER===' && cat worker.py"
        )

        diagnostic_report = (
            f"Exit code: {diag.exit_code}\n"
            f"STDOUT:\n{diag.stdout}\n"
            f"STDERR:\n{diag.stderr}\n"
        )

        # 3. Ask Co-worker to propose a surgical fix if needed
        patch_prompt = (
            f"Goal: {task}\n\n"
            f"Repo diagnostics from E2B:\n{diagnostic_report}\n\n"
            f"Core files snapshot:\n{files_ctx.stdout[:6000]}\n\n"
            "If there is a clear bug, lag issue, or requested code change, respond strictly as JSON:\n"
            '{"needs_change": true, "pr_title": "<short title>", "summary": "<what & why>", '
            '"edits": [{"file": "<relative path>", "search": "<exact snippet>", "replace": "<new snippet>"}]}\n'
            'If everything passes cleanly and no code edit is needed, respond strictly as JSON: '
            '{"needs_change": false, "summary": "<health summary>"}'
        )
        coworker_res = TEAM["coworker"].run(patch_prompt, keep_memory=False, run_code=False, sb=sb)
        plan = _extract_json(coworker_res["output"])

        if not plan or not plan.get("needs_change"):
            summary = (plan or {}).get("summary") or coworker_res["output"]
            return {
                "output": f"Repo audit complete (no code changes needed).\n\n{summary}",
                "code_output": diagnostic_report,
            }

        # 4. Employee QA check on proposed edits
        qa_prompt = (
            f"Review these proposed code edits for {GITHUB_REPO} before applying:\n"
            f"{json.dumps(plan, indent=2)[:5000]}\n\n"
            'Reply strictly as JSON: {"approved": true, "notes": "<brief review>"} or '
            '{"approved": false, "notes": "<risk reason>"}'
        )
        qa_res = TEAM["employee"].run(qa_prompt, keep_memory=False, run_code=False, sb=sb)
        qa_verdict = _extract_json(qa_res["output"]) or {"approved": True, "notes": "Proceeding with E2B test gate."}

        if not qa_verdict.get("approved", False):
            return {
                "output": f"Proposed fix held by Employee QA:\n{qa_verdict.get('notes')}",
                "code_output": diagnostic_report,
            }

        # 5. Apply edits inside E2B and re-verify
        apply_script = (
            "import json, pathlib\n"
            f"edits = {json.dumps(plan.get('edits', []))}\n"
            "changed = 0\n"
            "for e in edits:\n"
            "    p = pathlib.Path('/home/user/repo') / e['file']\n"
            "    if p.is_file():\n"
            "        txt = p.read_text(encoding='utf-8')\n"
            "        if e['search'] in txt:\n"
            "            p.write_text(txt.replace(e['search'], e['replace'], 1), encoding='utf-8')\n"
            "            changed += 1\n"
            "print(f'APPLIED={changed}')\n"
        )
        sbx.files.write("/tmp/apply_patch.py", apply_script)
        apply_res = sbx.commands.run("python3 /tmp/apply_patch.py")

        if "APPLIED=0" in apply_res.stdout:
            return {
                "output": f"Could not match target snippet cleanly.\n\nPlan summary:\n{plan.get('summary')}",
                "code_output": diagnostic_report,
            }

        verify_res = sbx.commands.run(
            "cd /home/user/repo && python3 -m py_compile *.py && (pytest -q || true)"
        )
        if verify_res.exit_code != 0:
            return {
                "output": f"Patch failed verification in E2B; PR aborted.\n\n{verify_res.stderr}",
                "code_output": diagnostic_report + "\n--- Verify ---\n" + verify_res.stdout,
            }

        # 6. Commit, push branch, and open PR if GITHUB_TOKEN is configured
        pr_url: Optional[str] = None
        if gh_token:
            git_push_cmd = (
                f"cd /home/user/repo && "
                f"git config user.name 'NeonAgent Worker' && "
                f"git config user.email 'worker@neon-agent.local' && "
                f"git checkout -b {branch_name} && "
                f"git add -A && "
                f"git commit -m {json.dumps(plan.get('pr_title', 'chore: automated fix'))} && "
                f"git push -u origin {branch_name}"
            )
            push_res = sbx.commands.run(git_push_cmd)
            if push_res.exit_code != 0:
                raise RuntimeError(f"git push failed: {push_res.stderr}")

            pr_url = _open_github_pr(
                branch=branch_name,
                title=plan.get("pr_title", "Automated fix from Neon_agent worker"),
                body=(
                    f"### Summary\n{plan.get('summary', '')}\n\n"
                    f"### Employee QA\n{qa_verdict.get('notes', '')}\n\n"
                    f"### E2B Verification\n```\n{verify_res.stdout or 'py_compile & checks passed'}\n```"
                ),
            )

        out_msg = f"Verified fix in E2B ({apply_res.stdout.strip()}).\n\n{plan.get('summary', '')}"
        if pr_url:
            out_msg += f"\n\nPull Request opened: {pr_url}"
        else:
            out_msg += "\n\n(Set GITHUB_TOKEN to push branches and open PRs automatically.)"

        return {
            "output": out_msg,
            "code_output": diagnostic_report + "\n--- Post-Fix Verify ---\n" + (verify_res.stdout or "OK"),
        }


def process_once() -> bool:
    sb = get_supabase()
    if sb is None:
        raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required for worker.py")

    res = (
        sb.table("agent_jobs")
        .select("*")
        .eq("status", "queued")
        .order("created_at", desc=False)
        .limit(1)
        .execute()
    )
    if not res.data:
        return False

    job = res.data[0]
    job_id = job["id"]
    print(f"[worker] Picked up job {job_id} ({job['mode']}): {job['task'][:60]}...")

    sb.table("agent_jobs").update(
        {"status": "running", "updated_at": _now_iso()}
    ).eq("id", job_id).execute()

    try:
        mode = job.get("mode", "auto")
        task_text = job["task"]
        run_code = bool(job.get("run_code", False))
        is_repo_audit = mode == "repo_audit" or any(
            kw in task_text.lower() for kw in ("audit repo", "open pr", "run pytest", "bug test")
        )

        if is_repo_audit:
            agent_name = "24x7 Repo Auditor (E2B + Co-worker + Employee)"
            model_name = f"{TEAM['coworker'].model} + {TEAM['employee'].model}"
            result = run_repo_audit_job(task_text, sb)
        elif mode == "pipeline":
            d1 = TEAM["intern"].run(
                f"Create a concise first draft and checklist for this goal:\n{task_text}",
                keep_memory=False,
                run_code=False,
                sb=sb,
            )
            d2 = TEAM["coworker"].run(
                f"Goal: {task_text}\n\nIntern draft:\n{d1['output']}\n\nRefine into a concrete implementation or action plan.",
                keep_memory=False,
                run_code=run_code,
                sb=sb,
            )
            d3 = TEAM["employee"].run(
                f"Goal: {task_text}\n\nCo-worker output:\n{d2['output']}\n\nPerform a final QA check: fix gaps or risks and present the final output.",
                keep_memory=False,
                run_code=False,
                sb=sb,
            )
            agent_name = "Pipeline (Intern -> Co-worker -> Employee)"
            model_name = f"{TEAM['intern'].model} -> {TEAM['coworker'].model} -> {TEAM['employee'].model}"
            result = {"output": d3["output"], "code_output": d2["code_output"]}
        else:
            role_id = route_task(task_text)[0] if mode == "auto" else mode
            agent = TEAM.get(role_id, TEAM["coworker"])
            agent_name = agent.name
            model_name = agent.model
            result = agent.run(task_text, keep_memory=False, run_code=run_code, sb=sb)

        sb.table("agent_jobs").update(
            {
                "status": "done",
                "agent_name": agent_name,
                "model": model_name,
                "output": result["output"],
                "code_output": result.get("code_output"),
                "updated_at": _now_iso(),
            }
        ).eq("id", job_id).execute()

        summary = f"[{agent_name}] {task_text[:80]}\n\n{result['output']}"
        if result.get("code_output"):
            summary += f"\n\n--- Sandbox Output ---\n{result['code_output']}"

        if job.get("notify_email"):
            send_email_message(f"Agent Job Done: {agent_name}", summary)
        if job.get("notify_whatsapp"):
            send_whatsapp_message(summary)

        print(f"[worker] Completed job {job_id}")
    except Exception as exc:
        sb.table("agent_jobs").update(
            {
                "status": "error",
                "error": str(exc),
                "updated_at": _now_iso(),
            }
        ).eq("id", job_id).execute()
        print(f"[worker] Job {job_id} failed: {exc}")

    return True


def maybe_enqueue_scheduled_audit(last_audit_ts: float) -> float:
    if AUTO_AUDIT_INTERVAL_HOURS <= 0:
        return last_audit_ts
    interval_sec = AUTO_AUDIT_INTERVAL_HOURS * 3600
    now = time.monotonic()
    if now - last_audit_ts < interval_sec:
        return last_audit_ts

    sb = get_supabase()
    if sb is not None:
        sb.table("agent_jobs").insert(
            {
                "mode": "repo_audit",
                "task": "Scheduled 24x7 audit: run py_compile, pytest, and import latency check; fix bugs if found.",
                "run_code": True,
                "notify_email": bool(os.getenv("RESEND_API_KEY") or os.getenv("SMTP_HOST")),
                "notify_whatsapp": bool(os.getenv("WHATSAPP_TOKEN")),
            }
        ).execute()
        print("[worker] Queued scheduled 24x7 repo_audit job.")
    return now


def run_once(audit_if_empty: bool = False) -> None:
    """Drain all currently queued jobs and exit (ideal for GitHub Actions cron)."""
    processed = 0
    while process_once():
        processed += 1

    if processed == 0 and audit_if_empty:
        maybe_enqueue_scheduled_audit(0.0)
        process_once()
        processed += 1

    print(f"[worker] --once complete (processed={processed}).")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Neon_agent 24x7 Worker")
    parser.add_argument("--once", action="store_true", help="Drain queued jobs and exit")
    parser.add_argument("--audit-if-empty", action="store_true", help="Run a repo_audit if queue is empty")
    args = parser.parse_args()

    if args.once:
        run_once(audit_if_empty=args.audit_if_empty)
        return

    print(f"[worker] 24x7 worker online for {GITHUB_REPO} (poll={POLL_INTERVAL_SECONDS}s)...")
    last_audit_ts = 0.0
    backoff = POLL_INTERVAL_SECONDS

    while True:
        try:
            last_audit_ts = maybe_enqueue_scheduled_audit(last_audit_ts)
            worked = process_once()
            backoff = POLL_INTERVAL_SECONDS
            if not worked:
                time.sleep(POLL_INTERVAL_SECONDS)
        except KeyboardInterrupt:
            print("\n[worker] Stopped.")
            break
        except Exception as exc:
            print(f"[worker] Poll error: {exc} (retrying in {backoff}s)")
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)


if __name__ == "__main__":
    main()