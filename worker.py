"""
Dedicated background worker for long-running jobs queued in Supabase (`agent_jobs`).
Run locally on your PC or on Railway / Render / Cloud Run:
  python3 worker.py
"""

from datetime import datetime, timezone
import time

from agents_core import (
    TEAM,
    get_supabase,
    route_task,
    send_email_message,
    send_whatsapp_message,
)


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
        {"status": "running", "updated_at": datetime.now(timezone.utc).isoformat()}
    ).eq("id", job_id).execute()

    try:
        mode = job.get("mode", "auto")
        run_code = bool(job.get("run_code", False))

        if mode == "pipeline":
            d1 = TEAM["intern"].run(
                f"Create a concise first draft and checklist for this goal:\n{job['task']}",
                keep_memory=False,
                run_code=False,
                sb=sb,
            )
            d2 = TEAM["coworker"].run(
                f"Goal: {job['task']}\n\nIntern draft:\n{d1['output']}\n\nRefine into a concrete implementation or action plan.",
                keep_memory=False,
                run_code=run_code,
                sb=sb,
            )
            d3 = TEAM["employee"].run(
                f"Goal: {job['task']}\n\nCo-worker output:\n{d2['output']}\n\nPerform a final QA check: fix gaps or risks and present the final output.",
                keep_memory=False,
                run_code=False,
                sb=sb,
            )
            agent_name = "Pipeline (Intern -> Co-worker -> Employee)"
            model_name = f"{TEAM['intern'].model} -> {TEAM['coworker'].model} -> {TEAM['employee'].model}"
            result = {
                "output": d3["output"],
                "code_output": d2["code_output"],
            }
        else:
            role_id = route_task(job["task"])[0] if mode == "auto" else mode
            agent = TEAM.get(role_id, TEAM["coworker"])
            agent_name = agent.name
            model_name = agent.model
            result = agent.run(
                job["task"],
                keep_memory=False,
                run_code=run_code,
                sb=sb,
            )

        sb.table("agent_jobs").update(
            {
                "status": "done",
                "agent_name": agent_name,
                "model": model_name,
                "output": result["output"],
                "code_output": result["code_output"],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        ).eq("id", job_id).execute()

        summary = f"[{agent_name}] {job['task'][:80]}\n\n{result['output']}"
        if result["code_output"]:
            summary += f"\n\n--- Code Output ---\n{result['code_output']}"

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
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        ).eq("id", job_id).execute()
        print(f"[worker] Job {job_id} failed: {exc}")

    return True


def main() -> None:
    print("[worker] Listening for queued jobs in Supabase (poll every 3s)...")
    while True:
        try:
            worked = process_once()
            if not worked:
                time.sleep(3)
        except KeyboardInterrupt:
            print("\n[worker] Stopped.")
            break
        except Exception as exc:
            print(f"[worker] Poll error: {exc}")
            time.sleep(5)


if __name__ == "__main__":
    main()
