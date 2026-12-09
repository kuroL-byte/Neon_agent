-- Run this in your Supabase SQL Editor (safe to run on top of v1 tables)

create table if not exists public.agent_sessions (
  agent_id text primary key,
  previous_interaction_id text,
  updated_at timestamptz not null default now()
);

create table if not exists public.agent_runs (
  id uuid primary key default gen_random_uuid(),
  run_type text not null check (run_type in ('single', 'pipeline')),
  mode text not null,
  task_or_goal text not null,
  agent_id text,
  agent_name text,
  model text,
  routing_reason text,
  output text,
  code_output text,
  tokens_used integer,
  stages jsonb,
  created_at timestamptz not null default now()
);

alter table public.agent_runs
  add column if not exists code_output text,
  add column if not exists tokens_used integer;

create index if not exists idx_agent_runs_created_at
  on public.agent_runs (created_at desc);

create index if not exists idx_agent_runs_agent_created
  on public.agent_runs (agent_id, run_type, created_at desc);

-- Persistent personal context & project specs injected into all agents
create table if not exists public.agent_memories (
  id uuid primary key default gen_random_uuid(),
  title text not null,
  content text not null,
  active boolean not null default true,
  created_at timestamptz not null default now()
);

create index if not exists idx_agent_memories_active_created
  on public.agent_memories (active, created_at asc);

-- Async job queue for long-running tasks & background worker execution
create table if not exists public.agent_jobs (
  id uuid primary key default gen_random_uuid(),
  mode text not null default 'auto',
  task text not null,
  run_code boolean not null default false,
  notify_email boolean not null default false,
  notify_whatsapp boolean not null default false,
  status text not null default 'queued' check (status in ('queued', 'running', 'done', 'error')),
  agent_name text,
  model text,
  output text,
  code_output text,
  error text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_agent_jobs_status_created
  on public.agent_jobs (status, created_at asc);
