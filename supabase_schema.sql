-- Run this in your Supabase project's SQL Editor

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
  stages jsonb,
  created_at timestamptz not null default now()
);

create index if not exists idx_agent_runs_created_at
  on public.agent_runs (created_at desc);
