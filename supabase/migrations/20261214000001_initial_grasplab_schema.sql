-- Initial GraspLab schema for COMP0213 OOP Coursework
-- Provides user profiles with role-based access, simulation runs, grasp records,
-- activity logs, and ML model metadata with strict Row Level Security (RLS).

create extension if not exists pgcrypto;

create schema if not exists private;
revoke all on schema private from public, anon;
grant usage on schema private to authenticated;

-- 1. User profiles linked to Supabase auth.users
create table if not exists public.profiles (
    id uuid primary key references auth.users (id) on delete cascade,
    email text not null unique,
    display_name text not null default '',
    role text not null default 'user' check (role in ('user', 'admin')),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- 2. Simulation runs
create table if not exists public.simulation_runs (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references public.profiles (id) on delete cascade,
    gripper_type text not null,
    object_type text not null,
    requested_samples integer not null check (requested_samples > 0),
    collected_samples integer not null default 0 check (collected_samples >= 0),
    success_count integer not null default 0 check (success_count >= 0),
    rejected_count integer not null default 0 check (rejected_count >= 0),
    seed integer,
    headless boolean not null default true,
    config_json jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

-- 3. Individual grasp records (relative 6D pose + arm base index + binary label)
create table if not exists public.grasp_records (
    id uuid primary key default gen_random_uuid(),
    run_id uuid references public.simulation_runs (id) on delete cascade,
    user_id uuid not null references public.profiles (id) on delete cascade,
    gripper_type text not null,
    object_type text not null,
    arm_base_index integer not null check (arm_base_index >= 0),
    x double precision not null,
    y double precision not null,
    z double precision not null,
    roll double precision not null,
    pitch double precision not null,
    yaw double precision not null,
    approach_x double precision,
    approach_y double precision,
    approach_z double precision,
    approach_roll double precision,
    approach_pitch double precision,
    approach_yaw double precision,
    success integer not null check (success in (0, 1)),
    failure_reason text not null default '',
    created_at timestamptz not null default now()
);

-- 4. User activity & system audit logs
create table if not exists public.activity_logs (
    id uuid primary key default gen_random_uuid(),
    user_id uuid references public.profiles (id) on delete set null,
    user_email text not null default '',
    action text not null,
    details jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

-- 5. ML model metadata placeholder (ready for ML pipeline integration)
create table if not exists public.ml_models (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references public.profiles (id) on delete cascade,
    model_name text not null,
    algorithm text not null,
    gripper_type text not null default 'all',
    object_type text not null default 'all',
    train_samples integer not null default 0 check (train_samples >= 0),
    validation_accuracy double precision,
    metrics_json jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

-- Indexes for query & RLS performance
create index if not exists idx_simulation_runs_user_created
    on public.simulation_runs (user_id, created_at desc);
create index if not exists idx_grasp_records_user_created
    on public.grasp_records (user_id, created_at desc);
create index if not exists idx_grasp_records_run_id
    on public.grasp_records (run_id);
create index if not exists idx_grasp_records_pair
    on public.grasp_records (gripper_type, object_type, success);
create index if not exists idx_activity_logs_user_created
    on public.activity_logs (user_id, created_at desc);
create index if not exists idx_ml_models_user_created
    on public.ml_models (user_id, created_at desc);

-- Private helper to check admin role without exposing RPC over Data API
create or replace function private.is_admin()
returns boolean
language sql
stable
security definer
set search_path = ''
as $$
    select exists (
        select 1
        from public.profiles
        where id = (select auth.uid())
          and role = 'admin'
    );
$$;

revoke all on function private.is_admin() from public, anon;
grant execute on function private.is_admin() to authenticated;

-- Auto-create profile when a new user registers via Supabase Auth
create or replace function private.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
declare
    assigned_role text;
    resolved_name text;
begin
    if lower(coalesce(new.email, '')) = 'jason0925pig@gmail.com' then
        assigned_role := 'admin';
    else
        assigned_role := 'user';
    end if;

    resolved_name := coalesce(
        nullif(trim(new.raw_user_meta_data ->> 'display_name'), ''),
        split_part(coalesce(new.email, 'user'), '@', 1)
    );

    insert into public.profiles (id, email, display_name, role)
    values (new.id, coalesce(new.email, ''), resolved_name, assigned_role)
    on conflict (id) do nothing;

    return new;
end;
$$;

revoke all on function private.handle_new_user() from public, anon, authenticated;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
    after insert on auth.users
    for each row execute function private.handle_new_user();

-- Prevent client-side privilege escalation on profiles.role
create or replace function private.guard_profile_update()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
    new.updated_at := now();
    if new.role is distinct from old.role and current_user in ('anon', 'authenticated') then
        raise exception 'Permission denied: cannot modify role from client';
    end if;
    return new;
end;
$$;

revoke all on function private.guard_profile_update() from public, anon;
grant execute on function private.guard_profile_update() to authenticated;

drop trigger if exists trg_profiles_guard_update on public.profiles;
create trigger trg_profiles_guard_update
    before update on public.profiles
    for each row execute function private.guard_profile_update();

-- Grants: only authenticated users can access tables via Data API (RLS enforced)
revoke all on public.profiles, public.simulation_runs, public.grasp_records,
    public.activity_logs, public.ml_models from anon, public;
grant select, insert, update, delete on public.profiles, public.simulation_runs,
    public.grasp_records, public.activity_logs, public.ml_models to authenticated;

-- Enable Row Level Security on every public table
alter table public.profiles enable row level security;
alter table public.simulation_runs enable row level security;
alter table public.grasp_records enable row level security;
alter table public.activity_logs enable row level security;
alter table public.ml_models enable row level security;

-- RLS Policies: profiles
create policy profiles_select_own_or_admin
    on public.profiles for select
    to authenticated
    using ((select auth.uid()) = id or (select private.is_admin()));

create policy profiles_insert_self
    on public.profiles for insert
    to authenticated
    with check ((select auth.uid()) = id and role = 'user');

create policy profiles_update_own_or_admin
    on public.profiles for update
    to authenticated
    using ((select auth.uid()) = id or (select private.is_admin()))
    with check ((select auth.uid()) = id or (select private.is_admin()));

-- RLS Policies: simulation_runs
create policy runs_select_own_or_admin
    on public.simulation_runs for select
    to authenticated
    using ((select auth.uid()) = user_id or (select private.is_admin()));

create policy runs_insert_own
    on public.simulation_runs for insert
    to authenticated
    with check ((select auth.uid()) = user_id);

create policy runs_update_own_or_admin
    on public.simulation_runs for update
    to authenticated
    using ((select auth.uid()) = user_id or (select private.is_admin()))
    with check ((select auth.uid()) = user_id or (select private.is_admin()));

create policy runs_delete_own_or_admin
    on public.simulation_runs for delete
    to authenticated
    using ((select auth.uid()) = user_id or (select private.is_admin()));

-- RLS Policies: grasp_records
create policy grasps_select_own_or_admin
    on public.grasp_records for select
    to authenticated
    using ((select auth.uid()) = user_id or (select private.is_admin()));

create policy grasps_insert_own
    on public.grasp_records for insert
    to authenticated
    with check ((select auth.uid()) = user_id);

create policy grasps_delete_own_or_admin
    on public.grasp_records for delete
    to authenticated
    using ((select auth.uid()) = user_id or (select private.is_admin()));

-- RLS Policies: activity_logs
create policy logs_select_own_or_admin
    on public.activity_logs for select
    to authenticated
    using ((select auth.uid()) = user_id or (select private.is_admin()));

create policy logs_insert_own
    on public.activity_logs for insert
    to authenticated
    with check ((select auth.uid()) = user_id);

-- RLS Policies: ml_models
create policy models_select_own_or_admin
    on public.ml_models for select
    to authenticated
    using ((select auth.uid()) = user_id or (select private.is_admin()));

create policy models_insert_own
    on public.ml_models for insert
    to authenticated
    with check ((select auth.uid()) = user_id);

create policy models_delete_own_or_admin
    on public.ml_models for delete
    to authenticated
    using ((select auth.uid()) = user_id or (select private.is_admin()));
