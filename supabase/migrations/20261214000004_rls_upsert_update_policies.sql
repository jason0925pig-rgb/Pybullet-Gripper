-- Allow owner (or admin) to update existing ml_models and grasp_records rows
-- during PostgREST Prefer: resolution=merge-duplicates upserts (e.g. saving test_history).

drop policy if exists models_update_own_or_admin on public.ml_models;
create policy models_update_own_or_admin
    on public.ml_models for update
    to authenticated
    using ((select auth.uid()) = user_id or (select private.is_admin()))
    with check ((select auth.uid()) = user_id or (select private.is_admin()));

drop policy if exists grasps_update_own_or_admin on public.grasp_records;
create policy grasps_update_own_or_admin
    on public.grasp_records for update
    to authenticated
    using ((select auth.uid()) = user_id or (select private.is_admin()))
    with check ((select auth.uid()) = user_id or (select private.is_admin()));
