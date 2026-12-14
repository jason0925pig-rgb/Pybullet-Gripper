-- Allow arm_base_index = -1 when a demo_0 pose lies outside KUKA reach
-- and record explicit arm_reachable flag for 3D KUKA visualization filtering.

alter table public.grasp_records
    drop constraint if exists grasp_records_arm_base_index_check;

alter table public.grasp_records
    add constraint grasp_records_arm_base_index_check check (arm_base_index >= -1);

alter table public.grasp_records
    add column if not exists arm_reachable boolean not null default false;
