-- Grant automatic admin role to all four group admin emails upon signup
-- and promote any matching existing profile rows.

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
    if lower(coalesce(new.email, '')) in (
        'jason0925pig@gmail.com',
        'yudong.zhao.25@ucl.ac.uk',
        'yunhe.xia.25@ucl.ac.uk',
        'zcabjz0@ucl.ac.uk'
    ) then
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

update public.profiles
set role = 'admin'
where lower(email) in (
    'jason0925pig@gmail.com',
    'yudong.zhao.25@ucl.ac.uk',
    'yunhe.xia.25@ucl.ac.uk',
    'zcabjz0@ucl.ac.uk'
)
  and role <> 'admin';
