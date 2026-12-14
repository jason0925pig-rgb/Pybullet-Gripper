"""Authentication service supporting Supabase Auth, offline SQLite cache, and admin recovery."""

from __future__ import annotations

import hmac
import re

from src.model.database import LocalDatabase
from src.model.entities import ActivityLog, AuthSession, UserProfile, new_uuid, utc_now_iso
from src.model.supabase_client import SupabaseClient
from src.model.sync_repository import sanitize_log_details, sanitize_log_text
from src.utils.config import AppConfig
from src.utils.exceptions import AuthenticationError, PermissionDeniedError, StorageError


_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthService:
    """Handles user registration, email/password sign-in, and admin recovery."""

    def __init__(
        self,
        config: AppConfig,
        local_db: LocalDatabase,
        supabase_client: SupabaseClient | None = None,
    ) -> None:
        self.config = config
        self.local_db = local_db
        if supabase_client is not None:
            self.supabase = supabase_client
        elif config.supabase_enabled:
            self.supabase = SupabaseClient(config.supabase_url, config.supabase_key)
        else:
            self.supabase = None

    @staticmethod
    def _validate_credentials(email: str, password: str) -> tuple[str, str]:
        cleaned_email = email.strip().lower()
        if not _EMAIL_RE.match(cleaned_email):
            raise AuthenticationError("Please enter a valid email address.")
        if len(password) < 6:
            raise AuthenticationError("Password must be at least 6 characters long.")
        return cleaned_email, password

    def _fetch_or_build_profile(
        self,
        user_id: str,
        email: str,
        access_token: str,
        fallback_name: str = "",
    ) -> UserProfile:
        if self.supabase is not None and access_token:
            try:
                rows = self.supabase.select(
                    "profiles",
                    access_token,
                    params={"id": f"eq.{user_id}", "select": "id,email,display_name,role,created_at"},
                )
                if rows:
                    row = rows[0]
                    return UserProfile(
                        id=str(row["id"]),
                        email=str(row["email"]).lower(),
                        display_name=str(row.get("display_name") or fallback_name or email.split("@")[0]),
                        role=str(row.get("role") or "user"),
                        created_at=str(row.get("created_at") or utc_now_iso()),
                    )
            except StorageError:
                pass

        role = "admin" if self.config.is_admin_email(email) else "user"
        return UserProfile(
            id=user_id,
            email=email.lower(),
            display_name=fallback_name or email.split("@")[0],
            role=role,
        )

    def _record_auth_log(self, session: AuthSession, action: str, details: dict | None = None) -> None:
        payload_details = sanitize_log_details(details)
        payload_details.setdefault("level", "INFO")
        payload_details.setdefault("module", "Auth")
        log = ActivityLog(
            id=new_uuid(),
            user_id=session.user.id,
            user_email=session.user.email,
            action=action,
            details=payload_details,
        )
        synced = 0
        if self.supabase is not None and session.access_token and not session.offline:
            try:
                self.supabase.upsert(
                    "activity_logs",
                    session.access_token,
                    [
                        {
                            "id": log.id,
                            "user_id": log.user_id,
                            "user_email": log.user_email,
                            "action": log.action,
                            "details": log.details,
                            "created_at": log.created_at,
                        }
                    ],
                )
                synced = 1
            except StorageError:
                synced = 0
        self.local_db.insert_activity_log(log, synced=synced)

    def _record_auth_failure(self, email: str, stage: str, exc: Exception) -> None:
        """Persist a local sanitized auth_failed audit record without storing any secret."""
        safe_email = sanitize_log_text(email.strip().lower(), max_len=120) or "anonymous"
        log = ActivityLog(
            id=new_uuid(),
            user_id=None,
            user_email=safe_email,
            action="auth_failed",
            details={
                "level": "ERROR",
                "module": "Auth",
                "stage": stage,
                "error_type": type(exc).__name__,
                "message": sanitize_log_text(exc),
            },
        )
        try:
            self.local_db.insert_activity_log(log, synced=1)
        except Exception:
            pass

    def register(self, email: str, password: str, display_name: str = "") -> AuthSession:
        """Register a new user via Supabase Auth and cache credentials locally."""
        try:
            cleaned_email, cleaned_password = self._validate_credentials(email, password)
            if self.supabase is None:
                raise AuthenticationError(
                    "Supabase is not configured. Please check .env before registering new accounts."
                )

            clean_name = display_name.strip() or cleaned_email.split("@")[0]
            payload = self.supabase.sign_up(cleaned_email, cleaned_password, display_name=clean_name)

            user_data = payload.get("user") or {}
            user_id = str(user_data.get("id") or "")
            access_token = str(payload.get("access_token") or "")
            refresh_token = str(payload.get("refresh_token") or "")

            if not user_id:
                raise AuthenticationError("Registration did not return a valid user ID.")
            if not access_token:
                raise AuthenticationError(
                    "Account created, please confirm your email before signing in."
                )

            profile = self._fetch_or_build_profile(user_id, cleaned_email, access_token, clean_name)
            self.local_db.upsert_user(profile, password=cleaned_password)

            session = AuthSession(
                user=profile,
                access_token=access_token,
                refresh_token=refresh_token,
                offline=False,
            )
            self._record_auth_log(session, "user_registered", {"display_name": profile.display_name})
            return session
        except (AuthenticationError, PermissionDeniedError, StorageError) as exc:
            self._record_auth_failure(email, "register", exc)
            raise

    def login(self, email: str, password: str) -> AuthSession:
        """Authenticate using Supabase Auth, falling back to cached SQLite if offline."""
        try:
            cleaned_email, cleaned_password = self._validate_credentials(email, password)

            if self.supabase is not None:
                try:
                    payload = self.supabase.sign_in_with_password(cleaned_email, cleaned_password)
                    user_data = payload.get("user") or {}
                    user_id = str(user_data.get("id") or "")
                    access_token = str(payload.get("access_token") or "")
                    refresh_token = str(payload.get("refresh_token") or "")
                    meta = user_data.get("user_metadata") or {}
                    fallback_name = str(meta.get("display_name") or cleaned_email.split("@")[0])
                    profile = self._fetch_or_build_profile(
                        user_id, cleaned_email, access_token, fallback_name=fallback_name
                    )
                    self.local_db.upsert_user(profile, password=cleaned_password)
                    session = AuthSession(
                        user=profile,
                        access_token=access_token,
                        refresh_token=refresh_token,
                        offline=False,
                    )
                    self._record_auth_log(session, "user_login", {"mode": "supabase"})
                    return session
                except AuthenticationError as exc:
                    msg = str(exc)
                    if "Network error contacting Supabase Auth" not in msg:
                        raise

            # Offline fallback only when Supabase is unreachable or disabled
            cached = self.local_db.authenticate_offline(cleaned_email, cleaned_password)
            if cached is None:
                raise AuthenticationError(
                    "Offline login failed: account not cached locally or invalid credentials."
                )
            session = AuthSession(user=cached, offline=True)
            self._record_auth_log(session, "user_login", {"mode": "offline_cache"})
            return session
        except (AuthenticationError, PermissionDeniedError, StorageError) as exc:
            self._record_auth_failure(email, "login", exc)
            raise

    def login_recovery(self, admin_identifier: str, password: str) -> AuthSession:
        """Authenticate administrator recovery mode from CLI (--recovery)."""
        ident = admin_identifier.strip()
        if not ident or not password:
            exc = AuthenticationError("Admin identifier and password are required for recovery mode.")
            self._record_auth_failure(ident, "admin_recovery", exc)
            raise exc

        # 1. Explicit .env recovery override (useful if cloud is unreachable or emergency access needed)
        if (
            self.config.recovery_user
            and self.config.recovery_password
            and hmac.compare_digest(ident.lower(), self.config.recovery_user.lower())
            and hmac.compare_digest(password, self.config.recovery_password)
        ):
            email = ident if "@" in ident else self.config.admin_email
            profile = UserProfile(
                id="00000000-0000-0000-0000-000000000001",
                email=email.lower(),
                display_name="Recovery Admin",
                role="admin",
            )
            self.local_db.upsert_user(profile, password=password)
            session = AuthSession(user=profile, offline=True, recovery_mode=True)
            self._record_auth_log(session, "admin_recovery_login", {"method": "env_recovery"})
            return session

        # 2. Normal admin email authentication (online Supabase or offline cache)
        session = self.login(ident, password)
        if not session.user.is_admin:
            exc = PermissionDeniedError(
                f"Account '{session.user.email}' does not have administrator privileges."
            )
            self._record_auth_failure(session.user.email, "admin_recovery", exc)
            raise exc
        session.recovery_mode = True
        self._record_auth_log(session, "admin_recovery_login", {"method": "account_auth"})
        return session

    def logout(self, session: AuthSession | None) -> None:
        """Sign out of Supabase and log the event locally."""
        if session is None:
            return
        self._record_auth_log(session, "user_logout", {"offline": session.offline})
        if self.supabase is not None and session.access_token and not session.offline:
            self.supabase.sign_out(session.access_token)
