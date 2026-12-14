"""Lightweight HTTPS client for Supabase Auth (GoTrue) and PostgREST with connection pooling."""

from __future__ import annotations

import threading
from typing import Any

import httpx

from src.utils.exceptions import AuthenticationError, StorageError


class SupabaseClient:
    """HTTP client communicating with Supabase Auth and REST endpoints."""

    def __init__(self, url: str, api_key: str, timeout: float = 15.0) -> None:
        self.base_url = url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._local = threading.local()

    def _client(self) -> httpx.Client:
        """Return a thread-local persistent httpx.Client to reuse TLS connections."""
        client = getattr(self._local, "client", None)
        if client is None or client.is_closed:
            client = httpx.Client(timeout=self.timeout)
            self._local.client = client
        return client

    def _headers(self, access_token: str | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "apikey": self.api_key,
            "Content-Type": "application/json",
        }
        if access_token:
            headers["Authorization"] = f"Bearer {access_token}"
        if extra:
            headers.update(extra)
        return headers

    @staticmethod
    def _extract_error(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text or f"HTTP {response.status_code}"
        for key in ("msg", "message", "error_description", "error", "hint"):
            if key in payload and payload[key]:
                return str(payload[key])
        return str(payload)

    # ------------------------------------------------------------------
    # Authentication (GoTrue /auth/v1)
    # ------------------------------------------------------------------
    def sign_up(self, email: str, password: str, display_name: str = "") -> dict[str, Any]:
        """Register a new user account with email and password."""
        try:
            resp = self._client().post(
                f"{self.base_url}/auth/v1/signup",
                headers=self._headers(),
                json={
                    "email": email,
                    "password": password,
                    "data": {"display_name": display_name} if display_name else {},
                },
            )
        except httpx.HTTPError as exc:
            raise AuthenticationError(f"Network error contacting Supabase Auth: {exc}") from exc

        if resp.status_code >= 400:
            raise AuthenticationError(self._extract_error(resp))
        return resp.json()

    def sign_in_with_password(self, email: str, password: str) -> dict[str, Any]:
        """Sign in with email and password and return token + user payload."""
        try:
            resp = self._client().post(
                f"{self.base_url}/auth/v1/token?grant_type=password",
                headers=self._headers(),
                json={"email": email, "password": password},
            )
        except httpx.HTTPError as exc:
            raise AuthenticationError(f"Network error contacting Supabase Auth: {exc}") from exc

        if resp.status_code >= 400:
            raise AuthenticationError(self._extract_error(resp))
        return resp.json()

    def sign_out(self, access_token: str) -> None:
        """Invalidate the active Supabase Auth session."""
        if not access_token:
            return
        try:
            self._client().post(
                f"{self.base_url}/auth/v1/logout",
                headers=self._headers(access_token),
            )
        except httpx.HTTPError:
            pass

    # ------------------------------------------------------------------
    # PostgREST Data API (/rest/v1)
    # ------------------------------------------------------------------
    def select(
        self,
        table: str,
        access_token: str,
        params: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Query rows from a public table using the caller's JWT (RLS enforced)."""
        try:
            resp = self._client().get(
                f"{self.base_url}/rest/v1/{table}",
                headers=self._headers(access_token),
                params=params or {},
            )
        except httpx.HTTPError as exc:
            raise StorageError(f"Supabase REST query error: {exc}") from exc

        if resp.status_code >= 400:
            raise StorageError(f"Supabase SELECT {table} failed: {self._extract_error(resp)}")
        return list(resp.json())

    def upsert(
        self,
        table: str,
        access_token: str,
        rows: list[dict[str, Any]],
        on_conflict: str = "id",
    ) -> list[dict[str, Any]]:
        """Insert or merge rows into Supabase table via PostgREST."""
        if not rows:
            return []
        try:
            resp = self._client().post(
                f"{self.base_url}/rest/v1/{table}",
                headers=self._headers(
                    access_token,
                    {
                        "Prefer": "resolution=merge-duplicates,return=representation",
                    },
                ),
                params={"on_conflict": on_conflict},
                json=rows,
            )
        except httpx.HTTPError as exc:
            raise StorageError(f"Supabase REST upsert error: {exc}") from exc

        if resp.status_code >= 400:
            raise StorageError(f"Supabase UPSERT {table} failed: {self._extract_error(resp)}")
        return list(resp.json())
