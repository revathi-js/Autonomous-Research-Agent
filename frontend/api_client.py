"""HTTP client used by the Streamlit frontend to talk to the FastAPI backend."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()


class APIError(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _error_detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text
    detail = body.get("detail", response.text)
    if body.get("errors"):
        detail = f"{detail}: " + "; ".join(e.get("msg", "") for e in body["errors"])
    return str(detail)


class APIClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, timeout: float = 60) -> None:
        self.base_url = (base_url or os.getenv("API_BASE_URL") or "http://127.0.0.1:8000").rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        key = api_key if api_key is not None else os.getenv("APP_API_KEY", "")
        if key:
            self.session.headers["X-API-Key"] = key

    def _request(
        self, method: str, path: str, *, timeout: float | None = None, ok_statuses: tuple[int, ...] = (), **kwargs: Any
    ) -> requests.Response:
        try:
            response = self.session.request(method, f"{self.base_url}{path}", timeout=timeout or self.timeout, **kwargs)
        except requests.ConnectionError as exc:
            raise APIError(0, "The research service is not reachable. Please make sure it is running.") from exc
        except requests.Timeout as exc:
            raise APIError(0, "The research service did not respond in time. Please try again.") from exc
        if response.status_code >= 400 and response.status_code not in ok_statuses:
            raise APIError(response.status_code, _error_detail(response))
        return response

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._request(method, path, **kwargs)
        return response.json() if response.content else None

    # ------------------------------ status ------------------------------ #
    def health(self) -> dict:
        # Generous timeout: free hosts (e.g. Render) take up to about a minute to wake from sleep.
        return self._json("GET", "/api/health", timeout=90)

    # ----------------------------- documents ---------------------------- #
    def list_documents(self, search: str | None = None) -> list[dict]:
        return self._json("GET", "/api/documents", params={"search": search} if search else None)["items"]

    def upload_document(self, filename: str, content: bytes) -> tuple[dict, bool]:
        """Return (document, duplicate). A 409 means the same content was already uploaded."""
        response = self._request(
            "POST", "/api/documents/upload", files={"file": (filename, content)}, timeout=300, ok_statuses=(409,)
        )
        return response.json().get("document", {}), response.status_code == 409

    def delete_document(self, document_id: int) -> None:
        self._request("DELETE", f"/api/documents/{document_id}")

    # ------------------------------ research ---------------------------- #
    def start_research(self, question: str, mode: str, document_ids: list[int] | None, web_enabled: bool) -> dict:
        payload = {"question": question, "mode": mode, "document_ids": document_ids or None, "web_enabled": web_enabled}
        return self._json("POST", "/api/research/start", json=payload)

    def list_sessions(self, limit: int = 50) -> list[dict]:
        return self._json("GET", "/api/research", params={"type": "research", "limit": limit})

    def get_session(self, session_id: int) -> dict:
        return self._json("GET", f"/api/research/{session_id}")

    def delete_session(self, session_id: int) -> None:
        self._request("DELETE", f"/api/research/{session_id}")

    def stream_events(self, session_id: int) -> Iterator[tuple[str, dict]]:
        """Yield (event, data) pairs from the Server-Sent Events progress stream."""
        try:
            with self.session.get(
                f"{self.base_url}/api/research/{session_id}/events", stream=True, timeout=(5, 120)
            ) as response:
                if response.status_code >= 400:
                    raise APIError(response.status_code, _error_detail(response))
                event = "message"
                for raw in response.iter_lines(decode_unicode=True):
                    line = (raw or "").strip()
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        try:
                            yield event, json.loads(line[5:].strip())
                        except json.JSONDecodeError:
                            continue
                    elif not line:
                        event = "message"
        except requests.RequestException as exc:
            raise APIError(0, "Lost connection to the research service.") from exc

    # ------------------------------ reports ----------------------------- #
    def get_report(self, report_id: int) -> dict:
        return self._json("GET", f"/api/reports/{report_id}")

    def download_report(self, report_id: int, fmt: str = "md") -> bytes:
        return self._request("GET", f"/api/reports/{report_id}/download", params={"format": fmt}, timeout=120).content

    # -------------------------------- chat ------------------------------ #
    def chat(self, message: str, session_id: int | None, document_ids: list[int] | None) -> dict:
        payload = {"message": message, "session_id": session_id, "document_ids": document_ids or None}
        return self._json("POST", "/api/chat", json=payload, timeout=300)

    def chat_sessions(self) -> list[dict]:
        return self._json("GET", "/api/chat/sessions")

    def chat_history(self, session_id: int) -> dict:
        return self._json("GET", f"/api/chat/{session_id}/history")

    def clear_history(self, session_id: int) -> None:
        self._request("DELETE", f"/api/chat/{session_id}/history")
