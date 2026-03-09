from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests

from .config import get_config


@dataclass
class ApiClient:
    base_url: str
    _access_token: Optional[str] = None

    @classmethod
    def from_config(cls) -> "ApiClient":
        cfg = get_config()
        return cls(base_url=cfg.api_base_url)

    def _headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self._access_token:
            headers["Authorization"] = f"Bearer {self._access_token}"
        return headers

    def login(self, email: str, password: str) -> requests.Response:
        resp = requests.post(
            f"{self.base_url}/auth/login",
            json={"email": email, "password": password},
            headers=self._headers(),
            timeout=10,
        )
        if resp.ok:
            data = resp.json()
            token = data.get("access_token")
            if token:
                self._access_token = token
        return resp

    def get(self, path: str, **kwargs: Any) -> requests.Response:
        return requests.get(
            f"{self.base_url}{path}",
            headers=self._headers(),
            timeout=10,
            **kwargs,
        )

    def post(self, path: str, json: Any | None = None, **kwargs: Any) -> requests.Response:
        return requests.post(
            f"{self.base_url}{path}",
            json=json,
            headers=self._headers(),
            timeout=10,
            **kwargs,
        )

