from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any
from urllib import error, request

from vastbase_g100.errors import VastbaseFeatureError

JsonTransport = Callable[[str, Mapping[str, Any], Mapping[str, str], float], Mapping[str, Any] | list[Any]]


def join_url(base_url: str, suffix: str) -> str:
    return base_url.rstrip("/") + "/" + suffix.lstrip("/")


def post_json(
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str] | None = None,
    timeout: float = 60.0,
) -> Mapping[str, Any] | list[Any]:
    data = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **dict(headers or {})},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise VastbaseFeatureError(f"model endpoint returned HTTP {exc.code}: {detail}") from exc
    except error.URLError as exc:
        raise VastbaseFeatureError(f"model endpoint request failed: {exc}") from exc
    parsed = json.loads(body)
    if not isinstance(parsed, (dict, list)):
        raise VastbaseFeatureError("model endpoint returned an unsupported JSON payload")
    return parsed


def auth_headers(api_key: str | None, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    headers = dict(extra or {})
    if api_key:
        headers.setdefault("Authorization", f"Bearer {api_key}")
    return headers
