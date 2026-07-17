from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlparse

from .client import VastbaseG100Client


class MilvusClient(VastbaseG100Client):
    """Application-level MilvusClient-compatible facade for Vastbase G100.

    The facade preserves common PyMilvus input/output shapes while mapping
    supported operations to Vastbase SQL. Unsupported Milvus-only mechanisms
    still raise the explicit errors implemented by VastbaseG100Client.
    """

    def __init__(
        self,
        uri: str | None = None,
        *,
        token: str | None = None,
        user: str | None = None,
        password: str | None = None,
        db_name: str | None = None,
        database: str | None = None,
        schema: str | None = None,
        **kwargs: Any,
    ) -> None:
        if token and (user is None or password is None):
            token_user, sep, token_password = token.partition(":")
            if sep:
                user = user or token_user
                password = password or token_password
        uri = self._normalize_milvus_uri(uri, kwargs)
        super().__init__(
            uri=uri,
            user=user,
            password=password,
            database=database or db_name or "postgres",
            schema=schema,
            **kwargs,
        )

    @staticmethod
    def _normalize_milvus_uri(uri: str | None, kwargs: dict[str, Any]) -> str | None:
        if not uri:
            return uri
        parsed = urlparse(uri)
        if parsed.scheme not in {"http", "https", "tcp"} or not parsed.hostname:
            return uri
        kwargs.setdefault("host", parsed.hostname)
        if parsed.port is not None:
            kwargs.setdefault("port", parsed.port)
        return None


class AsyncMilvusClient:
    """Async facade that preserves MilvusClient method names.

    Calls execute the synchronous Vastbase client in a worker thread, so the
    public contract is awaitable without changing the core SQL implementation.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._client = MilvusClient(*args, **kwargs)

    async def __aenter__(self) -> "AsyncMilvusClient":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    @property
    def connection(self) -> Any:
        return self._client.connection

    async def close(self) -> None:
        await asyncio.to_thread(self._client.close)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._client, name)
        if not callable(attr):
            return attr

        async def async_method(*args: Any, **kwargs: Any) -> Any:
            return await asyncio.to_thread(attr, *args, **kwargs)

        return async_method
