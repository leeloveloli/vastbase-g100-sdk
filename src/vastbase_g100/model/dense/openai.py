from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from vastbase_g100.errors import VastbaseFeatureError
from vastbase_g100.model._http import JsonTransport, auth_headers, join_url, post_json
from vastbase_g100.model.base import BaseEmbeddingFunction


class OpenAICompatibleEmbeddingFunction(BaseEmbeddingFunction):
    _KNOWN_DIMS = {
        "text-embedding-ada-002": 1536,
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
    }

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        dimensions: int | None = None,
        timeout: float = 60.0,
        headers: Mapping[str, str] | None = None,
        transport: JsonTransport | None = None,
        **kwargs: Any,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url
        self.dimensions = dimensions
        self.timeout = timeout
        self.headers = auth_headers(api_key or os.getenv("OPENAI_API_KEY"), headers)
        self.transport = transport or post_json
        self.extra = dict(kwargs)

    @property
    def dim(self) -> int | None:
        return self.dimensions or self._KNOWN_DIMS.get(self.model_name)

    def encode_documents(self, documents: list[str]) -> list[list[float]]:
        return self._encode(documents)

    def encode_queries(self, queries: list[str]) -> list[list[float]]:
        return self._encode(queries)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
            raise VastbaseFeatureError("embedding input must be a list of strings")
        payload: dict[str, Any] = {"model": self.model_name, "input": texts, **self.extra}
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions
        response = self.transport(join_url(self.base_url, "embeddings"), payload, self.headers, self.timeout)
        return self._parse_openai_embeddings(response)

    def _parse_openai_embeddings(self, response: Mapping[str, Any] | list[Any]) -> list[list[float]]:
        if not isinstance(response, Mapping) or not isinstance(response.get("data"), list):
            raise VastbaseFeatureError("embedding endpoint must return an OpenAI-compatible data list")
        data = list(response["data"])
        if all(isinstance(item, Mapping) and "index" in item for item in data):
            data.sort(key=lambda item: int(item["index"]))
        embeddings: list[list[float]] = []
        for item in data:
            if not isinstance(item, Mapping) or "embedding" not in item:
                raise VastbaseFeatureError("embedding endpoint response item must contain embedding")
            embedding = item["embedding"]
            embeddings.append([float(value) for value in embedding])
        return embeddings


class OpenAIEmbeddingFunction(OpenAICompatibleEmbeddingFunction):
    pass


class TEIEmbeddingFunction(OpenAICompatibleEmbeddingFunction):
    def __init__(
        self,
        endpoint: str,
        *,
        model_name: str = "text-embeddings-inference",
        api_key: str | None = None,
        dimensions: int | None = None,
        timeout: float = 60.0,
        headers: Mapping[str, str] | None = None,
        transport: JsonTransport | None = None,
        **kwargs: Any,
    ) -> None:
        base_url = endpoint.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = join_url(base_url, "v1")
        super().__init__(
            model_name=model_name,
            api_key=api_key,
            base_url=base_url,
            dimensions=dimensions,
            timeout=timeout,
            headers=headers,
            transport=transport,
            **kwargs,
        )
