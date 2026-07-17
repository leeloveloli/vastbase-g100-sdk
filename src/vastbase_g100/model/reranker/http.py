from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vastbase_g100.errors import VastbaseFeatureError, VastbaseValidationError
from vastbase_g100.model._http import JsonTransport, auth_headers, join_url, post_json
from vastbase_g100.model.base import BaseRerankFunction, RerankResult


class HTTPRerankFunction(BaseRerankFunction):
    def __init__(
        self,
        endpoint: str,
        *,
        provider: str = "tei",
        model_name: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
        headers: Mapping[str, str] | None = None,
        transport: JsonTransport | None = None,
        raw_scores: bool = False,
        **kwargs: Any,
    ) -> None:
        self.endpoint = endpoint
        self.provider = provider.lower()
        self.model_name = model_name
        self.timeout = timeout
        self.headers = auth_headers(api_key, headers)
        self.transport = transport or post_json
        self.raw_scores = raw_scores
        self.extra = dict(kwargs)

    def __call__(self, query: str, documents: list[str], top_k: int = 5) -> list[RerankResult]:
        if not isinstance(query, str) or not query:
            raise VastbaseValidationError("rerank query must be a non-empty string")
        if top_k < 1:
            raise VastbaseValidationError("top_k must be positive")
        if any(not isinstance(document, str) for document in documents):
            raise VastbaseValidationError("rerank documents must be strings")
        if self.provider == "tei":
            url = self.endpoint if self.endpoint.rstrip("/").endswith("/rerank") else join_url(self.endpoint, "rerank")
            payload: dict[str, Any] = {"query": query, "texts": documents, "raw_scores": self.raw_scores, **self.extra}
        elif self.provider in {"vllm", "openai"}:
            base = self.endpoint.rstrip("/")
            if base.endswith("/rerank"):
                url = self.endpoint
            elif base.endswith("/v1"):
                url = join_url(self.endpoint, "rerank")
            else:
                url = join_url(self.endpoint, "v1/rerank")
            payload = {"query": query, "documents": documents, **self.extra}
            if self.model_name:
                payload["model"] = self.model_name
        else:
            raise VastbaseFeatureError(f"unsupported rerank provider {self.provider!r}")
        response = self.transport(url, payload, self.headers, self.timeout)
        return self._parse_results(response, documents, top_k)

    def _parse_results(
        self,
        response: Mapping[str, Any] | list[Any],
        documents: list[str],
        top_k: int,
    ) -> list[RerankResult]:
        items: list[Any]
        if isinstance(response, list):
            items = response
        elif isinstance(response, Mapping):
            raw = response.get("results", response.get("data", response.get("rankings", [])))
            if not isinstance(raw, list):
                raise VastbaseFeatureError("rerank endpoint response must contain a result list")
            items = raw
        else:
            raise VastbaseFeatureError("rerank endpoint returned an unsupported JSON payload")

        results: list[RerankResult] = []
        for fallback_index, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            index = item.get("index", item.get("corpus_id", item.get("document_index", fallback_index)))
            score = item.get("score", item.get("relevance_score", item.get("similarity", item.get("logit", 0.0))))
            try:
                resolved_index = int(index)
            except (TypeError, ValueError) as exc:
                raise VastbaseFeatureError("rerank result index must be an integer") from exc
            if resolved_index < 0 or resolved_index >= len(documents):
                continue
            text = item.get("text")
            if text is None and isinstance(item.get("document"), Mapping):
                text = item["document"].get("text")
            if text is None:
                text = documents[resolved_index]
            results.append(RerankResult(text=str(text), score=float(score), index=resolved_index))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]


class TEIRerankFunction(HTTPRerankFunction):
    def __init__(self, endpoint: str, **kwargs: Any) -> None:
        super().__init__(endpoint, provider="tei", **kwargs)


class VLLMRerankFunction(HTTPRerankFunction):
    def __init__(self, endpoint: str, **kwargs: Any) -> None:
        super().__init__(endpoint, provider="vllm", **kwargs)
