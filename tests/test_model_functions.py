import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vastbase_g100.model.dense import OpenAIEmbeddingFunction, TEIEmbeddingFunction
from vastbase_g100.model.reranker import TEIRerankFunction, VLLMRerankFunction


class ModelFunctionTest(unittest.TestCase):
    def test_openai_embedding_function_parses_embeddings(self):
        calls = []

        def transport(url, payload, headers, timeout):
            calls.append((url, payload, headers, timeout))
            return {
                "data": [
                    {"index": 1, "embedding": [3, 4, 5]},
                    {"index": 0, "embedding": [0, 1, 2]},
                ]
            }

        fn = OpenAIEmbeddingFunction(
            model_name="text-embedding-3-small",
            api_key="test",
            dimensions=3,
            transport=transport,
        )
        self.assertEqual(fn.dim, 3)
        self.assertEqual(fn.encode_queries(["a", "b"]), [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
        url, payload, headers, _ = calls[0]
        self.assertTrue(url.endswith("/v1/embeddings"))
        self.assertEqual(payload["model"], "text-embedding-3-small")
        self.assertEqual(payload["dimensions"], 3)
        self.assertEqual(headers["Authorization"], "Bearer test")

    def test_tei_embedding_function_uses_openai_compatible_endpoint(self):
        def transport(url, payload, headers, timeout):
            self.assertEqual(url, "http://localhost:8080/v1/embeddings")
            return {"data": [{"index": 0, "embedding": [1, 2]}]}

        fn = TEIEmbeddingFunction("http://localhost:8080", transport=transport)
        self.assertEqual(fn.encode_documents(["doc"]), [[1.0, 2.0]])

    def test_tei_rerank_function_parses_results(self):
        def transport(url, payload, headers, timeout):
            self.assertEqual(url, "http://localhost:8080/rerank")
            self.assertEqual(payload["texts"], ["wrong", "right"])
            return [{"index": 1, "score": 0.95}, {"index": 0, "score": 0.1}]

        fn = TEIRerankFunction("http://localhost:8080", transport=transport)
        result = fn("query", ["wrong", "right"], top_k=1)
        self.assertEqual(result[0].index, 1)
        self.assertEqual(result[0].text, "right")
        self.assertEqual(result[0].score, 0.95)

    def test_vllm_rerank_function_uses_openai_style_payload(self):
        def transport(url, payload, headers, timeout):
            self.assertEqual(url, "http://localhost:8000/v1/rerank")
            self.assertEqual(payload["documents"], ["a", "b"])
            self.assertEqual(payload["model"], "BAAI/bge-reranker-base")
            return {"results": [{"index": 0, "relevance_score": 0.7}]}

        fn = VLLMRerankFunction(
            "http://localhost:8000",
            model_name="BAAI/bge-reranker-base",
            transport=transport,
        )
        self.assertEqual(fn("query", ["a", "b"])[0].score, 0.7)


if __name__ == "__main__":
    unittest.main()
