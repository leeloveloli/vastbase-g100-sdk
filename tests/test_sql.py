import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vastbase_g100.sql import (
    build_with_clause,
    metric_opclass,
    metric_operator,
    normalize_index_params,
    normalize_index_type,
    normalize_search_params,
    normalize_vector_sql_type,
    quote_ident,
    vector_literal,
)


class SqlHelpersTest(unittest.TestCase):
    def test_vector_literal(self):
        self.assertEqual(vector_literal([1, 2.5, 3], dimension=3), "[1,2.5,3]")

    def test_vector_dimension(self):
        with self.assertRaises(ValueError):
            vector_literal([1, 2], dimension=3)

    def test_quote_ident(self):
        self.assertEqual(quote_ident("zhishiku.items"), '"zhishiku"."items"')
        self.assertEqual(quote_ident('a"b'), '"a""b"')

    def test_metric_mapping(self):
        self.assertEqual(metric_operator("COSINE"), "<=>")
        self.assertEqual(metric_operator("L2"), "<->")
        self.assertEqual(metric_operator("IP"), "<#>")
        self.assertEqual(metric_opclass("COSINE"), "floatvector_cosine_ops")

    def test_native_vector_type_metric_mapping(self):
        self.assertEqual(normalize_vector_sql_type("FLOAT16_VECTOR"), "halfvector")
        self.assertEqual(normalize_vector_sql_type("SPARSE_FLOAT_VECTOR"), "sparsevector")
        self.assertEqual(metric_opclass("COSINE", vector_type="halfvector"), "halfvector_cosine_ops")
        self.assertEqual(metric_opclass("IP", vector_type="sparsevector"), "sparsevector_ip_ops")
        with self.assertRaises(ValueError):
            metric_opclass("L2", vector_type="sparsevector")

    def test_native_vector_literals(self):
        self.assertEqual(vector_literal([1, 2, 3], vector_type="int8vector"), "[1,2,3]")
        self.assertEqual(
            vector_literal({"indices": [0, 5], "values": [0.5, 1], "dim": 8}, vector_type="sparsevector"),
            "{0:0.5, 5:1}/8",
        )
        self.assertEqual(vector_literal({3: 2.5}, dimension=9, vector_type="sparsevector"), "{3:2.5}/9")
        with self.assertRaises(ValueError):
            vector_literal([128], vector_type="int8vector")

    def test_index_mapping(self):
        self.assertEqual(normalize_index_type("HNSW"), "hnsw")
        self.assertEqual(normalize_index_type("GRAPH_INDEX"), "graph_index")
        self.assertEqual(normalize_index_type("IVF_FLAT"), "ivfflat")
        self.assertEqual(normalize_index_type("DISKANN"), "diskann")
        self.assertEqual(normalize_index_type("HYBRIDANN"), "hybridann")
        self.assertEqual(normalize_index_type("BM25"), "fulltext")

    def test_param_aliases(self):
        self.assertEqual(normalize_index_params({"params": {"nlist": 100, "M": 16}}), {"ivf_nlist": 100, "m": 16})
        self.assertEqual(
            normalize_index_params({"params": {"nlist": 100}}, index_method="ivfflat"),
            {"ivf_nlist": 100},
        )
        self.assertEqual(
            normalize_search_params({"params": {"nprobe": 10, "ef": 100, "search_list_size": 32}}),
            {"ivf_probes": 10, "hnsw_ef_search": 100, "diskann_search_list_size": 32},
        )
        self.assertEqual(normalize_search_params({"params": {"max_vector_indexer_query_threads": 1}}), {})

    def test_index_param_allowlist(self):
        with self.assertRaises(ValueError):
            normalize_index_params({"params": {"ef": 100}}, index_method="ivfflat")

    def test_with_clause(self):
        self.assertEqual(build_with_clause({"m": 16, "ef_construction": 64}), " WITH (m=16, ef_construction=64)")
        self.assertEqual(
            build_with_clause({"algorithms": "BM25", "coefficients": "b=0.75:k=1.2"}),
            " WITH (algorithms=BM25, coefficients='b=0.75:k=1.2')",
        )


if __name__ == "__main__":
    unittest.main()
