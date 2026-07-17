import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vastbase_g100.filters import compile_filter


class FilterCompilerTest(unittest.TestCase):
    def test_comparison_and_boolean(self):
        sql, params = compile_filter('id >= 10 and status == "ready"')
        self.assertEqual(sql, '("id" >= %s AND "status" = %s)')
        self.assertEqual(params, (10, "ready"))

    def test_in_and_like(self):
        sql, params = compile_filter("category in ['a', 'b'] or title like 'foo%'")
        self.assertEqual(sql, '("category" IN (%s, %s) OR "title" LIKE %s)')
        self.assertEqual(params, ("a", "b", "foo%"))

    def test_not_and_null(self):
        sql, params = compile_filter("not deleted == true and parent != null")
        self.assertEqual(sql, "((NOT (\"deleted\" = %s)) AND \"parent\" IS NOT NULL)")
        self.assertEqual(params, (True,))

    def test_rejects_raw_sql(self):
        with self.assertRaises(ValueError):
            compile_filter("id in (select id from other)")

    def test_rejects_empty_in_list(self):
        with self.assertRaises(ValueError):
            compile_filter("id in []")

    def test_arithmetic_expression_filter(self):
        sql, params = compile_filter("price + tax * 2 >= 100")
        self.assertEqual(sql, '("price" + ("tax" * %s)) >= %s')
        self.assertEqual(params, (2, 100))

    def test_parenthesized_arithmetic_expression_filter(self):
        sql, params = compile_filter("(price + tax) / 2 < 50")
        self.assertEqual(sql, '((("price" + "tax")) / %s) < %s')
        self.assertEqual(params, (2, 50))

    def test_deep_dynamic_field_filter(self):
        sql, params = compile_filter(
            "$meta.profile.age >= 18",
            static_fields={"id", "$meta"},
            dynamic_field_name="$meta",
        )
        self.assertEqual(sql, '("$meta" #>> %s)::double precision >= %s')
        self.assertEqual(params, (["profile", "age"], 18))

    def test_implicit_deep_dynamic_field_filter(self):
        sql, params = compile_filter(
            "profile.age >= 18",
            static_fields={"id", "$meta"},
            dynamic_field_name="$meta",
        )
        self.assertEqual(sql, '("$meta" #>> %s)::double precision >= %s')
        self.assertEqual(params, (["profile", "age"], 18))


if __name__ == "__main__":
    unittest.main()
