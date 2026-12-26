import unittest

from local_llm_pilot import validated_answer


class LocalAnswerTests(unittest.TestCase):
    def setUp(self):
        self.packet = {"parts": ["When?", "If what?"], "passages": [
            {"passage": "Wait up to 72 hours."}, {"passage": "Keep it if pinned."}]}

    def raw(self, quote="up to 72 hours", second="Keep it if pinned"):
        return {"complete": True, "parts": [
            {"id": 1, "claims": [{"passage_id": 1, "quote": quote}]},
            {"id": 2, "claims": [{"passage_id": 2, "quote": second}]}]}

    def test_exact_quote_for_each_part(self):
        result = validated_answer(self.raw(), self.packet)
        self.assertEqual(result["status"], "answered")
        self.assertEqual([source["passage_id"] for source in result["citations"]], [1, 2])

    def test_wrong_numbers_units_or_passages_fail_closed(self):
        for quote in ("73 hours", "72 days", "2 hours", "72 hours", "up to 72", "Keep it if pinned"):
            with self.subTest(quote=quote):
                result = validated_answer(self.raw(quote), self.packet)
                self.assertIsNone(result["answer"])
                self.assertEqual(result["citations"], [])

    def test_dropped_trailing_condition_fails_closed(self):
        self.assertIsNone(validated_answer(self.raw(second="Keep it"), self.packet)["answer"])

    def test_missing_part_fails_closed(self):
        raw = self.raw()
        raw["parts"].pop()
        self.assertEqual(validated_answer(raw, self.packet)["citations"], [])


if __name__ == "__main__":
    unittest.main()
