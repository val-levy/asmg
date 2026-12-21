import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments" / "distill_cost"))
import common  # noqa: E402


class TestScoring(unittest.TestCase):
    def test_dates_match_across_formats(self):
        self.assertEqual(common.norm_date("25/12/2018"), common.norm_date("25 Dec 2018"))
        self.assertEqual(common.norm_date("25/12/2018 8:13:39 PM"), common.norm_date("25/12/2018"))
        self.assertNotEqual(common.norm_date("25/12/2018"), common.norm_date("26/12/2018"))

    def test_total_ignores_currency_and_commas(self):
        self.assertEqual(common.norm_total("RM 1,234.50"), "1234.50")
        self.assertEqual(common.norm_total("9"), common.norm_total("9.00"))

    def test_ocr_typo_is_close_but_not_exact(self):
        gold = "BOOK TA .K (TAMAN DAYA) SDN BHD"
        typo = "BOOK TA .K(TAMAN DAYA) SDN BND"
        self.assertGreaterEqual(common.similarity(typo, gold), 0.9)
        self.assertLess(common.similarity(typo, gold), 1.0)

    def test_summary_thresholds(self):
        gold = {"company": "ACME SDN BHD", "date": "01/02/2019", "address": "1 MAIN ST", "total": "5.00"}
        pred = {"company": "ACME SDN BND", "date": "1 Feb 2019", "address": "1 MAIN ST", "total": "RM5.00"}
        summary = common.summarize([common.score_example(pred, gold)])
        self.assertEqual(summary["at_0.9"]["mean"], 1.0)      # typo forgiven at 0.9
        self.assertEqual(summary["at_1.0"]["company"], 0.0)   # but not when strict
        self.assertEqual(summary["at_1.0"]["date"], 1.0)

    def test_missing_or_broken_reply_scores_zero(self):
        gold = {"company": "ACME", "date": "01/02/2019", "address": "1 MAIN ST", "total": "5.00"}
        self.assertEqual(common.parse_json("sorry, I can't"), {})
        self.assertEqual(common.summarize([common.score_example({}, gold)])["at_0.8"]["mean"], 0.0)

    def test_json_inside_chatter(self):
        self.assertEqual(common.parse_json('Sure! {"total": "5.00"} hope that helps'), {"total": "5.00"})


if __name__ == "__main__":
    unittest.main()
