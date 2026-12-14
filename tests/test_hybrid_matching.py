"""Focused unit, adversarial robustness, and benchmark tests for T-12F-F1/F2 hybrid_matching."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_evaluation
from hybrid_matching import HybridMatchingError, analyze_pair


BENCHMARK_PATH = REPO_ROOT / "eval" / "benchmark_pairs.json"


class TestCriticalDifferenceDetectors(unittest.TestCase):
    """Verify salaries, dates, quantities, IDs, entities, and polarity signals."""

    def test_different_salaries_dates_quantities_and_ids_penalized(self):
        cases = [
            (
                "Annual compensation for Backend Engineer is USD 110,000.",
                "Annual compensation for Backend Engineer is USD 145,000.",
                0.91,
                "numeric_difference",
            ),
            (
                "Tax filing deadline for fiscal year 2025 is March 31, 2026.",
                "Tax filing deadline for fiscal year 2025 is April 15, 2026.",
                0.98,
                "date_difference",
            ),
            (
                "Pharmacy inventory lists 120 boxes of sterile bandages.",
                "Pharmacy inventory lists 320 boxes of sterile bandages.",
                0.94,
                "numeric_difference",
            ),
            (
                "Purchase order PO-4418 was issued to Northwind Supply for 25 monitors.",
                "Purchase order PO-4920 was issued to Northwind Supply for 25 monitors.",
                0.95,
                "identifier_difference",
            ),
            (
                "Upgrade clusters to firmware version 2.4.1 to patch TLS.",
                "Upgrade clusters to firmware version 3.1.0 to patch TLS.",
                0.98,
                "identifier_difference",
            ),
        ]
        for text_a, text_b, sim, expected_type in cases:
            with self.subTest(expected_type=expected_type):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertEqual(res.semantic_score, sim)
                self.assertLess(res.hybrid_score, 0.75)
                self.assertTrue(res.human_review_recommended)
                self.assertIn(expected_type, [s.signal_type for s in res.detected_signals])

    def test_negation_and_polarity_reversals_penalized(self):
        cases = [
            (
                "Exporting user data requires explicit administrator approval.",
                "Exporting user data is allowed without prior administrator approval.",
                0.91,
            ),
            (
                "The automated health check passed on all three microservices.",
                "The automated health check failed on all three microservices.",
                0.87,
            ),
            (
                "The sensor triggers an alert when temperature rises above threshold.",
                "The sensor triggers an alert when temperature drops below threshold.",
                0.92,
            ),
            (
                "The application is approved for production deployment.",
                "The application is not approved for production deployment.",
                0.94,
            ),
        ]
        for text_a, text_b, sim in cases:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertLess(res.hybrid_score, 0.75)
                self.assertTrue(res.human_review_recommended)
                self.assertIn(
                    "negation_polarity_difference",
                    [s.signal_type for s in res.detected_signals],
                )

    def test_different_entities_and_locations_penalized(self):
        res_loc = analyze_pair(
            "The regional distribution hub is located in Bengaluru.",
            "The regional distribution hub is located in Hyderabad.",
            semantic_score=0.87,
        )
        self.assertLess(res_loc.hybrid_score, 0.75)
        self.assertIn("entity_difference", [s.signal_type for s in res_loc.detected_signals])

        res_org = analyze_pair(
            "Contract signed with Meridian Logistics for fleet operations.",
            "Contract signed with Horizon Freight for fleet operations.",
            semantic_score=0.85,
        )
        self.assertLess(res_org.hybrid_score, 0.75)
        self.assertIn("entity_difference", [s.signal_type for s in res_org.detected_signals])

    def test_adversarial_hard_negatives_ids_amounts_dates_locations_and_negation(self):
        cases = [
            (
                "Support ticket #INC-204 assigned to operations.",
                "Support ticket #INC-209 assigned to operations.",
                0.94,
                "identifier_difference",
            ),
            (
                "Annual compensation for the lead architect is $110k.",
                "Annual compensation for the lead architect is $145k.",
                0.93,
                "numeric_difference",
            ),
            (
                "सरकारी योजना के तहत 1.5 लाख रुपये अनुदान मिलेगा।",
                "सरकारी योजना के तहत 2.5 लाख रुपये अनुदान मिलेगा।",
                0.95,
                "numeric_difference",
            ),
            (
                "Submission deadline is 2026-03-31.",
                "Submission deadline is March 31, 2027.",
                0.94,
                "date_difference",
            ),
            (
                "Release freeze starts in April 2026.",
                "Release freeze starts in May 2026.",
                0.93,
                "date_difference",
            ),
            (
                "कंपनीचे नवीन गोदाम ठाणे येथे सुरू झाले आहे.",
                "कंपनीचे नवीन गोदाम पुणे येथे सुरू झाले आहे.",
                0.91,
                "entity_difference",
            ),
            (
                "Single sign-on enforcement is enabled for enterprise accounts.",
                "Single sign-on enforcement is disabled for enterprise accounts.",
                0.92,
                "negation_polarity_difference",
            ),
            (
                "कर्मचाऱ्याचा रजा अर्ज मंजूर करण्यात आला आहे.",
                "कर्मचाऱ्याचा रजा अर्ज नामंजूर करण्यात आला आहे.",
                0.92,
                "negation_polarity_difference",
            ),
        ]
        for text_a, text_b, sim, expected_type in cases:
            with self.subTest(expected_type=expected_type, text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertLess(res.hybrid_score, 0.75)
                self.assertIn(expected_type, [s.signal_type for s in res.detected_signals])
                self.assertTrue(res.human_review_recommended)


class TestAdversarialPositivesAndFalsePositiveGuards(unittest.TestCase):
    """Verify formatting, equivalent formats, incidental details, omissions, and multilingual equivalents."""

    def test_formatting_variations_not_flagged_or_penalized(self):
        pairs = [
            (
                "URGENT: Ticket #9042 — payment gateway timeout!",
                "urgent ticket 9042 payment gateway timeout",
            ),
            (
                "Release notes (v3.4): fixed memory leak in CSV parser.",
                "release notes v3 4 fixed memory leak in csv parser",
            ),
            (
                "Café menu updated: added gluten-free bread.",
                "cafe\u0301 menu updated added gluten free bread",
            ),
        ]
        for text_a, text_b in pairs:
            res = analyze_pair(text_a, text_b, semantic_score=1.0)
            self.assertEqual(res.hybrid_score, 1.0)
            self.assertEqual(res.detected_signals, ())
            self.assertEqual(res.risk_flags, ())
            self.assertFalse(res.human_review_recommended)

    def test_equivalent_date_formats_and_numeric_expressions_unpenalized(self):
        cases = [
            (
                "Submission deadline is 2026-03-31.",
                "Submission due on 31st March 2026.",
                0.80,
            ),
            (
                "Audit window closes on 31/03/2026.",
                "Audit ends March 31, 2026.",
                0.78,
            ),
            (
                "Scheduled launch is 04/05/2026.",
                "Scheduled launch is May 4, 2026.",
                0.79,
            ),
            (
                "अंतिम तिथि ३१ मार्च २०२६ है।",
                "Compliance deadline is 2026-03-31.",
                0.72,
            ),
            (
                "Base salary is USD 110,000.",
                "Annual pay equals $110k.",
                0.74,
            ),
            (
                "Support SLA response time is 24 hours.",
                "Replies are guaranteed within 1 day.",
                0.73,
            ),
            (
                "The maintenance briefing lasts 30 minutes.",
                "The briefing takes half an hour.",
                0.76,
            ),
            (
                "Checked baggage weight allowance is 1 kg.",
                "Hand carry parcels up to 1000 grams are permitted.",
                0.75,
            ),
            (
                "पांच हजार रुपये की छूट मिलेगी।",
                "A discount of ₹5,000 applies.",
                0.74,
            ),
            (
                "१४ दिवस परतावा कालावधी उपलब्ध आहे.",
                "Return window lasts two weeks.",
                0.72,
            ),
            (
                "Employees must submit travel expense receipts within fourteen days of returning.",
                "Staff are required to upload reimbursement documentation no later than two weeks after a business trip.",
                0.69,
            ),
            (
                "Enabling data compression reduced daily log storage usage by half.",
                "Compressing the audit logs cut their disk footprint by 50 percent each day.",
                0.81,
            ),
            (
                "The library remains closed on national holidays.",
                "Public libraries do not open during official government holidays.",
                0.86,
            ),
            (
                "Customers can cancel their monthly plan at any time without paying a penalty.",
                "Subscribers are free to end their recurring membership whenever they choose at zero extra charge.",
                0.85,
            ),
        ]
        for text_a, text_b, sim in cases:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertEqual(
                    res.detected_signals,
                    (),
                    f"Unexpected signals on {text_a!r} vs {text_b!r}: {res.detected_signals}",
                )
                self.assertGreaterEqual(res.hybrid_score, sim)

    def test_incidental_details_omissions_and_multilingual_different_wording_safe(self):
        safe_cases = [
            # Incidental Step/Note markers
            (
                "Step 1: Verify the server backup in Pune.",
                "Note 3: Confirm server backup at the Pune facility.",
                0.84,
            ),
            # Title-cased generic roles/policies must not look like competing organizations
            (
                "Human Resources updated the Annual Leave Policy.",
                "The HR team revised Employee Time Off Guidelines.",
                0.80,
            ),
            # Secondary city omitted on one side while org matches
            (
                "Agreement signed with Meridian Logistics in Bengaluru.",
                "Contract with Meridian Logistics remains active.",
                0.82,
            ),
            # Secondary fiscal year omitted on one side
            (
                "Tax filing deadline for 2025 is March 31, 2026.",
                "Tax filing deadline is March 31, 2026.",
                0.90,
            ),
            # Secondary quantity omitted on one side
            (
                "Order 2 monitors costing USD 500 each.",
                "Purchase monitors priced at USD 500 per unit.",
                0.85,
            ),
            # Date omits year on one side
            (
                "Safety inspections occur on April 10, 2026.",
                "Safety inspections take place on April 10.",
                0.89,
            ),
            # Marathi and Hindi equivalents with distinct wording
            (
                "अर्ज शुल्काशिवाय ही सेवा सर्व नागरिकांसाठी मोफत उपलब्ध आहे.",
                "इस सेवा के लिए कोई आवेदन शुल्क नहीं है, यह निःशुल्क है।",
                0.82,
            ),
            (
                "३१ मार्च २०२६ पर्यंत कर भरणे आवश्यक आहे.",
                "कर जमा करने की अंतिम तिथि 31 मार्च 2026 है।",
                0.84,
            ),
            # Cross-script matching city
            (
                "The office is located in Bengaluru.",
                "कार्यालय बेंगलुरु में स्थित है।",
                0.86,
            ),
        ]
        for text_a, text_b, sim in safe_cases:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertEqual(
                    res.detected_signals,
                    (),
                    f"Unexpected penalty on safe pair: {res.detected_signals}",
                )
                self.assertGreaterEqual(res.hybrid_score, sim)


class TestHindiMarathiAndBenchmarkPairs(unittest.TestCase):
    """Verify Hindi and Marathi examples from eval/benchmark_pairs.json."""

    @classmethod
    def setUpClass(cls):
        pairs = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))["pairs"]
        cls.by_id = {p["pair_id"]: p for p in pairs}

    def test_positive_hindi_marathi_benchmark_pairs_unpenalized(self):
        for pid in ("exact_07", "fmt_09", "para_09", "para_10", "ml_eq_04", "ml_eq_08", "ml_eq_09"):
            p = self.by_id[pid]
            with self.subTest(pair_id=pid):
                res = analyze_pair(p["text_a"], p["text_b"], semantic_score=0.88)
                self.assertEqual(
                    res.detected_signals,
                    (),
                    f"Unexpected signals on positive pair {pid}: {res.detected_signals}",
                )
                self.assertGreaterEqual(res.hybrid_score, 0.88)

    def test_negative_hindi_marathi_benchmark_pairs_detected(self):
        for pid, expected_signal in (
            ("hn_lex_09", "negation_polarity_difference"),
            ("hn_lex_10", "negation_polarity_difference"),
            ("hn_ent_09", "identifier_difference"),
            ("hn_ent_10", "identifier_difference"),
            ("ml_neq_09", "negation_polarity_difference"),
            ("ml_neq_10", "entity_difference"),
        ):
            p = self.by_id[pid]
            with self.subTest(pair_id=pid):
                res = analyze_pair(p["text_a"], p["text_b"], semantic_score=0.90)
                self.assertLess(res.hybrid_score, 0.75)
                self.assertIn(expected_signal, [s.signal_type for s in res.detected_signals])


class TestHybridValidationAndRunnerIntegration(unittest.TestCase):
    """Verify input validation and run_evaluation.py hybrid reporting."""

    def test_invalid_and_empty_inputs_rejected(self):
        for bad_text in (None, "", "   ", 123):
            with self.assertRaises(HybridMatchingError):
                analyze_pair(bad_text, "Valid text", semantic_score=0.8)
            with self.assertRaises(HybridMatchingError):
                analyze_pair("Valid text", bad_text, semantic_score=0.8)

        for bad_score in (True, False, None, "0.8", float("nan"), float("inf"), -1.1, 1.1):
            with self.assertRaises(HybridMatchingError):
                analyze_pair("First text", "Second text", semantic_score=bad_score)

    def test_run_evaluation_produces_semantic_and_hybrid_comparison(self):
        report = run_evaluation.run_benchmark_evaluation(
            dataset_path=BENCHMARK_PATH,
            allow_external_translation=False,
            encode_fn=lambda texts: np.ones((len(texts), 4), dtype=float),
        )
        self.assertIn("hybrid_threshold_sweep", report)
        self.assertIn("hybrid_category_metrics_at_0_75", report)
        self.assertIn("hybrid_comparison_summary", report)
        self.assertEqual(len(report["hybrid_threshold_sweep"]), 8)
        summary = report["hybrid_comparison_summary"]
        self.assertIn("hard_negative_entity_numeric", summary["key_categories"])
        self.assertIn("hard_negative_lexical", summary["key_categories"])
        self.assertIn("semantic_paraphrase", summary["key_categories"])

        console = run_evaluation.format_console_report(report)
        self.assertIn("Hybrid Threshold Sweep", console)
        self.assertIn("Semantic-Only vs Hybrid Summary", console)


class TestRealWorldValidationWeaknessFixes(unittest.TestCase):
    """Regression tests for genuine multilingual/hybrid weaknesses found in T-15."""

    def test_inflected_hindi_marathi_time_units_match_canonical_durations(self):
        cases = [
            (
                "मानक प्रतिसाद वेळ चोवीस तास निश्चित केला आहे.",
                "प्रमाणित उत्तर कालावधी २४ तासांचा ठेवण्यात आला आहे.",
                0.76,
            ),
            (
                "प्रवास आगाऊ रक्कम पाच दिवस मुदतीत जमा होते.",
                "प्रवास रक्कम 5 दिवसांत खात्यात जमा केली जाते.",
                0.80,
            ),
            (
                "प्रक्रिया तीस मिनिटे चालेल.",
                "प्रक्रिया 30 मिनिटांचा वेळ घेईल.",
                0.80,
            ),
        ]
        for text_a, text_b, sim in cases:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertEqual(res.detected_signals, ())
                self.assertGreaterEqual(res.hybrid_score, sim)

    def test_contracted_negations_and_curly_apostrophes_detected(self):
        for neg_word in ("shouldn't", "shouldn\u2019t", "mustn't", "couldn't"):
            with self.subTest(neg_word=neg_word):
                res = analyze_pair(
                    "Temporary staff should retain write access.",
                    f"Temporary staff {neg_word} retain write access.",
                    semantic_score=0.88,
                )
                self.assertLess(res.hybrid_score, 0.75)
                self.assertIn(
                    "negation_polarity_difference",
                    [s.signal_type for s in res.detected_signals],
                )

    def test_symmetric_antonyms_and_implicit_failure_parity(self):
        antonym_cases = [
            ("Password reset succeeded", "Password reset failed", 0.91),
            (
                "Exporting logs increases storage usage.",
                "Deleting logs reduces storage usage.",
                0.91,
            ),
            (
                "सम्मेलन में उपस्थिति अनिवार्य है।",
                "सम्मेलन में उपस्थिति वैकल्पिक है।",
                0.78,
            ),
            (
                "जुने पासवर्ड वापरण्याची परवानगी आहे.",
                "जुने पासवर्ड वापरण्यास मनाई आहे.",
                0.95,
            ),
        ]
        for text_a, text_b, sim in antonym_cases:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertLess(res.hybrid_score, 0.75)
                self.assertIn(
                    "negation_polarity_difference",
                    [s.signal_type for s in res.detected_signals],
                )

        # Affirmative-vs-negated should NOT falsely trigger when both express failure
        safe_failure_paraphrase = analyze_pair(
            "ऐप में रसीद अपलोड नहीं हो पाई।",
            "ऐप पर बिल जमा करने में विफलता हुई।",
            semantic_score=0.78,
        )
        self.assertEqual(safe_failure_paraphrase.detected_signals, ())

    def test_shared_privative_clause_negation_flip_without_hurting_repeated_not(self):
        flipped = analyze_pair(
            "बिना प्रबंधक की अनुमति के कर्मचारी भुगतान जारी कर सकते हैं।",
            "बिना प्रबंधक की अनुमति के कर्मचारी भुगतान जारी नहीं कर सकते हैं।",
            semantic_score=0.81,
        )
        self.assertLess(flipped.hybrid_score, 0.75)
        self.assertIn(
            "negation_polarity_difference",
            [s.signal_type for s in flipped.detected_signals],
        )

        repeated_not = analyze_pair(
            "Do not share API keys or passwords publicly.",
            "Do not share API keys and do not share passwords publicly.",
            semantic_score=0.90,
        )
        self.assertEqual(repeated_not.detected_signals, ())
        self.assertGreaterEqual(repeated_not.hybrid_score, 0.90)

    def test_realistic_validation_dataset_loads_cleanly(self):
        val_path = REPO_ROOT / "eval" / "realistic_validation_pairs.json"
        ds = run_evaluation.load_benchmark_dataset(val_path)
        self.assertEqual(ds["dataset_name"], "dupdetector_realistic_validation_v1")
        self.assertEqual(len(ds["pairs"]), 76)


if __name__ == "__main__":
    unittest.main()
