"""Focused unit and regression tests for T-16 relationship, event-order, and entity understanding."""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_matching import analyze_pair


class TestRelationshipAndRoleUnderstanding(unittest.TestCase):
    """Verify directional actor/recipient and role-swap detection across EN, HI, MR."""

    def test_actor_vs_recipient_swaps_penalized_across_languages(self):
        cases = [
            (
                "The supplier requested an invoice payment extension from the client finance team.",
                "The client finance team requested an invoice payment extension from the supplier.",
                0.98,
            ),
            (
                "The buyer sent the signed purchase order to the seller.",
                "The seller sent the signed purchase order to the buyer.",
                0.96,
            ),
            (
                "Escalation assigned to Priya Kulkarni by Rohan Deshmukh.",
                "Escalation assigned to Rohan Deshmukh by Priya Kulkarni.",
                0.97,
            ),
            (
                "वित्त विभाग ने क्रय टीम से अंतिम बजट रिपोर्ट प्राप्त की।",
                "क्रय टीम ने वित्त विभाग से अंतिम बजट रिपोर्ट प्राप्त की।",
                0.98,
            ),
            (
                "विक्रेत्याने खरेदी विभागाकडे प्रलंबित बिलाची मागणी केली.",
                "खरेदी विभागाने विक्रेत्याकडे प्रलंबित मालाची मागणी केली.",
                0.87,
            ),
        ]
        for text_a, text_b, sim in cases:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertLess(res.hybrid_score, 0.75)
                self.assertIn(
                    "relationship_role_difference",
                    [s.signal_type for s in res.detected_signals],
                )
                self.assertTrue(res.human_review_recommended)

    def test_converse_send_receive_paraphrases_not_falsely_blocked(self):
        paraphrases = [
            (
                "The supplier sent the invoice to the finance team.",
                "The finance team received the invoice from the supplier.",
                0.82,
            ),
            (
                "क्रय टीम ने वित्त विभाग को अंतिम बजट रिपोर्ट भेजी।",
                "वित्त विभाग ने क्रय टीम से अंतिम बजट रिपोर्ट प्राप्त की।",
                0.84,
            ),
            (
                "विक्रेत्याने खरेदी विभागाला पावती पाठवली.",
                "खरेदी विभागाला विक्रेत्याकडून पावती मिळाली.",
                0.84,
            ),
        ]
        for text_a, text_b, sim in paraphrases:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertNotIn(
                    "relationship_role_difference",
                    [s.signal_type for s in res.detected_signals],
                )
                self.assertGreaterEqual(res.hybrid_score, sim)

    def test_lifecycle_state_opposites_detected_without_blocking_same_state(self):
        conflicts = [
            (
                "Support team closed the customer ticket after deploying the hotfix.",
                "Customer reopened the support ticket after the hotfix failed in production.",
                0.78,
            ),
            (
                "Monthly reconciliation task is completed for April.",
                "Monthly reconciliation task is pending for April.",
                0.88,
            ),
        ]
        for text_a, text_b, sim in conflicts:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertLess(res.hybrid_score, 0.75)
                self.assertIn(
                    "negation_polarity_difference",
                    [s.signal_type for s in res.detected_signals],
                )


class TestEventOrderUnderstanding(unittest.TestCase):
    """Verify temporal before/after and release/test sequence reversals."""

    def test_event_order_reversals_penalized_across_languages(self):
        cases = [
            (
                "Database migration scripts must run before application servers are upgraded.",
                "Application servers must be upgraded before database migration scripts run.",
                0.95,
            ),
            (
                "Security tests must pass before the software version is released.",
                "The software version is released before security tests run.",
                0.93,
            ),
            (
                "सर्वर अपग्रेड करने से पहले डेटाबेस का बैकअप लेना आवश्यक है।",
                "डेटाबेस बैकअप लेने से पहले सर्वर को अपग्रेड करना आवश्यक है।",
                0.95,
            ),
            (
                "चाचणी पूर्ण झाल्यानंतर नवीन सॉफ्टवेअर आवृत्ती प्रसिद्ध केली जाईल.",
                "नवीन सॉफ्टवेअर आवृत्ती प्रसिद्ध झाल्यानंतर सुरक्षा चाचणी केली जाईल.",
                0.87,
            ),
        ]
        for text_a, text_b, sim in cases:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertLess(res.hybrid_score, 0.75)
                self.assertIn(
                    "event_order_difference",
                    [s.signal_type for s in res.detected_signals],
                )
                self.assertTrue(res.human_review_recommended)

    def test_equivalent_before_and_after_phrasings_not_blocked(self):
        equivalents = [
            (
                "Database migration scripts must run before application servers are upgraded.",
                "Application servers are upgraded after database migration scripts run.",
                0.86,
            ),
            (
                "New contractors must finish cybersecurity training before getting VPN credentials.",
                "VPN access is provisioned for external staff after they complete security training.",
                0.80,
            ),
            (
                "Automated smoke tests run prior to merging into the release branch.",
                "Before code is merged into the release branch, CI runs automated sanity checks.",
                0.82,
            ),
        ]
        for text_a, text_b, sim in equivalents:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertEqual(res.detected_signals, ())
                self.assertGreaterEqual(res.hybrid_score, sim)


class TestMultilingualEntityUnderstanding(unittest.TestCase):
    """Verify EN, HI, MR entity differences and safe duplicate preservation."""

    def test_companies_services_persons_and_locations_penalized(self):
        cases = [
            (
                "Security audit completed for the Inventory Service ahead of Q3 release.",
                "Security audit completed for the Payroll Service ahead of Q3 release.",
                0.94,
            ),
            (
                "Priya Kulkarni approved the quarterly procurement checklist.",
                "Rohan Deshmukh approved the quarterly procurement checklist.",
                0.90,
            ),
            (
                "सूर्योदय ट्रांसपोर्ट कंपनी को पश्चिम क्षेत्र के माल ढुलाई का ठेका दिया गया।",
                "नवयुग ट्रांसपोर्ट कंपनी को पश्चिम क्षेत्र के माल ढुलाई का ठेका दिया गया।",
                0.79,
            ),
            (
                "नाशिक विभागातील ग्राहक सेवा केंद्राचे नूतनीकरण पूर्ण झाले आहे.",
                "कोल्हापूर विभागातील ग्राहक सेवा केंद्राचे नूतनीकरण पूर्ण झाले आहे.",
                0.82,
            ),
            (
                "सह्याद्री लॉजिस्टिक्स सोबत वार्षिक पुरवठा करार करण्यात आला आहे.",
                "शिवनेरी लॉजिस्टिक्स सोबत वार्षिक पुरवठा करार करण्यात आला आहे.",
                0.92,
            ),
            # Contextual location not required to be in the hardcoded dictionary
            (
                "Regional logistics hub in Siliguri completed cold-chain calibration.",
                "Regional logistics hub in Haldwani completed cold-chain calibration.",
                0.88,
            ),
        ]
        for text_a, text_b, sim in cases:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertLess(res.hybrid_score, 0.75)
                self.assertIn(
                    "entity_difference",
                    [s.signal_type for s in res.detected_signals],
                )
                self.assertTrue(res.human_review_recommended)

    def test_generic_multilingual_phrases_and_matching_entities_not_blocked(self):
        safe_pairs = [
            (
                "नए विक्रेताओं को पहला भुगतान जारी होने से पहले बैंक खाता सत्यापन पूरा करना होगा।",
                "किसी भी सप्लायर को प्रारंभिक पेमेंट करने से पूर्व उनके बैंक विवरण की पुष्टि अनिवार्य है।",
                0.80,
            ),
            (
                "Contract signed with Apex Systems for cloud hosting in Pune.",
                "Agreement executed with Apex Systems for hosting services in Pune.",
                0.85,
            ),
            (
                "सह्याद्री लॉजिस्टिक्स सोबत वार्षिक पुरवठा करार करण्यात आला आहे.",
                "सह्याद्री लॉजिस्टिक्स सोबत वार्षिक पुरवठा करार करण्यात आला आहे.",
                1.00,
            ),
        ]
        for text_a, text_b, sim in safe_pairs:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertEqual(res.detected_signals, ())
                self.assertGreaterEqual(res.hybrid_score, sim)


if __name__ == "__main__":
    unittest.main()
