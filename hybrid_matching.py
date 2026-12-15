"""Hybrid semantic + critical-difference pair analysis for DupDetector AI.

Combines embedding cosine similarity with rule-based detectors for critical
differences (identifiers/versions, dates/years, numeric quantities/amounts,
named entities/locations, and negation/polarity reversals) while avoiding false
penalties on harmless formatting changes, date/unit reformulations, omitted
nonessential details, or equivalent unit/polarity phrasings.
"""

import math
import numbers
import re
import unicodedata
from dataclasses import dataclass

from text_utils import clean_text


class HybridMatchingError(ValueError):
    """Raised when hybrid_matching receives invalid or empty inputs."""


@dataclass(frozen=True)
class DifferenceSignal:
    """Structured signal describing a detected difference between two texts."""

    signal_type: str
    severity: str
    detail_a: str
    detail_b: str
    penalty: float
    explanation: str


@dataclass(frozen=True)
class HybridMatchResult:
    """Structured hybrid matching analysis for a text pair."""

    semantic_score: float
    hybrid_score: float
    detected_signals: tuple[DifferenceSignal, ...]
    risk_flags: tuple[str, ...]
    human_review_recommended: bool
    candidate_review_recommended: bool = False
    candidate_review_reason: str = ""


# Conservative penalties calibrated for [0.0, 1.0] cosine threshold 0.75.
_PENALTY_BY_TYPE = {
    "identifier_difference": 0.35,
    "date_difference": 0.35,
    "numeric_difference": 0.30,
    "entity_difference": 0.30,
    "negation_polarity_difference": 0.35,
    "relationship_role_difference": 0.35,
    "event_order_difference": 0.35,
}
_MAX_TOTAL_PENALTY = 0.55

# Unicode-aware boundaries so Devanagari vowel signs (matras) stay part of words.
_WB_L = r"(?<![\w\u0900-\u097F])"
_WB_R = r"(?![\w\u0900-\u097F])"

_ASCII_NUMBER_WORDS = {
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "dozen": 12.0,
    "thirteen": 13.0,
    "fourteen": 14.0,
    "fifteen": 15.0,
    "sixteen": 16.0,
    "seventeen": 17.0,
    "eighteen": 18.0,
    "nineteen": 19.0,
    "twenty": 20.0,
    "thirty": 30.0,
    "forty": 40.0,
    "fifty": 50.0,
    "sixty": 60.0,
    "seventy": 70.0,
    "eighty": 80.0,
    "ninety": 90.0,
    "hundred": 100.0,
    "thousand": 1000.0,
    "lakh": 100000.0,
    "lakhs": 100000.0,
    "million": 1000000.0,
    "crore": 10000000.0,
    "crores": 10000000.0,
}

_INDIC_NUMBER_WORDS = {
    "आधा": 0.5,
    "अर्धा": 0.5,
    "एक": 1.0,
    "दो": 2.0,
    "दोन": 2.0,
    "तीन": 3.0,
    "चार": 4.0,
    "पांच": 5.0,
    "पाच": 5.0,
    "छह": 6.0,
    "सहा": 6.0,
    "सात": 7.0,
    "आठ": 8.0,
    "नौ": 9.0,
    "नऊ": 9.0,
    "दस": 10.0,
    "दहा": 10.0,
    "बारह": 12.0,
    "बारा": 12.0,
    "चौदह": 14.0,
    "चौदा": 14.0,
    "पंद्रह": 15.0,
    "पंधरा": 15.0,
    "बीस": 20.0,
    "वीस": 20.0,
    "चौबीस": 24.0,
    "चोवीस": 24.0,
    "तीस": 30.0,
    "पचास": 50.0,
    "पन्नास": 50.0,
    "साठ": 60.0,
    "सौ": 100.0,
    "हजार": 1000.0,
    "लाख": 100000.0,
    "करोड़": 10000000.0,
    "कोटी": 10000000.0,
}

_ORDINAL_WORDS = {
    "first": 1.0, "1st": 1.0, "प्रथम": 1.0, "पहिला": 1.0, "पहला": 1.0, "पहली": 1.0,
    "second": 2.0, "2nd": 2.0, "द्वितीय": 2.0, "दुसरा": 2.0, "दूसरा": 2.0, "दूसरी": 2.0, "दुसरी": 2.0,
    "third": 3.0, "3rd": 3.0, "तृतीय": 3.0, "तिसरा": 3.0, "तीसरा": 3.0, "तीसरी": 3.0, "तिसरी": 3.0,
    "fourth": 4.0, "4th": 4.0, "चौथा": 4.0, "चौथी": 4.0,
    "fifth": 5.0, "5th": 5.0, "पांचवां": 5.0, "पाचवा": 5.0,
    "sixth": 6.0, "6th": 6.0,
    "seventh": 7.0, "7th": 7.0,
    "eighth": 8.0, "8th": 8.0,
    "ninth": 9.0, "9th": 9.0,
    "tenth": 10.0, "10th": 10.0,
}

_STANDALONE_SEQ_NUMBER_WORDS = {
    "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0,
    "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
    "eleven": 11.0, "twelve": 12.0,
    "एक": 1.0, "दो": 2.0, "दोन": 2.0, "तीन": 3.0, "चार": 4.0,
    "पांच": 5.0, "पाच": 5.0, "छह": 6.0, "सहा": 6.0, "सात": 7.0,
    "आठ": 8.0, "नौ": 9.0, "नऊ": 9.0, "दस": 10.0, "दहा": 10.0,
}

_SERIES_LABEL_WORDS = frozenset({
    "alpha", "beta", "gamma", "delta", "epsilon", "theta", "omega",
})

_MONTH_NUM = {
    "january": 1, "jan": 1, "जनवरी": 1, "जानेवारी": 1,
    "february": 2, "feb": 2, "फरवरी": 2, "फेब्रुवारी": 2,
    "march": 3, "mar": 3, "मार्च": 3,
    "april": 4, "apr": 4, "अप्रैल": 4, "एप्रिल": 4,
    "may": 5, "मई": 5, "मे": 5,
    "june": 6, "jun": 6, "जून": 6,
    "july": 7, "jul": 7, "जुलाई": 7, "जुलै": 7,
    "august": 8, "aug": 8, "अगस्त": 8, "ऑगस्ट": 8,
    "september": 9, "sep": 9, "sept": 9, "सितंबर": 9, "सप्टेंबर": 9,
    "october": 10, "oct": 10, "अक्टूबर": 10, "ऑक्टोबर": 10,
    "november": 11, "nov": 11, "नवंबर": 11, "नोव्हेंबर": 11,
    "december": 12, "dec": 12, "दिसंबर": 12, "डिसेंबर": 12,
}

_WEEKDAY_CANONICAL = {
    "monday": "mon", "सोमवार": "mon", "सोमवारी": "mon",
    "tuesday": "tue", "मंगलवार": "tue", "मंगळवार": "tue", "मंगळवारी": "tue",
    "wednesday": "wed", "बुधवार": "wed", "बुधवारी": "wed",
    "thursday": "thu", "गुरुवार": "thu", "गुरुवारी": "thu",
    "friday": "fri", "शुक्रवार": "fri", "शुक्रवारी": "fri",
    "saturday": "sat", "शनिवार": "sat", "शनिवारी": "sat",
    "sunday": "sun", "रविवार": "sun", "रविवारी": "sun",
}

_CANONICAL_LOCATIONS = {
    "bengaluru": "bengaluru", "bangalore": "bengaluru", "बेंगलुरु": "bengaluru", "बंगळुरू": "bengaluru",
    "hyderabad": "hyderabad", "हैदराबाद": "hyderabad",
    "mumbai": "mumbai", "मुंबई": "mumbai",
    "delhi": "delhi", "दिल्ली": "delhi", "new delhi": "delhi", "नई दिल्ली": "delhi",
    "pune": "pune", "पुणे": "pune",
    "nashik": "nashik", "नाशिक": "nashik",
    "nagpur": "nagpur", "नागपूर": "nagpur", "नागपुर": "nagpur",
    "kolhapur": "kolhapur", "कोल्हापूर": "kolhapur", "कोल्हापुर": "kolhapur",
    "noida": "noida", "नोएडा": "noida",
    "chennai": "chennai", "चेन्नई": "chennai",
    "kolkata": "kolkata", "कोलकाता": "kolkata",
    "thane": "thane", "ठाणे": "thane",
    "ahmedabad": "ahmedabad", "अहमदाबाद": "ahmedabad",
    "jaipur": "jaipur", "जयपुर": "jaipur", "जयपूर": "jaipur",
    "surat": "surat", "सूरत": "surat", "सुरत": "surat",
    "lucknow": "lucknow", "लखनऊ": "lucknow",
    "indore": "indore", "इंदौर": "indore",
    "bhopal": "bhopal", "भोपाल": "bhopal",
    "vadodara": "vadodara", "वडोदरा": "vadodara",
    "kochi": "kochi", "कोच्ची": "kochi",
    "chandigarh": "chandigarh", "चंडीगढ़": "chandigarh",
    "gurugram": "gurugram", "gurgaon": "gurugram", "गुरुग्राम": "gurugram",
    "patna": "patna", "पटना": "patna",
    "kanpur": "kanpur", "कानपुर": "kanpur",
    "solapur": "solapur", "सोलापूर": "solapur",
    "satara": "satara", "सातारा": "satara",
    "amravati": "amravati", "अमरावती": "amravati",
}

_COMMON_NON_ENTITY_CAPITALIZED = frozenset({
    "A", "An", "The", "This", "That", "These", "Those", "Please", "Warning",
    "Notice", "Urgent", "Step", "Section", "Chapter", "Appendix", "Monday",
    "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "Annual", "Tax",
    "Pharmacy", "Upgrade", "Account", "Contract", "Purchase", "Shipping",
    "Exporting", "Access", "Patients", "Employees", "Staff", "Customers",
    "Subscribers", "Public", "Library", "Visitors", "Order", "Quarterly",
    "Automatic", "Password", "Release", "Check", "Heavy", "Poor", "Enabling",
    "Compressing", "Adding", "Insufficient", "Available", "Query", "Verify",
    "Free", "Safety", "Take", "English", "Hindi", "Marathi", "Backend",
    "Engineer", "Developer", "Security", "Policy", "Guide", "Checklist",
    "Portal", "System", "Report", "Summary", "Manual", "Team", "Leave",
    "Time", "Off", "Human", "Resources", "Customer", "Support", "Help",
    "Desk", "Server", "Client", "Internal", "Standard", "Operating",
    "Procedure", "Data", "Privacy", "USD", "INR", "UTC", "API", "CSV",
    "RAM", "TLS", "HTTP", "ISO", "QA", "PO", "ID",
})

_ORG_INDICATOR_WORDS = frozenset({
    "corp", "corporation", "inc", "ltd", "llc", "llp", "co", "company",
    "supply", "logistics", "freight", "airlines", "bank", "hospital",
    "university", "institute", "ministry", "department", "agency",
    "technologies", "solutions", "systems", "group", "associates",
    "enterprises", "motors", "pharma", "labs", "industries", "services",
    "service", "platform", "portal", "gateway", "module", "engine",
})

_DEVANAGARI_ORG_SUFFIXES = (
    "ट्रांसपोर्ट कंपनी",
    "कंपनी",
    "ट्रांसपोर्ट",
    "लॉजिस्टिक्स",
    "सिस्टम्स",
    "टेक्नॉलॉजीज",
    "टेक्नोलॉजीज",
    "सॉल्यूशंस",
    "सोल्युशन्स",
    "सर्व्हिसेस",
    "सर्विसेज",
    "एंटरप्रायझेस",
    "एंटरप्राइजेज",
    "फायनान्स",
    "फाइनेंस",
    "इंडस्ट्रीज",
    "मोटर्स",
    "फार्मा",
    "लिमिटेड",
    "कॉर्पोरेशन",
    "कार्पोरेशन",
    "बँक",
    "बैंक",
)

_DEVANAGARI_NON_ENTITY_TOKENS = frozenset({
    "मुख्य", "नए", "नवीन", "जुने", "सभी", "सर्व", "इस", "या", "त्या", "एका", "एक",
    "किसी", "कोई", "प्रमुख", "क्षेत्रीय", "पश्चिम", "पूर्व", "उत्तर", "दक्षिण",
    "केंद्रीय", "राष्ट्रीय", "वार्षिक", "मासिक", "दैनिक", "नियोजित", "प्रलंबित",
    "कर्मचारी", "कर्मचाऱ्यांना", "ग्राहक", "ग्राहकांना", "प्रबंधक", "अधिकारी",
    "विभाग", "टीम", "प्रणाली", "केंद्र", "सेवा", "ठेका", "करार", "खाता",
    "को", "के", "का", "की", "में", "से", "पर", "ने", "सोबत", "द्वारे", "साठी",
    "ला", "आणि", "व", "तसेच", "अंतर्गत", "हे", "हा", "ही", "ते",
    "होने", "पहले", "बाद", "करने", "उनके", "इनके", "अपने", "हमारे", "त्यांचे",
    "त्यांच्या", "आपल्या", "देणारे", "घेणारे", "केलेल्या", "असलेल्या", "होणाऱ्या",
})

_DEVANAGARI_BANK_GENERIC_FOLLOWERS = frozenset({
    "खाता", "खाते", "खात्या", "खात्यात", "विवरण", "तपशील", "बैलेंस", "अकाउंट", "चेक",
})

_GENERIC_TITLE_WORDS = frozenset({
    "annual", "quarterly", "monthly", "daily", "policy", "guide", "manual",
    "checklist", "portal", "team", "report", "summary", "review", "update",
    "engineer", "developer", "manager", "officer", "administrator", "support",
    "help", "desk", "customer", "employee", "staff", "leave", "time", "off",
    "human", "resources", "backend", "frontend", "server", "database", "data",
    "privacy", "security", "access", "account", "compliance", "audit",
    "onboarding", "orientation", "procedure", "guidelines", "status", "mode",
})

_EXPLICIT_NEGATIONS = frozenset({
    "not", "no", "never", "without", "neither", "nor", "cannot", "can't",
    "won't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't",
    "weren't", "hasn't", "haven't", "hadn't", "shouldn't", "couldn't",
    "wouldn't", "mustn't", "needn't", "shan't", "mightn't", "none",
    "नहीं", "बिना", "रहित", "मना",
    "नाही", "नसणे", "नसलेल्या", "शिवाय", "विना", "कोणतीही",
})

_PRIVATIVE_NEGATIONS = frozenset({
    "without", "बिना", "रहित", "शिवाय", "विना",
})

_IMPLICIT_NEGATIVE_STATES = frozenset({
    "closed", "unavailable", "offline", "prohibited", "forbidden",
    "blocked", "clear", "cancelled", "canceled", "discontinued",
    "waived", "exempt", "free", "failed", "failure", "unable",
    "uninterrupted", "gap-free", "error-free", "delay-free",
    "बंद", "माफ़", "रद्द", "निःशुल्क", "विफल", "विफलता", "असफल",
    "मोफत", "अनुपलब्ध", "प्रतिबंधित", "वर्जित", "मनाई",
})

_ANTONYM_PAIRS = (
    ({"cancel", "cancelled", "canceled"}, {"renew", "renewed"}),
    ({"grant", "granted", "allow", "allowed", "permit", "permitted"}, {"revoke", "revoked", "deny", "denied", "prohibit", "prohibited", "forbid", "forbidden"}),
    ({"pass", "passed"}, {"fail", "failed"}),
    ({"succeed", "succeeded", "success"}, {"fail", "failed", "failure"}),
    ({"close", "closed"}, {"reopen", "reopened"}),
    ({"complete", "completed", "finished"}, {"pending", "incomplete", "unfinished"}),
    ({"waive", "waived", "free"}, {"charge", "charged"}),
    ({"rise", "rises", "rose", "above", "increase", "increases", "increased"}, {"drop", "drops", "dropped", "below", "decrease", "decreases", "decreased", "reduce", "reduces", "reduced"}),
    ({"receive", "received", "inbound"}, {"ship", "shipped", "outbound", "dispatch", "dispatched"}),
    ({"require", "requires", "required", "mandatory"}, {"optional", "without"}),
    ({"enable", "enabled"}, {"disable", "disabled"}),
    ({"include", "included"}, {"exclude", "excluded"}),
    ({"accept", "accepted", "approve", "approved"}, {"reject", "rejected", "decline", "declined"}),
    ({"valid", "active"}, {"invalid", "expired"}),
    ({"माफ़"}, {"अनिवार्य"}),
    ({"अनिवार्य", "आवश्यक", "बंधनकारक"}, {"वैकल्पिक", "ऐच्छिक"}),
    ({"परवानगी", "अनुमति"}, {"मनाई", "प्रतिबंधित", "वर्जित", "मना"}),
    ({"रद्द", "नामंजूर", "अस्वीकृत"}, {"होणार", "आयोजित", "सुरू", "चालू", "मंज़ूर", "मंजूर"}),
    ({"न्यूनतम"}, {"कोणतीही"}),
    ({"समाविष्ट"}, {"वगळण्यात", "वगळले"}),
    ({"उपलब्ध", "available"}, {"संपला", "संपले", "अनुपलब्ध", "unavailable"}),
)

_DOMAIN_EXPANSIONS = (
    (re.compile(r"\bPRs?\b"), "pull request"),
    (re.compile(r"\bCI\b"), "continuous integration"),
    (re.compile(r"\bQA\b"), "quality assurance"),
    (re.compile(r"\bDB\b"), "database"),
    (re.compile(r"\bSLA\b"), "service level agreement"),
    (re.compile(r"\b(?:MFA|2FA)\b"), "two factor authentication"),
    (re.compile(r"\bmicroservices?\b", re.IGNORECASE), "service"),
)

_DEVANAGARI_TO_LATIN_MAP = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "अं": "an", "ॲ": "a", "ऑ": "o",
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॅ": "a", "ॉ": "o", "ं": "n", "ः": "h", "्": "",
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "f", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "k", "ख़": "kh", "ग़": "g", "ज़": "z", "फ़": "f", "ड़": "d", "ढ़": "dh",
}
_DEVANAGARI_CONSONANTS = frozenset("कखगघङचछजझञटठडढणतथदधनपफबभमयरलळवशषसह")
_DEVANAGARI_MATRAS = frozenset("ािीुूृेैोौॅॉ्")

_CORE_BUSINESS_SYNONYM_GROUPS = (
    {"bill", "invoice", "bills", "invoices", "बिल", "चालान", "बिलाची"},
    {"payment", "pay", "paid", "भुगतान", "पेमेंट"},
    {"pending", "due", "remaining", "लंबित", "प्रलंबित", "बाकी"},
    {"unavailable", "closed", "down", "बंद", "अनुपलब्ध"},
    {"fault", "error", "issue", "failure", "failed", "बिघाड", "विफलता", "विफल", "त्रुटि"},
    {"service", "services", "सेवा"},
    {"maintenance", "देखभाल", "मेंटेनेंस"},
    {"scheduled", "planned", "नियोजित", "निर्धारित"},
    {"days", "day", "दिन", "दिनों", "दिवस", "दिवसांत"},
    {"working", "business", "कार्यदिवस", "कार्यदिवसों", "कामकाजाच्या"},
    {"advance", "advances", "आगाऊ", "अग्रिम"},
    {"travel", "प्रवास", "यात्रा"},
    {"approved", "approval", "मंजूर", "स्वीकृत"},
    {"compress", "compressed", "zip", "zipped"},
    {"archive", "archives", "log", "logs", "files"},
    {"smoke", "sanity"},
    {"test", "tests", "check", "checks"},
)
_CONCEPT_BY_TERM = {
    term: f"c{idx}"
    for idx, group in enumerate(_CORE_BUSINESS_SYNONYM_GROUPS)
    for term in group
}


def normalize_domain_terminology(text):
    """Expand conservative technical/business abbreviations without mutating source text."""
    if not isinstance(text, str) or not text:
        return ""
    out = text
    for pat, repl in _DOMAIN_EXPANSIONS:
        out = pat.sub(repl, out)
    return out


def devanagari_to_latin(text):
    """Phonetic Devanagari-to-Latin transliteration for cross-script loanword matching."""
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        mapped = _DEVANAGARI_TO_LATIN_MAP.get(ch)
        if mapped is not None:
            out.append(mapped)
            if (
                ch in _DEVANAGARI_CONSONANTS
                and i + 1 < n
                and text[i + 1] not in _DEVANAGARI_MATRAS
                and not text[i + 1].isspace()
            ):
                out.append("a")
        else:
            out.append(ch)
    return "".join(out)


def _char_trigrams(text):
    s = re.sub(r"\s+", " ", devanagari_to_latin(text.lower())).strip()
    if len(s) < 3:
        return {s} if s else set()
    return {s[i:i + 3] for i in range(len(s) - 2)}


def compute_alternative_similarity(text_a, text_b):
    """Return (trigram_jaccard, concept_overlap, min_token_count) independent of embeddings."""
    norm_a = normalize_domain_terminology(text_a)
    norm_b = normalize_domain_terminology(text_b)

    ga = _char_trigrams(norm_a)
    gb = _char_trigrams(norm_b)
    trigram_sim = (len(ga & gb) / len(ga | gb)) if (ga and gb) else 0.0

    toks_a = [
        tok.strip(".,;:!?\"'()[]{}—–-।")
        for tok in norm_a.lower().split()
    ]
    toks_b = [
        tok.strip(".,;:!?\"'()[]{}—–-।")
        for tok in norm_b.lower().split()
    ]
    ca = {_CONCEPT_BY_TERM.get(t, devanagari_to_latin(t)) for t in toks_a if len(t) > 1}
    cb = {_CONCEPT_BY_TERM.get(t, devanagari_to_latin(t)) for t in toks_b if len(t) > 1}
    concept_sim = (len(ca & cb) / min(len(ca), len(cb))) if (ca and cb) else 0.0
    min_len = min(len([t for t in toks_a if t]), len([t for t in toks_b if t]))
    return trigram_sim, concept_sim, min_len


def evaluate_candidate_review(text_a, text_b, hybrid_score, has_signals, threshold=0.75):
    """Determine if a sub-threshold conflict-free pair merits bounded candidate review."""
    if has_signals or hybrid_score >= threshold or hybrid_score < 0.15:
        return False, ""
    if hybrid_score >= 0.60:
        return True, "Borderline semantic similarity with zero critical conflicts"

    trigram_sim, concept_sim, min_len = compute_alternative_similarity(text_a, text_b)
    if hybrid_score >= 0.45 and (trigram_sim >= 0.22 or concept_sim >= 0.35):
        return True, "Moderate semantic similarity corroborated by lexical/cross-script overlap"
    if min_len <= 5 and concept_sim >= 0.60:
        return True, "Short-text core business concept match"
    return False, ""


def _normalize_digits(text):
    """Convert Unicode decimal digits (e.g., Devanagari ०-९) to ASCII 0-9."""
    out = []
    for ch in text:
        if ch.isdigit() and not ch.isascii():
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except ValueError:
                pass
        out.append(ch)
    return "".join(out)


def _validate_inputs(text_a, text_b, semantic_score):
    """Validate pair texts and cosine similarity score."""
    if not isinstance(text_a, str) or not text_a.strip():
        raise HybridMatchingError("text_a must be a non-empty string.")
    if not isinstance(text_b, str) or not text_b.strip():
        raise HybridMatchingError("text_b must be a non-empty string.")
    return _validate_score(semantic_score)


def _span_overlaps(start, end, spans):
    """Return True if [start, end) overlaps any existing span."""
    return any(not (end <= s or start >= e) for s, e in spans)


def _extract_identifiers(text):
    """Extract normalized IDs, codes, dotted versions, and contextual reference numbers."""
    norm = _normalize_digits(text)
    ids = set()
    spans = []

    # Dotted versions like v2.4.1, 3.1.0 (at least 2 dots so decimals like 1.5 are unaffected)
    for m in re.finditer(r"\bv?(\d+(?:\.\d+){2,3})\b", norm, flags=re.IGNORECASE):
        ids.add(f"ver:{m.group(1)}")
        spans.append(m.span())

    # Prefixed/hyphenated alphanumeric codes like PO-4418, #8831-A, SKU-12B
    for m in re.finditer(r"(?:#|\b)([A-Za-z]{1,6}-\d+[A-Za-z0-9-]*|\d{3,}-[A-Za-z0-9]+)\b", norm):
        ids.add(f"code:{m.group(1).lower()}")
        spans.append(m.span())

    # Contextual IDs in English, Hindi, and Marathi
    ctx_pattern = (
        r"(?:\b(?:order|ticket|account|invoice|po|ref|id|scheme|train)\b|क्रमांक|संख्या|ऑर्डर)"
        r"\s*(?:no\.?|number|#)?\s*[:#-]?\s*([A-Za-z0-9-]+)"
    )
    for m in re.finditer(ctx_pattern, norm, flags=re.IGNORECASE):
        val = m.group(1).lstrip("#").lower()
        if any(ch.isdigit() for ch in val):
            ids.add(f"ref:{val}")
            spans.append(m.span(1))

    return ids, spans


def _extract_dates(text):
    """Extract canonical dates, explicit years, and weekday references."""
    norm = _normalize_digits(text).lower()
    dates = set()
    spans = []

    def _add_full(yr, mo, dy, span):
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            dates.add(("full", yr, mo, dy))
            spans.append(span)

    # ISO / YYYY-M-D dates: 2026-03-31 or 2026/03/31
    for m in re.finditer(rf"{_WB_L}((?:19|20)\d{{2}})[/-](\d{{1,2}})[/-](\d{{1,2}}){_WB_R}", norm):
        _add_full(int(m.group(1)), int(m.group(2)), int(m.group(3)), m.span())

    # Numeric DD/MM/YYYY, MM/DD/YYYY, DD-MM-YYYY, or DD.MM.YYYY
    for m in re.finditer(rf"{_WB_L}(\d{{1,2}})[/.-](\d{{1,2}})[/.-]((?:19|20)\d{{2}}){_WB_R}", norm):
        if _span_overlaps(m.start(), m.end(), spans):
            continue
        p1, p2, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if p1 > 12 and 1 <= p2 <= 12 and p1 <= 31:
            _add_full(yr, p2, p1, m.span())
        elif p2 > 12 and 1 <= p1 <= 12 and p2 <= 31:
            _add_full(yr, p1, p2, m.span())
        elif 1 <= p1 <= 12 and 1 <= p2 <= 12:
            if p1 == p2:
                _add_full(yr, p1, p2, m.span())
            else:
                dates.add(("ambig_full", yr, p1, p2))
                spans.append(m.span())

    month_alt = "|".join(re.escape(k) for k in sorted(_MONTH_NUM, key=len, reverse=True))
    # Month + day(st|nd|rd|th)? (+ optional year)
    for m in re.finditer(
        rf"{_WB_L}({month_alt})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+((?:19|20)\d{{2}}))?{_WB_R}",
        norm,
    ):
        if _span_overlaps(m.start(), m.end(), spans):
            continue
        mo = _MONTH_NUM[m.group(1)]
        dy = int(m.group(2))
        if 1 <= dy <= 31:
            if m.group(3):
                _add_full(int(m.group(3)), mo, dy, m.span())
            else:
                dates.add(("md", mo, dy))
                spans.append(m.span())

    # Day(st|nd|rd|th)? + month (+ optional year), e.g., 31st March 2026 or 1 एप्रिल 2026
    for m in re.finditer(
        rf"{_WB_L}(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_alt})(?:,?\s+((?:19|20)\d{{2}}))?{_WB_R}",
        norm,
    ):
        if _span_overlaps(m.start(), m.end(), spans):
            continue
        dy = int(m.group(1))
        mo = _MONTH_NUM[m.group(2)]
        if 1 <= dy <= 31:
            if m.group(3):
                _add_full(int(m.group(3)), mo, dy, m.span())
            else:
                dates.add(("md", mo, dy))
                spans.append(m.span())

    # Month + Year without day, e.g., April 2026
    for m in re.finditer(rf"{_WB_L}({month_alt})\s+((?:19|20)\d{{2}}){_WB_R}", norm):
        if _span_overlaps(m.start(), m.end(), spans):
            continue
        dates.add(("ym", int(m.group(2)), _MONTH_NUM[m.group(1)]))
        spans.append(m.span())

    # Standalone 4-digit years (1900-2099) outside parsed dates
    for m in re.finditer(rf"{_WB_L}((?:19|20)\d{{2}}){_WB_R}", norm):
        if not _span_overlaps(m.start(), m.end(), spans):
            dates.add(("year", int(m.group(1))))
            spans.append(m.span())

    # Weekdays across English, Hindi, and Marathi
    weekdays = set()
    for tok in norm.split():
        cleaned = tok.strip(".,;:!?\"'()[]{}—–-।")
        if cleaned in _WEEKDAY_CANONICAL:
            weekdays.add(_WEEKDAY_CANONICAL[cleaned])

    return dates, weekdays, spans


def _date_compatible(item, other_dates):
    """Return True if a canonical date item matches or is a compatible subset of other_dates."""
    if item in other_dates:
        return True
    kind = item[0]
    if kind == "full":
        _, yr, mo, dy = item
        for o in other_dates:
            if o == ("md", mo, dy) or o == ("ym", yr, mo) or o == ("year", yr):
                return True
            if o[0] == "ambig_full" and o[1] == yr and ((o[2] == mo and o[3] == dy) or (o[2] == dy and o[3] == mo)):
                return True
    elif kind == "ambig_full":
        _, yr, p1, p2 = item
        for o in other_dates:
            if o[0] == "full" and o[1] == yr and ((o[2] == p1 and o[3] == p2) or (o[2] == p2 and o[3] == p1)):
                return True
            if o[0] == "md" and ((o[1] == p1 and o[2] == p2) or (o[1] == p2 and o[2] == p1)):
                return True
            if o in (("ym", yr, p1), ("ym", yr, p2), ("year", yr)):
                return True
    elif kind == "md":
        _, mo, dy = item
        for o in other_dates:
            if o[0] == "full" and o[2] == mo and o[3] == dy:
                return True
            if o[0] == "ambig_full" and ((o[2] == mo and o[3] == dy) or (o[2] == dy and o[3] == mo)):
                return True
    elif kind == "ym":
        _, yr, mo = item
        for o in other_dates:
            if o[0] == "full" and o[1] == yr and o[2] == mo:
                return True
            if o[0] == "ambig_full" and o[1] == yr and (o[2] == mo or o[3] == mo):
                return True
    elif kind == "year":
        _, yr = item
        for o in other_dates:
            if len(o) >= 2 and o[1] == yr and o[0] in ("full", "ambig_full", "ym"):
                return True
    return False


def _format_date_token(item):
    """Format canonical date tuple into a concise readable label."""
    kind = item[0]
    if kind == "full":
        return f"{item[1]:04d}-{item[2]:02d}-{item[3]:02d}"
    if kind == "ambig_full":
        return f"{item[1]:04d}-{item[2]:02d}/{item[3]:02d}"
    if kind == "md":
        return f"{item[1]:02d}-{item[2]:02d}"
    if kind == "ym":
        return f"{item[1]:04d}-{item[2]:02d}"
    return str(item[1])


def _parse_number_token(tok):
    """Parse ASCII/comma-grouped number string or number word to float."""
    cleaned = tok.replace(",", "")
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        return float(cleaned)
    low = tok.lower()
    if low in _ASCII_NUMBER_WORDS:
        return _ASCII_NUMBER_WORDS[low]
    if tok in _INDIC_NUMBER_WORDS:
        return _INDIC_NUMBER_WORDS[tok]
    return None


def _extract_numeric_quantities(text, excluded_spans):
    """Extract normalized quantities, currencies, durations, weights, lengths, and percentages."""
    norm = _normalize_digits(text)
    lower = norm.lower()
    quantities = set()
    consumed = list(excluded_spans)

    # Ignore structural document markers (e.g., "Step 1", "Section 3", "Page 2")
    marker_pat = r"\b(?:step|section|chapter|part|figure|fig\.?|table|page|note|appendix|clause|bullet|item)\s+\d+\b"
    for m in re.finditer(marker_pat, lower):
        consumed.append(m.span())

    # Normalized half-hour / fractional durations BEFORE generic "half" percentage
    for m in re.finditer(rf"{_WB_L}(?:half\s+(?:an?\s+)?hour|आधा\s+घंटा|अर्धा\s+तास){_WB_R}", lower):
        if not _span_overlaps(m.start(), m.end(), consumed):
            quantities.add(("time_min", 30.0))
            consumed.append(m.span())

    # Normalized percentages: "by half" / "50%" / "50 percent" / "50 प्रतिशत" / "५० टक्के"
    for m in re.finditer(rf"{_WB_L}(?:by\s+half|cut\s+in\s+half){_WB_R}", lower):
        if not _span_overlaps(m.start(), m.end(), consumed):
            quantities.add(("pct", 50.0))
            consumed.append(m.span())

    for m in re.finditer(rf"{_WB_L}(\d+(?:\.\d+)?)\s*(?:%|percent|प्रतिशत|टक्के|फ़ीसदी){_WB_R}", lower):
        if not _span_overlaps(m.start(), m.end(), consumed):
            quantities.add(("pct", float(m.group(1))))
            consumed.append(m.span())

    # Time & calendar duration normalization (minutes base for min..week, months base for month/year)
    all_word_keys = sorted(
        list(_ASCII_NUMBER_WORDS.keys()) + list(_INDIC_NUMBER_WORDS.keys()),
        key=len,
        reverse=True,
    )
    num_word_alt = "|".join(re.escape(k) for k in all_word_keys)
    unit_scales = (
        (r"minutes?|mins?|min|मिनटों?|मिनिटां(?:चा|ची|चे|च्या|त|नी)?|मिनिटे", "time_min", 1.0),
        (r"hours?|hrs?|hr|घंटों?|घंटा|घंटे|तासां(?:चा|ची|चे|च्या|त|नी)?|तास", "time_min", 60.0),
        (r"days?|दिनों|दिन|दिवसां(?:चा|ची|चे|च्या|त|नी)?|दिवस", "time_min", 1440.0),
        (r"weeks?|सप्ताह|हफ्तों?|हफ्ते|आठवड्यां?(?:चा|ची|चे|च्या|त|नी)?|आठवडा|आठवडे", "time_min", 10080.0),
        (r"months?|महीनों?|महीना|महीने|महिन्यां(?:चा|ची|चे|च्या|त|नी)?|महिना", "months", 1.0),
        (r"years?|yrs?|सालों?|साल|वर्षों?|वर्षां(?:चा|ची|चे|च्या|त|नी)?|वर्ष", "months", 12.0),
        (r"kilograms?|kgs?|kg|किलोग्राम|किलो", "weight_g", 1000.0),
        (r"grams?|g|ग्राम", "weight_g", 1.0),
        (r"kilometers?|kilometres?|kms?|km|किलोमीटर", "length_m", 1000.0),
        (r"meters?|metres?|मीटर", "length_m", 1.0),
    )
    for unit_pat, dim, scale in unit_scales:
        dur_pat = rf"{_WB_L}(\d+(?:,\d+)*(?:\.\d+)?|{num_word_alt})(?:\s+|-)({unit_pat}){_WB_R}"
        for m in re.finditer(dur_pat, lower):
            if _span_overlaps(m.start(), m.end(), consumed):
                continue
            val = _parse_number_token(m.group(1))
            if val is not None:
                quantities.add((dim, round(val * scale, 6)))
                consumed.append(m.span())

    # Shorthand suffixes: $110k, 1.5k, 2.5M (million)
    for m in re.finditer(rf"(?:USD|INR|Rs\.?|EUR|\$|₹|€)?\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*([kKmM]){_WB_R}", norm):
        if _span_overlaps(m.start(), m.end(), consumed):
            continue
        base = float(m.group(1).replace(",", ""))
        suffix = m.group(2).lower()
        scale = 1000.0 if suffix == "k" else 1000000.0
        quantities.add(("num", round(base * scale, 6)))
        consumed.append(m.span())

    # Compound word/digit multipliers: "five thousand", "पांच हजार", "2.5 lakh", "१.५ लाख"
    mult_pat = (
        rf"{_WB_L}(\d+(?:,\d+)*(?:\.\d+)?|{num_word_alt})\s+"
        rf"(dozen|hundred|thousand|lakhs?|crores?|million|हजार|सौ|लाख|करोड़|कोटी){_WB_R}"
    )
    for m in re.finditer(mult_pat, lower):
        if _span_overlaps(m.start(), m.end(), consumed):
            continue
        base = _parse_number_token(m.group(1))
        scale = _parse_number_token(m.group(2).rstrip("s"))
        if scale is None:
            scale = _parse_number_token(m.group(2))
        if base is not None and scale is not None:
            quantities.add(("num", round(base * scale, 6)))
            consumed.append(m.span())

    # Remaining plain numeric literals outside excluded/consumed spans
    for m in re.finditer(rf"{_WB_L}(\d+(?:,\d+)*(?:\.\d+)?){_WB_R}", norm):
        if _span_overlaps(m.start(), m.end(), consumed):
            continue
        val = float(m.group(1).replace(",", ""))
        quantities.add(("num", round(val, 6)))
        consumed.append(m.span())

    # Standalone small non-unit frequency cues
    if re.search(rf"{_WB_L}(?:twice|दो\s+बार|दोनदा){_WB_R}", lower):
        quantities.add(("freq", 2.0))
    elif re.search(rf"{_WB_L}(?:once|एक\s+बार|एकदा){_WB_R}", lower):
        quantities.add(("freq", 1.0))

    return quantities, consumed


def _extract_sequence_and_label_tokens(text, consumed_spans):
    """Extract standalone number/ordinal words and explicit series/letter designators outside unit/date spans."""
    norm = _normalize_digits(text)
    lower = norm.lower()
    seq_nums = set()
    labels = set()

    # Skip indefinite/pronoun collocations like "no one", "this one", "each one", "any one", "every one"
    pronoun_one_spans = [
        m.span()
        for m in re.finditer(r"\b(?:no|this|that|each|any|every|which)\s+one\b", lower)
    ]
    blocked_spans = list(consumed_spans) + pronoun_one_spans

    seq_vocab = {**_STANDALONE_SEQ_NUMBER_WORDS, **_ORDINAL_WORDS}
    seq_alt = "|".join(re.escape(k) for k in sorted(seq_vocab, key=len, reverse=True))
    seq_pat = rf"(?<![\w\u0900-\u097F-])({seq_alt})(?![\w\u0900-\u097F-])"
    for m in re.finditer(seq_pat, lower):
        if _span_overlaps(m.start(), m.end(), blocked_spans):
            continue
        seq_nums.add(("seq_num", seq_vocab[m.group(1)]))

    # Explicit series labels (alpha, beta, gamma, ...)
    series_alt = "|".join(sorted(_SERIES_LABEL_WORDS))
    for m in re.finditer(rf"(?<![\w-])({series_alt})(?![\w-])", lower):
        if not _span_overlaps(m.start(), m.end(), blocked_spans):
            labels.add(f"series:{m.group(1)}")

    # Trailing/clause-final uppercase single-letter designators (e.g., "Item A", "Test entry B")
    for m in re.finditer(r"(?<=\s)([A-Z])(?=$|[.,;:)\]])", norm):
        if not _span_overlaps(m.start(), m.end(), blocked_spans):
            labels.add(f"code_char:{m.group(1).lower()}")

    return seq_nums, labels


_EVENT_CLAUSE_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "must", "should", "shall", "will", "would", "can", "could", "may", "might",
    "to", "in", "on", "of", "for", "with", "by", "from", "at", "as", "it",
    "that", "this", "these", "those", "all", "every", "each", "only", "then",
    "का", "की", "के", "को", "से", "में", "पर", "ने", "है", "हैं", "होगा",
    "होगी", "होना", "करना", "करने", "लेना", "लेने", "देना", "आवश्यक", "जरूरी",
    "आहे", "आहेत", "केली", "केला", "केले", "जाईल", "जाते", "होते", "असते",
    "ते", "त्या", "हा", "ही", "हे", "सर्व", "नवीन", "आधी", "नंतर",
})

_ROLE_STOPWORDS = frozenset({
    "the", "a", "an", "this", "that", "all", "any", "our", "their", "its",
    "एक", "इस", "उस", "सभी", "सर्व", "त्या", "या",
})


def _clean_role_phrase(raw_phrase):
    """Normalize an actor/recipient phrase into comparable stem tokens."""
    cleaned = re.sub(r"[^\w\s\u0900-\u097F-]", " ", raw_phrase.lower())
    tokens = []
    for tok in cleaned.split():
        if tok in _ROLE_STOPWORDS:
            continue
        # Light Marathi/Hindi oblique stem normalization for role nouns
        if not tok.isascii() and len(tok) > 4:
            if tok.endswith("्या"):
                tok = tok[:-2]
            elif tok.endswith("ा"):
                tok = tok[:-1]
        tokens.append(tok)
    return tuple(tokens)


def _roles_overlap_ratio(role_a, role_b):
    if not role_a or not role_b:
        return 0.0
    set_a = set(role_a)
    set_b = set(role_b)
    return len(set_a & set_b) / min(len(set_a), len(set_b))


def _extract_role_relations(text):
    """Extract canonical directional actor-counterparty role tuples across EN, HI, MR."""
    relations = []
    for sentence in re.split(r"[.;।!?]+", text):
        sent = sentence.strip()
        if not sent:
            continue
        low = sent.lower()

        # English passive transfer: "<obj> assigned/sent/escalated to <target> by <agent>"
        m = re.search(
            r"\b(?:assigned|escalated|sent|submitted|issued|delegated|delivered)\s+to\s+([^,]+?)\s+by\s+([^,]+)$",
            low,
        )
        if m:
            target = _clean_role_phrase(m.group(1))
            agent = _clean_role_phrase(m.group(2))
            if agent and target and agent != target:
                relations.append(("transfer", agent, target))
            continue

        # English active transfer: "<actor> sent/submitted/issued/... to/for <target>"
        m = re.match(
            r"^(.+?)\s+\b(?:sent|send|submitted|submit|forwarded|forward|issued|issue|delivered|deliver|shipped|ship|transferred|transfer|assigned|assign|escalated|escalate|paid|granted)\b\s+.+?\b(?:to|for)\s+(.+)$",
            low,
        )
        if m:
            actor = _clean_role_phrase(m.group(1))
            target = _clean_role_phrase(m.group(2))
            if actor and target and len(actor) <= 5 and len(target) <= 5 and actor != target:
                relations.append(("transfer", actor, target))
            continue

        # English receive (converse of transfer): "<receiver> received/obtained ... from <source>" => source -> receiver
        m = re.match(
            r"^(.+?)\s+\b(?:received|receive|obtained|obtain|collected|collect)\b\s+.+?\bfrom\s+(.+)$",
            low,
        )
        if m:
            receiver = _clean_role_phrase(m.group(1))
            source = _clean_role_phrase(m.group(2))
            if receiver and source and len(receiver) <= 5 and len(source) <= 5 and receiver != source:
                relations.append(("transfer", source, receiver))
            continue

        # English request: "<requester> requested/asked/demanded ... from <source>"
        m = re.match(
            r"^(.+?)\s+\b(?:requested|request|asked|ask|demanded|demand)\b\s+.+?\bfrom\s+(.+)$",
            low,
        )
        if m:
            requester = _clean_role_phrase(m.group(1))
            source = _clean_role_phrase(m.group(2))
            if requester and source and len(requester) <= 5 and len(source) <= 5 and requester != source:
                relations.append(("request", requester, source))
            continue

        # Hindi ergative: "<actor> ने <counterparty> से/को <rest>"
        m = re.match(r"^(.+?)\s+ने\s+(.+?)\s+(?:से|को)\s+(.+)$", sent)
        if m:
            actor = _clean_role_phrase(m.group(1))
            other = _clean_role_phrase(m.group(2))
            tail = m.group(3)
            if actor and other and len(actor) <= 5 and len(other) <= 5 and actor != other:
                if any(v in tail for v in ("प्राप्त", "हासिल", "मिली", "मिला", "लिया", "ली")):
                    relations.append(("transfer", other, actor))
                elif any(v in tail for v in ("मांग", "माँगा", "माँगी", "अनुरोध")):
                    relations.append(("request", actor, other))
                elif any(v in tail for v in ("भेज", "दिया", "दी", "जारी", "सौंपा", "सौंपी")):
                    relations.append(("transfer", actor, other))
            continue

        # Marathi ergative: "<actor>ने <counterparty>(कडे|ला|पासून) <rest>"
        m = re.match(r"^(.+?)ने\s+(.+?)(?:कडे|ला|पासून)\s+(.+)$", sent)
        if m:
            actor = _clean_role_phrase(m.group(1))
            other = _clean_role_phrase(m.group(2))
            tail = m.group(3)
            if actor and other and len(actor) <= 5 and len(other) <= 5 and actor != other:
                if any(v in tail for v in ("मागणी", "विनंती")):
                    relations.append(("request", actor, other))
                elif any(v in tail for v in ("मिळाल", "प्राप्त", "घेतल")):
                    relations.append(("transfer", other, actor))
                elif any(v in tail for v in ("पाठव", "दिल", "सुपूर्द", "सोपव")):
                    relations.append(("transfer", actor, other))

    return tuple(relations)


def _detect_role_conflict(rels_a, rels_b):
    """Return (detail_a, detail_b) if actor/recipient roles are explicitly swapped."""
    for kind_a, a1, a2 in rels_a:
        for kind_b, b1, b2 in rels_b:
            if kind_a != kind_b:
                continue
            cross_1 = _roles_overlap_ratio(a1, b2)
            cross_2 = _roles_overlap_ratio(a2, b1)
            same_1 = _roles_overlap_ratio(a1, b1)
            same_2 = _roles_overlap_ratio(a2, b2)
            if cross_1 >= 0.5 and cross_2 >= 0.5 and same_1 < 0.5 and same_2 < 0.5:
                return f"{' '.join(a1)} -> {' '.join(a2)}", f"{' '.join(b1)} -> {' '.join(b2)}"
    return None


def _tokenize_event_clause(clause):
    cleaned = re.sub(r"[^\w\s\u0900-\u097F-]", " ", clause.lower())
    return frozenset(
        tok for tok in cleaned.split()
        if len(tok) > 1 and tok not in _EVENT_CLAUSE_STOPWORDS
    )


def _extract_event_orders(text):
    """Extract canonical (earlier_tokens, later_tokens) event sequence pairs."""
    orders = []
    for sentence in re.split(r"[.;।!?]+", text):
        sent = sentence.strip()
        if not sent:
            continue
        low = sent.lower()
        earlier, later = None, None

        # English fronted temporal clause: "Before/After X, Y"
        m = re.match(r"^(?:before|prior to|ahead of)\s+([^,]+?),\s*(.+)$", low)
        if m:
            earlier, later = m.group(2), m.group(1)
        elif (m := re.match(r"^(?:after|following)\s+([^,]+?),\s*(.+)$", low)):
            earlier, later = m.group(1), m.group(2)
        # English medial temporal connective: "X before/after Y"
        elif (m := re.match(r"^(.+?)\s+\b(?:before|prior to|ahead of)\b\s+(.+)$", low)):
            earlier, later = m.group(1), m.group(2)
        elif (m := re.match(r"^(.+?)\s+\b(?:after|following)\b\s+(.+)$", low)):
            earlier, later = m.group(2), m.group(1)
        # Hindi: "<later> से पहले/पूर्व <earlier>" or "<earlier> के बाद/पश्चात <later>"
        elif (m := re.match(r"^(.+?)\s+(?:से\s+पहले|से\s+पूर्व)\s+(.+)$", sent)):
            earlier, later = m.group(2), m.group(1)
        elif (m := re.match(r"^(.+?)\s+(?:होने\s+के\s+बाद|के\s+बाद|के\s+पश्चात)\s+(.+)$", sent)):
            earlier, later = m.group(1), m.group(2)
        # Marathi: "<later> आधी/पूर्वी/अगोदर <earlier>" or "<earlier> झाल्यानंतर/नंतर <later>"
        elif (m := re.match(r"^(.+?)\s+(?:च्या\s+आधी|च्या\s+पूर्वी|च्या\s+अगोदर|आधी|पूर्वी|अगोदर)\s+(.+)$", sent)):
            earlier, later = m.group(2), m.group(1)
        elif (m := re.match(r"^(.+?)(?:झाल्यानंतर|\s+नंतर)\s+(.+)$", sent)):
            earlier, later = m.group(1), m.group(2)

        if earlier and later:
            t1 = _tokenize_event_clause(earlier)
            t2 = _tokenize_event_clause(later)
            if t1 and t2 and t1 != t2:
                orders.append((t1, t2))
    return tuple(orders)


def _clause_overlap(tokens_a, tokens_b):
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / min(len(tokens_a), len(tokens_b))


def _detect_event_order_conflict(orders_a, orders_b):
    """Return (detail_a, detail_b) if two event sequences are symmetrically inverted."""
    for e1_a, e2_a in orders_a:
        for e1_b, e2_b in orders_b:
            cross_1 = _clause_overlap(e1_a, e2_b)
            cross_2 = _clause_overlap(e2_a, e1_b)
            para_1 = _clause_overlap(e1_a, e1_b)
            para_2 = _clause_overlap(e2_a, e2_b)
            if (
                cross_1 >= 0.45
                and cross_2 >= 0.45
                and cross_1 > para_1
                and cross_2 > para_2
            ):
                return (
                    f"{' '.join(sorted(e1_a)[:3])} -> {' '.join(sorted(e2_a)[:3])}",
                    f"{' '.join(sorted(e1_b)[:3])} -> {' '.join(sorted(e2_b)[:3])}",
                )
    return None


def _extract_entities(text):
    """Extract canonical locations, organizations, products/services, and person names across EN, HI, MR."""
    locations = set()
    organizations = set()
    persons = set()
    lower = text.lower()

    # Known locations across English, Hindi, and Marathi
    for loc_variant, canonical in _CANONICAL_LOCATIONS.items():
        if loc_variant.isascii():
            if re.search(rf"\b{re.escape(loc_variant)}\b", lower):
                locations.add(f"loc:{canonical}")
        elif loc_variant in text:
            locations.add(f"loc:{canonical}")

    # Contextual English locations (e.g., "hub in Kochi", "office at Vadodara")
    for m in re.finditer(
        r"\b(?:located|based|hub|office|branch|plant|depot|facility|warehouse)\s+(?:in|at|near)\s+([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+)?)\b",
        text,
    ):
        cand = m.group(1).strip()
        if cand not in _COMMON_NON_ENTITY_CAPITALIZED and cand.lower() not in _GENERIC_TITLE_WORDS:
            canonical = _CANONICAL_LOCATIONS.get(cand.lower(), cand.lower())
            locations.add(f"loc:{canonical}")

    # Contextual Hindi/Marathi locations (e.g., "कोल्हापूर विभागातील", "लखनऊ क्षेत्रीय कार्यालय")
    for m in re.finditer(
        r"([\u0900-\u097F]{2,})\s+(?:क्षेत्रीय\s+कार्यालय|विभाग(?:ातील|ात|ाचे|ीय)?|कार्यालय(?:ात|ाचे)?|शाखा|जिल्हा|जिले|शहर|येथे)",
        text,
    ):
        cand = m.group(1).strip()
        if cand not in _DEVANAGARI_NON_ENTITY_TOKENS:
            canonical = _CANONICAL_LOCATIONS.get(cand, cand)
            locations.add(f"loc:{canonical}")

    # English multi-word capitalized organization / service phrases
    org_pat = r"\b([A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+)+)\b"
    for m in re.finditer(org_pat, text):
        words = m.group(1).split()
        while words and words[0] in _COMMON_NON_ENTITY_CAPITALIZED:
            words = words[1:]
        if len(words) < 2:
            continue
        low_words = [w.lower() for w in words]
        if all(w in _GENERIC_TITLE_WORDS or w.title() in _COMMON_NON_ENTITY_CAPITALIZED for w in low_words):
            continue
        prefix_window = lower[max(0, m.start() - 22):m.start()]
        has_org_indicator = any(w in _ORG_INDICATOR_WORDS for w in low_words)
        has_org_prep = bool(
            re.search(r"\b(?:with|to|from|by|at|for|via|issued|signed)(?:\s+(?:the|a|an))?\s+$", prefix_window)
        )
        if has_org_indicator or has_org_prep:
            organizations.add(f"org:{' '.join(low_words)}")

    # English person names (assignee / reviewer / actor cues and subject action verbs)
    person_cue_pat = (
        r"\b(?:assigned to|escalated to|reported to|approved by|reviewed by|"
        r"managed by|handled by|submitted by|requested by|created by|contact|assignee)\s+"
        r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b"
    )
    for m in re.finditer(person_cue_pat, text):
        pwords = m.group(1).split()
        low_p = [w.lower() for w in pwords]
        if (
            all(w not in _ORG_INDICATOR_WORDS and w not in _GENERIC_TITLE_WORDS and w not in _CANONICAL_LOCATIONS for w in low_p)
            and pwords[0] not in _COMMON_NON_ENTITY_CAPITALIZED
        ):
            persons.add(f"person:{' '.join(low_p)}")

    person_subj_pat = (
        r"(?:^|[.!?]\s+)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\s+"
        r"(?:approved|reviewed|submitted|requested|rejected|assigned|escalated|sent|received|signed|confirmed|completed|verified)\b"
    )
    for m in re.finditer(person_subj_pat, text):
        pwords = m.group(1).split()
        low_p = [w.lower() for w in pwords]
        if (
            all(w not in _ORG_INDICATOR_WORDS and w not in _GENERIC_TITLE_WORDS and w not in _CANONICAL_LOCATIONS for w in low_p)
            and pwords[0] not in _COMMON_NON_ENTITY_CAPITALIZED
        ):
            persons.add(f"person:{' '.join(low_p)}")

    # Hindi/Marathi organization names anchored by business/org suffixes
    suffix_alt = "|".join(re.escape(s) for s in _DEVANAGARI_ORG_SUFFIXES)
    dev_org_pat = rf"((?:[\u0900-\u097F]+\s+){{1,3}}?(?:{suffix_alt}))(?![\w\u0900-\u097F])"
    for m in re.finditer(dev_org_pat, text):
        tokens = m.group(1).split()
        # Strip leading generic modifiers/postpositions while preserving the org suffix
        suffix_word_count = 2 if m.group(1).endswith("ट्रांसपोर्ट कंपनी") else 1
        prefix_tokens = tokens[:-suffix_word_count]
        while prefix_tokens and prefix_tokens[0] in _DEVANAGARI_NON_ENTITY_TOKENS:
            prefix_tokens = prefix_tokens[1:]
        if prefix_tokens and not any(tok in _DEVANAGARI_NON_ENTITY_TOKENS for tok in prefix_tokens):
            suffix_tok = tokens[-1]
            if suffix_tok in ("बैंक", "बँक"):
                after_words = text[m.end():].strip().split()
                if after_words and after_words[0].strip(".,।!?") in _DEVANAGARI_BANK_GENERIC_FOLLOWERS:
                    continue
            full_org = " ".join(prefix_tokens + tokens[-suffix_word_count:])
            organizations.add(f"org:{full_org}")

    # Hindi/Marathi person names before assignee/agent markers
    for m in re.finditer(
        r"([\u0900-\u097F]{2,}\s+[\u0900-\u097F]{2,})\s+(?:यांनी|यांना|यांच्याकडे|द्वारा)\b",
        text,
    ):
        ptoks = m.group(1).split()
        if all(t not in _DEVANAGARI_NON_ENTITY_TOKENS for t in ptoks):
            persons.add(f"person:{' '.join(ptoks)}")

    return locations, organizations, persons


def _polarity_profile(text):
    """Extract explicit/implicit negation presence and tokens cleanly across scripts."""
    lower = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    # "no later than" / "no more than" / "no less than" express bounds, not sentence negation
    normalized_for_neg = re.sub(
        r"\b(?:no|not)\s+(?:later|more|less)\s+than\b",
        "within",
        lower,
    )
    tokens = [
        tok.strip(".,;:!?\"'()[]{}—–-।")
        for tok in normalized_for_neg.split()
    ]
    tokens = [tok for tok in tokens if tok]
    token_set = set(tokens)

    explicit_neg = sum(1 for tok in tokens if tok in _EXPLICIT_NEGATIONS)
    if "कोणतीही" in token_set and "नाही" in token_set:
        explicit_neg = max(1, explicit_neg - 1)
    privative_neg = sum(1 for tok in tokens if tok in _PRIVATIVE_NEGATIONS)
    implicit_neg = sum(1 for tok in tokens if tok in _IMPLICIT_NEGATIVE_STATES)
    if re.search(r"\bzero\s+(?:extra\s+)?(?:charge|fee|cost|penalty)\b", lower):
        implicit_neg += 1

    return token_set, explicit_neg, implicit_neg, privative_neg


@dataclass(frozen=True)
class RecordFeatures:
    """Pre-extracted structural features for fast O(N) pipeline comparison."""

    text: str
    cleaned: str
    ids: frozenset[str]
    dates: frozenset[tuple]
    weekdays: frozenset[str]
    quantities: frozenset[tuple]
    locations: frozenset[str]
    organizations: frozenset[str]
    polarity_tokens: frozenset[str]
    explicit_neg: int
    implicit_neg: int
    privative_neg: int = 0
    persons: frozenset[str] = frozenset()
    role_relations: tuple = ()
    event_orders: tuple = ()
    seq_nums: frozenset[tuple] = frozenset()
    series_labels: frozenset[str] = frozenset()


_SCORE_OVERSHOOT_TOLERANCE = 1e-5


def _validate_score(semantic_score):
    """Validate finite cosine similarity score within [-1.0, 1.0] (clamping float32 overshoot)."""
    if isinstance(semantic_score, bool) or not isinstance(semantic_score, numbers.Real):
        raise HybridMatchingError("semantic_score must be a finite numeric value within [-1.0, 1.0].")
    score_val = float(semantic_score)
    if (
        not math.isfinite(score_val)
        or score_val < -1.0 - _SCORE_OVERSHOOT_TOLERANCE
        or score_val > 1.0 + _SCORE_OVERSHOOT_TOLERANCE
    ):
        raise HybridMatchingError("semantic_score must be a finite numeric value within [-1.0, 1.0].")
    if score_val > 1.0:
        return 1.0
    if score_val < -1.0:
        return -1.0
    return score_val


def extract_record_features(text):
    """Extract normalized IDs, dates, quantities, entities, and polarity profile once."""
    if not isinstance(text, str) or not text.strip():
        raise HybridMatchingError("text must be a non-empty string.")
    ids, id_spans = _extract_identifiers(text)
    dates, weekdays, date_spans = _extract_dates(text)
    nums, consumed_num_spans = _extract_numeric_quantities(text, id_spans + date_spans)
    seq_nums, series_labels = _extract_sequence_and_label_tokens(text, consumed_num_spans)
    locs, orgs, persons = _extract_entities(text)
    pol_tokens, exp_neg, imp_neg, priv_neg = _polarity_profile(text)
    role_rels = _extract_role_relations(text)
    ev_orders = _extract_event_orders(text)
    return RecordFeatures(
        text=text,
        cleaned=clean_text(text),
        ids=frozenset(ids),
        dates=frozenset(dates),
        weekdays=frozenset(weekdays),
        quantities=frozenset(nums),
        locations=frozenset(locs),
        organizations=frozenset(orgs),
        polarity_tokens=frozenset(pol_tokens),
        explicit_neg=exp_neg,
        implicit_neg=imp_neg,
        privative_neg=priv_neg,
        persons=frozenset(persons),
        role_relations=role_rels,
        event_orders=ev_orders,
        seq_nums=frozenset(seq_nums),
        series_labels=frozenset(series_labels),
    )


def _detect_polarity_difference_from_profiles(prof_a, prof_b):
    """Detect antonym reversals or asymmetric negation between two polarity profiles."""
    toks_a, exp_a, imp_a, priv_a = prof_a
    toks_b, exp_b, imp_b, priv_b = prof_b

    for side_a_words, side_b_words in _ANTONYM_PAIRS:
        hit_a1 = toks_a & side_a_words
        hit_b2 = toks_b & side_b_words
        if hit_a1 and hit_b2:
            return sorted(hit_a1)[0], sorted(hit_b2)[0], "antonym_or_polarity_reversal"
        hit_a2 = toks_a & side_b_words
        hit_b1 = toks_b & side_a_words
        if hit_a2 and hit_b1:
            return sorted(hit_a2)[0], sorted(hit_b1)[0], "antonym_or_polarity_reversal"

    tot_a = exp_a + imp_a
    tot_b = exp_b + imp_b
    if (tot_a == 0) != (tot_b == 0):
        if (exp_a > 0 and tot_b == 0) or (exp_b > 0 and tot_a == 0):
            return (
                "negated" if exp_a > 0 else "affirmative",
                "negated" if exp_b > 0 else "affirmative",
                "explicit_negation_asymmetry",
            )

    if priv_a > 0 and priv_b > 0:
        clause_a = max(0, exp_a - priv_a)
        clause_b = max(0, exp_b - priv_b)
        if (clause_a > 0 and clause_b == 0 and imp_b == 0) or (
            clause_b > 0 and clause_a == 0 and imp_a == 0
        ):
            return (
                "negated" if clause_a > 0 else "affirmative",
                "negated" if clause_b > 0 else "affirmative",
                "explicit_negation_asymmetry",
            )

    return None


def _detect_polarity_difference(text_a, text_b):
    """Detect antonym reversals or asymmetric negation between text_a and text_b."""
    return _detect_polarity_difference_from_profiles(
        _polarity_profile(text_a),
        _polarity_profile(text_b),
    )


def _has_polarity_conflict_from_profiles(prof_a, prof_b):
    """Fast boolean check matching _detect_polarity_difference_from_profiles without sorting."""
    toks_a, exp_a, imp_a, priv_a = prof_a
    toks_b, exp_b, imp_b, priv_b = prof_b

    for side_a_words, side_b_words in _ANTONYM_PAIRS:
        if (toks_a & side_a_words) and (toks_b & side_b_words):
            return True
        if (toks_a & side_b_words) and (toks_b & side_a_words):
            return True

    tot_a = exp_a + imp_a
    tot_b = exp_b + imp_b
    if (tot_a == 0) != (tot_b == 0):
        if (exp_a > 0 and tot_b == 0) or (exp_b > 0 and tot_a == 0):
            return True

    if priv_a > 0 and priv_b > 0:
        clause_a = max(0, exp_a - priv_a)
        clause_b = max(0, exp_b - priv_b)
        if (clause_a > 0 and clause_b == 0 and imp_b == 0) or (
            clause_b > 0 and clause_a == 0 and imp_a == 0
        ):
            return True
    return False


def compute_feature_adjustment_summary(feat_a, feat_b):
    """Fast symmetric (penalty_total, has_anchors, has_signals) without string/object overhead."""
    if feat_a.cleaned == feat_b.cleaned:
        return 0.0, False, False

    penalty_sum = 0.0
    has_anchors = False
    has_signals = False

    has_id_conflict = bool((feat_a.ids - feat_b.ids) and (feat_b.ids - feat_a.ids))
    has_label_conflict = bool(
        (feat_a.series_labels - feat_b.series_labels)
        and (feat_b.series_labels - feat_a.series_labels)
    )
    if has_id_conflict or has_label_conflict:
        penalty_sum += _PENALTY_BY_TYPE["identifier_difference"]
        has_signals = True
    elif (feat_a.ids and not feat_a.ids.isdisjoint(feat_b.ids)) or (
        feat_a.series_labels and not feat_a.series_labels.isdisjoint(feat_b.series_labels)
    ):
        has_anchors = True

    dates_a = feat_a.dates
    dates_b = feat_b.dates
    wk_a = feat_a.weekdays
    wk_b = feat_b.weekdays
    has_date_conflict = False
    if dates_a and dates_b:
        if any(not _date_compatible(d, dates_b) for d in dates_a) and any(
            not _date_compatible(d, dates_a) for d in dates_b
        ):
            has_date_conflict = True
    if not has_date_conflict and wk_a and wk_b:
        if (wk_a - wk_b) and (wk_b - wk_a):
            has_date_conflict = True
    if has_date_conflict:
        penalty_sum += _PENALTY_BY_TYPE["date_difference"]
        has_signals = True
    elif (dates_a and dates_b and any(_date_compatible(d, dates_b) for d in dates_a)) or (
        wk_a and not wk_a.isdisjoint(wk_b)
    ):
        has_anchors = True

    nums_a = feat_a.quantities
    nums_b = feat_b.quantities
    seq_a = feat_a.seq_nums
    seq_b = feat_b.seq_nums
    has_num_conflict = bool((nums_a - nums_b) and (nums_b - nums_a))
    has_seq_conflict = bool((seq_a - seq_b) and (seq_b - seq_a))
    if has_num_conflict or has_seq_conflict:
        penalty_sum += _PENALTY_BY_TYPE["numeric_difference"]
        has_signals = True
    elif (nums_a and not nums_a.isdisjoint(nums_b)) or (seq_a and not seq_a.isdisjoint(seq_b)):
        has_anchors = True

    loc_conflict = bool((feat_a.locations - feat_b.locations) and (feat_b.locations - feat_a.locations))
    org_conflict = bool((feat_a.organizations - feat_b.organizations) and (feat_b.organizations - feat_a.organizations))
    person_conflict = bool((feat_a.persons - feat_b.persons) and (feat_b.persons - feat_a.persons))
    if loc_conflict or org_conflict or person_conflict:
        penalty_sum += _PENALTY_BY_TYPE["entity_difference"]
        has_signals = True
    elif (
        (feat_a.locations and not feat_a.locations.isdisjoint(feat_b.locations))
        or (feat_a.organizations and not feat_a.organizations.isdisjoint(feat_b.organizations))
        or (feat_a.persons and not feat_a.persons.isdisjoint(feat_b.persons))
    ):
        has_anchors = True

    if _has_polarity_conflict_from_profiles(
        (feat_a.polarity_tokens, feat_a.explicit_neg, feat_a.implicit_neg, feat_a.privative_neg),
        (feat_b.polarity_tokens, feat_b.explicit_neg, feat_b.implicit_neg, feat_b.privative_neg),
    ):
        penalty_sum += _PENALTY_BY_TYPE["negation_polarity_difference"]
        has_signals = True

    if feat_a.role_relations and feat_b.role_relations:
        if _detect_role_conflict(feat_a.role_relations, feat_b.role_relations) is not None:
            penalty_sum += _PENALTY_BY_TYPE["relationship_role_difference"]
            has_signals = True

    if feat_a.event_orders and feat_b.event_orders:
        if _detect_event_order_conflict(feat_a.event_orders, feat_b.event_orders) is not None:
            penalty_sum += _PENALTY_BY_TYPE["event_order_difference"]
            has_signals = True

    return min(_MAX_TOTAL_PENALTY, penalty_sum), has_anchors, has_signals


def compare_record_features(feat_a, feat_b):
    """Compare two RecordFeatures and return (detected_signals_tuple, matched_anchors_tuple)."""
    if feat_a.cleaned == feat_b.cleaned:
        return (), ()

    signals = []
    matched_anchors = []

    id_only_a = (feat_a.ids - feat_b.ids) | (feat_a.series_labels - feat_b.series_labels)
    id_only_b = (feat_b.ids - feat_a.ids) | (feat_b.series_labels - feat_a.series_labels)
    if (
        ((feat_a.ids - feat_b.ids) and (feat_b.ids - feat_a.ids))
        or ((feat_a.series_labels - feat_b.series_labels) and (feat_b.series_labels - feat_a.series_labels))
    ):
        signals.append(
            DifferenceSignal(
                signal_type="identifier_difference",
                severity="critical",
                detail_a=", ".join(sorted(id_only_a)),
                detail_b=", ".join(sorted(id_only_b)),
                penalty=_PENALTY_BY_TYPE["identifier_difference"],
                explanation="Identifiers, codes, or versions differ between the two records.",
            )
        )
    elif (feat_a.ids & feat_b.ids) or (feat_a.series_labels & feat_b.series_labels):
        matched_anchors.extend(sorted((feat_a.ids & feat_b.ids) | (feat_a.series_labels & feat_b.series_labels)))

    conflict_dates_a = {d for d in feat_a.dates if not _date_compatible(d, feat_b.dates)}
    conflict_dates_b = {d for d in feat_b.dates if not _date_compatible(d, feat_a.dates)}
    conflict_wk_a = feat_a.weekdays - feat_b.weekdays
    conflict_wk_b = feat_b.weekdays - feat_a.weekdays
    if (conflict_dates_a and conflict_dates_b) or (
        feat_a.weekdays and feat_b.weekdays and conflict_wk_a and conflict_wk_b
    ):
        det_a = [_format_date_token(d) for d in sorted(conflict_dates_a)] + sorted(conflict_wk_a)
        det_b = [_format_date_token(d) for d in sorted(conflict_dates_b)] + sorted(conflict_wk_b)
        signals.append(
            DifferenceSignal(
                signal_type="date_difference",
                severity="critical",
                detail_a=", ".join(det_a),
                detail_b=", ".join(det_b),
                penalty=_PENALTY_BY_TYPE["date_difference"],
                explanation="Dates, years, or scheduled weekdays differ between the two records.",
            )
        )
    else:
        compat_dates = [d for d in feat_a.dates if _date_compatible(d, feat_b.dates)]
        if feat_b.dates and compat_dates:
            matched_anchors.extend(f"date:{_format_date_token(d)}" for d in sorted(compat_dates))
        if feat_a.weekdays & feat_b.weekdays:
            matched_anchors.extend(f"wk:{w}" for w in sorted(feat_a.weekdays & feat_b.weekdays))

    only_nums_a = feat_a.quantities - feat_b.quantities
    only_nums_b = feat_b.quantities - feat_a.quantities
    only_seq_a = feat_a.seq_nums - feat_b.seq_nums
    only_seq_b = feat_b.seq_nums - feat_a.seq_nums
    if (only_nums_a and only_nums_b) or (only_seq_a and only_seq_b):
        det_nums_a = [f"{v:g}{u if u != 'num' else ''}" for u, v in sorted(only_nums_a)]
        det_nums_b = [f"{v:g}{u if u != 'num' else ''}" for u, v in sorted(only_nums_b)]
        if only_seq_a and only_seq_b:
            det_nums_a.extend(f"#{v:g}" for _, v in sorted(only_seq_a))
            det_nums_b.extend(f"#{v:g}" for _, v in sorted(only_seq_b))
        signals.append(
            DifferenceSignal(
                signal_type="numeric_difference",
                severity="critical",
                detail_a=", ".join(det_nums_a),
                detail_b=", ".join(det_nums_b),
                penalty=_PENALTY_BY_TYPE["numeric_difference"],
                explanation="Numeric amounts, quantities, or measurements differ.",
            )
        )
    elif (feat_a.quantities & feat_b.quantities) or (feat_a.seq_nums & feat_b.seq_nums):
        matched_anchors.extend(
            f"qty:{v:g}{u if u != 'num' else ''}" for u, v in sorted(feat_a.quantities & feat_b.quantities)
        )
        matched_anchors.extend(
            f"seq:{v:g}" for _, v in sorted(feat_a.seq_nums & feat_b.seq_nums)
        )

    loc_conflict = bool((feat_a.locations - feat_b.locations) and (feat_b.locations - feat_a.locations))
    org_conflict = bool((feat_a.organizations - feat_b.organizations) and (feat_b.organizations - feat_a.organizations))
    person_conflict = bool((feat_a.persons - feat_b.persons) and (feat_b.persons - feat_a.persons))
    if loc_conflict or org_conflict or person_conflict:
        ents_det_a = []
        ents_det_b = []
        if loc_conflict:
            ents_det_a.extend(sorted(feat_a.locations - feat_b.locations))
            ents_det_b.extend(sorted(feat_b.locations - feat_a.locations))
        if org_conflict:
            ents_det_a.extend(sorted(feat_a.organizations - feat_b.organizations))
            ents_det_b.extend(sorted(feat_b.organizations - feat_a.organizations))
        if person_conflict:
            ents_det_a.extend(sorted(feat_a.persons - feat_b.persons))
            ents_det_b.extend(sorted(feat_b.persons - feat_a.persons))
        signals.append(
            DifferenceSignal(
                signal_type="entity_difference",
                severity="critical",
                detail_a=", ".join(ents_det_a),
                detail_b=", ".join(ents_det_b),
                penalty=_PENALTY_BY_TYPE["entity_difference"],
                explanation="Named locations, organizations, or persons differ between the two records.",
            )
        )
    else:
        matched_anchors.extend(
            sorted(
                (feat_a.locations & feat_b.locations)
                | (feat_a.organizations & feat_b.organizations)
                | (feat_a.persons & feat_b.persons)
            )
        )

    pol_diff = _detect_polarity_difference_from_profiles(
        (feat_a.polarity_tokens, feat_a.explicit_neg, feat_a.implicit_neg, feat_a.privative_neg),
        (feat_b.polarity_tokens, feat_b.explicit_neg, feat_b.implicit_neg, feat_b.privative_neg),
    )
    if pol_diff is not None:
        det_a, det_b, reason = pol_diff
        signals.append(
            DifferenceSignal(
                signal_type="negation_polarity_difference",
                severity="critical",
                detail_a=det_a,
                detail_b=det_b,
                penalty=_PENALTY_BY_TYPE["negation_polarity_difference"],
                explanation=f"Negation or polarity reversal detected ({reason}).",
            )
        )

    if feat_a.role_relations and feat_b.role_relations:
        role_diff = _detect_role_conflict(feat_a.role_relations, feat_b.role_relations)
        if role_diff is not None:
            signals.append(
                DifferenceSignal(
                    signal_type="relationship_role_difference",
                    severity="critical",
                    detail_a=role_diff[0],
                    detail_b=role_diff[1],
                    penalty=_PENALTY_BY_TYPE["relationship_role_difference"],
                    explanation="Actor and recipient or directional relationship roles are reversed.",
                )
            )

    if feat_a.event_orders and feat_b.event_orders:
        order_diff = _detect_event_order_conflict(feat_a.event_orders, feat_b.event_orders)
        if order_diff is not None:
            signals.append(
                DifferenceSignal(
                    signal_type="event_order_difference",
                    severity="critical",
                    detail_a=order_diff[0],
                    detail_b=order_diff[1],
                    penalty=_PENALTY_BY_TYPE["event_order_difference"],
                    explanation="Temporal event sequence or execution order is reversed.",
                )
            )

    return tuple(signals), tuple(matched_anchors)


def score_pair_comparison(
    signals,
    matched_anchors,
    semantic_score,
    is_cleaned_identical=False,
    normalized_semantic_score=None,
    text_a=None,
    text_b=None,
    candidate_threshold=0.75,
):
    """Compute HybridMatchResult from precomputed signals, anchors, and cosine score."""
    score_val = _validate_score(semantic_score)
    if is_cleaned_identical:
        return HybridMatchResult(
            semantic_score=score_val,
            hybrid_score=score_val,
            detected_signals=(),
            risk_flags=(),
            human_review_recommended=False,
            candidate_review_recommended=False,
            candidate_review_reason="",
        )

    effective_score = score_val
    if not signals and normalized_semantic_score is not None:
        effective_score = max(score_val, _validate_score(normalized_semantic_score))

    if signals:
        total_penalty = min(_MAX_TOTAL_PENALTY, sum(sig.penalty for sig in signals))
        hybrid_score = max(-1.0, min(1.0, score_val - total_penalty))
    elif matched_anchors and effective_score >= 0.60:
        corroboration_bonus = 0.08
        hybrid_score = max(-1.0, min(1.0, effective_score + corroboration_bonus))
    else:
        hybrid_score = effective_score

    risk_flags = tuple(
        f"{sig.signal_type}: {sig.detail_a} != {sig.detail_b} ({sig.explanation})"
        for sig in signals
    )
    cand_rec, cand_reason = (False, "")
    if text_a is not None and text_b is not None:
        cand_rec, cand_reason = evaluate_candidate_review(
            text_a,
            text_b,
            hybrid_score,
            bool(signals),
            threshold=candidate_threshold,
        )
    human_review = bool(signals) or (0.60 <= effective_score < 0.85) or cand_rec
    return HybridMatchResult(
        semantic_score=score_val,
        hybrid_score=hybrid_score,
        detected_signals=tuple(signals),
        risk_flags=risk_flags,
        human_review_recommended=human_review,
        candidate_review_recommended=cand_rec,
        candidate_review_reason=cand_reason,
    )


def analyze_pair_from_features(feat_a, feat_b, semantic_score, normalized_semantic_score=None):
    """Analyze pre-extracted RecordFeatures pair and return HybridMatchResult."""
    if feat_a.cleaned == feat_b.cleaned:
        return score_pair_comparison((), (), semantic_score, is_cleaned_identical=True)
    signals, matched_anchors = compare_record_features(feat_a, feat_b)
    return score_pair_comparison(
        signals,
        matched_anchors,
        semantic_score,
        is_cleaned_identical=False,
        normalized_semantic_score=normalized_semantic_score,
        text_a=feat_a.text,
        text_b=feat_b.text,
    )


def analyze_pair(
    text_a,
    text_b,
    semantic_score,
    language_a=None,
    language_b=None,
    normalized_semantic_score=None,
):
    """Analyze a text pair for critical differences and compute a hybrid match score."""
    score_val = _validate_inputs(text_a, text_b, semantic_score)
    feat_a = extract_record_features(text_a)
    feat_b = extract_record_features(text_b)
    return analyze_pair_from_features(
        feat_a,
        feat_b,
        score_val,
        normalized_semantic_score=normalized_semantic_score,
    )
