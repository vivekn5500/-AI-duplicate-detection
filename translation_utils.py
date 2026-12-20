"""Thread-safe translation reliability, conservative English detection, and structured reporting."""

import contextlib
import re
import threading
import time
from dataclasses import dataclass, field

import deep_translator.google as deep_translator_google
import requests
from deep_translator import GoogleTranslator
from deep_translator.exceptions import (
    BaseError,
    ElementNotFoundInGetRequest,
    InvalidSourceOrTargetLanguage,
    LanguageNotSupportedException,
    NotValidLength,
    NotValidPayload,
    RequestError,
    TooManyRequests,
    TranslationNotFound,
)


DEFAULT_REQUEST_TIMEOUT_SECONDS = 10
DEFAULT_BATCH_BUDGET_SECONDS = 45.0
DEFAULT_CONSECUTIVE_FAILURE_LIMIT = 3
MAX_TRANSLATION_CHARS = 5000

STATUS_TRANSLATED = "translated"
STATUS_SKIPPED_ENGLISH = "skipped_english"
STATUS_SKIPPED_NON_ALPHA = "skipped_non_alpha"
STATUS_SKIPPED_DISABLED = "skipped_disabled"
STATUS_FALLBACK_FAILED = "fallback_failed"

FAILURE_RATE_LIMITED = "rate_limited"
FAILURE_TIMEOUT = "timeout"
FAILURE_NETWORK_ERROR = "network_error"
FAILURE_UNSUPPORTED_LANGUAGE = "unsupported_language"
FAILURE_LENGTH_EXCEEDED = "length_exceeded"
FAILURE_EMPTY_RESPONSE = "empty_response"
FAILURE_BATCH_TIMEOUT = "batch_budget_exceeded"
FAILURE_CIRCUIT_OPEN = "circuit_breaker_open"
FAILURE_PROVIDER_ERROR = "provider_error"

_ENGLISH_FUNCTION_WORDS = frozenset({
    "the", "is", "are", "was", "were", "been", "being",
    "have", "has", "had", "does", "did",
    "will", "would", "should", "could", "must", "shall",
    "and", "but", "because", "while", "with", "about",
    "between", "into", "through", "during", "before", "after",
    "from", "this", "that", "these", "those",
    "they", "them", "their", "our", "your", "not",
    "very", "today", "outside", "for",
})

_FOREIGN_ASCII_MARKERS = frozenset({
    # Spanish / Portuguese unaccented function words
    "el", "la", "los", "las", "del", "muy", "esta", "estas", "estoy",
    "eres", "somos", "son", "por", "para", "con", "sin", "sobre",
    "pero", "porque", "como", "que", "quien", "donde", "cuando",
    "hoy", "ayer", "manana", "hola", "amigo", "gracias",
    "nao", "sim", "voce", "obrigado",
    # French unaccented function words
    "une", "des", "les", "est", "sont", "avec", "pour", "dans",
    "sur", "mais", "comme", "qui", "tres", "bien", "bonjour", "merci",
    # German unaccented function words
    "der", "die", "das", "den", "dem", "ein", "eine", "und",
    "ist", "sind", "war", "nicht", "mit", "auf", "fur", "von",
    "zu", "nach", "bei", "oder", "aber", "sehr", "heute", "auch",
    "ich", "wir", "ihr", "sie",
    # Italian unaccented function words
    "della", "delle", "degli", "sono", "molto", "oggi", "ciao",
})

_PROXY_LOCK = threading.Lock()
_PROXY_REFCOUNT = 0
_ORIGINAL_REQUESTS_MODULE = None
_THREAD_TIMEOUT_STATE = threading.local()


@dataclass(frozen=True)
class TranslationResult:
    """Structured translation outcome for a single input record."""

    index: int
    original_text: str
    translated_text: str
    status: str
    was_skipped: bool
    used_fallback: bool
    failure_reason: str | None = None


@dataclass
class TranslationSummary:
    """Aggregate translation metrics and ordered per-record results."""

    total: int
    translated_count: int
    skipped_count: int
    fallback_count: int
    failure_reasons: dict[str, int] = field(default_factory=dict)
    results: list[TranslationResult] = field(default_factory=list)


class _ScopedTimeoutRequestsProxy:
    """Thread-safe proxy for deep_translator.google.requests enforcing per-thread timeout."""

    def __init__(self, wrapped_requests):
        self._wrapped_requests = wrapped_requests

    def get(self, *args, **kwargs):
        timeout = getattr(_THREAD_TIMEOUT_STATE, "timeout", None)
        if timeout is not None and "timeout" not in kwargs:
            kwargs["timeout"] = timeout
        return self._wrapped_requests.get(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._wrapped_requests, name)


@contextlib.contextmanager
def scoped_google_translate_timeout(timeout_seconds=DEFAULT_REQUEST_TIMEOUT_SECONDS):
    """Apply a per-request timeout strictly to deep_translator.google.requests.get.

    Uses reference counting plus thread-local timeout storage so concurrent
    Streamlit sessions do not overwrite or prematurely clear each other's
    timeout, and restores the original module attribute reliably on exit.
    """
    global _PROXY_REFCOUNT, _ORIGINAL_REQUESTS_MODULE

    if not hasattr(deep_translator_google, "requests"):
        raise RuntimeError(
            "Installed deep_translator.google does not expose 'requests'."
        )

    previous_timeout = getattr(_THREAD_TIMEOUT_STATE, "timeout", None)
    _THREAD_TIMEOUT_STATE.timeout = timeout_seconds

    with _PROXY_LOCK:
        if _PROXY_REFCOUNT == 0:
            _ORIGINAL_REQUESTS_MODULE = deep_translator_google.requests
            deep_translator_google.requests = _ScopedTimeoutRequestsProxy(
                _ORIGINAL_REQUESTS_MODULE
            )
        _PROXY_REFCOUNT += 1

    try:
        yield
    finally:
        _THREAD_TIMEOUT_STATE.timeout = previous_timeout
        with _PROXY_LOCK:
            _PROXY_REFCOUNT -= 1
            if _PROXY_REFCOUNT == 0 and _ORIGINAL_REQUESTS_MODULE is not None:
                deep_translator_google.requests = _ORIGINAL_REQUESTS_MODULE
                _ORIGINAL_REQUESTS_MODULE = None


def _has_alphabetic_chars(text):
    """Return True if text contains at least one alphabetic character."""
    return any(ch.isalpha() for ch in text)


def is_likely_english_for_skip(text):
    """Conservatively determine whether text is clearly English and safe to skip.

    ASCII alone is never treated as proof of English. Non-ASCII, short ASCII,
    and ambiguous strings return False so they are translated when consent is on.
    """
    if not text or not isinstance(text, str):
        return False
    if not _has_alphabetic_chars(text):
        return False
    if not text.isascii():
        return False

    tokens = re.findall(r"[a-z]+", text.lower())
    if len(tokens) < 4:
        return False

    if any(token in _FOREIGN_ASCII_MARKERS for token in tokens):
        return False

    english_hits = sum(1 for token in tokens if token in _ENGLISH_FUNCTION_WORDS)
    return english_hits >= 2


def _default_translator_factory():
    """Create a fresh GoogleTranslator instance targeting English."""
    return GoogleTranslator(source="auto", target="en")


def _make_skipped_result(index, text, status):
    return TranslationResult(
        index=index,
        original_text=text,
        translated_text=text,
        status=status,
        was_skipped=True,
        used_fallback=False,
        failure_reason=None,
    )


def _make_fallback_result(index, text, failure_reason):
    return TranslationResult(
        index=index,
        original_text=text,
        translated_text=text,
        status=STATUS_FALLBACK_FAILED,
        was_skipped=False,
        used_fallback=True,
        failure_reason=failure_reason,
    )


def _build_summary(results):
    translated_count = sum(1 for r in results if r.status == STATUS_TRANSLATED)
    skipped_count = sum(1 for r in results if r.was_skipped)
    fallback_count = sum(1 for r in results if r.used_fallback)
    failure_reasons = {}
    for res in results:
        if res.failure_reason:
            failure_reasons[res.failure_reason] = (
                failure_reasons.get(res.failure_reason, 0) + 1
            )
    return TranslationSummary(
        total=len(results),
        translated_count=translated_count,
        skipped_count=skipped_count,
        fallback_count=fallback_count,
        failure_reasons=failure_reasons,
        results=results,
    )


def translate_records(
    records,
    consent_enabled=False,
    translator_factory=None,
    request_timeout=DEFAULT_REQUEST_TIMEOUT_SECONDS,
    batch_budget_seconds=DEFAULT_BATCH_BUDGET_SECONDS,
    consecutive_failure_limit=DEFAULT_CONSECUTIVE_FAILURE_LIMIT,
):
    """Translate records into English safely while preserving order and alignment.

    External calls occur only when consent_enabled=True and a record requires
    translation. Failed translations fall back to original text and are
    explicitly recorded in the returned TranslationSummary.
    """
    if not records:
        return _build_summary([])

    if not consent_enabled:
        results = [
            _make_skipped_result(
                idx,
                "" if item is None else str(item),
                STATUS_SKIPPED_DISABLED,
            )
            for idx, item in enumerate(records)
        ]
        return _build_summary(results)

    factory = translator_factory or _default_translator_factory
    translator = None
    run_cache = {}
    results = []

    batch_start = time.monotonic()
    consecutive_failures = 0
    circuit_open = False
    rate_limited = False

    with scoped_google_translate_timeout(timeout_seconds=request_timeout):
        for idx, item in enumerate(records):
            text = "" if item is None else str(item)

            if not _has_alphabetic_chars(text):
                results.append(_make_skipped_result(idx, text, STATUS_SKIPPED_NON_ALPHA))
                continue

            if is_likely_english_for_skip(text):
                results.append(_make_skipped_result(idx, text, STATUS_SKIPPED_ENGLISH))
                continue

            cached = run_cache.get(text)
            if cached is not None:
                results.append(
                    TranslationResult(
                        index=idx,
                        original_text=text,
                        translated_text=cached.translated_text,
                        status=cached.status,
                        was_skipped=cached.was_skipped,
                        used_fallback=cached.used_fallback,
                        failure_reason=cached.failure_reason,
                    )
                )
                continue

            if len(text.strip()) > MAX_TRANSLATION_CHARS:
                results.append(
                    _make_fallback_result(idx, text, FAILURE_LENGTH_EXCEEDED)
                )
                continue

            if rate_limited:
                results.append(_make_fallback_result(idx, text, FAILURE_RATE_LIMITED))
                continue

            if circuit_open:
                results.append(_make_fallback_result(idx, text, FAILURE_CIRCUIT_OPEN))
                continue

            if (time.monotonic() - batch_start) >= batch_budget_seconds:
                results.append(_make_fallback_result(idx, text, FAILURE_BATCH_TIMEOUT))
                continue

            if translator is None:
                translator = factory()

            try:
                translated = translator.translate(text)
            except TooManyRequests:
                rate_limited = True
                consecutive_failures += 1
                results.append(_make_fallback_result(idx, text, FAILURE_RATE_LIMITED))
                continue
            except requests.exceptions.Timeout:
                consecutive_failures += 1
                if consecutive_failures >= consecutive_failure_limit:
                    circuit_open = True
                results.append(_make_fallback_result(idx, text, FAILURE_TIMEOUT))
                continue
            except (
                RequestError,
                requests.exceptions.ConnectionError,
                requests.exceptions.RequestException,
            ):
                consecutive_failures += 1
                if consecutive_failures >= consecutive_failure_limit:
                    circuit_open = True
                results.append(_make_fallback_result(idx, text, FAILURE_NETWORK_ERROR))
                continue
            except (LanguageNotSupportedException, InvalidSourceOrTargetLanguage):
                results.append(
                    _make_fallback_result(idx, text, FAILURE_UNSUPPORTED_LANGUAGE)
                )
                continue
            except (NotValidLength, NotValidPayload):
                results.append(
                    _make_fallback_result(idx, text, FAILURE_LENGTH_EXCEEDED)
                )
                continue
            except (TranslationNotFound, ElementNotFoundInGetRequest, BaseError):
                results.append(
                    _make_fallback_result(idx, text, FAILURE_PROVIDER_ERROR)
                )
                continue

            if (
                translated is None
                or not isinstance(translated, str)
                or not translated.strip()
            ):
                results.append(
                    _make_fallback_result(idx, text, FAILURE_EMPTY_RESPONSE)
                )
                continue

            consecutive_failures = 0
            success_result = TranslationResult(
                index=idx,
                original_text=text,
                translated_text=translated,
                status=STATUS_TRANSLATED,
                was_skipped=False,
                used_fallback=False,
                failure_reason=None,
            )
            run_cache[text] = success_result
            results.append(success_result)

    return _build_summary(results)
