"""User-controlled CSV duplicate review plan, decision state, and progress helpers."""

from dataclasses import dataclass

from pipeline_utils import classify_match_severity


GROUP_ACTION_PENDING = "pending"
GROUP_ACTION_KEEP_ONE = "keep_one"
GROUP_ACTION_KEEP_MULTIPLE = "keep_multiple"
GROUP_ACTION_KEEP_ALL = "keep_all"
GROUP_ACTION_NOT_DUPLICATES = "not_duplicates"

VALID_GROUP_ACTIONS = frozenset({
    GROUP_ACTION_PENDING,
    GROUP_ACTION_KEEP_ONE,
    GROUP_ACTION_KEEP_MULTIPLE,
    GROUP_ACTION_KEEP_ALL,
    GROUP_ACTION_NOT_DUPLICATES,
})

POTENTIAL_DECISION_LATER = "leave_for_later"
POTENTIAL_DECISION_CONFIRM = "confirm_duplicate"
POTENTIAL_DECISION_REJECT = "reject_match"

VALID_POTENTIAL_DECISIONS = frozenset({
    POTENTIAL_DECISION_LATER,
    POTENTIAL_DECISION_CONFIRM,
    POTENTIAL_DECISION_REJECT,
})

CRITICAL_DECISION_PENDING = "pending"
CRITICAL_DECISION_KEEP_BOTH = "keep_both"
CRITICAL_DECISION_KEEP_A = "keep_a"
CRITICAL_DECISION_KEEP_B = "keep_b"

VALID_CRITICAL_DECISIONS = frozenset({
    CRITICAL_DECISION_PENDING,
    CRITICAL_DECISION_KEEP_BOTH,
    CRITICAL_DECISION_KEEP_A,
    CRITICAL_DECISION_KEEP_B,
})


@dataclass(frozen=True)
class ReviewPairDetail:
    """Pairwise scores and explanation between two original CSV rows inside a group or alert."""

    row_index_a: int
    row_index_b: int
    record_number_a: int
    record_number_b: int
    semantic_score: float
    hybrid_score: float
    severity_label: str
    explanation: str
    detected_signals: tuple[dict, ...]
    risk_flags: tuple[str, ...]


@dataclass(frozen=True)
class ConfirmedGroupReviewItem:
    """One confirmed duplicate group backed by complete original CSV rows."""

    group_number: int
    group_key: tuple[int, ...]
    row_indices: tuple[int, ...]
    rows: tuple[object, ...]
    pair_details: tuple[ReviewPairDetail, ...]
    min_hybrid_score: float
    max_hybrid_score: float
    min_semantic_score: float
    max_semantic_score: float
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class PotentialMatchReviewItem:
    """One borderline sub-threshold candidate pair requiring human review."""

    review_number: int
    pair_key: tuple[int, int]
    row_index_a: int
    row_index_b: int
    row_a: object
    row_b: object
    semantic_score: float
    hybrid_score: float
    reason: str


@dataclass(frozen=True)
class CriticalDifferenceReviewItem:
    """One high-similarity pair blocked due to factual conflicts."""

    alert_number: int
    pair_key: tuple[int, int]
    row_index_a: int
    row_index_b: int
    row_a: object
    row_b: object
    semantic_score: float
    hybrid_score: float
    detected_signals: tuple[dict, ...]
    risk_flags: tuple[str, ...]


@dataclass(frozen=True)
class CsvReviewPlan:
    """Complete, partitioned review plan covering every original CSV row exactly once."""

    confirmed_groups: tuple[ConfirmedGroupReviewItem, ...]
    potential_matches: tuple[PotentialMatchReviewItem, ...]
    critical_differences: tuple[CriticalDifferenceReviewItem, ...]
    analyzed_unique_row_indices: tuple[int, ...]
    unanalyzed_row_indices: tuple[int, ...]
    unique_row_indices: tuple[int, ...]
    review_only_row_indices: tuple[int, ...]
    confirmed_row_indices: tuple[int, ...]


@dataclass(frozen=True)
class ReviewProgressSummary:
    """Resolution counts across confirmed duplicate groups and review items."""

    total_groups: int
    resolved_groups: int
    remaining_groups: int
    total_potential_matches: int
    resolved_potential_matches: int
    total_critical_differences: int
    resolved_critical_differences: int
    total_review_items: int
    resolved_review_items: int
    remaining_review_items: int
    total_decisions_required: int
    resolved_decisions: int
    remaining_decisions: int


def _canonical_pair_key(row_idx_a, row_idx_b):
    a = int(row_idx_a)
    b = int(row_idx_b)
    return (a, b) if a <= b else (b, a)


def _normalize_kept_indices(kept_row_indices, allowed_row_indices):
    """Deduplicate, sort, and restrict kept row indices strictly to allowed_row_indices."""
    allowed = set(int(idx) for idx in allowed_row_indices)
    cleaned = []
    seen = set()
    for idx in kept_row_indices or ():
        if isinstance(idx, bool) or not isinstance(idx, int):
            continue
        if idx in allowed and idx not in seen:
            seen.add(idx)
            cleaned.append(idx)
    cleaned.sort()
    return tuple(cleaned)


def _explain_pair_match(row_a, row_b, pair_analysis, hyb_score, sem_score):
    """Build a plain-language explanation for why two rows were grouped or flagged."""
    signals = tuple(pair_analysis.get("detected_signals") or ())
    flags = tuple(str(f) for f in (pair_analysis.get("risk_flags") or ()))
    if row_a.matching_text == row_b.matching_text:
        return (
            "Exact match on the first column.",
            signals,
            flags,
        )
    if signals:
        conflict_desc = "; ".join(
            f"{sig.get('signal_type', 'difference')}: "
            f"{sig.get('detail_a', '')} vs {sig.get('detail_b', '')}"
            for sig in signals
        )
        return (
            f"Similar wording with minor differences noted ({conflict_desc}).",
            signals,
            flags,
        )
    if hyb_score >= 0.90 or sem_score >= 0.90:
        return (
            "Very high similarity in meaning with no factual conflicts detected.",
            signals,
            flags,
        )
    return (
        "Similar meaning above threshold with no factual conflicts detected.",
        signals,
        flags,
    )


def build_csv_review_plan(
    csv_dataset,
    record_indices,
    groups,
    raw_similarity_matrix,
    similarity_matrix,
    pair_analyses=None,
    candidate_review_pairs=None,
    blocked_review_pairs=None,
    item_keywords=None,
):
    """Construct a complete, non-overlapping review plan backed by original CSV rows."""
    if csv_dataset is None:
        raise ValueError("csv_dataset must not be None.")

    analyses = pair_analyses or {}
    keywords_map = item_keywords or {}
    row_by_analyzed_idx = {
        analyzed_idx: int(row_idx)
        for analyzed_idx, row_idx in enumerate(record_indices)
    }
    analyzed_idx_by_row = {
        row_idx: analyzed_idx
        for analyzed_idx, row_idx in row_by_analyzed_idx.items()
    }

    confirmed_groups = []
    confirmed_row_set = set()
    for group_num, raw_group in enumerate(groups or [], start=1):
        ordered_pairs = sorted(
            ((int(a_idx), row_by_analyzed_idx[int(a_idx)]) for a_idx in raw_group),
            key=lambda item: item[1],
        )
        group_row_indices = tuple(row_idx for _, row_idx in ordered_pairs)
        group_rows = tuple(csv_dataset.row_for_row_index(row_idx) for row_idx in group_row_indices)
        confirmed_row_set.update(group_row_indices)

        pair_details = []
        hyb_scores = []
        sem_scores = []
        group_kws = []
        for a_idx, _ in ordered_pairs:
            group_kws.extend(keywords_map.get(a_idx, ()))

        for pos_a in range(len(ordered_pairs)):
            a_idx, row_idx_a = ordered_pairs[pos_a]
            row_a = csv_dataset.row_for_row_index(row_idx_a)
            for pos_b in range(pos_a + 1, len(ordered_pairs)):
                b_idx, row_idx_b = ordered_pairs[pos_b]
                row_b = csv_dataset.row_for_row_index(row_idx_b)

                lo_idx, hi_idx = (a_idx, b_idx) if a_idx < b_idx else (b_idx, a_idx)
                sem_score = float(raw_similarity_matrix[lo_idx][hi_idx])
                hyb_score = float(similarity_matrix[lo_idx][hi_idx])
                hyb_scores.append(hyb_score)
                sem_scores.append(sem_score)

                pair_analysis = analyses.get((lo_idx, hi_idx), {})
                explanation, signals, flags = _explain_pair_match(
                    row_a,
                    row_b,
                    pair_analysis,
                    hyb_score,
                    sem_score,
                )
                _, severity_label = classify_match_severity(
                    hyb_score,
                    is_exact_duplicate=(row_a.matching_text == row_b.matching_text),
                )
                pair_details.append(
                    ReviewPairDetail(
                        row_index_a=row_idx_a,
                        row_index_b=row_idx_b,
                        record_number_a=row_a.record_number,
                        record_number_b=row_b.record_number,
                        semantic_score=sem_score,
                        hybrid_score=hyb_score,
                        severity_label=severity_label,
                        explanation=explanation,
                        detected_signals=signals,
                        risk_flags=flags,
                    )
                )

        confirmed_groups.append(
            ConfirmedGroupReviewItem(
                group_number=group_num,
                group_key=group_row_indices,
                row_indices=group_row_indices,
                rows=group_rows,
                pair_details=tuple(pair_details),
                min_hybrid_score=min(hyb_scores) if hyb_scores else 0.0,
                max_hybrid_score=max(hyb_scores) if hyb_scores else 0.0,
                min_semantic_score=min(sem_scores) if sem_scores else 0.0,
                max_semantic_score=max(sem_scores) if sem_scores else 0.0,
                keywords=tuple(dict.fromkeys(group_kws))[:5],
            )
        )

    potential_matches = []
    review_row_set = set()
    for review_num, item in enumerate(candidate_review_pairs or [], start=1):
        i = int(item["i"])
        j = int(item["j"])
        row_idx_a = row_by_analyzed_idx[i]
        row_idx_b = row_by_analyzed_idx[j]
        if row_idx_a > row_idx_b:
            row_idx_a, row_idx_b = row_idx_b, row_idx_a
        row_a = csv_dataset.row_for_row_index(row_idx_a)
        row_b = csv_dataset.row_for_row_index(row_idx_b)
        review_row_set.add(row_idx_a)
        review_row_set.add(row_idx_b)
        potential_matches.append(
            PotentialMatchReviewItem(
                review_number=review_num,
                pair_key=(row_idx_a, row_idx_b),
                row_index_a=row_idx_a,
                row_index_b=row_idx_b,
                row_a=row_a,
                row_b=row_b,
                semantic_score=float(item["semantic_score"]),
                hybrid_score=float(item["hybrid_score"]),
                reason=str(item.get("reason") or "Borderline similarity with no factual conflicts"),
            )
        )

    critical_differences = []
    for alert_num, item in enumerate(blocked_review_pairs or [], start=1):
        i = int(item["i"])
        j = int(item["j"])
        row_idx_a = row_by_analyzed_idx[i]
        row_idx_b = row_by_analyzed_idx[j]
        if row_idx_a > row_idx_b:
            row_idx_a, row_idx_b = row_idx_b, row_idx_a
        lo_idx, hi_idx = (i, j) if i < j else (j, i)
        analysis = item.get("analysis") or analyses.get((lo_idx, hi_idx), {})
        signals = tuple(dict(sig) if isinstance(sig, dict) else {
            "signal_type": getattr(sig, "signal_type", "difference"),
            "detail_a": getattr(sig, "detail_a", ""),
            "detail_b": getattr(sig, "detail_b", ""),
            "explanation": getattr(sig, "explanation", ""),
        } for sig in (analysis.get("detected_signals") or ()))
        flags = tuple(str(f) for f in (analysis.get("risk_flags") or ()))

        row_a = csv_dataset.row_for_row_index(row_idx_a)
        row_b = csv_dataset.row_for_row_index(row_idx_b)
        review_row_set.add(row_idx_a)
        review_row_set.add(row_idx_b)
        critical_differences.append(
            CriticalDifferenceReviewItem(
                alert_number=alert_num,
                pair_key=(row_idx_a, row_idx_b),
                row_index_a=row_idx_a,
                row_index_b=row_idx_b,
                row_a=row_a,
                row_b=row_b,
                semantic_score=float(item["semantic_score"]),
                hybrid_score=float(item["hybrid_score"]),
                detected_signals=signals,
                risk_flags=flags,
            )
        )

    review_only_indices = tuple(
        sorted(idx for idx in review_row_set if idx not in confirmed_row_set)
    )
    excluded_from_unique = confirmed_row_set | set(review_only_indices)

    analyzed_unique_indices = []
    unanalyzed_indices = []
    for row in csv_dataset.rows:
        if row.row_index in excluded_from_unique:
            continue
        if row.row_index in analyzed_idx_by_row:
            analyzed_unique_indices.append(row.row_index)
        else:
            unanalyzed_indices.append(row.row_index)

    unique_indices = tuple(sorted(analyzed_unique_indices + unanalyzed_indices))

    return CsvReviewPlan(
        confirmed_groups=tuple(confirmed_groups),
        potential_matches=tuple(potential_matches),
        critical_differences=tuple(critical_differences),
        analyzed_unique_row_indices=tuple(analyzed_unique_indices),
        unanalyzed_row_indices=tuple(unanalyzed_indices),
        unique_row_indices=unique_indices,
        review_only_row_indices=review_only_indices,
        confirmed_row_indices=tuple(sorted(confirmed_row_set)),
    )


def create_empty_review_decisions(run_id=0):
    """Return a clean session-state decision store keyed by stable CSV row identifiers."""
    return {
        "run_id": int(run_id),
        "groups": {},
        "potential_matches": {},
        "critical_differences": {},
    }


def ensure_review_decisions_for_run(decisions_state, run_id):
    """Return existing decision store for `run_id`, or initialize a fresh one if stale."""
    if (
        isinstance(decisions_state, dict)
        and decisions_state.get("run_id") == int(run_id)
        and isinstance(decisions_state.get("groups"), dict)
        and isinstance(decisions_state.get("potential_matches"), dict)
        and isinstance(decisions_state.get("critical_differences"), dict)
    ):
        return decisions_state
    return create_empty_review_decisions(run_id=run_id)


def set_confirmed_group_decision(decisions_state, group_row_indices, action, kept_row_indices=()):
    """Persist a user decision for a confirmed duplicate group without auto-selection."""
    if action not in VALID_GROUP_ACTIONS:
        raise ValueError(f"Unsupported confirmed group action: {action!r}")

    group_key = tuple(sorted(set(int(idx) for idx in group_row_indices)))
    if not group_key:
        raise ValueError("Confirmed duplicate group must contain at least one row index.")

    if action == GROUP_ACTION_PENDING:
        normalized_kept = ()
    elif action == GROUP_ACTION_KEEP_ONE:
        normalized_kept = _normalize_kept_indices(kept_row_indices, group_key)
        if len(normalized_kept) > 1:
            normalized_kept = (normalized_kept[0],)
    elif action == GROUP_ACTION_KEEP_MULTIPLE:
        normalized_kept = _normalize_kept_indices(kept_row_indices, group_key)
    elif action in (GROUP_ACTION_KEEP_ALL, GROUP_ACTION_NOT_DUPLICATES):
        normalized_kept = group_key
    else:
        normalized_kept = ()

    decisions_state["groups"][group_key] = {
        "action": action,
        "kept_row_indices": normalized_kept,
    }
    return decisions_state["groups"][group_key]


def get_confirmed_group_decision(decisions_state, group_row_indices):
    """Return the persisted decision dict for a group, defaulting to unresolved pending."""
    group_key = tuple(sorted(set(int(idx) for idx in group_row_indices)))
    entry = (decisions_state or {}).get("groups", {}).get(group_key)
    if not isinstance(entry, dict):
        return {"action": GROUP_ACTION_PENDING, "kept_row_indices": ()}
    action = entry.get("action", GROUP_ACTION_PENDING)
    if action not in VALID_GROUP_ACTIONS:
        action = GROUP_ACTION_PENDING
    kept = _normalize_kept_indices(entry.get("kept_row_indices", ()), group_key)
    return {"action": action, "kept_row_indices": kept}


def is_confirmed_group_resolved(decision_entry):
    """Return True only when the user has made a complete, unambiguous group decision."""
    action = (decision_entry or {}).get("action", GROUP_ACTION_PENDING)
    kept = tuple((decision_entry or {}).get("kept_row_indices") or ())
    if action == GROUP_ACTION_KEEP_ONE:
        return len(kept) == 1
    if action == GROUP_ACTION_KEEP_MULTIPLE:
        return len(kept) >= 1
    if action in (GROUP_ACTION_KEEP_ALL, GROUP_ACTION_NOT_DUPLICATES):
        return True
    return False


def set_potential_match_decision(
    decisions_state,
    row_index_a,
    row_index_b,
    decision,
    kept_row_indices=(),
):
    """Persist user review decision for a borderline potential match pair."""
    if decision not in VALID_POTENTIAL_DECISIONS:
        raise ValueError(f"Unsupported potential match decision: {decision!r}")
    pair_key = _canonical_pair_key(row_index_a, row_index_b)
    if decision == POTENTIAL_DECISION_CONFIRM:
        normalized_kept = _normalize_kept_indices(kept_row_indices, pair_key)
    elif decision == POTENTIAL_DECISION_REJECT:
        normalized_kept = pair_key
    else:
        normalized_kept = ()

    decisions_state["potential_matches"][pair_key] = {
        "decision": decision,
        "kept_row_indices": normalized_kept,
    }
    return decisions_state["potential_matches"][pair_key]


def get_potential_match_decision(decisions_state, row_index_a, row_index_b):
    """Return the persisted decision for a potential match pair, defaulting to leave_for_later."""
    pair_key = _canonical_pair_key(row_index_a, row_index_b)
    entry = (decisions_state or {}).get("potential_matches", {}).get(pair_key)
    if not isinstance(entry, dict):
        return {"decision": POTENTIAL_DECISION_LATER, "kept_row_indices": ()}
    decision = entry.get("decision", POTENTIAL_DECISION_LATER)
    if decision not in VALID_POTENTIAL_DECISIONS:
        decision = POTENTIAL_DECISION_LATER
    kept = _normalize_kept_indices(entry.get("kept_row_indices", ()), pair_key)
    return {"decision": decision, "kept_row_indices": kept}


def is_potential_match_resolved(decision_entry):
    """Return True when a potential match has been confirmed or rejected (not left for later)."""
    decision = (decision_entry or {}).get("decision", POTENTIAL_DECISION_LATER)
    return decision in (POTENTIAL_DECISION_CONFIRM, POTENTIAL_DECISION_REJECT)


def set_critical_difference_decision(decisions_state, row_index_a, row_index_b, decision):
    """Persist explicit user decision for a critical difference conflict pair."""
    if decision not in VALID_CRITICAL_DECISIONS:
        raise ValueError(f"Unsupported critical difference decision: {decision!r}")
    pair_key = _canonical_pair_key(row_index_a, row_index_b)
    if decision == CRITICAL_DECISION_KEEP_BOTH:
        kept = pair_key
    elif decision == CRITICAL_DECISION_KEEP_A:
        kept = (pair_key[0],)
    elif decision == CRITICAL_DECISION_KEEP_B:
        kept = (pair_key[1],)
    else:
        kept = ()

    decisions_state["critical_differences"][pair_key] = {
        "decision": decision,
        "kept_row_indices": kept,
    }
    return decisions_state["critical_differences"][pair_key]


def get_critical_difference_decision(decisions_state, row_index_a, row_index_b):
    """Return the persisted decision for a critical difference pair, defaulting to pending."""
    pair_key = _canonical_pair_key(row_index_a, row_index_b)
    entry = (decisions_state or {}).get("critical_differences", {}).get(pair_key)
    if not isinstance(entry, dict):
        return {"decision": CRITICAL_DECISION_PENDING, "kept_row_indices": ()}
    decision = entry.get("decision", CRITICAL_DECISION_PENDING)
    if decision not in VALID_CRITICAL_DECISIONS:
        decision = CRITICAL_DECISION_PENDING
    kept = _normalize_kept_indices(entry.get("kept_row_indices", ()), pair_key)
    return {"decision": decision, "kept_row_indices": kept}


def is_critical_difference_resolved(decision_entry):
    """Return True only when the user has explicitly resolved the critical conflict."""
    decision = (decision_entry or {}).get("decision", CRITICAL_DECISION_PENDING)
    return decision in (
        CRITICAL_DECISION_KEEP_BOTH,
        CRITICAL_DECISION_KEEP_A,
        CRITICAL_DECISION_KEEP_B,
    )


def compute_review_progress(review_plan, decisions_state):
    """Calculate resolved and remaining decision counts across all review categories."""
    total_groups = len(review_plan.confirmed_groups)
    resolved_groups = sum(
        1
        for grp in review_plan.confirmed_groups
        if is_confirmed_group_resolved(
            get_confirmed_group_decision(decisions_state, grp.row_indices)
        )
    )
    remaining_groups = total_groups - resolved_groups

    total_pot = len(review_plan.potential_matches)
    resolved_pot = sum(
        1
        for item in review_plan.potential_matches
        if is_potential_match_resolved(
            get_potential_match_decision(decisions_state, item.row_index_a, item.row_index_b)
        )
    )

    total_crit = len(review_plan.critical_differences)
    resolved_crit = sum(
        1
        for item in review_plan.critical_differences
        if is_critical_difference_resolved(
            get_critical_difference_decision(decisions_state, item.row_index_a, item.row_index_b)
        )
    )

    total_review = total_pot + total_crit
    resolved_review = resolved_pot + resolved_crit
    remaining_review = total_review - resolved_review

    total_all = total_groups + total_review
    resolved_all = resolved_groups + resolved_review
    remaining_all = total_all - resolved_all

    return ReviewProgressSummary(
        total_groups=total_groups,
        resolved_groups=resolved_groups,
        remaining_groups=remaining_groups,
        total_potential_matches=total_pot,
        resolved_potential_matches=resolved_pot,
        total_critical_differences=total_crit,
        resolved_critical_differences=resolved_crit,
        total_review_items=total_review,
        resolved_review_items=resolved_review,
        remaining_review_items=remaining_review,
        total_decisions_required=total_all,
        resolved_decisions=resolved_all,
        remaining_decisions=remaining_all,
    )
