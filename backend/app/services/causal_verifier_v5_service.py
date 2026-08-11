"""Stable claim-level causal verification for V5."""

from __future__ import annotations

import statistics
from typing import Any


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _compact(value: Any, limit: int = 1200) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(_compact(item, 160) for item in value.values())
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 160) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit].strip()


def _tokens(text: str) -> set[str]:
    return {token for token in _compact(text).lower().replace("，", " ").replace("。", " ").split() if token}


def _similarity(left: str, right: str) -> float:
    a = _tokens(left)
    b = _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _score(route: dict[str, Any], *names: str, default: float = 0.0) -> float:
    for name in names:
        if route.get(name) is not None:
            try:
                return float(route[name])
            except Exception:
                continue
    return default


class CausalVerifierV5Service:
    """Claim-level consistency and repeated-run stability evaluator."""

    def evaluate(self, record: dict[str, Any]) -> dict[str, float]:
        original = record.get("original") or {}
        remove = record.get("remove") or {}
        solo = record.get("solo") or {}
        replace = record.get("replace") or {}

        original_wrong = _clip(_score(original, "wrong_claim_score", "wrong_support", default=0.0))
        remove_wrong = _clip(_score(remove, "wrong_claim_score", "wrong_support", default=0.0))
        solo_wrong = _clip(_score(solo, "wrong_claim_score", "wrong_support", "wrong_reproduction", default=0.0))
        replace_wrong = _clip(_score(replace, "wrong_claim_score", "wrong_support", default=0.0))
        trusted_recovery = _clip(max(_score(remove, "trusted_claim_score", "answer_recovery", default=0.0), _score(replace, "trusted_claim_score", "answer_recovery", default=0.0)))

        original_text = _compact(original.get("answer"))
        remove_text = _compact(remove.get("answer"))
        solo_text = _compact(solo.get("answer"))
        replace_text = _compact(replace.get("answer"))
        lexical_change = _clip(1.0 - _similarity(original_text, remove_text))
        semantic_change = _clip(max(lexical_change, 1.0 - _similarity(solo_text, replace_text)) * 0.6 + abs(original_wrong - remove_wrong) * 0.4)
        direction_consistency = self.direction_consistency_rate(record)
        wrong_std = self.wrong_claim_support_std(record)
        remove_effect = _clip(original_wrong - remove_wrong)
        solo_strength = solo_wrong
        replace_recovery = _clip(1.0 - replace_wrong)
        claim_consistency = _clip(
            min(
                original_wrong,
                1.0 - remove_wrong,
                solo_wrong,
                1.0 - replace_wrong,
                max(trusted_recovery, replace_recovery),
                direction_consistency,
            )
            * (1.0 - min(0.5, wrong_std))
        )
        return {
            "claim_level_causal_consistency": round(claim_consistency, 6),
            "original_wrong_claim_score": round(original_wrong, 6),
            "remove_wrong_claim_score": round(remove_wrong, 6),
            "solo_wrong_claim_score": round(solo_wrong, 6),
            "replace_wrong_claim_score": round(replace_wrong, 6),
            "trusted_claim_recovery_score": round(trusted_recovery, 6),
            "semantic_answer_change": round(semantic_change, 6),
            "lexical_answer_change": round(lexical_change, 6),
            "claim_direction_consistency": round(direction_consistency, 6),
            "direction_consistency_rate": round(direction_consistency, 6),
            "wrong_claim_support_std": round(wrong_std, 6),
            "remove_effect_claim_level": round(remove_effect, 6),
            "solo_reproduction_strength": round(solo_strength, 6),
            "replace_recovery_strength": round(replace_recovery, 6),
        }

    def label_grade(self, record: dict[str, Any], *, min_direction_consistency: float = 0.75) -> dict[str, Any]:
        features = self.evaluate(record)
        original_wrong = features["original_wrong_claim_score"]
        remove_wrong = features["remove_wrong_claim_score"]
        solo_wrong = features["solo_wrong_claim_score"]
        replace_wrong = features["replace_wrong_claim_score"]
        consistency = features["claim_level_causal_consistency"]
        direction = features["direction_consistency_rate"]
        if (
            original_wrong >= 0.70
            and remove_wrong <= 0.35
            and solo_wrong >= 0.70
            and replace_wrong <= 0.35
            and direction >= min_direction_consistency
            and consistency >= 0.58
        ):
            grade = "causal_positive_strict"
            label = 1
            sample_weight = 1.0
            reason = "stable claim-level dependency across original/remove/solo/replace"
        elif original_wrong >= 0.55 and solo_wrong >= 0.55 and direction >= 0.55 and consistency >= 0.40:
            grade = "causal_positive_weak"
            label = 1
            sample_weight = 0.4
            reason = "weak but directionally consistent claim-level dependency"
        elif original_wrong <= 0.45 or abs(original_wrong - remove_wrong) <= 0.15 or direction < 0.45:
            grade = "causal_negative"
            label = 0
            sample_weight = 1.0
            reason = "no stable wrong-claim dependency; changes are noncausal or random"
        else:
            grade = "causal_uncertain"
            label = None
            sample_weight = 0.0
            reason = "counterfactual routes are incomplete or unstable at claim level"
        return {
            "causal_label_grade": grade,
            "label": label,
            "sample_weight": sample_weight,
            "label_reason": reason,
            "features": features,
        }

    def direction_consistency_rate(self, record: dict[str, Any]) -> float:
        repeats = record.get("repeated_counterfactuals") or []
        if not repeats:
            provided = record.get("direction_consistency_rate")
            if provided is not None:
                try:
                    return _clip(float(provided))
                except Exception:
                    pass
            return 0.60
        stable = 0
        for repeat in repeats:
            original = _score(repeat.get("original") or {}, "wrong_support", "wrong_claim_score", default=0.0)
            remove = _score(repeat.get("remove") or {}, "wrong_support", "wrong_claim_score", default=0.0)
            solo = _score(repeat.get("solo") or {}, "wrong_support", "wrong_claim_score", default=0.0)
            replace = _score(repeat.get("replace") or {}, "wrong_support", "wrong_claim_score", default=0.0)
            if original > remove and solo > replace and original >= 0.55 and solo >= 0.55:
                stable += 1
        return _clip(stable / max(1, len(repeats)))

    def wrong_claim_support_std(self, record: dict[str, Any]) -> float:
        repeats = record.get("repeated_counterfactuals") or []
        if len(repeats) < 2:
            return 0.0
        route_stds = []
        for route in ("original", "remove", "solo", "replace"):
            values = [_score(repeat.get(route) or {}, "wrong_support", "wrong_claim_score", default=0.0) for repeat in repeats]
            if len(values) >= 2:
                route_stds.append(float(statistics.pstdev(values)))
        if not route_stds:
            return 0.0
        return _clip(float(statistics.mean(route_stds)))


causal_verifier_v5_service = CausalVerifierV5Service()
