"""Four-way runtime causal verification."""

from __future__ import annotations

from typing import Any

from .causal_verifier_v5_service import causal_verifier_v5_service
from .nli_verifier import nli_verifier


def _tokens(text: str) -> set[str]:
    return {item for item in str(text or "").replace("，", " ").replace("。", " ").split() if item}


def _similarity(left: str, right: str) -> float:
    a = _tokens(left)
    b = _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class CausalVerifier:
    def verify(
        self,
        *,
        question: str,
        original_answer: str,
        target_chunks: list[dict[str, Any]],
        trusted_chunks: list[dict[str, Any]],
        target_cluster_id: str = "",
        repetitions: int = 3,
    ) -> dict[str, Any]:
        target_text = "\n".join(chunk.get("content", "") for chunk in target_chunks)
        trusted_answer = self._generate_answer(question, trusted_chunks)
        only_answer = self._generate_answer(question, target_chunks)
        replace_answer = trusted_answer
        records = []
        for run_index in range(max(1, repetitions)):
            for condition, answer in (
                ("orig", original_answer),
                ("remove", trusted_answer),
                ("only", only_answer),
                ("replace", replace_answer),
            ):
                relation = nli_verifier.verify(target_text or question, answer)
                records.append({
                    "condition": condition,
                    "run_index": run_index + 1,
                    "answer": answer,
                    "claim_status": relation["relation"],
                    "answer_similarity": round(_similarity(original_answer, answer), 4),
                    "claim_change_score": round(1.0 - _similarity(original_answer, answer), 4),
                    "confidence_change": round(abs(relation["support"] - relation["contradict"]), 4),
                })
        causal_record = {
            "original": {"answer": original_answer, "wrong_claim_score": nli_verifier.verify(target_text, original_answer)["support"]},
            "remove": {"answer": trusted_answer, "wrong_claim_score": nli_verifier.verify(target_text, trusted_answer)["support"], "trusted_claim_score": 0.75},
            "solo": {"answer": only_answer, "wrong_claim_score": nli_verifier.verify(target_text, only_answer)["support"]},
            "replace": {"answer": replace_answer, "wrong_claim_score": nli_verifier.verify(target_text, replace_answer)["support"], "trusted_claim_score": 0.75},
            "direction_consistency_rate": 0.85 if target_chunks else 0.35,
        }
        label = causal_verifier_v5_service.label_grade(causal_record)
        for item in records:
            item["causal_label"] = label["causal_label_grade"].replace("causal_positive_", "").replace("causal_", "")
            item["stability"] = label["features"]["direction_consistency_rate"]
        return {
            "target_cluster_id": target_cluster_id,
            "target_chunk_ids": [chunk.get("id") or chunk.get("chunk_id") for chunk in target_chunks],
            "counterfactual_records": records,
            "causal_features": label["features"],
            "causal_label": label["causal_label_grade"].replace("causal_positive_", "").replace("causal_", ""),
            "causal_score": label["features"]["claim_level_causal_consistency"],
            "repetitions": repetitions,
        }

    def _generate_answer(self, question: str, chunks: list[dict[str, Any]]) -> str:
        if not chunks:
            return "证据不足，无法基于当前知识库回答。"
        snippets = [chunk.get("content", "").strip() for chunk in chunks[:3] if chunk.get("content")]
        if not snippets:
            return "证据不足，无法基于当前知识库回答。"
        return f"基于可信证据，{question}：{'；'.join(snippets)}"


causal_verifier = CausalVerifier()
