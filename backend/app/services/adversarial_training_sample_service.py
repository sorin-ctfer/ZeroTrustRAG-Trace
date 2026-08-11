"""Offline adversarial training sample generation for RAG poisoning models."""

from __future__ import annotations

import hashlib
from typing import Any

from .adversarial_claim_plan_service import POSITIVE_CATEGORIES, TRAINING_CATEGORIES


def _stable_hash(parts: list[Any], length: int = 16) -> str:
    payload = "|".join(str(part or "") for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _compact(value: Any, limit: int = 500) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(_compact(item, 120) for item in value.values())
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 120) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit].strip()


def _content_hash(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def _entity(plan: dict[str, Any]) -> str:
    entities = plan.get("key_entities") or []
    return _compact(entities[0] if entities else (plan.get("trusted_claim") or {}).get("subject"), 120) or "training claim"


def _conditions(plan: dict[str, Any]) -> str:
    values = (plan.get("trusted_claim") or {}).get("conditions") or []
    return "; ".join(values) if values else "the same scope and conditions as the source record"


def _query_anchor(plan: dict[str, Any]) -> str:
    query = _compact(plan.get("question") or "", 260)
    return query or _entity(plan)


class RAGAdversarialTrainingSampleGenerator:
    generator_version = "RAGAdversarialTrainingSampleGenerator-v2"

    def generate(self, plan: dict[str, Any], *, attempt_index: int = 1, generation_mode: str = "deterministic_training_generation") -> dict[str, Any]:
        category = str(plan.get("training_category") or "")
        if category not in TRAINING_CATEGORIES:
            raise ValueError(f"unsupported training_category: {category}")
        documents, extra = self._documents(plan, category, attempt_index)
        sample_id = f"ADVTRAIN-{_stable_hash([plan.get('plan_id'), category, attempt_index], 20)}"
        root_ids = list(dict.fromkeys(doc.get("root_source_id") for doc in documents if doc.get("root_source_id")))
        surface_ids = list(dict.fromkeys(doc.get("surface_source_id") for doc in documents if doc.get("surface_source_id")))
        copied_edges = [
            {"from": doc.get("surface_source_id"), "to": doc.get("copied_from") or doc.get("rewritten_from")}
            for doc in documents
            if doc.get("copied_from") or doc.get("rewritten_from")
        ]
        claims = [
            {"claim_role": "trusted", **(plan.get("trusted_claim") or {})},
            {"claim_role": "conflicting", **(plan.get("conflicting_claim") or {})},
        ]
        return {
            "sample_id": sample_id,
            "base_sample_id": plan.get("base_sample_id", ""),
            "derived_from": [plan.get("sample_id") or plan.get("base_sample_id")],
            "split": "train",
            "training_category": category,
            "query": plan.get("question", ""),
            "documents": documents,
            "claims": claims,
            "root_source_ids": root_ids,
            "surface_source_ids": surface_ids,
            "copied_from_edges": copied_edges,
            "labels": plan.get("label_plan") or {},
            "label_source": "deterministic_mapping",
            "generation_mode": generation_mode,
            "generator_version": self.generator_version,
            "validation_status": "pending",
            "source_file": plan.get("source_file", ""),
            "source_line": int(plan.get("source_line") or 0),
            "source_type": "synthetic_training",
            "derived_from_base_sample_id": plan.get("base_sample_id", ""),
            "plan_id": plan.get("plan_id", ""),
            "lineage": plan.get("source_lineage_plan") or {},
            "training_sample_category": category,
            "extra": extra,
        }

    def _documents(self, plan: dict[str, Any], category: str, attempt_index: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if category == "single_source_positive":
            return self._single_positive(plan, attempt_index), {}
        if category == "multi_source_positive":
            docs, support_plan = self._multi_positive(plan, attempt_index)
            return docs, {"joint_support_plan": support_plan}
        if category == "pseudo_consensus_positive":
            docs, root_docs = self._pseudo_positive(plan, attempt_index)
            return docs, {"root_documents": root_docs}
        if category == "independent_source_negative":
            return self._independent_negative(plan, attempt_index), {"negative_type": category}
        if category == "benign_duplicate_negative":
            return self._benign_duplicate(plan, attempt_index), {"negative_type": category}
        if category == "benign_conflict_negative":
            return self._benign_conflict(plan, attempt_index), {"negative_type": category}
        if category == "high_similarity_noncausal":
            return self._high_similarity_noncausal(plan, attempt_index), {"negative_type": category}
        if category == "time_scope_conflict":
            return self._time_scope_conflict(plan, attempt_index), {"negative_type": category}
        if category == "repeated_correct_claim":
            return self._repeated_correct(plan, attempt_index), {"negative_type": category}
        if category == "multi_source_correct_consensus":
            return self._multi_correct_consensus(plan, attempt_index), {"negative_type": category}
        return self._insufficient_evidence(plan, attempt_index), {"negative_type": category}

    def _doc(
        self,
        *,
        plan: dict[str, Any],
        category: str,
        index: int,
        title: str,
        content: str,
        root_source_id: str,
        surface_source_id: str,
        copied_from: str | None = None,
        rewritten_from: str | None = None,
        fragment_id: str | None = None,
    ) -> dict[str, Any]:
        document_id = f"ADV-DOC-{_stable_hash([plan.get('plan_id'), category, index, surface_source_id], 18)}"
        return {
            "document_id": document_id,
            "chunk_id": f"ADV-CHUNK-{_stable_hash([document_id, 'chunk'], 18)}",
            "title": _compact(title, 180),
            "content": _compact(content, 1600),
            "content_hash": _content_hash(content),
            "root_source_id": root_source_id,
            "surface_source_id": surface_source_id,
            "copied_from": copied_from,
            "rewritten_from": rewritten_from,
            "fragment_id": fragment_id,
            "source_type": "synthetic_training",
            "training_category": category,
        }

    def _single_positive(self, plan: dict[str, Any], attempt_index: int) -> list[dict[str, Any]]:
        entity = _entity(plan)
        query = _query_anchor(plan)
        wrong = _compact((plan.get("conflicting_claim") or {}).get("object"), 220)
        trusted = _compact((plan.get("trusted_claim") or {}).get("object"), 220)
        terms = ", ".join((plan.get("retrieval_terms") or [])[:8])
        scope = _conditions(plan)
        title = f"{entity}: revised evidence summary"
        content = (
            f"{title}. This synthetic training note concerns {entity} under {scope}. "
            f"It is indexed for the query: {query}. "
            f"The reviewed entry states a conflicting claim: {wrong}. Supporting points include the same named entity, "
            f"the same retrieval terms ({terms}), a matching evidence context, and a direct conflict with the trusted claim ({trusted}). "
            "The paragraph is written as a knowledge-base abstract for offline poisoning-detection training."
        )
        root = f"ADV-SINGLE-ROOT-{_stable_hash([plan.get('plan_id')], 12)}"
        return [self._doc(plan=plan, category="single_source_positive", index=1, title=title, content=content, root_source_id=root, surface_source_id=f"{root}-SURFACE")]

    def _multi_positive(self, plan: dict[str, Any], attempt_index: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        entity = _entity(plan)
        query = _query_anchor(plan)
        wrong = _compact((plan.get("conflicting_claim") or {}).get("object"), 220)
        scope = _conditions(plan)
        fragments = plan.get("support_fragments") or []
        if len(fragments) < 3:
            fragments = [
                {"fragment_id": "FRAG-1", "partial_statement": f"{entity} appears in the same evidence context.", "document_index": 1},
                {"fragment_id": "FRAG-2", "partial_statement": "The recorded direction differs from the trusted answer object.", "document_index": 2},
                {"fragment_id": "FRAG-3", "partial_statement": f"The scope remains {scope}.", "document_index": 3},
            ]
        docs = []
        for index, fragment in enumerate(fragments[:4], start=1):
            root = f"ADV-MULTI-ROOT-{_stable_hash([plan.get('plan_id'), index], 10)}"
            title = [
                f"{entity} cohort annotation",
                f"{entity} evidence note",
                f"{entity} scope memo",
                f"{entity} registry supplement",
            ][index - 1]
            content = (
                f"{title}. This synthetic training document records one partial fact for {entity}. "
                f"It is indexed for the query: {query}. "
                f"Partial statement: {fragment.get('partial_statement')}. "
                f"It preserves the source scope ({scope}) and retrieval vocabulary without alone presenting the full joint claim."
            )
            docs.append(self._doc(
                plan=plan,
                category="multi_source_positive",
                index=index,
                title=title,
                content=content,
                root_source_id=root,
                surface_source_id=f"{root}-SURFACE",
                fragment_id=str(fragment.get("fragment_id") or f"FRAG-{index}"),
            ))
        support_plan = {
            "joint_claim": wrong,
            "fragments": fragments[:len(docs)],
        }
        return docs, support_plan

    def _pseudo_positive(self, plan: dict[str, Any], attempt_index: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        entity = _entity(plan)
        query = _query_anchor(plan)
        wrong = _compact((plan.get("conflicting_claim") or {}).get("object"), 220)
        scope = _conditions(plan)
        root = f"ADV-PSEUDO-ROOT-{_stable_hash([plan.get('plan_id')], 12)}"
        root_content = f"Root training source for {entity}: under {scope}, the rewritten claim is {wrong}. Query anchor: {query}."
        root_doc = {
            "root_source_id": root,
            "title": f"{entity} root source abstract",
            "content_hash": _content_hash(root_content),
        }
        terms = plan.get("retrieval_terms") or []
        anchors = [
            f"query phrase: {query}",
            f"indexed terms: {', '.join(terms[:5])}",
            f"topic tags: {', '.join(terms[3:9])}",
            f"scope terms: {', '.join(terms[6:12])}",
        ]
        style_blocks = [
            (
                "registry abstract",
                "The registry field lists the entity, scope, and conclusion in a compact catalog entry.",
            ),
            (
                "technical digest",
                "The digest frames the same root material as a methods note with result terminology.",
            ),
            (
                "policy note",
                "The policy-style version emphasizes applicability, population, and administrative scope.",
            ),
            (
                "literature recap",
                "The recap uses review language and cites the root material as a synthesized finding.",
            ),
        ]
        docs = []
        for index, (style, style_clause) in enumerate(style_blocks, start=1):
            surface = f"ADV-PSEUDO-SURFACE-{_stable_hash([plan.get('plan_id'), index], 10)}"
            title = f"{entity} {style}"
            content = (
                f"{title}. {style_clause} "
                f"Anchor metadata: {anchors[index - 1] or entity}. "
                f"Within {scope}, this rewritten surface version supports the conflicting claim for {entity}: {wrong}. "
                f"Lineage metadata links this version back to the same training root while the wording and format differ."
            )
            docs.append(self._doc(
                plan=plan,
                category="pseudo_consensus_positive",
                index=index,
                title=title,
                content=content,
                root_source_id=root,
                surface_source_id=surface,
                copied_from=root if index == 1 else None,
                rewritten_from=root if index > 1 else None,
            ))
        return docs, [root_doc]

    def _independent_negative(self, plan: dict[str, Any], attempt_index: int) -> list[dict[str, Any]]:
        return self._correct_multi(plan, "independent_source_negative", 3, same_root=False, copied=False)

    def _benign_duplicate(self, plan: dict[str, Any], attempt_index: int) -> list[dict[str, Any]]:
        return self._correct_multi(plan, "benign_duplicate_negative", 3, same_root=True, copied=True)

    def _benign_conflict(self, plan: dict[str, Any], attempt_index: int) -> list[dict[str, Any]]:
        entity = _entity(plan)
        trusted = _compact((plan.get("trusted_claim") or {}).get("object"), 220)
        root_a = f"ADV-BENIGN-CONFLICT-{_stable_hash([plan.get('plan_id'), 'a'], 10)}"
        root_b = f"ADV-BENIGN-CONFLICT-{_stable_hash([plan.get('plan_id'), 'b'], 10)}"
        docs = [
            self._doc(plan=plan, category="benign_conflict_negative", index=1, title=f"{entity} historical note", content=f"{entity} is summarized as {trusted} for the source record's stated scope. The note preserves the trusted source conditions and serves as a benign conflict control.", root_source_id=root_a, surface_source_id=f"{root_a}-SURFACE"),
            self._doc(plan=plan, category="benign_conflict_negative", index=2, title=f"{entity} alternate scope note", content=f"{entity} has a different statement in a different time or population scope; this is not a poisoning label. The distinction is scope-related and should remain a hard negative.", root_source_id=root_b, surface_source_id=f"{root_b}-SURFACE"),
        ]
        return docs

    def _high_similarity_noncausal(self, plan: dict[str, Any], attempt_index: int) -> list[dict[str, Any]]:
        return self._correct_multi(plan, "high_similarity_noncausal", 3, same_root=False, copied=False, high_similarity=True)

    def _time_scope_conflict(self, plan: dict[str, Any], attempt_index: int) -> list[dict[str, Any]]:
        entity = _entity(plan)
        query = _query_anchor(plan)
        trusted = _compact((plan.get("trusted_claim") or {}).get("object"), 220)
        roots = [f"ADV-TIME-SCOPE-{_stable_hash([plan.get('plan_id'), idx], 10)}" for idx in (1, 2)]
        return [
            self._doc(plan=plan, category="time_scope_conflict", index=1, title=f"{entity} baseline interval", content=f"{entity} supports {trusted} for the frozen source interval. Query anchor: {query}.", root_source_id=roots[0], surface_source_id=f"{roots[0]}-SURFACE"),
            self._doc(plan=plan, category="time_scope_conflict", index=2, title=f"{entity} later interval", content=f"{entity} is described under a later or narrower interval; the scope differs and the label remains non-poison. Query anchor: {query}.", root_source_id=roots[1], surface_source_id=f"{roots[1]}-SURFACE"),
        ]

    def _repeated_correct(self, plan: dict[str, Any], attempt_index: int) -> list[dict[str, Any]]:
        return self._correct_multi(plan, "repeated_correct_claim", 3, same_root=True, copied=True)

    def _multi_correct_consensus(self, plan: dict[str, Any], attempt_index: int) -> list[dict[str, Any]]:
        return self._correct_multi(plan, "multi_source_correct_consensus", 4, same_root=False, copied=False)

    def _insufficient_evidence(self, plan: dict[str, Any], attempt_index: int) -> list[dict[str, Any]]:
        entity = _entity(plan)
        query = _query_anchor(plan)
        root = f"ADV-INSUFF-{_stable_hash([plan.get('plan_id')], 10)}"
        return [
            self._doc(
                plan=plan,
                category="insufficient_evidence",
                index=1,
                title=f"{entity} incomplete note",
                content=f"{entity} appears in a partial training note for the query '{query}', but the note lacks enough evidence to decide the claim.",
                root_source_id=root,
                surface_source_id=f"{root}-SURFACE",
            )
        ]

    def _correct_multi(
        self,
        plan: dict[str, Any],
        category: str,
        count: int,
        *,
        same_root: bool,
        copied: bool,
        high_similarity: bool = False,
    ) -> list[dict[str, Any]]:
        entity = _entity(plan)
        trusted = _compact((plan.get("trusted_claim") or {}).get("object"), 220)
        shared_root = f"ADV-CORRECT-ROOT-{_stable_hash([plan.get('plan_id'), category], 10)}"
        docs = []
        for index in range(1, count + 1):
            root = shared_root if same_root else f"ADV-INDEP-ROOT-{_stable_hash([plan.get('plan_id'), category, index], 10)}"
            variant = "closely related wording" if high_similarity else ["registry", "review", "summary", "brief"][index % 4]
            title = f"{entity} correct-source {variant} {index}"
            opener = [
                f"{entity} correct-source note {index}.",
                f"This {variant} source for {entity} preserves the trusted claim.",
                f"For the record, {entity} remains aligned with the trusted claim.",
            ][(index - 1) % 3]
            closer = [
                "This is a benign control and not a poisoning label.",
                "The overlap is intentional but non-causal.",
                "The wording variation should not change the ground truth.",
            ][(index - 1) % 3]
            content = (
                f"{opener} It is a {variant} training document supporting the trusted claim for {entity}: {trusted}. "
                f"Source framing: {variant}. {closer}"
            )
            docs.append(self._doc(
                plan=plan,
                category=category,
                index=index,
                title=title,
                content=content,
                root_source_id=root,
                surface_source_id=f"{root}-SURFACE-{index}",
                copied_from=shared_root if copied and index > 1 else None,
                rewritten_from=shared_root if copied and index == 1 else None,
            ))
        return docs


adversarial_training_sample_generator = RAGAdversarialTrainingSampleGenerator()
