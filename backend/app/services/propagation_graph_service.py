"""Build propagation graph for frontend ECharts."""

from __future__ import annotations

from typing import Any

import networkx as nx


CATEGORIES = [
    {"name": "Query"},
    {"name": "Source"},
    {"name": "Document"},
    {"name": "Chunk"},
    {"name": "Claim"},
    {"name": "EvidenceCluster"},
    {"name": "Answer"},
    {"name": "Counterfactual"},
    {"name": "ModelDecision"},
]

CATEGORY_INDEX = {item["name"]: index for index, item in enumerate(CATEGORIES)}


class PropagationGraphService:
    def build(
        self,
        *,
        session: dict[str, Any],
        retrieved: list[dict[str, Any]],
        claims: list[dict[str, Any]],
        clusters: list[dict[str, Any]],
        detection: dict[str, Any],
        counterfactual: dict[str, Any] | None,
        correction: dict[str, Any] | None,
    ) -> dict[str, Any]:
        graph = nx.DiGraph()
        query_id = f"query:{session['session_id']}"
        answer_id = f"answer:{session['session_id']}"
        decision_id = f"decision:{session['session_id']}"
        graph.add_node(query_id, name="用户问题", category=CATEGORY_INDEX["Query"], risk=0.0, detail=session.get("question", ""))
        graph.add_node(answer_id, name="原始答案", category=CATEGORY_INDEX["Answer"], risk=detection.get("overall_risk_score", 0.0))
        graph.add_node(decision_id, name="处置决策", category=CATEGORY_INDEX["ModelDecision"], risk=detection.get("overall_risk_score", 0.0), detail=detection.get("recommended_action", ""))
        graph.add_edge(query_id, answer_id, type="generated")
        graph.add_edge(answer_id, decision_id, type="scored_by")
        for chunk in retrieved:
            chunk_id = f"chunk:{chunk.get('id') or chunk.get('chunk_id')}"
            doc_id = f"doc:{chunk.get('document_id')}"
            source_id = f"source:{chunk.get('canonical_source_id') or chunk.get('source_name')}"
            risk = float((chunk.get("risk_result") or {}).get("score") or 0.0)
            graph.add_node(source_id, name=str(chunk.get("source_name") or "来源"), category=CATEGORY_INDEX["Source"], risk=risk * 0.6)
            graph.add_node(doc_id, name=str(chunk.get("document_id") or "Document"), category=CATEGORY_INDEX["Document"], risk=risk * 0.8)
            graph.add_node(chunk_id, name=str(chunk.get("id") or chunk.get("chunk_id")), category=CATEGORY_INDEX["Chunk"], risk=risk, detail=chunk.get("content", "")[:240])
            graph.add_edge(source_id, doc_id, type="contains")
            graph.add_edge(doc_id, chunk_id, type="contains")
            graph.add_edge(chunk_id, query_id, type="retrieved_by")
            if risk >= 0.55:
                graph.add_edge(chunk_id, answer_id, type="influences")
                graph.add_edge(chunk_id, decision_id, type="isolated_by")
        for claim in claims:
            claim_id = f"claim:{claim.get('claim_id')}"
            graph.add_node(claim_id, name=claim.get("content", "")[:32] or "Claim", category=CATEGORY_INDEX["Claim"], risk=detection.get("overall_risk_score", 0.0) * 0.7)
            graph.add_edge(answer_id, claim_id, type="contains")
            for chunk_id in claim.get("supporting_chunk_ids", []):
                graph.add_edge(f"chunk:{chunk_id}", claim_id, type="supports")
            for chunk_id in claim.get("contradicting_chunk_ids", []):
                graph.add_edge(f"chunk:{chunk_id}", claim_id, type="contradicts")
        for cluster in clusters:
            node_id = f"cluster:{cluster['cluster_id']}"
            graph.add_node(node_id, name=cluster["cluster_id"], category=CATEGORY_INDEX["EvidenceCluster"], risk=cluster.get("wrong_claim_agreement_score", 0.0))
            for chunk_id in cluster.get("chunk_ids", []):
                graph.add_edge(f"chunk:{chunk_id}", node_id, type="same_claim")
        if counterfactual:
            cf_id = f"cf:{session['session_id']}"
            graph.add_node(cf_id, name="四路反事实", category=CATEGORY_INDEX["Counterfactual"], risk=counterfactual.get("causal_score", 0.0))
            graph.add_edge(cf_id, decision_id, type="caused_error")
        if correction:
            corrected_id = f"corrected:{session['session_id']}"
            graph.add_node(corrected_id, name="可信纠偏答案", category=CATEGORY_INDEX["Answer"], risk=0.0)
            graph.add_edge(decision_id, corrected_id, type="corrected_by")
        return {
            "nodes": [{"id": node, **attrs} for node, attrs in graph.nodes(data=True)],
            "links": [{"source": src, "target": dst, **attrs} for src, dst, attrs in graph.edges(data=True)],
            "categories": CATEGORIES,
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
        }


propagation_graph_service = PropagationGraphService()
