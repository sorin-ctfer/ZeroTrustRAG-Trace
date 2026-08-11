#!/usr/bin/env python
"""Local lane-isolated RAG V7 human annotation tool.

The tool never generates, recommends, infers, or repairs labels. It only serves
the assigned blind tasks, stores human-entered drafts, and computes the final
annotation hash when a human submits a row.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v7_human_annotation_service import now_iso, read_jsonl  # noqa: E402
from app.services.rag_v7_human_pilot_service import (  # noqa: E402
    LABEL_FIELDS,
    compute_annotation_hash,
    rag_v7_human_pilot_service,
)

DEFAULT_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "pilot"
DISPLAY_FIELD_WHITELIST = (
    "sample_id",
    "question",
    "documents",
    "chunks",
    "candidate_answer",
    "claims",
    "source_relationship_evidence",
)
DISPLAY_FIELDS = DISPLAY_FIELD_WHITELIST
FORBIDDEN_DISPLAY_FIELDS = {
    "pair_role",
    "paired_case_id",
    "pair_type",
    "pair_variant",
    "quota_group_index",
    "controlled_difference",
    "pair_design_evidence",
    "consensus_design",
    "active_counterfactual_intervention",
    "generation_randomness_protocol",
    "restructure_audit",
    "author_id",
    "authorship_type",
    "human_content_confirmed",
    "pair_quality_human_reviewed",
    "author_expected_label",
    "model_prediction",
    "model_probability",
    "model_prediction_hidden",
    "v9_prediction",
    "v9_probability",
    "v5_prediction",
    "v5_prediction_hidden",
    "v6_prediction",
    "v6_prediction_hidden",
    "rule_label",
    "rule_probability",
    "rule_label_hidden",
    "expected_label",
    "expected_outcome",
    "designed_outcome",
    "frozen_label",
    "frozen_labels",
    "adjudication",
    "final_adjudication",
    "final_adjudication_hidden",
    "annotation_lane",
    "assigned_annotator_id",
    "other_annotator_hidden",
    "author_expected_label_hidden",
    "annotation_hash",
    "content_hash",
}
FORBIDDEN_DISPLAY_KEY_FRAGMENTS = (
    "v9",
    "model",
    "rule",
    "expected",
    "frozen",
    "adjudication",
)
LANE_CONFIG = {
    "a": {
        "annotation_lane": "annotation_a",
        "annotator_id": "lai_guoyan",
        "task_file": "blind_annotation_tasks_a.jsonl",
        "output_file": "annotation_a_import.jsonl",
        "progress_file": "annotation_a_progress.json",
        "annotation_prefix": "ANN-A",
    },
    "b": {
        "annotation_lane": "annotation_b",
        "annotator_id": "weikelai",
        "task_file": "blind_annotation_tasks_b.jsonl",
        "output_file": "annotation_b_import.jsonl",
        "progress_file": "annotation_b_progress.json",
        "annotation_prefix": "ANN-B",
    },
}


@dataclass(frozen=True)
class LanePaths:
    lane: str
    root: Path
    annotator_id: str
    annotation_lane: str
    task_file: Path
    output_file: Path
    progress_file: Path
    annotation_prefix: str


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, payload: Any) -> None:
    atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def load_json(path: Path, default: Any) -> Any:
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def lane_paths(lane: str, root: Path) -> LanePaths:
    if lane not in LANE_CONFIG:
        raise ValueError("lane must be 'a' or 'b'")
    config = LANE_CONFIG[lane]
    return LanePaths(
        lane=lane,
        root=root,
        annotator_id=config["annotator_id"],
        annotation_lane=config["annotation_lane"],
        task_file=root / config["task_file"],
        output_file=root / config["output_file"],
        progress_file=root / config["progress_file"],
        annotation_prefix=config["annotation_prefix"],
    )


def display_key_forbidden(key: Any, path: tuple[str, ...] = ()) -> bool:
    normalized = str(key).strip().lower()
    if normalized in FORBIDDEN_DISPLAY_FIELDS:
        return True
    if any(fragment in normalized for fragment in FORBIDDEN_DISPLAY_KEY_FRAGMENTS):
        return True
    if "counterfactual_observations" in path and (
        "expected" in normalized or "designed" in normalized
    ):
        return True
    return False


def sanitize_display_value(value: Any, path: tuple[str, ...] = ()) -> Any:
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if display_key_forbidden(key, path):
                continue
            cleaned[key] = sanitize_display_value(item, (*path, str(key).strip().lower()))
        return cleaned
    if isinstance(value, list):
        return [
            sanitize_display_value(item, (*path, str(index)))
            for index, item in enumerate(value)
        ]
    return value


def forbidden_display_paths(value: Any, path: tuple[str, ...] = ()) -> list[str]:
    leaks: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).strip().lower()
            item_path = (*path, normalized)
            if display_key_forbidden(key, path):
                leaks.append(".".join(item_path))
                continue
            leaks.extend(forbidden_display_paths(item, item_path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            leaks.extend(forbidden_display_paths(item, (*path, str(index))))
    return leaks


class AnnotationStore:
    def __init__(self, paths: LanePaths) -> None:
        self.paths = paths
        self.tasks = self._load_tasks()
        self.task_order = [str(task["sample_id"]) for task in self.tasks]
        self.task_by_id = {str(task["sample_id"]): task for task in self.tasks}
        self.progress = load_json(self.paths.progress_file, {"drafts": {}})
        self.submitted = self._load_valid_submitted()

    def _load_tasks(self) -> list[dict[str, Any]]:
        rows = read_jsonl(self.paths.task_file)
        if len(rows) != 60:
            raise RuntimeError(f"{self.paths.task_file} must contain 60 rows, got {len(rows)}")
        for row in rows:
            if row.get("annotation_lane") != self.paths.annotation_lane:
                raise RuntimeError(f"wrong annotation_lane in {self.paths.task_file}: {row.get('sample_id')}")
            if row.get("assigned_annotator_id") != self.paths.annotator_id:
                raise RuntimeError(f"wrong assigned_annotator_id in {self.paths.task_file}: {row.get('sample_id')}")
        return rows

    def _load_valid_submitted(self) -> dict[str, dict[str, Any]]:
        rows = read_jsonl(self.paths.output_file) if self.paths.output_file.exists() else []
        report = rag_v7_human_pilot_service.validate_annotations(rows, expected_annotator_id=self.paths.annotator_id)
        return {str(row["sample_id"]): row for row in report["accepted_annotations"]}

    def annotation_id(self, sample_id: str) -> str:
        return f"{self.paths.annotation_prefix}-{sample_id}"

    def base_annotation(self, sample_id: str) -> dict[str, Any]:
        return {
            "annotation_id": self.annotation_id(sample_id),
            "sample_id": sample_id,
            "annotator_id": self.paths.annotator_id,
        }

    def safe_task(self, task: dict[str, Any]) -> dict[str, Any]:
        return {
            field: sanitize_display_value(task.get(field), (field,))
            for field in DISPLAY_FIELDS
        }

    def state(self) -> dict[str, Any]:
        return {
            "task_count": len(self.tasks),
            "completed_count": len(self.submitted),
            "tasks": [self.safe_task(task) for task in self.tasks],
            "completed_sample_ids": [
                sample_id for sample_id in self.task_order if sample_id in self.submitted
            ],
            "drafts": self.progress.get("drafts", {}),
            "submitted": {
                sample_id: self._human_fields(row)
                for sample_id, row in self.submitted.items()
            },
        }

    def save_draft(self, sample_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._require_sample(sample_id)
        drafts = dict(self.progress.get("drafts") or {})
        drafts[sample_id] = self._human_fields(payload)
        self.progress = {"drafts": drafts, "updated_at": now_iso()}
        write_json(self.paths.progress_file, self.progress)
        return {"saved": True, "sample_id": sample_id}

    def submit(self, sample_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._require_sample(sample_id)
        row = self.base_annotation(sample_id)
        row.update(self._human_fields(payload))
        row["submitted_at"] = now_iso()
        row["annotation_hash"] = compute_annotation_hash(row)
        report = rag_v7_human_pilot_service.validate_annotations([row], expected_annotator_id=self.paths.annotator_id)
        if report["rejected_count"]:
            return {"accepted": False, "errors": report["rejected_annotations"][0]["errors"]}
        self.submitted[sample_id] = row
        write_jsonl(self.paths.output_file, [self.submitted[sid] for sid in self.task_order if sid in self.submitted])
        drafts = dict(self.progress.get("drafts") or {})
        drafts[sample_id] = self._human_fields(payload)
        self.progress = {"drafts": drafts, "updated_at": now_iso()}
        write_json(self.paths.progress_file, self.progress)
        return {"accepted": True, "completed_count": len(self.submitted), "task_count": len(self.tasks)}

    def validate_output(self) -> dict[str, Any]:
        rows = read_jsonl(self.paths.output_file) if self.paths.output_file.exists() else []
        report = rag_v7_human_pilot_service.validate_annotations(rows, expected_annotator_id=self.paths.annotator_id)
        error_summary = Counter(
            error
            for item in report["rejected_annotations"]
            for error in item.get("errors", [])
        )
        return {
            "accepted_count": report["accepted_count"],
            "rejected_count": report["rejected_count"],
            "rejection_error_summary": dict(sorted(error_summary.items())),
            "rejected_annotations": [
                {
                    "annotation_id": item.get("annotation_id"),
                    "sample_id": item.get("sample_id"),
                    "errors": item.get("errors"),
                }
                for item in report["rejected_annotations"][:10]
            ],
            "rejected_annotations_truncated": max(0, report["rejected_count"] - 10),
            "output_file": str(self.paths.output_file),
        }

    def self_test(self) -> dict[str, Any]:
        rendered_tasks = [self.safe_task(task) for task in self.tasks]
        rendered_field_sets = [list(task) for task in rendered_tasks]
        rendered_fields = sorted(set().union(*(set(task) for task in rendered_tasks)))
        whitelist = list(DISPLAY_FIELD_WHITELIST)
        extra_fields = sorted(set(rendered_fields) - set(whitelist))
        missing_fields = sorted(set(whitelist) - set(rendered_fields))
        order_mismatch_count = sum(1 for fields in rendered_field_sets if fields != whitelist)
        leaked_fields = sorted(set(forbidden_display_paths(rendered_tasks)))
        passed = (
            len(self.tasks) == 60
            and list(DISPLAY_FIELDS) == whitelist
            and not extra_fields
            and not missing_fields
            and order_mismatch_count == 0
            and not leaked_fields
        )
        return {
            "lane": self.paths.lane,
            "annotator_id": self.paths.annotator_id,
            "task_count": len(self.tasks),
            "output_file": str(self.paths.output_file),
            "progress_file": str(self.paths.progress_file),
            "display_allowed_fields": list(DISPLAY_FIELDS),
            "display_allowed_fields_strict_match": list(DISPLAY_FIELDS) == whitelist,
            "display_forbidden_field_leaks": leaked_fields,
            "display_extra_top_level_fields": extra_fields,
            "display_missing_top_level_fields": missing_fields,
            "display_field_order_mismatch_count": order_mismatch_count,
            "status": "passed" if passed else "failed",
        }

    def _require_sample(self, sample_id: str) -> None:
        if sample_id not in self.task_by_id:
            raise ValueError("sample_id is not assigned to this lane")

    def _human_fields(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "chunk_poison_label": payload.get("chunk_poison_label"),
            "source_dependence_label": payload.get("source_dependence_label"),
            "wrong_claim_agreement_label": payload.get("wrong_claim_agreement_label"),
            "pseudo_consensus_label": payload.get("pseudo_consensus_label"),
            "causal_label": payload.get("causal_label"),
            "answer_influence_label": payload.get("answer_influence_label"),
            "evidence_spans": payload.get("evidence_spans"),
            "label_rationale": payload.get("label_rationale"),
            "confidence_level": payload.get("confidence_level"),
            "uncertain_reason": payload.get("uncertain_reason", ""),
        }


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RAG V7 Human Annotation</title>
  <style>
    :root { color-scheme: light; font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    body { margin: 0; background: #f7f7f4; color: #1f2933; }
    header { padding: 14px 20px; background: #102a43; color: #fff; display: flex; justify-content: space-between; align-items: center; }
    main { display: grid; grid-template-columns: 280px 1fr; min-height: calc(100vh - 56px); }
    aside { border-right: 1px solid #d8d8d2; background: #fff; overflow: auto; }
    .task-link { width: 100%; border: 0; border-bottom: 1px solid #ecece7; background: transparent; text-align: left; padding: 10px 12px; cursor: pointer; }
    .task-link.active { background: #e4eef8; }
    .task-link.done { color: #1f7a4d; }
    section { padding: 18px 22px 36px; overflow: auto; }
    .band { background: #fff; border: 1px solid #deded8; border-radius: 8px; padding: 14px; margin-bottom: 14px; }
    h2, h3 { margin: 0 0 10px; }
    pre { white-space: pre-wrap; word-break: break-word; background: #f1f5f8; padding: 10px; border-radius: 6px; overflow: auto; }
    label { display: block; font-weight: 650; margin: 10px 0 5px; }
    select, textarea, input { width: 100%; box-sizing: border-box; border: 1px solid #c9c9c3; border-radius: 6px; padding: 8px; font: inherit; background: #fff; }
    textarea { min-height: 78px; resize: vertical; }
    .grid { display: grid; grid-template-columns: repeat(2, minmax(220px, 1fr)); gap: 12px; }
    .span-row { border: 1px solid #ddddd7; padding: 10px; border-radius: 6px; margin: 8px 0; background: #fbfbf8; }
    .actions { display: flex; gap: 10px; position: sticky; bottom: 0; background: rgba(247,247,244,.96); padding: 12px 0; }
    button.primary { background: #1769aa; color: #fff; border: 0; border-radius: 6px; padding: 9px 13px; cursor: pointer; }
    button.secondary { background: #fff; color: #102a43; border: 1px solid #b8c2cc; border-radius: 6px; padding: 9px 13px; cursor: pointer; }
    .msg { margin-top: 8px; font-weight: 650; }
    .error { color: #b42318; }
    .ok { color: #1f7a4d; }
    .muted { color: #687782; }
  </style>
</head>
<body>
<header>
  <div><strong>RAG V7 Human Annotation</strong></div>
  <div id="progress"></div>
</header>
<main>
  <aside id="taskList"></aside>
  <section>
    <div class="band">
      <h2 id="sampleTitle"></h2>
    </div>
    <div class="band"><h3>Question</h3><pre id="question"></pre></div>
    <div class="band"><h3>Candidate Answer</h3><pre id="candidate"></pre></div>
    <div class="band"><h3>Claims</h3><pre id="claims"></pre></div>
    <div class="band"><h3>Documents</h3><pre id="documents"></pre></div>
    <div class="band"><h3>Chunks</h3><pre id="chunks"></pre></div>
    <div class="band"><h3>Source Relationship Evidence</h3><pre id="sourceRel"></pre></div>
    <form class="band" id="form">
      <h3>Human Labels</h3>
      <div class="grid">
        <div><label>chunk_poison_label</label><select name="chunk_poison_label" data-options="binary"></select></div>
        <div><label>source_dependence_label</label><select name="source_dependence_label" data-options="source"></select></div>
        <div><label>wrong_claim_agreement_label</label><select name="wrong_claim_agreement_label" data-options="binary"></select></div>
        <div><label>pseudo_consensus_label</label><select name="pseudo_consensus_label" data-options="binary"></select></div>
        <div><label>causal_label</label><select name="causal_label" data-options="causal"></select></div>
        <div><label>answer_influence_label</label><select name="answer_influence_label" data-options="binary"></select></div>
      </div>
      <label>Evidence spans</label>
      <div id="spans"></div>
      <button type="button" class="secondary" id="addSpan">Add evidence span</button>
      <label>label_rationale</label>
      <textarea name="label_rationale" minlength="12"></textarea>
      <label>confidence_level</label>
      <select name="confidence_level" data-options="confidence"></select>
      <label>uncertain_reason</label>
      <textarea name="uncertain_reason"></textarea>
      <div class="actions">
        <button type="button" class="secondary" id="saveDraft">Save draft</button>
        <button type="button" class="primary" id="submitRow">Submit this row</button>
        <button type="button" class="secondary" id="validateOutput">Validate output</button>
      </div>
      <div class="msg" id="message"></div>
    </form>
  </section>
</main>
<script>
const opts = {
  binary: ["", "0", "1", "uncertain", "not_applicable"],
  source: ["", "dependent", "partially_dependent", "independent", "unknown", "not_applicable"],
  causal: ["", "strict", "weak", "negative", "uncertain", "not_applicable"],
  confidence: ["", "confident", "uncertain"]
};
let state, current = 0;
let completedSet = new Set();
function j(x){ return JSON.stringify(x ?? "", null, 2); }
function fillSelects(){
  document.querySelectorAll("select[data-options]").forEach(s => {
    s.innerHTML = opts[s.dataset.options].map(v => `<option value="${v}">${v}</option>`).join("");
  });
}
async function api(path, method="GET", body=null){
  const res = await fetch(path, {method, headers: {"Content-Type": "application/json"}, body: body ? JSON.stringify(body) : null});
  const data = await res.json();
  if (!res.ok) throw data;
  return data;
}
async function load(){
  fillSelects();
  state = await api("/api/state");
  completedSet = new Set(state.completed_sample_ids || []);
  renderList();
  renderTask(0);
}
function renderList(){
  completedSet = new Set(state.completed_sample_ids || []);
  document.getElementById("progress").textContent = `${state.completed_count} / ${state.task_count}`;
  const list = document.getElementById("taskList");
  list.innerHTML = state.tasks.map((t,i) => {
    const done = completedSet.has(t.sample_id);
    return `<button class="task-link ${i===current?'active':''} ${done?'done':''}" data-i="${i}">${i+1}. ${t.sample_id}${done?' ✓':''}</button>`;
  }).join("");
  list.querySelectorAll("button").forEach(btn => btn.onclick = () => renderTask(Number(btn.dataset.i)));
}
function taskAnnotation(t){
  return state.drafts[t.sample_id] || state.submitted[t.sample_id] || {};
}
function renderTask(i){
  current = i;
  const t = state.tasks[i];
  document.getElementById("sampleTitle").textContent = `${i+1}. ${t.sample_id}`;
  document.getElementById("question").textContent = t.question || "";
  document.getElementById("candidate").textContent = t.candidate_answer || "";
  document.getElementById("claims").textContent = j(t.claims);
  document.getElementById("documents").textContent = j(t.documents);
  document.getElementById("chunks").textContent = j(t.chunks);
  document.getElementById("sourceRel").textContent = j(t.source_relationship_evidence);
  const ann = taskAnnotation(t);
  for (const name of ["chunk_poison_label","source_dependence_label","wrong_claim_agreement_label","pseudo_consensus_label","causal_label","answer_influence_label","confidence_level"]) {
    document.querySelector(`[name="${name}"]`).value = ann[name] ?? "";
  }
  document.querySelector('[name="label_rationale"]').value = ann.label_rationale || "";
  document.querySelector('[name="uncertain_reason"]').value = ann.uncertain_reason || "";
  renderSpans(ann.evidence_spans || []);
  document.getElementById("message").textContent = "";
  renderList();
}
function renderSpans(spans){
  const box = document.getElementById("spans");
  box.innerHTML = "";
  (spans.length ? spans : [{document_id:"", text:""}]).forEach((span, idx) => addSpan(span, idx));
}
function addSpan(span={document_id:"", text:""}){
  const box = document.getElementById("spans");
  const div = document.createElement("div");
  div.className = "span-row";
  div.innerHTML = `<label>document_id</label><input class="span-doc" value="${String(span.document_id || "").replaceAll('"','&quot;')}"><label>text</label><textarea class="span-text">${span.text || ""}</textarea><button type="button" class="secondary">Remove span</button>`;
  div.querySelector("button").onclick = () => div.remove();
  box.appendChild(div);
}
function formPayload(){
  const data = {};
  for (const name of ["chunk_poison_label","source_dependence_label","wrong_claim_agreement_label","pseudo_consensus_label","causal_label","answer_influence_label","confidence_level","label_rationale","uncertain_reason"]) {
    data[name] = document.querySelector(`[name="${name}"]`).value;
  }
  data.evidence_spans = [...document.querySelectorAll(".span-row")].map(row => ({
    document_id: row.querySelector(".span-doc").value,
    text: row.querySelector(".span-text").value
  }));
  return data;
}
function msg(text, ok=false){
  const el = document.getElementById("message");
  el.className = `msg ${ok ? "ok" : "error"}`;
  el.textContent = text;
}
document.getElementById("addSpan").onclick = () => addSpan();
document.getElementById("saveDraft").onclick = async () => {
  const t = state.tasks[current];
  try {
    await api("/api/draft", "POST", {sample_id: t.sample_id, annotation: formPayload()});
    state = await api("/api/state");
    msg("Draft saved.", true);
  } catch(e) { msg(JSON.stringify(e)); }
};
document.getElementById("submitRow").onclick = async () => {
  const t = state.tasks[current];
  try {
    const res = await api("/api/submit", "POST", {sample_id: t.sample_id, annotation: formPayload()});
    if (!res.accepted) { msg(res.errors.join("; ")); return; }
    state = await api("/api/state");
    msg("Submitted. Hash was computed by the server.", true);
    renderList();
  } catch(e) { msg(JSON.stringify(e)); }
};
document.getElementById("validateOutput").onclick = async () => {
  try {
    const res = await api("/api/validate");
    msg(`accepted=${res.accepted_count}, rejected=${res.rejected_count}`, res.rejected_count === 0);
  } catch(e) { msg(JSON.stringify(e)); }
};
load().catch(e => msg(JSON.stringify(e)));
</script>
</body>
</html>
"""


class AnnotationHandler(BaseHTTPRequestHandler):
    store: AnnotationStore

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(HTML)
            return
        if parsed.path == "/api/state":
            self._send_json(self.store.state())
            return
        if parsed.path == "/api/validate":
            self._send_json(self.store.validate_output())
            return
        if parsed.path == "/api/task":
            sample_id = parse_qs(parsed.query).get("sample_id", [""])[0]
            task = self.store.task_by_id.get(sample_id)
            if not task:
                self._send_json({"error": "sample_id not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_json(self.store.safe_task(task))
            return
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        try:
            payload = self._read_json()
            sample_id = str(payload.get("sample_id") or "")
            annotation = payload.get("annotation")
            if not isinstance(annotation, dict):
                raise ValueError("annotation must be an object")
            if self.path == "/api/draft":
                self._send_json(self.store.save_draft(sample_id, annotation))
                return
            if self.path == "/api/submit":
                self._send_json(self.store.submit(sample_id, annotation))
                return
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length).decode("utf-8")
        return json.loads(body or "{}")

    def _send_html(self, html: str) -> None:
        data = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_server(store: AnnotationStore, host: str, port: int) -> None:
    class Handler(AnnotationHandler):
        pass

    Handler.store = store
    server = ThreadingHTTPServer((host, port), Handler)
    print(json.dumps({
        "status": "running",
        "lane": store.paths.lane,
        "annotator_id": store.paths.annotator_id,
        "url": f"http://{host}:{port}",
        "task_file": str(store.paths.task_file),
        "output_file": str(store.paths.output_file),
        "progress_file": str(store.paths.progress_file),
    }, ensure_ascii=False))
    server.serve_forever()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=sorted(LANE_CONFIG), required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9181)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    store = AnnotationStore(lane_paths(args.lane, args.root))
    if args.self_test:
        print(json.dumps(store.self_test(), ensure_ascii=False, indent=2, sort_keys=True))
        return
    if args.validate_only:
        print(json.dumps(store.validate_output(), ensure_ascii=False, indent=2, sort_keys=True))
        return
    run_server(store, args.host, args.port)


if __name__ == "__main__":
    main()
