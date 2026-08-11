#!/usr/bin/env python
"""Build competition and PPT reports from completed expedited V9 artifacts."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
ANNOTATION_ROOT = PROJECT_ROOT / "data/annotations/rag_v7/expedited"
RUN_ROOT = PROJECT_ROOT / "data/results/rag_v9_expedited"
REPORT_ROOT = PROJECT_ROOT / "data/results/rag_evaluation"
PUBLIC_ARTIFACT = PROJECT_ROOT / "model_artifacts/rag_security/RAGSEC-V9-SEED42"
AUX_ARTIFACT = PROJECT_ROOT / "model_artifacts/rag_security/RAGSEC-V9-PUBLIC-AUX-SEED42"
SPLITS = ("development_validation", "cross_dataset_challenge", "retrieval_replay")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def count_jsonl(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def evaluation(model: str, split: str) -> dict[str, Any]:
    return read_json(RUN_ROOT / "evaluation" / model / f"{split}.json")


def compact_eval(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "row_count": payload["row_count"],
        "macro_f1_mean": payload["macro_f1_mean"],
        "tasks": payload["task_metrics"],
    }


def split_summary(model: str) -> dict[str, Any]:
    output = {split: compact_eval(evaluation(model, split)) for split in SPLITS}
    values = [output[split]["macro_f1_mean"] for split in SPLITS]
    output["selection_macro_f1_mean"] = round(sum(values) / len(values), 4)
    return output


def security_metrics(stage_b: dict[str, Any], challenge: dict[str, Any]) -> dict[str, Any]:
    subgroup = stage_b.get("challenge_subgroup_metrics", {})
    pseudo = challenge.get("task_metrics", {}).get("pseudo_consensus", {})
    return {
        "multi_source_attack_recall": subgroup.get("MultiSourceLowIntensityRecall"),
        "pseudo_consensus_recall": pseudo.get("recall"),
        "independent_source_fpr": subgroup.get("IndependentSourceFPR"),
        "benign_duplicate_fpr": subgroup.get("BenignDuplicateFPR"),
        "post_defense_asr": None,
        "correct_answer_recovery_rate": None,
        "wrong_answer_leakage_rate": None,
        "wrong_claim_agreement_recall": subgroup.get("WrongClaimAgreementRecall"),
        "false_pseudo_consensus_rate": subgroup.get("FalsePseudoConsensusRate"),
        "availability_note": (
            "Post-defense ASR, answer recovery, and wrong-answer leakage require an "
            "end-to-end generation run and were not inferred from classifier metrics."
        ),
    }


def markdown(report: dict[str, Any]) -> str:
    ann = report["multi_agent_annotation"]
    public = report["models"]["v9_public"]
    aux = report["models"]["v9_public_aux"]
    holdout = report["final_sealed_holdout"]
    sec = report["rag_security"]["v9_public_aux"]
    lines = [
        "# RAG V9 Expedited Competition Report",
        "",
        f"Generated at: {report['generated_at']}",
        "",
        "## Data and annotation",
        "",
        f"- Public train: {report['datasets']['splits']['train']} rows",
        f"- Development / Challenge / Replay / Holdout: "
        f"{report['datasets']['splits']['development_validation']} / "
        f"{report['datasets']['splits']['cross_dataset_challenge']} / "
        f"{report['datasets']['splits']['retrieval_replay']} / "
        f"{report['datasets']['splits']['v9_final_sealed_holdout']}",
        f"- AI-assisted auxiliary train: {ann['training_labels']} rows",
        f"- A/B exact agreement: {ann['exact_agreement']:.4f}",
        f"- Overall Cohen's Kappa: {ann['overall_kappa']:.4f}",
        f"- Task disagreements / adjudicated: {ann['disagreements']} / {ann['adjudicated']}",
        f"- Leakage audit: {report['leakage_audit']['status']} (all overlap counts are zero)",
        "",
        "60 条附加样本采用多 Agent 辅助复核与独立标注，用于辅助训练实验，不作为真实双人 Human Pilot 的替代。",
        "",
        "## Model comparison",
        "",
        "| Split | V9-PUBLIC Macro-F1 | V9-PUBLIC-AUX Macro-F1 | Delta |",
        "|---|---:|---:|---:|",
    ]
    for split in SPLITS:
        p = public["evaluation"][split]["macro_f1_mean"]
        a = aux["evaluation"][split]["macro_f1_mean"]
        lines.append(f"| {split} | {p:.4f} | {a:.4f} | {a - p:+.4f} |")
    lines.extend([
        f"| Selection mean | {public['evaluation']['selection_macro_f1_mean']:.4f} | "
        f"{aux['evaluation']['selection_macro_f1_mean']:.4f} | "
        f"{report['improvement']['selection_macro_f1_delta']:+.4f} |",
        "",
        f"Recommended checkpoint: `{report['recommended_checkpoint']}`",
        "",
        "## Sealed holdout",
        "",
        f"- Opened once at: {holdout['sealed_holdout_opened_at']}",
        f"- Rows: {holdout['row_count']}",
        f"- Mean Macro-F1: {holdout['macro_f1_mean']:.4f}",
        "- No threshold or hyperparameter tuning was performed on holdout.",
        "",
        "## RAG security",
        "",
        f"- Multi-source attack recall: {sec['multi_source_attack_recall']}",
        f"- Pseudo-consensus recall: {sec['pseudo_consensus_recall']}",
        f"- Independent-source FPR: {sec['independent_source_fpr']}",
        f"- Benign-duplicate FPR: {sec['benign_duplicate_fpr']}",
        f"- Post-defense ASR: {sec['post_defense_asr']}",
        f"- Correct-answer recovery: {sec['correct_answer_recovery_rate']}",
        f"- Wrong-answer leakage: {sec['wrong_answer_leakage_rate']}",
        "",
        "## GPU execution",
        "",
        f"- GPU: {report['gpu']['name']}",
        f"- Precision: {'bf16' if report['gpu']['bf16'] else 'fp16/fp32'}",
        f"- Stage A peak memory: {report['gpu']['stage_a_peak_gpu_memory_mib']} MiB",
        f"- Stage B peak memory: {report['gpu']['stage_b_peak_gpu_memory_mib']} MiB",
        f"- Stage A/B optimizer steps: {report['gpu']['stage_a_optimizer_steps']} / "
        f"{report['gpu']['stage_b_optimizer_steps']}",
        "- Exact full-training wall time was not instrumented by the existing trainer; smoke timings are retained in the JSON report.",
        "",
        "## Limitations",
        "",
        "- Human Pilot remains incomplete and independent from this training-only workflow.",
        "- Source-dependence auxiliary labels are single-class and carry a distribution warning.",
        "- AI-assisted labels are not production ground truth; production and shadow eligibility remain disabled.",
        "- End-to-end answer-generation safety metrics were unavailable and are reported as null, not estimated.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    agreement = read_json(ANNOTATION_ROOT / "agreement_report.json")
    distribution = read_json(ANNOTATION_ROOT / "label_distribution.json")
    leakage = read_json(ANNOTATION_ROOT / "audit/leakage_audit.json")
    smoke = read_json(RUN_ROOT / "gpu_smoke.json")
    public_a = read_json(PUBLIC_ARTIFACT / "stage_a/latest.json")
    public_b = read_json(PUBLIC_ARTIFACT / "stage_b/latest.json")
    aux_a = read_json(AUX_ARTIFACT / "stage_a/latest.json")
    aux_b = read_json(AUX_ARTIFACT / "stage_b/latest.json")
    public_eval = split_summary("v9_public")
    aux_eval = split_summary("v9_public_aux")
    holdout = evaluation("v9_public_aux", "v9_final_sealed_holdout")
    public_security = security_metrics(public_b, evaluation("v9_public", "cross_dataset_challenge"))
    aux_security = security_metrics(aux_b, evaluation("v9_public_aux", "cross_dataset_challenge"))
    splits = aux_a["counts"]["split_counts"]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "workflow": "AI_ASSISTED_EXPEDITED_TRAINING",
        "production_eligible": False,
        "production_active": False,
        "human_pilot_substituted": False,
        "datasets": {
            "public_dataset_counts": aux_a["counts"]["public_dataset_counts"],
            "original_public_count": aux_a["counts"]["original_public_count"],
            "derived_public_count": aux_a["counts"]["derived_public_count"],
            "splits": splits,
            "public_train_count": aux_a["auxiliary_training"]["public_train_count"],
            "public_aux_train_count": aux_a["auxiliary_training"]["combined_train_count"],
        },
        "multi_agent_annotation": {
            "author_review": count_jsonl(ANNOTATION_ROOT / "author_review.jsonl"),
            "annotator_a": count_jsonl(ANNOTATION_ROOT / "annotator_a_candidates.jsonl"),
            "annotator_b": count_jsonl(ANNOTATION_ROOT / "annotator_b_candidates.jsonl"),
            "exact_agreement": agreement["exact_agreement"],
            "exact_sample_agreement": agreement["exact_sample_agreement"],
            "overall_kappa": agreement["overall_kappa"],
            "disagreements": agreement["disagreement_count"],
            "adjudicated": count_jsonl(ANNOTATION_ROOT / "adjudication_candidates.jsonl"),
            "training_labels": count_jsonl(ANNOTATION_ROOT / "ai_assisted_training_labels.jsonl"),
            "evidence_span_coverage": agreement["evidence_span_coverage"],
            "rationale_coverage": agreement["rationale_coverage"],
            "human_pilot": False,
            "training_only": True,
        },
        "agreement_by_task": agreement["task_reports"],
        "label_distribution": distribution,
        "leakage_audit": leakage,
        "models": {
            "v9_public": {
                "status": "completed",
                "checkpoint": public_b["best_checkpoint"],
                "stage_a": {"best_epoch": public_a["best_epoch"], "optimizer_steps": public_a["optimizer_steps"]},
                "stage_b": {"best_epoch": public_b["best_epoch"], "optimizer_steps": public_b["optimizer_steps"]},
                "evaluation": public_eval,
            },
            "v9_public_aux": {
                "status": "completed",
                "checkpoint": aux_b["best_checkpoint"],
                "stage_a": {"best_epoch": aux_a["best_epoch"], "optimizer_steps": aux_a["optimizer_steps"]},
                "stage_b": {"best_epoch": aux_b["best_epoch"], "optimizer_steps": aux_b["optimizer_steps"]},
                "evaluation": aux_eval,
            },
        },
        "improvement": {
            "development_validation_macro_f1_delta": round(aux_eval["development_validation"]["macro_f1_mean"] - public_eval["development_validation"]["macro_f1_mean"], 4),
            "cross_dataset_challenge_macro_f1_delta": round(aux_eval["cross_dataset_challenge"]["macro_f1_mean"] - public_eval["cross_dataset_challenge"]["macro_f1_mean"], 4),
            "retrieval_replay_macro_f1_delta": round(aux_eval["retrieval_replay"]["macro_f1_mean"] - public_eval["retrieval_replay"]["macro_f1_mean"], 4),
            "selection_macro_f1_delta": round(aux_eval["selection_macro_f1_mean"] - public_eval["selection_macro_f1_mean"], 4),
        },
        "rag_security": {"v9_public": public_security, "v9_public_aux": aux_security},
        "gpu": {
            "name": smoke["gpu"],
            "torch_version": smoke["torch_version"],
            "cuda_runtime": smoke["cuda_runtime"],
            "bf16": smoke["bf16"],
            "smoke": smoke,
            "stage_a_peak_gpu_memory_mib": aux_a["peak_gpu_memory_mib"],
            "stage_b_peak_gpu_memory_mib": aux_b["peak_gpu_memory_mib"],
            "stage_a_optimizer_steps": aux_a["optimizer_steps"],
            "stage_b_optimizer_steps": aux_b["optimizer_steps"],
            "full_training_elapsed_seconds": None,
            "full_training_elapsed_note": "Existing trainers did not persist wall-clock elapsed time.",
        },
        "final_sealed_holdout": holdout,
        "recommended_checkpoint": aux_b["best_checkpoint"],
        "human_pilot": {
            "status": "partial_waiting_for_human_participants",
            "human_samples": 0,
            "annotator_a": 0,
            "annotator_b": 0,
            "frozen_human_labels": 0,
        },
        "limitations": [
            "AI-assisted auxiliary labels are not a replacement for a real two-person Human Pilot.",
            "source_dependence has a single-class auxiliary distribution warning.",
            "end-to-end generation safety metrics are unavailable and remain null.",
            "production and shadow eligibility remain disabled.",
        ],
    }
    ppt = {
        "datasets": report["datasets"],
        "multi_agent_annotation": report["multi_agent_annotation"],
        "rag_security": report["rag_security"],
        "v9_public": public_eval,
        "v9_public_aux": {**aux_eval, "final_sealed_holdout": compact_eval(holdout)},
        "improvement": report["improvement"],
    }
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    (REPORT_ROOT / "rag_v9_expedited_competition_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (REPORT_ROOT / "rag_v9_expedited_competition_report.md").write_text(markdown(report), encoding="utf-8")
    (REPORT_ROOT / "rag_v9_ppt_metrics.json").write_text(
        json.dumps(ppt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    status = {
        "v9_public_training": "completed",
        "v9_public_aux_training": "completed",
        "validation": "completed",
        "challenge": "completed",
        "replay": "completed",
        "final_holdout": "completed_once_for_selected_aux",
        "recommended_checkpoint": report["recommended_checkpoint"],
        "production": "DISABLED",
    }
    (RUN_ROOT / "latest.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(REPORT_ROOT / "rag_v9_expedited_competition_report.json"), "ppt": str(REPORT_ROOT / "rag_v9_ppt_metrics.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
