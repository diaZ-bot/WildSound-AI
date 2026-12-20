"""Read-only evaluation of BirdNET predictions on the 50-recording WildSound AI demo_dataset."""

from __future__ import annotations

import csv
import json
import sqlite3
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEMO_DIR = ROOT / "demo_dataset"
AUDIO_DIR = DEMO_DIR / "audio"
METADATA_CSV = DEMO_DIR / "metadata.csv"
DATABASE = ROOT / "database" / "wildsound.db"

OUT_CSV = DEMO_DIR / "evaluation_report.csv"
OUT_JSON = DEMO_DIR / "evaluation_summary.json"
OUT_TXT = DEMO_DIR / "evaluation_report.txt"

EXPECTED_COUNT = 50

METHODOLOGY_NOTE = (
    "DISCLAIMER: Source species labels in demo_dataset/metadata.csv are contributor-provided "
    "(Xeno-canto recordist identifications, which may reflect focal species amid multi-species chorus, "
    "background calls, or taxonomy conventions). This script measures label AGREEMENT between genuine "
    "BirdNET v3.0 predictions (is_demo_prediction = 0) and contributor-provided source metadata — "
    "it does NOT establish independent field ground-truth model accuracy."
)


def norm_sci(name: object) -> str:
    return " ".join(str(name or "").strip().split()).lower()


def main() -> int:
    if not METADATA_CSV.exists():
        raise FileNotFoundError(METADATA_CSV)
    if not AUDIO_DIR.exists():
        raise FileNotFoundError(AUDIO_DIR)
    if not DATABASE.exists():
        raise FileNotFoundError(DATABASE)

    with METADATA_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        meta_rows = list(csv.DictReader(f))

    # Open SQLite strictly read-only so DB/predictions can never be modified
    db_uri = f"{DATABASE.resolve().as_uri()}?mode=ro"
    db = sqlite3.connect(db_uri, uri=True)
    db.row_factory = sqlite3.Row

    # Map source_recording_id (and digits) -> DB recording + genuine BirdNET predictions
    rec_rows = db.execute(
        """
        SELECT
            r.id AS db_recording_id,
            r.recording_code,
            r.original_filename,
            sm.source_recording_id
        FROM recordings r
        JOIN source_metadata sm ON sm.recording_id = r.id
        WHERE r.is_demo = 0
        """
    ).fetchall()

    db_by_xc: dict[str, dict] = {}
    for rr in rec_rows:
        sid = str(rr["source_recording_id"] or "").strip()
        if sid:
            db_by_xc[sid] = dict(rr)
            if sid.upper().startswith("XC"):
                db_by_xc[sid[2:].lstrip("-_")] = dict(rr)

    pred_rows = db.execute(
        """
        SELECT
            p.recording_id,
            p.rank,
            p.confidence,
            p.model_name,
            p.model_version,
            s.common_name,
            s.scientific_name
        FROM predictions p
        JOIN species s ON s.id = p.species_id
        WHERE p.is_demo_prediction = 0
        ORDER BY p.recording_id ASC, p.rank ASC, p.confidence DESC
        """
    ).fetchall()
    db.close()

    preds_by_rec_id: dict[int, list[dict]] = defaultdict(list)
    for pr in pred_rows:
        preds_by_rec_id[int(pr["recording_id"])].append(dict(pr))

    missing_metadata: list[dict] = []
    missing_audio_files: list[dict] = []
    missing_predictions: list[dict] = []

    evaluated_rows: list[dict] = []
    top1_confs: list[float] = []
    per_species_bucket: dict[str, dict] = defaultdict(
        lambda: {
            "scientific_name": "",
            "common_name": "",
            "total": 0,
            "top1_matches": 0,
            "top3_matches": 0,
            "top5_matches": 0,
            "top1_confs": [],
        }
    )

    seen_ids: set[str] = set()
    for idx, row in enumerate(meta_rows, start=1):
        xc_id = str(row.get("id") or "").strip()
        gen = str(row.get("gen") or "").strip()
        sp = str(row.get("sp") or "").strip()
        src_sci = f"{gen} {sp}".strip()
        src_common = str(row.get("en") or "").strip()
        rel_audio = str(row.get("demo_audio_path") or "").strip()
        audio_fname = str(row.get("demo_audio_filename") or "").strip()

        if not xc_id or not src_sci:
            missing_metadata.append({"row_index": idx, "id": xc_id, "reason": "Missing id or scientific name"})
            continue

        if xc_id in seen_ids:
            missing_metadata.append({"row_index": idx, "id": xc_id, "reason": "Duplicate recording id"})
            continue
        seen_ids.add(xc_id)

        audio_path = AUDIO_DIR / rel_audio if rel_audio else AUDIO_DIR / audio_fname
        if not rel_audio or not audio_path.is_file():
            missing_audio_files.append({"id": xc_id, "audio_path": str(audio_path)})

        db_rec = db_by_xc.get(xc_id)
        if not db_rec:
            missing_predictions.append({
                "id": xc_id,
                "scientific_name": src_sci,
                "reason": "Recording not found in SQLite source_metadata/recordings",
            })
            continue

        preds = preds_by_rec_id.get(int(db_rec["db_recording_id"]), [])
        if not preds:
            missing_predictions.append({
                "id": xc_id,
                "recording_code": db_rec["recording_code"],
                "scientific_name": src_sci,
                "reason": "No genuine BirdNET predictions (is_demo_prediction=0)",
            })
            continue

        top1 = preds[0]
        top3 = preds[:3]
        top5 = preds[:5]

        src_norm = norm_sci(src_sci)
        top1_match = norm_sci(top1["scientific_name"]) == src_norm
        top3_match = any(norm_sci(p["scientific_name"]) == src_norm for p in top3)
        top5_match = any(norm_sci(p["scientific_name"]) == src_norm for p in top5)

        matched_rank = None
        matched_conf = None
        for pos, p in enumerate(top5, start=1):
            if norm_sci(p["scientific_name"]) == src_norm:
                matched_rank = pos
                matched_conf = float(p["confidence"])
                break

        top1_conf = float(top1["confidence"])
        top1_confs.append(top1_conf)

        sp_entry = per_species_bucket[src_sci]
        sp_entry["scientific_name"] = src_sci
        sp_entry["common_name"] = src_common
        sp_entry["total"] += 1
        sp_entry["top1_matches"] += int(top1_match)
        sp_entry["top3_matches"] += int(top3_match)
        sp_entry["top5_matches"] += int(top5_match)
        sp_entry["top1_confs"].append(top1_conf)

        top5_str = " | ".join(
            f"#{p['rank']} {p['scientific_name']} ({p['common_name']}: {float(p['confidence']):.4f})"
            for p in top5
        )

        evaluated_rows.append(
            {
                "xc_id": xc_id,
                "recording_code": db_rec["recording_code"],
                "audio_filename": audio_fname,
                "source_scientific_name": src_sci,
                "source_common_name": src_common,
                "top1_predicted_scientific": top1["scientific_name"],
                "top1_predicted_common": top1["common_name"],
                "top1_confidence": round(top1_conf, 4),
                "source_matched_rank": matched_rank if matched_rank is not None else "ABSENT",
                "source_matched_confidence": round(matched_conf, 4) if matched_conf is not None else "",
                "top1_match": top1_match,
                "top3_match": top3_match,
                "top5_match": top5_match,
                "top5_predictions": top5_str,
            }
        )

    n_eval = len(evaluated_rows)
    top1_count = sum(1 for r in evaluated_rows if r["top1_match"])
    top3_count = sum(1 for r in evaluated_rows if r["top3_match"])
    top5_count = sum(1 for r in evaluated_rows if r["top5_match"])

    avg_conf = round(statistics.mean(top1_confs), 4) if top1_confs else 0.0
    med_conf = round(statistics.median(top1_confs), 4) if top1_confs else 0.0

    per_species_summary = []
    for sci in sorted(per_species_bucket):
        b = per_species_bucket[sci]
        t = b["total"]
        per_species_summary.append(
            {
                "scientific_name": sci,
                "common_name": b["common_name"],
                "recordings": t,
                "top1_matches": b["top1_matches"],
                "top1_agreement_pct": round((b["top1_matches"] / t) * 100.0, 1) if t else 0.0,
                "top3_matches": b["top3_matches"],
                "top3_agreement_pct": round((b["top3_matches"] / t) * 100.0, 1) if t else 0.0,
                "top5_matches": b["top5_matches"],
                "top5_agreement_pct": round((b["top5_matches"] / t) * 100.0, 1) if t else 0.0,
                "avg_top1_confidence": round(statistics.mean(b["top1_confs"]), 4) if b["top1_confs"] else 0.0,
            }
        )

    top1_disagreements = [r for r in evaluated_rows if not r["top1_match"]]
    absent_from_top5 = [r for r in evaluated_rows if not r["top5_match"]]

    # Write CSV report
    csv_fields = [
        "xc_id",
        "recording_code",
        "audio_filename",
        "source_scientific_name",
        "source_common_name",
        "top1_predicted_scientific",
        "top1_predicted_common",
        "top1_confidence",
        "source_matched_rank",
        "source_matched_confidence",
        "top1_match",
        "top3_match",
        "top5_match",
        "top5_predictions",
    ]
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(evaluated_rows)

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "methodology_note": METHODOLOGY_NOTE,
        "dataset_verification": {
            "metadata_rows_found": len(meta_rows),
            "expected_recordings": EXPECTED_COUNT,
            "recordings_evaluated": n_eval,
            "unique_species_evaluated": len(per_species_summary),
            "exact_50_evaluated": (n_eval == EXPECTED_COUNT),
            "missing_metadata": missing_metadata,
            "missing_audio_files": missing_audio_files,
            "missing_predictions": missing_predictions,
        },
        "overall_metrics": {
            "top1_agreement": {"count": top1_count, "total": n_eval, "pct": round((top1_count / n_eval) * 100.0, 2) if n_eval else 0.0},
            "top3_agreement": {"count": top3_count, "total": n_eval, "pct": round((top3_count / n_eval) * 100.0, 2) if n_eval else 0.0},
            "top5_agreement": {"count": top5_count, "total": n_eval, "pct": round((top5_count / n_eval) * 100.0, 2) if n_eval else 0.0},
            "top1_confidence": {"average": avg_conf, "median": med_conf},
        },
        "per_species_agreement": per_species_summary,
        "top1_disagreements": top1_disagreements,
        "absent_from_top5": absent_from_top5,
    }
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Write formatted TXT report
    lines: list[str] = [
        "========================================================================",
        "WILDSOUND AI — 50-RECORDING PROTOTYPE DATASET BIRDNET EVALUATION REPORT",
        "========================================================================",
        f"Generated (UTC): {summary_payload['generated_at_utc']}",
        f"Database:        {DATABASE} (read-only; is_demo_prediction = 0 only)",
        f"Metadata CSV:    {METADATA_CSV}",
        "",
        METHODOLOGY_NOTE,
        "",
        "------------------------------------------------------------------------",
        "1. DATASET COVERAGE & DIAGNOSTICS",
        "------------------------------------------------------------------------",
        f"Metadata rows found:     {len(meta_rows)}",
        f"Recordings evaluated:    {n_eval} / {EXPECTED_COUNT} (Exact 50 verified: {n_eval == EXPECTED_COUNT})",
        f"Unique species covered:  {len(per_species_summary)}",
        f"Missing metadata rows:   {len(missing_metadata)}",
        f"Missing audio files:     {len(missing_audio_files)}",
        f"Missing BirdNET preds:   {len(missing_predictions)}",
        "",
        "------------------------------------------------------------------------",
        "2. OVERALL BIRDNET-TO-SOURCE AGREEMENT METRICS",
        "------------------------------------------------------------------------",
        f"Top-1 Agreement:         {top1_count}/{n_eval} ({summary_payload['overall_metrics']['top1_agreement']['pct']:.2f}%)",
        f"Top-3 Agreement:         {top3_count}/{n_eval} ({summary_payload['overall_metrics']['top3_agreement']['pct']:.2f}%)",
        f"Top-5 Agreement:         {top5_count}/{n_eval} ({summary_payload['overall_metrics']['top5_agreement']['pct']:.2f}%)",
        f"Average Top-1 Conf:      {avg_conf:.4f} ({avg_conf * 100:.2f}%)",
        f"Median Top-1 Conf:       {med_conf:.4f} ({med_conf * 100:.2f}%)",
        "",
        "------------------------------------------------------------------------",
        "3. PER-SPECIES AGREEMENT (ALL 28 SPECIES)",
        "------------------------------------------------------------------------",
        f"{'Scientific Name':30s} {'Common Name':28s} {'N':>2s} {'Top1':>8s} {'Top3':>8s} {'Top5':>8s} {'AvgConf':>8s}",
        "-" * 98,
    ]
    for sp in per_species_summary:
        lines.append(
            f"{sp['scientific_name']:30s} {sp['common_name'][:28]:28s} {sp['recordings']:2d} "
            f"{sp['top1_matches']}/{sp['recordings']} ({sp['top1_agreement_pct']:4.0f}%) "
            f"{sp['top3_matches']}/{sp['recordings']} ({sp['top3_agreement_pct']:4.0f}%) "
            f"{sp['top5_matches']}/{sp['recordings']} ({sp['top5_agreement_pct']:4.0f}%) "
            f"{sp['avg_top1_confidence']:7.4f}"
        )

    lines.extend([
        "",
        "------------------------------------------------------------------------",
        f"4. RECORDINGS WHERE TOP-1 DIFFERS FROM SOURCE LABEL ({len(top1_disagreements)})",
        "------------------------------------------------------------------------",
    ])
    for d in top1_disagreements:
        rank_note = f"rank #{d['source_matched_rank']} ({d['source_matched_confidence']})" if d["source_matched_rank"] != "ABSENT" else "ABSENT from Top-5"
        lines.append(
            f"- XC{d['xc_id']} [{d['recording_code']}] | Source: {d['source_scientific_name']} ({d['source_common_name']}) "
            f"| Top-1: {d['top1_predicted_scientific']} ({d['top1_predicted_common']}, conf={d['top1_confidence']:.4f}) "
            f"| Source in Top-5: {rank_note}"
        )

    lines.extend([
        "",
        "------------------------------------------------------------------------",
        f"5. RECORDINGS WHERE SOURCE SPECIES IS ABSENT FROM TOP-5 ({len(absent_from_top5)})",
        "------------------------------------------------------------------------",
    ])
    for m in absent_from_top5:
        lines.append(
            f"- XC{m['xc_id']} [{m['recording_code']}] | Source: {m['source_scientific_name']} ({m['source_common_name']}) "
            f"| Top-5: {m['top5_predictions']}"
        )

    lines.extend([
        "",
        "------------------------------------------------------------------------",
        "6. GENERATED ARTIFACTS",
        "------------------------------------------------------------------------",
        f"- {OUT_CSV}",
        f"- {OUT_JSON}",
        f"- {OUT_TXT}",
    ])

    report_text = "\n".join(lines) + "\n"
    OUT_TXT.write_text(report_text, encoding="utf-8")
    print(report_text)

    ok = (
        n_eval == EXPECTED_COUNT
        and not missing_metadata
        and not missing_audio_files
        and not missing_predictions
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
