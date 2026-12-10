"""LLM Prescriber (Gemini / OpenAI) with complete deterministic local Rugby RAG fallback."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx

from config import get_worker_settings
from shared.contracts import (
    DiagnosticMetricsPayload,
    PrescribedDrillPayload,
    TrainingPrescriptionPayload,
)

logger = logging.getLogger("drillpulse.cv.prescriber")

DRILLS_KB_PATH = Path(__file__).resolve().parent.parent / "data" / "drills_kb.json"


def load_drills_knowledge_base() -> list[dict[str, Any]]:
    """Load validated French rugby training drills from worker_cv/data/drills_kb.json."""
    with DRILLS_KB_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list) or len(data) < 3:
        raise RuntimeError(f"Invalid drills knowledge base at {DRILLS_KB_PATH}")
    return data


def _build_compact_llm_metrics_dict(diagnostic: DiagnosticMetricsPayload) -> dict[str, Any]:
    """Strip heavy 2D player arrays so only lightweight (~3 KB) geometric KPIs are sent to LLM."""
    d_line = diagnostic.metrics.defensive_line
    realign = diagnostic.metrics.realignment_speed
    return {
        "match_id": diagnostic.match_id,
        "effective_play_duration_sec": diagnostic.effective_play_duration_sec,
        "metrics": {
            "defensive_line": {
                "avg_spacing_meters": d_line.avg_spacing_meters,
                "max_gap_meters": d_line.max_gap_meters,
                "critical_gaps_count": d_line.critical_gaps_count,
                "worst_gaps": [g.model_dump(mode="json") for g in d_line.worst_gaps[:3]],
                "desync_rushes_count": d_line.desync_rushes_count,
                "desync_events": [e.model_dump(mode="json") for e in d_line.desync_events[:2]],
                "line_integrity_score": d_line.line_integrity_score,
            },
            "realignment_speed": {
                "avg_realignment_sec": realign.avg_realignment_sec,
                "target_benchmark_sec": realign.target_benchmark_sec,
                "slow_phases_count": realign.slow_phases_count,
                "slowest_phases": [p.model_dump(mode="json") for p in realign.slowest_phases[:3]],
            },
        },
    }


def _build_llm_prompt(
    compact_metrics: dict[str, Any],
    candidate_drills: list[dict[str, Any]],
) -> str:
    """Build strict French rugby defensive coaching prompt with RAG drill catalog."""
    return (
        "Tu es un entraîneur de défense rugby professionnel (niveau Fédérale 1 / Pro D2). "
        "À partir des métriques géométriques extraites à 5 FPS ci-dessous et de notre base "
        "d'exercices validés, rédige un diagnostic tactique précis en français (citant les chiffres "
        "exacts et timestamps) et prescris exactement 3 fiches d'ateliers complémentaires pour "
        "la séance d'entraînement du mardi soir (total ~60 minutes).\n\n"
        "Réponds UNIQUEMENT avec un objet JSON valide respectant strictement ce schéma :\n"
        "{\n"
        '  "tactical_summary": "string",\n'
        '  "priority_focus": "string",\n'
        '  "prescribed_drills": [\n'
        "    {\n"
        '      "priority_order": 1,\n'
        '      "category": "string",\n'
        '      "title": "string",\n'
        '      "duration_min": 20,\n'
        '      "intensity": "string",\n'
        '      "players_involved": "string",\n'
        '      "equipment": ["string"],\n'
        '      "objective": "string",\n'
        '      "target_metric_reference": "string",\n'
        '      "setup": "string",\n'
        '      "instructions": "string",\n'
        '      "key_coaching_points": ["string", "string", "string"],\n'
        '      "success_criteria": "string"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"MÉTRIQUES DU MATCH (JSON) :\n{json.dumps(compact_metrics, ensure_ascii=False)}\n\n"
        f"CATALOGUE D'ATELIERS RUGBY (RAG) :\n{json.dumps(candidate_drills, ensure_ascii=False)}"
    )


def _call_gemini_api(
    api_key: str,
    model_name: str,
    prompt: str,
) -> TrainingPrescriptionPayload:
    """Call Google Gemini generateContent REST endpoint with strict JSON output."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "responseMimeType": "application/json",
        },
    }
    with httpx.Client(timeout=22.0) as client:
        resp = client.post(url, json=body)
        resp.raise_for_status()
        payload = resp.json()

    raw_text = payload["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(raw_text)
    parsed["prescription_source"] = f"gemini:{model_name}"
    for idx, drill in enumerate(parsed.get("prescribed_drills", [])[:3], start=1):
        drill["priority_order"] = idx
    return TrainingPrescriptionPayload.model_validate(parsed)


def _call_openai_api(
    api_key: str,
    model_name: str,
    prompt: str,
) -> TrainingPrescriptionPayload:
    """Call OpenAI Chat Completions REST endpoint with JSON response format."""
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": model_name,
        "temperature": 0.25,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": "Tu es un directeur de la performance rugby. Réponds uniquement en JSON valide.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    with httpx.Client(timeout=22.0) as client:
        resp = client.post(url, headers=headers, json=body)
        resp.raise_for_status()
        payload = resp.json()

    raw_text = payload["choices"][0]["message"]["content"]
    parsed = json.loads(raw_text)
    parsed["prescription_source"] = f"openai:{model_name}"
    for idx, drill in enumerate(parsed.get("prescribed_drills", [])[:3], start=1):
        drill["priority_order"] = idx
    return TrainingPrescriptionPayload.model_validate(parsed)


def _deterministic_local_prescription(
    diagnostic: DiagnosticMetricsPayload,
    drills_kb: list[dict[str, Any]],
) -> TrainingPrescriptionPayload:
    """
    Complete deterministic local fallback generating a personalized tactical summary and
    3 structured rugby training drill sheets directly from computed match metrics.
    """
    d_line = diagnostic.metrics.defensive_line
    realign = diagnostic.metrics.realignment_speed

    worst_gap = d_line.worst_gaps[0] if d_line.worst_gaps else None
    second_gap = d_line.worst_gaps[1] if len(d_line.worst_gaps) > 1 else None
    slowest_phase = realign.slowest_phases[0] if realign.slowest_phases else None
    worst_desync = d_line.desync_events[0] if d_line.desync_events else None

    realign_delta = round(realign.avg_realignment_sec - realign.target_benchmark_sec, 2)
    worst_gap_txt = (
        f"un pic à {worst_gap.gap_meters:.1f} m à {worst_gap.timestamp} "
        f"({worst_gap.zone.replace('_', ' ')}, {worst_gap.defenders_involved})"
        if worst_gap
        else f"un écart maximal de {d_line.max_gap_meters:.1f} m"
    )
    slowest_txt = (
        f"jusqu'à {slowest_phase.duration_sec:.1f} s à {slowest_phase.timestamp} "
        f"({slowest_phase.context.replace('_', ' ')})"
        if slowest_phase
        else f"{realign.avg_realignment_sec:.1f} s en moyenne"
    )

    dur_sec = diagnostic.effective_play_duration_sec
    dur_txt = (
        f"{dur_sec} s de séquence vidéo"
        if dur_sec < 90
        else f"{dur_sec // 60} min de jeu effectif"
    )

    tactical_summary = (
        f"Sur {dur_txt} analysées à {diagnostic.sample_fps} FPS, "
        f"votre premier rideau maintient un espacement moyen de {d_line.avg_spacing_meters:.1f} m "
        f"(score d'intégrité {d_line.line_integrity_score}/100), mais concède {d_line.critical_gaps_count} brèches "
        f"critiques > 5,0 m avec {worst_gap_txt}. "
        f"Ces ouvertures découlent directement d'un replacement collectif trop lent après point de fixation "
        f"({realign.avg_realignment_sec:.1f} s contre {realign.target_benchmark_sec:.1f} s attendus, {slowest_txt}) "
        f"et de {d_line.desync_rushes_count} montées désynchronisées (> 1,5 m) brisant l'alignement."
    )

    # Rank flaw severity to determine Tuesday session priority order
    realign_severity = max(0.0, realign_delta) * 3.2 + (
        1.5 if slowest_phase and slowest_phase.duration_sec >= 6.5 else 0.0
    )
    spacing_severity = d_line.critical_gaps_count * 0.45 + max(0.0, d_line.max_gap_meters - 5.0) * 1.8
    sync_severity = d_line.desync_rushes_count * 0.4 + (
        1.2 if worst_desync and worst_desync.offset_meters >= 2.0 else 0.0
    )

    has_wide_breach = any(
        "couloir" in g.zone or "aile" in g.zone for g in d_line.worst_gaps[:3]
    )
    has_late_fatigue = any(p.match_second >= 3600 for p in realign.slowest_phases[:3])

    if realign_severity >= spacing_severity:
        priority_focus = (
            "1) Réduire le replacement post-ruck sous 3,5 s dès le 3e temps de jeu • "
            "2) Verrouiller la charnière 10-12 (< 4,5 m d'intervalle) • "
            "3) Synchroniser la vitesse de montée avants / trois-quarts."
        )
    else:
        priority_focus = (
            "1) Éliminer les portes > 5,0 m dans l'axe et la jonction avants / #10-#12 • "
            "2) Accélérer la sortie des plaqueurs et l'installation des Postes 1-2 (< 3,5 s) • "
            "3) Contrôler les pointes isolées sans couverture interne."
        )

    by_id = {d["id"]: d for d in drills_kb}

    # Select Drill 1: Primary Realignment or Primary Spacing depending on top severity
    realign_drill = (
        by_id["drill-realign-01"]
        if (slowest_phase and slowest_phase.duration_sec >= 6.0)
        else by_id["drill-realign-02"]
    )
    spacing_drill = (
        by_id["drill-spacing-02"]
        if (worst_gap and ("axe" in worst_gap.zone or "centre" in worst_gap.zone))
        else by_id["drill-spacing-01"]
    )

    if sync_severity >= 2.8:
        third_drill = by_id["drill-sync-01"]
    elif has_wide_breach:
        third_drill = by_id["drill-wide-01"]
    elif has_late_fatigue:
        third_drill = by_id["drill-transition-01"]
    else:
        third_drill = by_id["drill-sync-02"]

    ordered_raw = (
        [realign_drill, spacing_drill, third_drill]
        if realign_severity >= spacing_severity
        else [spacing_drill, realign_drill, third_drill]
    )

    prescribed: list[PrescribedDrillPayload] = []
    for idx, raw in enumerate(ordered_raw, start=1):
        cat = str(raw["category"])
        if cat == "realignment_speed":
            metric_ref = (
                f"Corrige le temps de replacement moyen de {realign.avg_realignment_sec:.1f} s "
                f"(cible ≤ {realign.target_benchmark_sec:.1f} s"
                + (
                    f", pic à {slowest_phase.duration_sec:.1f} s à {slowest_phase.timestamp})"
                    if slowest_phase
                    else ")"
                )
            )
        elif cat == "defensive_spacing":
            gap_extra_ref = (
                f" et {second_gap.gap_meters:.1f} m à {second_gap.timestamp}" if second_gap else ""
            )
            metric_ref = (
                f"Cible les {d_line.critical_gaps_count} brèches > 5,0 m détectées "
                + (
                    f"(max {worst_gap.gap_meters:.1f} m à {worst_gap.timestamp}{gap_extra_ref})"
                    if worst_gap
                    else f"(écart moyen {d_line.avg_spacing_meters:.1f} m)"
                )
            )
        elif cat == "line_synchronization":
            metric_ref = (
                f"Corrige les {d_line.desync_rushes_count} montées désynchronisées > 1,5 m "
                + (
                    f"(pic {worst_desync.offset_meters:.1f} m par {worst_desync.defender_label} à {worst_desync.timestamp})"
                    if worst_desync
                    else "détectées sur le premier rideau"
                )
            )
        else:
            metric_ref = (
                f"Sécurise la lucidité défensive de fin de séquence ({realign.slow_phases_count} phases "
                f"au-dessus de {realign.target_benchmark_sec:.1f} s)"
            )

        prescribed.append(
            PrescribedDrillPayload(
                priority_order=idx,
                category=cat,
                title=str(raw["title"]),
                duration_min=int(raw["duration_min"]),
                intensity=str(raw["intensity"]),
                players_involved=str(raw["players_involved"]),
                equipment=[str(x) for x in raw.get("equipment", [])],
                objective=str(raw["objective"]),
                target_metric_reference=metric_ref,
                setup=str(raw["setup"]),
                instructions=str(raw["instructions"]),
                key_coaching_points=[str(x) for x in raw["key_coaching_points"]],
                success_criteria=str(raw["success_criteria"]),
            )
        )

    return TrainingPrescriptionPayload(
        tactical_summary=tactical_summary,
        priority_focus=priority_focus,
        prescription_source="deterministic_local_rag",
        prescribed_drills=prescribed,
    )


def generate_training_prescription(
    diagnostic: DiagnosticMetricsPayload,
) -> TrainingPrescriptionPayload:
    """
    Generate the 3 Tuesday rugby training drills using Gemini/OpenAI API if configured,
    or fall back seamlessly to the deterministic local rugby RAG engine.
    """
    settings = get_worker_settings()
    drills_kb = load_drills_knowledge_base()
    compact_metrics = _build_compact_llm_metrics_dict(diagnostic)

    gemini_key = (settings.gemini_api_key or "").strip()
    openai_key = (settings.openai_api_key or "").strip()

    if gemini_key:
        try:
            logger.info("Calling Gemini API (%s) for rugby training prescription...", settings.gemini_model)
            prompt = _build_llm_prompt(compact_metrics, drills_kb)
            return _call_gemini_api(gemini_key, settings.gemini_model, prompt)
        except Exception as exc:
            logger.warning("Gemini API unavailable (%s) — activating deterministic local fallback.", exc)

    if openai_key:
        try:
            logger.info("Calling OpenAI API (%s) for rugby training prescription...", settings.openai_model)
            prompt = _build_llm_prompt(compact_metrics, drills_kb)
            return _call_openai_api(openai_key, settings.openai_model, prompt)
        except Exception as exc:
            logger.warning("OpenAI API unavailable (%s) — activating deterministic local fallback.", exc)

    logger.info("Using deterministic local Rugby RAG prescriber (drills_kb.json + computed metrics).")
    return _deterministic_local_prescription(diagnostic, drills_kb)
