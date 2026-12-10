"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Clock,
  Cpu,
  Gauge,
  Loader2,
  Printer,
  RefreshCw,
  Ruler,
  ShieldAlert,
  Sparkles,
  Zap,
} from "lucide-react";
import { DrillPrescriptionCards } from "@/components/DrillPrescriptionCards";
import { TacticalPitchSVG } from "@/components/TacticalPitchSVG";
import {
  fetchMatchDetail,
  formatDurationMinSec,
  formatZoneLabel,
  reanalyzeMatch,
} from "@/lib/api";
import type { MatchDetail } from "@/types/drillpulse";

const PIPELINE_STEPS = [
  { threshold: 10, label: "Extraction FFmpeg 5 FPS & filtrage des temps morts" },
  { threshold: 35, label: "Détection & tracking joueurs YOLOv11 + ByteTrack" },
  { threshold: 60, label: "Projection homographique 2D (Terrain 100m × 70m)" },
  { threshold: 78, label: "Calcul des brèches (> 5m) & vitesse de replacement" },
  { threshold: 90, label: "Prescription IA des 3 fiches d'ateliers du mardi" },
];

export default function MatchDiagnosticPage() {
  const params = useParams<{ id: string }>();
  const matchId = params?.id || "";

  const [match, setMatch] = useState<MatchDetail | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [activeSnapshotId, setActiveSnapshotId] = useState<string>("");
  const [isReanalyzing, setIsReanalyzing] = useState<boolean>(false);

  const loadDetail = useCallback(async () => {
    if (!matchId) return;
    try {
      const data = await fetchMatchDetail(matchId);
      setMatch(data);
      setError(null);
      if (
        data.diagnostic?.metrics_json?.timeline_snapshots?.length &&
        !activeSnapshotId
      ) {
        setActiveSnapshotId(
          data.diagnostic.metrics_json.timeline_snapshots[0].snapshot_id
        );
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Impossible de charger ce diagnostic tactique."
      );
    } finally {
      setLoading(false);
    }
  }, [matchId, activeSnapshotId]);

  useEffect(() => {
    loadDetail();
  }, [loadDetail]);

  // Poll every 900ms while Celery CV task is running
  useEffect(() => {
    if (!match) return;
    if (match.status !== "PENDING" && match.status !== "PROCESSING") return;

    const timer = setInterval(loadDetail, 900);
    return () => clearInterval(timer);
  }, [match, loadDetail]);

  const handleReanalyze = async () => {
    if (!matchId) return;
    setIsReanalyzing(true);
    try {
      const reset = await reanalyzeMatch(matchId);
      setMatch(reset);
      setActiveSnapshotId("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Échec de la relance.");
    } finally {
      setIsReanalyzing(false);
    }
  };

  if (loading) {
    return (
      <div className="tactical-card rounded-xl p-12 flex flex-col items-center justify-center gap-3 text-slate-300">
        <Loader2 className="w-7 h-7 animate-spin text-[#22c55e]" />
        <p className="text-sm">Chargement du rapport tactique...</p>
      </div>
    );
  }

  if (error || !match) {
    return (
      <div className="tactical-card rounded-xl p-8 space-y-4">
        <div className="flex items-center gap-2 text-red-400 font-semibold">
          <ShieldAlert className="w-5 h-5" />
          <span>Rapport introuvable ou erreur serveur</span>
        </div>
        <p className="text-sm text-slate-300">{error}</p>
        <Link
          href="/"
          className="inline-flex items-center gap-2 text-sm text-[#22c55e] hover:underline"
        >
          <ArrowLeft className="w-4 h-4" />
          Retour au tableau de bord
        </Link>
      </div>
    );
  }

  const diag = match.diagnostic;
  const telemetry = diag?.metrics_json;
  const snapshots = telemetry?.timeline_snapshots || [];
  const worstGaps = telemetry?.metrics?.defensive_line?.worst_gaps || [];
  const slowestPhases = telemetry?.metrics?.realignment_speed?.slowest_phases || [];

  return (
    <div className="space-y-7">
      {/* Navigation & Match Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="space-y-1.5">
          <Link
            href="/"
            id="link-back-dashboard"
            className="no-print inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 hover:text-[#22c55e] transition-colors"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>Retour aux matchs du club</span>
          </Link>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-2xl sm:text-3xl font-bold text-white tracking-tight">
              {match.title}
            </h1>
            {telemetry?.pipeline_mode === "real_cv_yolo11" ? (
              <span className="no-print px-2.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-400/50 text-emerald-200 font-mono text-xs font-semibold">
                ✓ Vidéo Réelle YOLOv11 + ByteTrack ({telemetry.device_used.toUpperCase()})
              </span>
            ) : match.is_demo ? (
              <span className="no-print px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-300 font-mono text-xs">
                Simulation Homographique 180°
              </span>
            ) : null}
          </div>
          <p className="text-xs sm:text-sm text-slate-400">
            {match.club_name} ({match.club_division}) • {match.competition} •{" "}
            {new Date(match.match_date).toLocaleDateString("fr-FR", {
              weekday: "long",
              day: "numeric",
              month: "long",
              year: "numeric",
            })}
          </p>
        </div>

        <div className="no-print flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            id="btn-reanalyze-match"
            onClick={handleReanalyze}
            disabled={
              isReanalyzing ||
              match.status === "PENDING" ||
              match.status === "PROCESSING"
            }
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-[#111827] hover:bg-slate-800 border border-slate-800 text-xs font-medium text-slate-200 transition-colors disabled:opacity-50"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${isReanalyzing ? "animate-spin" : ""}`}
            />
            <span>Relancer l&apos;analyse</span>
          </button>

          {match.status === "COMPLETED" && (
            <button
              type="button"
              id="btn-header-print"
              onClick={() => window.print()}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#22c55e] hover:bg-[#16a34a] text-slate-950 font-semibold text-xs sm:text-sm transition-colors"
            >
              <Printer className="w-4 h-4" />
              <span>Imprimer la séance</span>
            </button>
          )}
        </div>
      </div>

      {/* Live Celery Pipeline Progress View while PENDING / PROCESSING */}
      {(match.status === "PENDING" || match.status === "PROCESSING") && (
        <section className="tactical-card rounded-xl p-6 sm:p-8 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div className="flex items-center gap-3">
              <Loader2 className="w-6 h-6 animate-spin text-[#22c55e]" />
              <div>
                <h2 className="text-lg font-semibold text-white">
                  Pipeline Computer Vision &amp; Prescription en cours...
                </h2>
                <p className="text-sm text-slate-400">{match.current_stage}</p>
              </div>
            </div>
            <span className="font-mono text-xl font-bold text-[#22c55e] tabular-nums">
              {match.progress_pct}%
            </span>
          </div>

          <div className="w-full h-2.5 rounded-full bg-slate-800 overflow-hidden">
            <div
              className="h-full bg-[#22c55e] transition-all duration-300"
              style={{ width: `${Math.max(10, match.progress_pct)}%` }}
            />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-5 gap-3">
            {PIPELINE_STEPS.map((step, i) => {
              const done = match.progress_pct > step.threshold + 15;
              const active =
                !done && match.progress_pct >= step.threshold - 5;
              return (
                <div
                  key={i}
                  className={`p-3 rounded-lg border text-xs ${
                    done
                      ? "bg-emerald-950/30 border-emerald-500/30 text-emerald-200"
                      : active
                      ? "bg-[#111827] border-[#22c55e] text-white"
                      : "bg-[#090d16]/60 border-slate-800/80 text-slate-500"
                  }`}
                >
                  <div className="font-mono text-[11px] mb-1 flex items-center gap-1.5">
                    {done ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-[#22c55e]" />
                    ) : active ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-[#22c55e]" />
                    ) : (
                      <span>0{i + 1}</span>
                    )}
                    <span>Étape {i + 1}</span>
                  </div>
                  <p className="leading-snug">{step.label}</p>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Error Banner if FAILED */}
      {match.status === "FAILED" && (
        <div className="p-5 rounded-xl bg-red-950/50 border border-red-800 text-sm text-red-200 space-y-2">
          <div className="font-semibold">Échec du traitement vidéo</div>
          <p>{match.error_message || "Une erreur inattendue est survenue."}</p>
        </div>
      )}

      {/* Completed Diagnostic & 3 Drills */}
      {match.status === "COMPLETED" && diag && (
        <>
          {/* Executive AI Tactical Summary Card */}
          <section
            aria-labelledby="ai-summary-heading"
            className="tactical-card rounded-xl p-5 sm:p-6 space-y-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-[#22c55e]" />
                <h2
                  id="ai-summary-heading"
                  className="text-base font-semibold text-white"
                >
                  Synthèse Tactique &amp; Axe Prioritaire du Mardi
                </h2>
              </div>
              <div className="no-print flex items-center gap-2 text-xs font-mono text-slate-400">
                <Cpu className="w-3.5 h-3.5 text-slate-500" />
                <span>
                  Temps effectif :{" "}
                  {formatDurationMinSec(diag.effective_play_duration_sec)} (
                  {diag.sampled_frames_count.toLocaleString("fr-FR")} frames @ 5
                  FPS)
                </span>
              </div>
            </div>

            <p className="text-sm sm:text-base text-slate-200 leading-relaxed">
              {diag.tactical_summary}
            </p>

            <div className="px-4 py-3 rounded-lg bg-emerald-950/35 border border-emerald-500/30">
              <div className="text-[11px] font-mono uppercase tracking-wider text-emerald-400 mb-1">
                Focus Prioritaire Séance Mardi Soir
              </div>
              <p className="text-xs sm:text-sm font-medium text-emerald-100">
                {diag.priority_focus}
              </p>
            </div>
          </section>

          {/* 4 Key Geometric KPIs */}
          <section
            aria-label="Métriques géométriques clés"
            className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4"
          >
            <div className="tactical-card rounded-xl p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Espacement Moyen 1er Rideau</span>
                <Ruler className="w-4 h-4 text-[#22c55e]" />
              </div>
              <div className="text-2xl font-bold font-mono tabular-nums text-white">
                {diag.avg_spacing_meters.toFixed(1)} m
              </div>
              <div className="text-xs text-slate-400">
                Score d&apos;intégrité ligne :{" "}
                <span className="text-emerald-400 font-mono font-semibold">
                  {diag.line_integrity_score}/100
                </span>
              </div>
            </div>

            <div className="tactical-card rounded-xl p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Brèches Critiques (&gt; 5,0 m)</span>
                <AlertTriangle className="w-4 h-4 text-red-400" />
              </div>
              <div className="text-2xl font-bold font-mono tabular-nums text-red-400">
                {diag.critical_gaps_count} brèches
              </div>
              <div className="text-xs text-slate-400">
                Ouverture maximale :{" "}
                <span className="text-red-300 font-mono font-semibold">
                  {diag.max_gap_meters.toFixed(1)} m
                </span>
              </div>
            </div>

            <div className="tactical-card rounded-xl p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Vitesse de Replacement</span>
                <Clock className="w-4 h-4 text-amber-400" />
              </div>
              <div className="text-2xl font-bold font-mono tabular-nums text-amber-300">
                {diag.avg_realignment_sec.toFixed(1)} s
              </div>
              <div className="text-xs text-slate-400">
                Cible standard :{" "}
                <span className="text-emerald-400 font-mono">
                  ≤ {diag.target_benchmark_sec.toFixed(1)} s
                </span>{" "}
                (8+ joueurs)
              </div>
            </div>

            <div className="tactical-card rounded-xl p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Montées Désynchronisées</span>
                <Zap className="w-4 h-4 text-amber-300" />
              </div>
              <div className="text-2xl font-bold font-mono tabular-nums text-white">
                {diag.desync_rushes_count} dog-legs
              </div>
              <div className="text-xs text-slate-400 flex items-center gap-1">
                <Gauge className="w-3.5 h-3.5 text-slate-500" />
                <span>Seuil de cassure : ±1,5 m</span>
              </div>
            </div>
          </section>

          {/* Interactive 2D SVG Rugby Pitch */}
          {snapshots.length > 0 && (
            <TacticalPitchSVG
              snapshots={snapshots}
              activeSnapshotId={activeSnapshotId}
              onSelectSnapshot={(id) => setActiveSnapshotId(id)}
            />
          )}

          {/* Timestamped Breach & Slow Realignment Tables (Clickable to jump SVG Pitch) */}
          <section className="no-print grid grid-cols-1 lg:grid-cols-2 gap-5">
            {/* Worst Breaches */}
            <div className="tactical-card rounded-xl p-5 space-y-3">
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-red-400" />
                <span>Pires Brèches Défensives Détectées (&gt; 5,0 m)</span>
              </h3>
              <div className="divide-y divide-slate-800/70 text-xs">
                {worstGaps.map((g, idx) => (
                  <div
                    key={idx}
                    onClick={() => {
                      if (g.snapshot_id) setActiveSnapshotId(g.snapshot_id);
                    }}
                    className={`py-2.5 flex items-center justify-between gap-3 ${
                      g.snapshot_id
                        ? "cursor-pointer hover:bg-slate-800/40 px-2 -mx-2 rounded"
                        : ""
                    }`}
                  >
                    <div className="flex items-center gap-2.5">
                      <span className="font-mono font-semibold text-red-300 bg-red-950/60 border border-red-800/50 px-2 py-0.5 rounded">
                        {g.timestamp}
                      </span>
                      <div>
                        <div className="text-slate-200 font-medium">
                          {formatZoneLabel(g.zone)}
                        </div>
                        {g.defenders_involved && (
                          <div className="text-slate-400 font-mono text-[11px]">
                            Intervalle {g.defenders_involved}
                          </div>
                        )}
                      </div>
                    </div>
                    <span className="font-mono font-bold text-sm text-red-400 tabular-nums">
                      {g.gap_meters.toFixed(1)} m
                    </span>
                  </div>
                ))}
              </div>
            </div>

            {/* Slowest Realignments */}
            <div className="tactical-card rounded-xl p-5 space-y-3">
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Clock className="w-4 h-4 text-amber-400" />
                <span>Replacements Collectifs les Plus Lents (après Ruck)</span>
              </h3>
              <div className="divide-y divide-slate-800/70 text-xs">
                {slowestPhases.map((p, idx) => (
                  <div
                    key={idx}
                    onClick={() => {
                      if (p.snapshot_id) setActiveSnapshotId(p.snapshot_id);
                    }}
                    className={`py-2.5 flex items-center justify-between gap-3 ${
                      p.snapshot_id
                        ? "cursor-pointer hover:bg-slate-800/40 px-2 -mx-2 rounded"
                        : ""
                    }`}
                  >
                    <div className="flex items-center gap-2.5">
                      <span className="font-mono font-semibold text-amber-200 bg-amber-950/60 border border-amber-800/50 px-2 py-0.5 rounded">
                        {p.timestamp}
                      </span>
                      <div>
                        <div className="text-slate-200 font-medium">
                          {p.context.replace(/_/g, " ")}
                        </div>
                        <div className="text-slate-400 text-[11px]">
                          {formatZoneLabel(p.zone)}
                        </div>
                      </div>
                    </div>
                    <span className="font-mono font-bold text-sm text-amber-300 tabular-nums">
                      {p.duration_sec.toFixed(1)} s
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {/* 3 Printable Tuesday Training Drill Sheets */}
          {match.drills.length > 0 && (
            <DrillPrescriptionCards
              drills={match.drills}
              matchTitle={match.title}
              prescriptionSource={diag.prescription_source}
            />
          )}
        </>
      )}
    </div>
  );
}
