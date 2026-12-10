"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  ArrowRight,
  Calendar,
  CheckCircle2,
  Clock,
  FileSpreadsheet,
  Loader2,
  RefreshCw,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { QuickMatchSubmit } from "@/components/QuickMatchSubmit";
import { fetchMatches } from "@/lib/api";
import type { MatchListItem } from "@/types/drillpulse";

export default function DashboardPage() {
  const [matches, setMatches] = useState<MatchListItem[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadMatches = useCallback(async () => {
    try {
      const data = await fetchMatches();
      setMatches(data);
      setError(null);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Impossible de charger la liste des matchs."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadMatches();
  }, [loadMatches]);

  // Auto-poll every 1.5s while any match is PENDING or PROCESSING
  const hasActiveJobs = useMemo(
    () =>
      matches.some(
        (m) => m.status === "PENDING" || m.status === "PROCESSING"
      ),
    [matches]
  );

  useEffect(() => {
    if (!hasActiveJobs) return;
    const interval = setInterval(loadMatches, 1500);
    return () => clearInterval(interval);
  }, [hasActiveJobs, loadMatches]);

  const completedMatches = useMemo(
    () => matches.filter((m) => m.status === "COMPLETED" && m.kpis),
    [matches]
  );

  const avgClubSpacing = useMemo(() => {
    if (!completedMatches.length) return null;
    const sum = completedMatches.reduce(
      (acc, m) => acc + (m.kpis?.avg_spacing_meters || 0),
      0
    );
    return (sum / completedMatches.length).toFixed(1);
  }, [completedMatches]);

  const avgClubRealign = useMemo(() => {
    if (!completedMatches.length) return null;
    const sum = completedMatches.reduce(
      (acc, m) => acc + (m.kpis?.avg_realignment_sec || 0),
      0
    );
    return (sum / completedMatches.length).toFixed(1);
  }, [completedMatches]);

  const totalCriticalGaps = useMemo(
    () =>
      completedMatches.reduce(
        (acc, m) => acc + (m.kpis?.critical_gaps_count || 0),
        0
      ),
    [completedMatches]
  );

  return (
    <div className="space-y-8">
      {/* Page Hero Header */}
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold text-white tracking-tight">
            Tableau de Bord Tactique — Staff Défense
          </h1>
          <p className="text-sm sm:text-base text-slate-400 mt-1.5 max-w-3xl">
            Transformez vos captations panoramiques du dimanche en un diagnostic
            géométrique objectif du rideau défensif et 3 ateliers prêts à imprimer pour
            le mardi soir.
          </p>
        </div>
        <button
          type="button"
          id="btn-refresh-dashboard"
          onClick={loadMatches}
          className="self-start md:self-auto inline-flex items-center gap-2 px-3 py-2 rounded-lg bg-[#111827] hover:bg-slate-800 border border-slate-800 text-xs font-medium text-slate-300 transition-colors"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${hasActiveJobs ? "animate-spin text-[#22c55e]" : ""}`} />
          <span>Actualiser</span>
        </button>
      </div>

      {/* 1-Click Quick Submission + Demo Launcher */}
      <QuickMatchSubmit onMatchCreated={loadMatches} />

      {/* Aggregate Club KPI Summary */}
      <section aria-label="Indicateurs globaux du club" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="tactical-card rounded-xl p-4">
          <span className="text-xs text-slate-400">Matchs Analysés</span>
          <div className="mt-1.5 flex items-baseline justify-between">
            <span className="text-2xl font-bold font-mono tabular-nums text-white">
              {completedMatches.length}
            </span>
            <span className="text-xs font-mono text-emerald-400">
              {matches.length} total
            </span>
          </div>
        </div>

        <div className="tactical-card rounded-xl p-4">
          <span className="text-xs text-slate-400">Espacement Moyen Rideau</span>
          <div className="mt-1.5 flex items-baseline justify-between">
            <span className="text-2xl font-bold font-mono tabular-nums text-white">
              {avgClubSpacing ? `${avgClubSpacing} m` : "—"}
            </span>
            <span className="text-xs text-slate-400">Cible ≤ 4,5 m</span>
          </div>
        </div>

        <div className="tactical-card rounded-xl p-4">
          <span className="text-xs text-slate-400">Brèches Critiques (&gt; 5 m)</span>
          <div className="mt-1.5 flex items-baseline justify-between">
            <span className="text-2xl font-bold font-mono tabular-nums text-red-400">
              {completedMatches.length ? totalCriticalGaps : "—"}
            </span>
            <span className="text-xs text-slate-400">Portes franches</span>
          </div>
        </div>

        <div className="tactical-card rounded-xl p-4">
          <span className="text-xs text-slate-400">Replacement Moyen Post-Ruck</span>
          <div className="mt-1.5 flex items-baseline justify-between">
            <span className="text-2xl font-bold font-mono tabular-nums text-amber-400">
              {avgClubRealign ? `${avgClubRealign} s` : "—"}
            </span>
            <span className="text-xs text-emerald-400">Standard 3,5 s</span>
          </div>
        </div>
      </section>

      {/* Matches List */}
      <section aria-labelledby="matches-list-heading" className="space-y-4">
        <div className="flex items-center justify-between">
          <h2
            id="matches-list-heading"
            className="text-lg font-semibold text-white"
          >
            Historique des Matchs &amp; Diagnostics
          </h2>
          {hasActiveJobs && (
            <span className="inline-flex items-center gap-2 text-xs text-emerald-400 font-mono">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Traitement Celery en cours...
            </span>
          )}
        </div>

        {error && (
          <div className="p-4 rounded-xl bg-red-950/40 border border-red-800/60 text-sm text-red-200">
            {error}
          </div>
        )}

        {loading ? (
          <div className="tactical-card rounded-xl p-10 flex items-center justify-center gap-3 text-slate-400 text-sm">
            <Loader2 className="w-5 h-5 animate-spin text-[#22c55e]" />
            <span>Chargement des diagnostics tactiques...</span>
          </div>
        ) : matches.length === 0 ? (
          <div className="tactical-card rounded-xl p-10 text-center space-y-3">
            <ShieldCheck className="w-10 h-10 text-[#22c55e] mx-auto opacity-80" />
            <h3 className="text-base font-semibold text-white">
              Aucun match analysé pour le moment
            </h3>
            <p className="text-sm text-slate-400 max-w-md mx-auto">
              Cliquez sur le bouton vert{" "}
              <strong className="text-emerald-400">
                « Tester avec un match démo »
              </strong>{" "}
              ci-dessus pour exécuter immédiatement une simulation complète (Homographie
              2D + 3 fiches ateliers).
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4">
            {matches.map((match) => {
              const formattedDate = new Date(match.match_date).toLocaleDateString(
                "fr-FR",
                {
                  day: "2-digit",
                  month: "short",
                  year: "numeric",
                }
              );

              return (
                <Link
                  key={match.id}
                  href={`/matches/${match.id}`}
                  id={`match-card-${match.id}`}
                  className="tactical-card tactical-card-interactive rounded-xl p-5 block"
                >
                  <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2.5">
                        {match.status === "COMPLETED" ? (
                          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-md bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 text-xs font-medium">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            Analysé
                          </span>
                        ) : match.status === "FAILED" ? (
                          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-md bg-red-500/15 border border-red-500/30 text-red-300 text-xs font-medium">
                            <XCircle className="w-3.5 h-3.5" />
                            Échec
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-md bg-amber-500/15 border border-amber-500/30 text-amber-300 text-xs font-medium">
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                            Analyse CV ({match.progress_pct}%)
                          </span>
                        )}

                        <span className="text-xs font-mono text-slate-400">
                          {match.competition}
                        </span>
                        <span className="text-slate-600">•</span>
                        <span className="inline-flex items-center gap-1 text-xs text-slate-400">
                          <Calendar className="w-3 h-3" />
                          {formattedDate}
                        </span>
                        {match.is_demo && (
                          <span className="px-2 py-0.5 rounded bg-slate-800 text-[11px] font-mono text-slate-300">
                            DÉMO 180°
                          </span>
                        )}
                      </div>

                      <h3 className="text-base sm:text-lg font-semibold text-white">
                        {match.title}
                      </h3>
                      <p className="text-xs text-slate-400">{match.current_stage}</p>
                    </div>

                    {/* Right Side KPIs or Live Progress Bar */}
                    {match.status === "COMPLETED" && match.kpis ? (
                      <div className="flex flex-wrap items-center gap-4 sm:gap-6">
                        <div>
                          <div className="text-[11px] text-slate-400">Espacement</div>
                          <div className="font-mono font-semibold text-sm text-white tabular-nums">
                            {match.kpis.avg_spacing_meters.toFixed(1)} m
                          </div>
                        </div>

                        <div>
                          <div className="text-[11px] text-slate-400">Brèches &gt;5m</div>
                          <div className="font-mono font-semibold text-sm text-red-400 tabular-nums flex items-center gap-1">
                            <AlertTriangle className="w-3.5 h-3.5" />
                            {match.kpis.critical_gaps_count}
                          </div>
                        </div>

                        <div>
                          <div className="text-[11px] text-slate-400">Replacement</div>
                          <div className="font-mono font-semibold text-sm text-amber-300 tabular-nums flex items-center gap-1">
                            <Clock className="w-3.5 h-3.5" />
                            {match.kpis.avg_realignment_sec.toFixed(1)} s
                          </div>
                        </div>

                        <div>
                          <div className="text-[11px] text-slate-400">Séance Mardi</div>
                          <div className="font-mono font-semibold text-sm text-[#22c55e] flex items-center gap-1">
                            <FileSpreadsheet className="w-3.5 h-3.5" />
                            {match.kpis.drills_count} ateliers
                          </div>
                        </div>

                        <div className="inline-flex items-center gap-1 text-xs font-semibold text-[#22c55e]">
                          <span>Ouvrir</span>
                          <ArrowRight className="w-4 h-4" />
                        </div>
                      </div>
                    ) : match.status === "PENDING" ||
                      match.status === "PROCESSING" ? (
                      <div className="w-full lg:w-64 space-y-1.5">
                        <div className="flex justify-between text-xs font-mono text-slate-300">
                          <span>Pipeline 5 FPS</span>
                          <span>{match.progress_pct}%</span>
                        </div>
                        <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                          <div
                            className="h-full bg-[#22c55e] transition-all duration-300"
                            style={{ width: `${Math.max(8, match.progress_pct)}%` }}
                          />
                        </div>
                      </div>
                    ) : (
                      <div className="text-xs text-red-400 max-w-xs">
                        {match.error_message || "Erreur de traitement"}
                      </div>
                    )}
                  </div>
                </Link>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
