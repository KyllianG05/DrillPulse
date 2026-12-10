"use client";

import React from "react";
import {
  CheckCircle2,
  ClipboardList,
  Clock,
  Flame,
  Printer,
  Target,
  Users,
  Wrench,
} from "lucide-react";
import { formatCategoryLabel } from "@/lib/api";
import type { TrainingDrill } from "@/types/drillpulse";

interface DrillPrescriptionCardsProps {
  drills: TrainingDrill[];
  matchTitle: string;
  prescriptionSource: string;
}

export function DrillPrescriptionCards({
  drills,
  matchTitle,
  prescriptionSource,
}: DrillPrescriptionCardsProps) {
  const totalMinutes = drills.reduce((acc, d) => acc + d.duration_min, 0);

  const handlePrint = () => {
    if (typeof window !== "undefined") {
      window.print();
    }
  };

  return (
    <section aria-labelledby="drills-section-heading" className="space-y-5">
      {/* Header & Print CTA */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h2
              id="drills-section-heading"
              className="text-xl font-bold text-white tracking-tight"
            >
              Séance Prescrite du Mardi Soir — 3 Fiches d&apos;Ateliers Terrain
            </h2>
            <span className="px-2.5 py-0.5 rounded-md bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 font-mono text-xs">
              {totalMinutes} min au total
            </span>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Ateliers sélectionnés et calibrés directement sur les failles géométriques
            mesurées lors de <span className="text-slate-200">{matchTitle}</span>.
          </p>
        </div>

        <div className="no-print flex items-center gap-3">
          <span className="hidden xl:inline-block text-[11px] font-mono text-slate-400 px-2.5 py-1 rounded bg-[#111827] border border-slate-800">
            Moteur :{" "}
            {prescriptionSource === "deterministic_local_rag"
              ? "RAG Rugby Local Déterministe"
              : prescriptionSource}
          </span>
          <button
            type="button"
            id="btn-print-drills"
            onClick={handlePrint}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#22c55e] hover:bg-[#16a34a] text-slate-950 font-semibold text-sm transition-colors shadow-md"
          >
            <Printer className="w-4 h-4" />
            <span>Imprimer les 3 fiches (A4)</span>
          </button>
        </div>
      </div>

      {/* 3 Drill Cards Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {drills.map((drill) => {
          const instructionLines = drill.instructions
            .split("\n")
            .map((line) => line.trim())
            .filter(Boolean);

          return (
            <article
              key={drill.id}
              id={`drill-card-${drill.priority_order}`}
              className="tactical-card drill-print-card rounded-xl p-5 flex flex-col justify-between"
            >
              <div className="space-y-4">
                {/* Priority & Duration Top Row */}
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="drill-print-badge inline-flex items-center justify-center px-2.5 py-1 rounded-md bg-[#22c55e] text-slate-950 font-mono font-bold text-xs">
                      ATELIER #{drill.priority_order}
                    </span>
                    <span className="text-xs font-medium text-emerald-400">
                      {formatCategoryLabel(drill.category)}
                    </span>
                  </div>
                  <span className="inline-flex items-center gap-1 font-mono text-xs text-slate-200 px-2 py-1 rounded bg-[#090d16] border border-slate-800">
                    <Clock className="w-3.5 h-3.5 text-[#22c55e]" />
                    {drill.duration_min} min
                  </span>
                </div>

                {/* Title */}
                <h3 className="text-base font-bold text-white leading-snug">
                  {drill.title}
                </h3>

                {/* Direct Metric Flaw Reference */}
                {drill.target_metric_reference && (
                  <div className="px-3 py-2 rounded-lg bg-emerald-950/35 border border-emerald-500/25 text-xs text-emerald-200 flex items-start gap-2">
                    <Target className="w-3.5 h-3.5 text-[#22c55e] shrink-0 mt-0.5" />
                    <span>{drill.target_metric_reference}</span>
                  </div>
                )}

                {/* Meta Row: Players & Intensity */}
                <div className="grid grid-cols-1 gap-2 text-xs text-slate-300 pt-1">
                  <div className="flex items-center gap-2">
                    <Users className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                    <span>{drill.players_involved}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <Flame className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                    <span>Intensité : {drill.intensity}</span>
                  </div>
                </div>

                {/* Objective */}
                <div className="pt-2 border-t border-slate-800/80">
                  <h4 className="text-[11px] font-mono uppercase tracking-wider text-slate-400 mb-1">
                    Objectif Opérationnel
                  </h4>
                  <p className="text-xs text-slate-200 leading-relaxed">
                    {drill.objective}
                  </p>
                </div>

                {/* Field Setup & Equipment */}
                <div className="pt-2 border-t border-slate-800/80">
                  <h4 className="text-[11px] font-mono uppercase tracking-wider text-slate-400 mb-1 flex items-center gap-1.5">
                    <Wrench className="w-3 h-3 text-slate-400" />
                    Mise en place &amp; Matériel
                  </h4>
                  <p className="text-xs text-slate-300 leading-relaxed mb-2">
                    {drill.setup}
                  </p>
                  {drill.equipment.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {drill.equipment.map((eq, i) => (
                        <span
                          key={i}
                          className="px-2 py-0.5 rounded bg-[#090d16] border border-slate-800 text-[11px] text-slate-300"
                        >
                          {eq}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                {/* Instructions */}
                <div className="pt-2 border-t border-slate-800/80">
                  <h4 className="text-[11px] font-mono uppercase tracking-wider text-slate-400 mb-1.5 flex items-center gap-1.5">
                    <ClipboardList className="w-3.5 h-3.5 text-slate-400" />
                    Déroulement Terrain
                  </h4>
                  <ul className="space-y-1.5 text-xs text-slate-300 leading-relaxed">
                    {instructionLines.map((line, i) => (
                      <li key={i}>{line}</li>
                    ))}
                  </ul>
                </div>

                {/* Key Coaching Points */}
                <div className="pt-2 border-t border-slate-800/80">
                  <h4 className="text-[11px] font-mono uppercase tracking-wider text-emerald-400 mb-1.5">
                    Points Clés de Coaching
                  </h4>
                  <ul className="space-y-1.5">
                    {drill.key_coaching_points.map((pt, i) => (
                      <li
                        key={i}
                        className="text-xs text-slate-200 flex items-start gap-2 leading-relaxed"
                      >
                        <CheckCircle2 className="w-3.5 h-3.5 text-[#22c55e] shrink-0 mt-0.5" />
                        <span>{pt}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              {/* Validation Criterion Footer */}
              {drill.success_criteria && (
                <div className="mt-4 pt-3 border-t border-slate-800/90">
                  <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                    Critère de Réussite Terrain
                  </div>
                  <p className="text-xs font-medium text-emerald-300 mt-0.5">
                    {drill.success_criteria}
                  </p>
                </div>
              )}
            </article>
          );
        })}
      </div>
    </section>
  );
}
