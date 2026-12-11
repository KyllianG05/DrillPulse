"use client";

import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  Camera,
  Clock,
  Crosshair,
  Eye,
  Layers,
  Shield,
  Zap,
} from "lucide-react";
import { formatZoneLabel } from "@/lib/api";
import type { PitchSnapshot2D, PlayerNode2D } from "@/types/drillpulse";

interface TacticalPitchSVGProps {
  snapshots: PitchSnapshot2D[];
  activeSnapshotId: string;
  onSelectSnapshot: (snapshotId: string) => void;
}

const PAD_X = 40;
const PAD_Y = 36;
const PLAY_W = 880; // 120m (-10..110m)
const PLAY_H = 488; // 70m  (0..70m, 0=top/far touchline, 70=bottom/near touchline)

function toSvgX(xMeters: number): number {
  const clamped = Math.max(-10, Math.min(110, xMeters));
  return PAD_X + ((clamped + 10) / 120) * PLAY_W;
}

function toSvgY(yMeters: number): number {
  const clamped = Math.max(0, Math.min(70, yMeters));
  return PAD_Y + (clamped / 70) * PLAY_H;
}

export function TacticalPitchSVG({
  snapshots,
  activeSnapshotId,
  onSelectSnapshot,
}: TacticalPitchSVGProps) {
  const [showAttack, setShowAttack] = useState<boolean>(true);
  const [showDefLine, setShowDefLine] = useState<boolean>(true);
  const [showBreaches, setShowBreaches] = useState<boolean>(true);
  const [selectedPlayer, setSelectedPlayer] = useState<PlayerNode2D | null>(null);

  const activeSnap = useMemo(() => {
    if (!snapshots.length) return null;
    return (
      snapshots.find((s) => s.snapshot_id === activeSnapshotId) || snapshots[0]
    );
  }, [snapshots, activeSnapshotId]);

  const firstCurtainDefenders = useMemo(() => {
    if (!activeSnap) return [];
    return activeSnap.players
      .filter((p) => p.team === "defense" && p.in_first_curtain)
      .sort((a, b) => a.y - b.y);
  }, [activeSnap]);

  // Split defensive polyline into connected segments (never draw a giant line across >14.5m of empty pitch)
  const connectedCurtainSegments = useMemo(() => {
    const segments: PlayerNode2D[][] = [];
    for (const d of firstCurtainDefenders) {
      if (segments.length === 0) {
        segments.push([d]);
        continue;
      }
      const curSeg = segments[segments.length - 1];
      const prev = curSeg[curSeg.length - 1];
      const dist = Math.hypot(d.x - prev.x, d.y - prev.y);
      if (dist <= 14.5) {
        curSeg.push(d);
      } else {
        segments.push([d]);
      }
    }
    return segments.filter((seg) => seg.length >= 2);
  }, [firstCurtainDefenders]);

  const backfieldDefenders = useMemo(() => {
    if (!activeSnap) return [];
    return activeSnap.players.filter(
      (p) => p.team === "defense" && !p.in_first_curtain
    );
  }, [activeSnap]);

  const attackers = useMemo(() => {
    if (!activeSnap) return [];
    return activeSnap.players.filter((p) => p.team === "attack");
  }, [activeSnap]);

  if (!activeSnap) {
    return null;
  }

  const hasRealFrame = Boolean(activeSnap.frame_jpeg_data_url);

  const tryLeftX = toSvgX(0);
  const tryRightX = toSvgX(100);
  const line22Left = toSvgX(22);
  const line40Left = toSvgX(40);
  const line50 = toSvgX(50);
  const line60Right = toSvgX(60);
  const line78Right = toSvgX(78);
  const medianDefSvgX = toSvgX(activeSnap.median_line_x);

  return (
    <section
      aria-labelledby="pitch-viewer-heading"
      className="no-print tactical-card rounded-xl overflow-hidden"
    >
      {/* Top Bar & Layer Controls */}
      <div className="p-4 sm:p-5 border-b border-slate-800/80 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <Crosshair className="w-4 h-4 text-[#22c55e]" />
            <h2
              id="pitch-viewer-heading"
              className="text-base sm:text-lg font-semibold text-white"
            >
              {hasRealFrame
                ? "Analyse Visuelle Synchronisée — Capture Vidéo YOLOv11 & Projection 2D"
                : "Schéma Tactique 2D — Homographie Terrain Normalisé (100m × 70m)"}
            </h2>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            {hasRealFrame
              ? "À gauche : l'image réelle extraite de Veo avec les boîtes YOLOv11 et brèches mesurées. À droite : la projection vue de dessus."
              : "Cliquez sur un timestamp critique ci-dessous ou survolez un joueur pour inspecter sa position métrique exacte."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            id="toggle-pitch-def-line"
            onClick={() => setShowDefLine((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border transition-colors ${
              showDefLine
                ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                : "bg-[#090d16] border-slate-800 text-slate-400"
            }`}
          >
            <Shield className="w-3.5 h-3.5" />
            <span>Rideau défensif</span>
          </button>

          <button
            type="button"
            id="toggle-pitch-breaches"
            onClick={() => setShowBreaches((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border transition-colors ${
              showBreaches
                ? "bg-red-500/15 border-red-500/40 text-red-300"
                : "bg-[#090d16] border-slate-800 text-slate-400"
            }`}
          >
            <AlertTriangle className="w-3.5 h-3.5" />
            <span>Zones de brèches (&gt;5m)</span>
          </button>

          <button
            type="button"
            id="toggle-pitch-attack"
            onClick={() => setShowAttack((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border transition-colors ${
              showAttack
                ? "bg-sky-500/15 border-sky-500/40 text-sky-300"
                : "bg-[#090d16] border-slate-800 text-slate-400"
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            <span>Attaquants</span>
          </button>
        </div>
      </div>

      {/* Sequence Timeline Selector */}
      <div className="px-4 sm:px-5 py-3 bg-[#090d16]/75 border-b border-slate-800/80 flex items-center gap-2 overflow-x-auto">
        <span className="text-[11px] font-mono uppercase tracking-wider text-slate-400 shrink-0 mr-1 flex items-center gap-1">
          <Layers className="w-3.5 h-3.5 text-slate-500" />
          Séquences :
        </span>
        {snapshots.map((snap) => {
          const isActive = snap.snapshot_id === activeSnap.snapshot_id;
          const badgeColor =
            snap.event_type === "critical_gap"
              ? isActive
                ? "bg-red-500/20 border-red-500/60 text-red-200"
                : "bg-[#111827] border-slate-800 text-slate-300 hover:border-red-500/40"
              : snap.event_type === "slow_realignment"
              ? isActive
                ? "bg-amber-500/20 border-amber-500/60 text-amber-200"
                : "bg-[#111827] border-slate-800 text-slate-300 hover:border-amber-500/40"
              : isActive
              ? "bg-emerald-500/20 border-emerald-500/60 text-emerald-200"
              : "bg-[#111827] border-slate-800 text-slate-300 hover:border-emerald-500/40";

          return (
            <button
              key={snap.snapshot_id}
              type="button"
              id={`btn-snapshot-${snap.snapshot_id}`}
              onClick={() => {
                onSelectSnapshot(snap.snapshot_id);
                setSelectedPlayer(null);
              }}
              className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs transition-all shrink-0 ${badgeColor}`}
            >
              <span className="font-mono font-semibold">{snap.timestamp}</span>
              <span className="text-[11px] opacity-90">
                {snap.event_type === "critical_gap"
                  ? `Brèche ${snap.severity_value.toFixed(1)}m`
                  : snap.event_type === "slow_realignment"
                  ? `Replacement ${snap.severity_value.toFixed(1)}s`
                  : `Désynchro ${snap.severity_value.toFixed(1)}m`}
              </span>
            </button>
          );
        })}
      </div>

      {/* Active Snapshot Context Callout */}
      <div className="px-4 sm:px-5 py-3 bg-[#0d1422] border-b border-slate-800/70 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div className="flex items-start sm:items-center gap-2.5">
          {activeSnap.event_type === "critical_gap" ? (
            <AlertTriangle className="w-4 h-4 text-red-400 shrink-0 mt-0.5 sm:mt-0" />
          ) : activeSnap.event_type === "slow_realignment" ? (
            <Clock className="w-4 h-4 text-amber-400 shrink-0 mt-0.5 sm:mt-0" />
          ) : (
            <Zap className="w-4 h-4 text-amber-300 shrink-0 mt-0.5 sm:mt-0" />
          )}
          <div>
            <span className="font-mono text-xs font-semibold text-white mr-2">
              [{activeSnap.timestamp}]
            </span>
            <span className="text-xs sm:text-sm font-medium text-slate-100">
              {activeSnap.headline}
            </span>
            <p className="text-xs text-slate-400 mt-0.5">{activeSnap.tactical_note}</p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-slate-400 shrink-0">
          {activeSnap.defense_kit_hex && (
            <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-emerald-950/50 border border-emerald-700/40 text-emerald-200">
              <span
                className="w-2.5 h-2.5 rounded-full border border-white/40"
                style={{ backgroundColor: activeSnap.defense_kit_hex }}
              />
              <span>Équipe D ({firstCurtainDefenders.length + backfieldDefenders.length})</span>
            </span>
          )}
          {activeSnap.attack_kit_hex && (
            <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-sky-950/50 border border-sky-700/40 text-sky-200">
              <span
                className="w-2.5 h-2.5 rounded-full border border-white/40"
                style={{ backgroundColor: activeSnap.attack_kit_hex }}
              />
              <span>Adversaire A ({attackers.length})</span>
            </span>
          )}
          {(activeSnap.officials_count ?? 0) > 0 && (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-fuchsia-950/50 border border-fuchsia-700/40 text-fuchsia-200">
              <span>{activeSnap.officials_count} Arbitre(s) exclu(s) (ARB)</span>
            </span>
          )}
          <span>
            Zone : <span className="text-slate-200">{formatZoneLabel(activeSnap.zone)}</span>
          </span>
        </div>
      </div>

      {/* Main Visual Area: Side-by-Side Real Annotated Veo Frame + 2D Homography Pitch when real CV */}
      <div className="p-3 sm:p-5 bg-[#070b12]">
        <div
          className={
            hasRealFrame
              ? "grid grid-cols-1 xl:grid-cols-12 gap-4 items-stretch"
              : "w-full"
          }
        >
          {/* Left Panel: Actual Annotated Veo Frame */}
          {hasRealFrame && activeSnap.frame_jpeg_data_url && (
            <div className="xl:col-span-6 rounded-lg border border-slate-800/90 bg-[#0b111c] overflow-hidden flex flex-col justify-between">
              <div className="px-3 py-2 border-b border-slate-800/80 flex items-center justify-between text-xs">
                <span className="inline-flex items-center gap-1.5 font-medium text-emerald-300">
                  <Camera className="w-3.5 h-3.5" />
                  <span>Capture Veo 1080p • YOLOv11 HD + Filtrage Touche & Arbitre</span>
                </span>
                <span className="font-mono text-slate-400">{activeSnap.timestamp}</span>
              </div>
              <div className="relative flex-1 flex items-center justify-center bg-black">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={activeSnap.frame_jpeg_data_url}
                  alt={`Capture vidéo annotée YOLOv11 à ${activeSnap.timestamp}`}
                  className="w-full h-auto object-contain"
                />
              </div>
              <div className="px-3 py-2 border-t border-slate-800/80 text-[11px] text-slate-400 font-mono">
                Vert = Défense (D) • Bleu = Attaque (A) • Violet = Arbitre exclu (ARB) • Jaune/Cyan = Ligne de touche
              </div>
            </div>
          )}

          {/* Right Panel (or Full Width): Interactive 2D SVG Pitch */}
          <div
            className={`${
              hasRealFrame ? "xl:col-span-6" : "w-full"
            } overflow-x-auto rounded-lg border border-slate-800/90 bg-[#0b1512]`}
          >
            <svg
              id="rugby-tactical-pitch-svg"
              viewBox="0 0 960 560"
              className="w-full h-auto min-w-[600px] select-none"
              role="img"
              aria-label={`Terrain de rugby 2D à ${activeSnap.timestamp} : ${activeSnap.headline}`}
            >
              <defs>
                <pattern
                  id="turf-stripes"
                  width="73.33"
                  height="488"
                  patternUnits="userSpaceOnUse"
                >
                  <rect width="36.66" height="488" fill="#0d1f18" />
                  <rect x="36.66" width="36.67" height="488" fill="#0f241c" />
                </pattern>
              </defs>

              <rect x="0" y="0" width="960" height="560" fill="#080e14" />

              <rect
                x={PAD_X}
                y={PAD_Y}
                width={PLAY_W}
                height={PLAY_H}
                fill="url(#turf-stripes)"
              />

              <rect
                x={PAD_X}
                y={PAD_Y}
                width={tryLeftX - PAD_X}
                height={PLAY_H}
                fill="#091713"
                opacity="0.85"
              />
              <rect
                x={tryRightX}
                y={PAD_Y}
                width={PAD_X + PLAY_W - tryRightX}
                height={PLAY_H}
                fill="#091713"
                opacity="0.85"
              />

              {/* Regulation Pitch Lines */}
              <g stroke="rgba(226, 232, 240, 0.28)" strokeWidth="1.5">
                <rect
                  x={PAD_X}
                  y={PAD_Y}
                  width={PLAY_W}
                  height={PLAY_H}
                  fill="none"
                  stroke="rgba(226, 232, 240, 0.42)"
                  strokeWidth="2"
                />
                <line x1={tryLeftX} y1={PAD_Y} x2={tryLeftX} y2={PAD_Y + PLAY_H} strokeWidth="2.2" stroke="rgba(248, 250, 252, 0.52)" />
                <line x1={tryRightX} y1={PAD_Y} x2={tryRightX} y2={PAD_Y + PLAY_H} strokeWidth="2.2" stroke="rgba(248, 250, 252, 0.52)" />
                <line x1={toSvgX(5)} y1={PAD_Y} x2={toSvgX(5)} y2={PAD_Y + PLAY_H} strokeDasharray="5 6" />
                <line x1={toSvgX(95)} y1={PAD_Y} x2={toSvgX(95)} y2={PAD_Y + PLAY_H} strokeDasharray="5 6" />
                <line x1={line22Left} y1={PAD_Y} x2={line22Left} y2={PAD_Y + PLAY_H} stroke="rgba(248, 250, 252, 0.42)" strokeWidth="1.8" />
                <line x1={line78Right} y1={PAD_Y} x2={line78Right} y2={PAD_Y + PLAY_H} stroke="rgba(248, 250, 252, 0.42)" strokeWidth="1.8" />
                <line x1={line40Left} y1={PAD_Y} x2={line40Left} y2={PAD_Y + PLAY_H} strokeDasharray="6 6" />
                <line x1={line60Right} y1={PAD_Y} x2={line60Right} y2={PAD_Y + PLAY_H} strokeDasharray="6 6" />
                <line x1={line50} y1={PAD_Y} x2={line50} y2={PAD_Y + PLAY_H} stroke="rgba(248, 250, 252, 0.48)" strokeWidth="2" />
                <line x1={tryLeftX} y1={toSvgY(5)} x2={tryRightX} y2={toSvgY(5)} strokeDasharray="3 9" strokeOpacity="0.22" />
                <line x1={tryLeftX} y1={toSvgY(15)} x2={tryRightX} y2={toSvgY(15)} strokeDasharray="6 10" strokeOpacity="0.28" />
                <line x1={tryLeftX} y1={toSvgY(55)} x2={tryRightX} y2={toSvgY(55)} strokeDasharray="6 10" strokeOpacity="0.28" />
                <line x1={tryLeftX} y1={toSvgY(65)} x2={tryRightX} y2={toSvgY(65)} strokeDasharray="3 9" strokeOpacity="0.22" />
              </g>

              {/* Goalposts */}
              <g stroke="#e2e8f0" strokeWidth="3" strokeLinecap="round">
                <line x1={tryLeftX} y1={toSvgY(32.2)} x2={tryLeftX} y2={toSvgY(37.8)} />
                <circle cx={tryLeftX} cy={toSvgY(32.2)} r="2.5" fill="#f8fafc" />
                <circle cx={tryLeftX} cy={toSvgY(37.8)} r="2.5" fill="#f8fafc" />
                <line x1={tryRightX} y1={toSvgY(32.2)} x2={tryRightX} y2={toSvgY(37.8)} />
                <circle cx={tryRightX} cy={toSvgY(32.2)} r="2.5" fill="#f8fafc" />
                <circle cx={tryRightX} cy={toSvgY(37.8)} r="2.5" fill="#f8fafc" />
              </g>

              {/* Distance Ruler Labels */}
              <g
                fill="rgba(148, 163, 184, 0.72)"
                fontSize="11"
                fontFamily="monospace"
                textAnchor="middle"
              >
                <text x={tryLeftX} y={22}>En-but (0m)</text>
                <text x={line22Left} y={22}>22m</text>
                <text x={line40Left} y={22}>40m</text>
                <text x={line50} y={22}>50m</text>
                <text x={line60Right} y={22}>40m</text>
                <text x={line78Right} y={22}>22m</text>
                <text x={tryRightX} y={22}>100m</text>

                <text x={PAD_X} y={PAD_Y + PLAY_H + 22} fill="#22c55e" textAnchor="start">
                  ÉQUIPE ANALYSÉE (RIDEAU DÉFENSIF)
                </text>
                <text x={PAD_X + PLAY_W} y={PAD_Y + PLAY_H + 22} fill="#38bdf8" textAnchor="end">
                  ÉQUIPE ADVERSE (ATTAQUE)
                </text>
              </g>

              {/* Median Defensive Line Reference */}
              {showDefLine && (
                <g>
                  <line
                    x1={medianDefSvgX}
                    y1={PAD_Y + 6}
                    x2={medianDefSvgX}
                    y2={PAD_Y + PLAY_H - 6}
                    stroke="#22c55e"
                    strokeWidth="1.2"
                    strokeDasharray="4 4"
                    strokeOpacity="0.45"
                  />
                  <rect
                    x={medianDefSvgX - 38}
                    y={PAD_Y + PLAY_H - 22}
                    width="76"
                    height="16"
                    rx="4"
                    fill="#090d16"
                    stroke="#22c55e"
                    strokeOpacity="0.4"
                  />
                  <text
                    x={medianDefSvgX}
                    y={PAD_Y + PLAY_H - 11}
                    textAnchor="middle"
                    fill="#86efac"
                    fontSize="9.5"
                    fontFamily="monospace"
                  >
                    Ligne {activeSnap.median_line_x.toFixed(1)}m
                  </text>
                </g>
              )}

              {/* True Vector Breach Corridors (> 5.0m) between exact defender coordinates */}
              {showBreaches &&
                activeSnap.breaches.map((breach, idx) => {
                  const x1 = toSvgX(breach.left_x ?? breach.x_center);
                  const y1 = toSvgY(breach.y_start);
                  const x2 = toSvgX(breach.right_x ?? breach.x_center);
                  const y2 = toSvgY(breach.y_end);
                  const midX = (x1 + x2) / 2;
                  const midY = (y1 + y2) / 2;

                  return (
                    <g key={`breach-${idx}`}>
                      {/* Thick translucent breach capsule */}
                      <line
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke="#ef4444"
                        strokeWidth="20"
                        strokeOpacity="0.22"
                        strokeLinecap="round"
                      />
                      {/* Dashed breach measurement vector */}
                      <line
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke="#f87171"
                        strokeWidth="2.6"
                        strokeDasharray="5 4"
                      />
                      {/* Breach Width Callout Pill */}
                      <rect
                        x={midX - 30}
                        y={midY - 10}
                        width="60"
                        height="20"
                        rx="5"
                        fill="#450a0a"
                        stroke="#ef4444"
                        strokeWidth="1.5"
                      />
                      <text
                        x={midX}
                        y={midY + 3.5}
                        textAnchor="middle"
                        fill="#fecaca"
                        fontSize="10.5"
                        fontWeight="700"
                        fontFamily="monospace"
                      >
                        {breach.gap_meters.toFixed(1)} m
                      </text>
                    </g>
                  );
                })}

              {/* Connected First-Curtain Defensive Polyline Segments */}
              {showDefLine &&
                connectedCurtainSegments.map((seg, sIdx) => (
                  <polyline
                    key={`seg-${sIdx}`}
                    points={seg
                      .map((d) => `${toSvgX(d.x).toFixed(1)},${toSvgY(d.y).toFixed(1)}`)
                      .join(" ")}
                    fill="none"
                    stroke="#22c55e"
                    strokeWidth="2.4"
                    strokeOpacity="0.76"
                    strokeLinejoin="round"
                  />
                ))}

              {/* Ruck / Convergence Marker */}
              <g
                transform={`translate(${toSvgX(activeSnap.ruck_x)}, ${toSvgY(
                  activeSnap.ruck_y
                )})`}
              >
                <circle
                  r="13"
                  fill="#f59e0b"
                  fillOpacity="0.16"
                  stroke="#f59e0b"
                  strokeWidth="1.4"
                  strokeDasharray="3 2"
                />
                <text
                  y="3"
                  textAnchor="middle"
                  fill="#fcd34d"
                  fontSize="8.5"
                  fontWeight="700"
                  fontFamily="monospace"
                >
                  ZONE
                </text>
              </g>

              {/* Attacking Team Nodes */}
              {showAttack &&
                attackers.map((player) => {
                  const cx = toSvgX(player.x);
                  const cy = toSvgY(player.y);
                  const isSelected =
                    selectedPlayer?.team === player.team &&
                    selectedPlayer?.jersey_number === player.jersey_number;
                  return (
                    <g
                      key={`att-${player.track_id}-${player.jersey_number}`}
                      transform={`translate(${cx}, ${cy})`}
                      className="cursor-pointer"
                      onMouseEnter={() => setSelectedPlayer(player)}
                      onClick={() => setSelectedPlayer(player)}
                    >
                      {isSelected && (
                        <circle r="14" fill="none" stroke="#38bdf8" strokeWidth="2" />
                      )}
                      <circle r="9.5" fill="#0c4a6e" stroke="#38bdf8" strokeWidth="1.8" />
                      <text
                        y="3.5"
                        textAnchor="middle"
                        fill="#e0f2fe"
                        fontSize="9"
                        fontWeight="700"
                        fontFamily="monospace"
                      >
                        {hasRealFrame ? `A${player.jersey_number}` : player.jersey_number}
                      </text>
                    </g>
                  );
                })}

              {/* Backfield Cover Defenders */}
              {backfieldDefenders.map((player) => {
                const cx = toSvgX(player.x);
                const cy = toSvgY(player.y);
                const isSelected =
                  selectedPlayer?.team === player.team &&
                  selectedPlayer?.jersey_number === player.jersey_number;
                return (
                  <g
                    key={`def-back-${player.track_id}-${player.jersey_number}`}
                    transform={`translate(${cx}, ${cy})`}
                    className="cursor-pointer"
                    onMouseEnter={() => setSelectedPlayer(player)}
                    onClick={() => setSelectedPlayer(player)}
                  >
                    {isSelected && (
                      <circle r="15" fill="none" stroke="#22c55e" strokeWidth="2" />
                    )}
                    <circle
                      r="10"
                      fill="#064e3b"
                      stroke="#34d399"
                      strokeWidth="1.8"
                      strokeDasharray="3 2"
                    />
                    <text
                      y="3.5"
                      textAnchor="middle"
                      fill="#d1fae5"
                      fontSize="9"
                      fontWeight="700"
                      fontFamily="monospace"
                    >
                      {hasRealFrame ? `D${player.jersey_number}` : player.jersey_number}
                    </text>
                  </g>
                );
              })}

              {/* First-Curtain Defenders */}
              {firstCurtainDefenders.map((player) => {
                const cx = toSvgX(player.x);
                const cy = toSvgY(player.y);
                const isSelected =
                  selectedPlayer?.team === player.team &&
                  selectedPlayer?.jersey_number === player.jersey_number;

                const fill = player.is_breach_edge
                  ? "#7f1d1d"
                  : player.is_desync
                  ? "#78350f"
                  : "#14532d";
                const stroke = player.is_breach_edge
                  ? "#ef4444"
                  : player.is_desync
                  ? "#f59e0b"
                  : "#22c55e";

                return (
                  <g
                    key={`def-curtain-${player.track_id}-${player.jersey_number}`}
                    className="cursor-pointer"
                    onMouseEnter={() => setSelectedPlayer(player)}
                    onClick={() => setSelectedPlayer(player)}
                  >
                    {player.is_desync && showDefLine && (
                      <line
                        x1={medianDefSvgX}
                        y1={cy}
                        x2={cx}
                        y2={cy}
                        stroke="#f59e0b"
                        strokeWidth="2"
                        strokeDasharray="3 2"
                      />
                    )}
                    <g transform={`translate(${cx}, ${cy})`}>
                      {isSelected && (
                        <circle r="15.5" fill="none" stroke="#ffffff" strokeWidth="2" />
                      )}
                      <circle r="11" fill={fill} stroke={stroke} strokeWidth="2.2" />
                      <text
                        y="3.5"
                        textAnchor="middle"
                        fill="#ffffff"
                        fontSize="9"
                        fontWeight="700"
                        fontFamily="monospace"
                      >
                        {hasRealFrame ? `D${player.jersey_number}` : player.jersey_number}
                      </text>
                    </g>
                  </g>
                );
              })}

              {/* Rugby Ball Oval */}
              <g
                transform={`translate(${toSvgX(activeSnap.ball_x)}, ${toSvgY(
                  activeSnap.ball_y
                )}) rotate(-25)`}
              >
                <ellipse
                  rx="6.5"
                  ry="4.2"
                  fill="#fef08a"
                  stroke="#090d16"
                  strokeWidth="1.5"
                />
              </g>
            </svg>
          </div>
        </div>

        {/* Legend & Live Player Telemetry Inspector */}
        <div className="mt-3.5 flex flex-col md:flex-row md:items-center md:justify-between gap-3 px-1 text-xs">
          <div className="flex flex-wrap items-center gap-4 text-slate-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full bg-[#14532d] border-2 border-[#22c55e]" />
              <span>1er Rideau Défensif</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full bg-[#7f1d1d] border-2 border-[#ef4444]" />
              <span>Bord de Brèche (&gt; 5m)</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full bg-[#78350f] border-2 border-[#f59e0b]" />
              <span>Désynchronisé (&gt; 1,5m)</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full bg-[#0c4a6e] border-2 border-[#38bdf8]" />
              <span>Attaque Adverse</span>
            </span>
          </div>

          <div className="px-3 py-2 rounded-lg bg-[#111827] border border-slate-800 font-mono text-xs text-slate-200 min-h-[36px] flex items-center">
            {selectedPlayer ? (
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <span
                  className={
                    selectedPlayer.team === "defense"
                      ? "text-[#22c55e] font-semibold"
                      : "text-sky-400 font-semibold"
                  }
                >
                  {selectedPlayer.team === "defense" ? "D" : "A"}
                  {selectedPlayer.jersey_number} — {selectedPlayer.role}
                </span>
                <span className="text-slate-500">|</span>
                <span>
                  X={selectedPlayer.x.toFixed(1)}m, Y={selectedPlayer.y.toFixed(1)}m
                </span>
                {selectedPlayer.team === "defense" && selectedPlayer.in_first_curtain && (
                  <>
                    <span className="text-slate-500">|</span>
                    <span
                      className={
                        selectedPlayer.is_desync ? "text-amber-400" : "text-slate-300"
                      }
                    >
                      ΔLigne:{" "}
                      {selectedPlayer.line_offset_m >= 0 ? "+" : ""}
                      {selectedPlayer.line_offset_m.toFixed(1)}m
                    </span>
                  </>
                )}
              </div>
            ) : (
              <span className="text-slate-400">
                Survolez ou cliquez sur un joueur du terrain 2D pour inspecter sa télémétrie.
              </span>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
