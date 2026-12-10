"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  Check,
  CheckCircle2,
  ClipboardCopy,
  Download,
  Loader2,
  ShieldAlert,
} from "lucide-react";
import { fetchHealth } from "@/lib/api";
import type { HealthStatus } from "@/types/drillpulse";

export function Navbar() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthErr, setHealthErr] = useState<boolean>(false);
  const [copyState, setCopyState] = useState<"idle" | "loading" | "copied">("idle");

  useEffect(() => {
    let mounted = true;
    const check = async () => {
      try {
        const res = await fetchHealth();
        if (mounted) {
          setHealth(res);
          setHealthErr(res.status !== "ok");
        }
      } catch {
        if (mounted) {
          setHealthErr(true);
        }
      }
    };
    check();
    const timer = setInterval(check, 15000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  const handleCopyPowerShellInstaller = async () => {
    setCopyState("loading");
    try {
      const res = await fetch("/api/export/bundle-json", { cache: "no-store" });
      const data = await res.json();
      await navigator.clipboard.writeText(data.ps1_script);
      setCopyState("copied");
      setTimeout(() => setCopyState("idle"), 3500);
    } catch {
      setCopyState("idle");
    }
  };

  return (
    <header className="no-print sticky top-0 z-40 border-b border-slate-800/80 bg-[#090d16]/90 backdrop-blur-md">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-3">
        <Link
          href="/"
          id="nav-brand-home"
          className="flex items-center gap-3 group focus:outline-none"
        >
          <div className="w-9 h-9 rounded-lg bg-[#111827] border border-emerald-500/30 flex items-center justify-center shadow-inner group-hover:border-emerald-400 transition-colors">
            <svg
              viewBox="0 0 28 28"
              className="w-5 h-5 text-[#22c55e]"
              fill="none"
              aria-hidden="true"
            >
              <ellipse
                cx="14"
                cy="14"
                rx="10"
                ry="6.5"
                transform="rotate(-32 14 14)"
                stroke="currentColor"
                strokeWidth="2"
              />
              <path
                d="M7 17.5L11.5 14L14 16.5L17.5 11.5L21 10.5"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-base font-bold tracking-tight text-white">
                Drill<span className="text-[#22c55e]">Pulse</span>
              </span>
              <span className="text-[10px] font-mono uppercase tracking-wider px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                Rugby CV
              </span>
            </div>
            <p className="text-[11px] text-slate-400 hidden sm:block">
              Diagnostic Géométrique 5 FPS &amp; Séance du Mardi
            </p>
          </div>
        </Link>

        <div className="flex items-center gap-2 sm:gap-2.5">
          {/* 1-Click Export to Windows PC (E:\Projet Perso\DrillPulse) */}
          <a
            href="/api/export/zip"
            download="DrillPulse.zip"
            id="btn-download-project-zip"
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/40 text-xs font-medium text-emerald-300 transition-colors"
            title="Télécharger l'archive complète DrillPulse.zip pour E:\Projet Perso\DrillPulse"
          >
            <Download className="w-3.5 h-3.5" />
            <span className="hidden md:inline">DrillPulse.zip</span>
          </a>

          <button
            type="button"
            id="btn-copy-ps1-installer"
            onClick={handleCopyPowerShellInstaller}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-[#111827] hover:bg-slate-800 border border-slate-700 text-xs font-medium text-slate-200 transition-colors"
            title="Copier le script PowerShell auto-extractible vers E:\Projet Perso\DrillPulse"
          >
            {copyState === "loading" ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[#22c55e]" />
            ) : copyState === "copied" ? (
              <Check className="w-3.5 h-3.5 text-[#22c55e]" />
            ) : (
              <ClipboardCopy className="w-3.5 h-3.5 text-[#22c55e]" />
            )}
            <span className="hidden lg:inline">
              {copyState === "copied"
                ? "Script E:\\Projet Perso copié !"
                : "Copier script E:\\Projet Perso"}
            </span>
          </button>

          <div className="hidden xl:flex items-center gap-2 px-3 py-1.5 rounded-md bg-[#111827] border border-slate-800 text-xs text-slate-300">
            <Activity className="w-3.5 h-3.5 text-[#22c55e]" />
            <span>RC Valbonne Rugby</span>
          </div>

          <div
            id="nav-system-health-indicator"
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-[#111827] border border-slate-800 text-xs"
            title={
              health
                ? `DB: ${health.database} | Redis: ${health.redis}`
                : "Vérification de l'API..."
            }
          >
            {health && !healthErr ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5 text-[#22c55e]" />
                <span className="text-slate-300 hidden sm:inline">Pipeline Actif</span>
              </>
            ) : healthErr ? (
              <>
                <ShieldAlert className="w-3.5 h-3.5 text-amber-400" />
                <span className="text-amber-300 hidden sm:inline">API Dégradée</span>
              </>
            ) : (
              <>
                <span className="w-2 h-2 rounded-full bg-slate-500 animate-pulse" />
                <span className="text-slate-400 hidden sm:inline">Connexion...</span>
              </>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
