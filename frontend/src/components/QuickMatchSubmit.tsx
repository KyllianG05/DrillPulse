"use client";

import React, { useState } from "react";
import { useRouter } from "next/navigation";
import { Loader2, Play, Sparkles, UploadCloud, Video } from "lucide-react";
import { createDemoMatch, createMatch } from "@/lib/api";

interface QuickMatchSubmitProps {
  onMatchCreated?: () => void;
}

export function QuickMatchSubmit({ onMatchCreated }: QuickMatchSubmitProps) {
  const router = useRouter();
  const [videoUrl, setVideoUrl] = useState<string>("");
  const [opponent, setOpponent] = useState<string>("RC Port-de-Bouc");
  const [clipDuration, setClipDuration] = useState<number>(30);
  const [defenseSide, setDefenseSide] = useState<
    "auto" | "left" | "right" | "dark_kit" | "vivid_kit"
  >("auto");
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [isDemoLoading, setIsDemoLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleLaunchDemo = async () => {
    setErrorMsg(null);
    setIsDemoLoading(true);
    try {
      const created = await createDemoMatch();
      onMatchCreated?.();
      router.push(`/matches/${created.id}`);
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Impossible de lancer le match démo."
      );
      setIsDemoLoading(false);
    }
  };

  const handleSubmitForm = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setIsSubmitting(true);
    try {
      const cleanUrl =
        videoUrl.trim() ||
        "https://app.veo.co/matches/demo-panoramic-180-rugby.mp4";
      const created = await createMatch({
        opponent: opponent.trim() || "Adversaire",
        competition: "Championnat Rugby",
        video_url: cleanUrl,
        clip_duration_sec: clipDuration,
        defense_side: defenseSide,
      });
      setVideoUrl("");
      onMatchCreated?.();
      router.push(`/matches/${created.id}`);
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Erreur lors de la création de l'analyse."
      );
      setIsSubmitting(false);
    }
  };

  return (
    <section
      aria-labelledby="quick-submit-heading"
      className="tactical-card rounded-xl p-5 sm:p-6"
    >
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 pb-5 border-b border-slate-800/80">
        <div>
          <h2
            id="quick-submit-heading"
            className="text-lg sm:text-xl font-semibold text-white tracking-tight"
          >
            Analyser un Match Veo (Lien Direct + Timestamp #t=MM:SS)
          </h2>
          <p className="text-sm text-slate-400 mt-1">
            Collez un lien Veo (ex. <code className="text-emerald-300 font-mono text-xs">.../#t=14:20</code> sur une phase de jeu en cours) pour lancer la détection réelle YOLOv11 + Homographie 2D.
          </p>
        </div>

        <button
          type="button"
          id="btn-launch-demo-match"
          onClick={handleLaunchDemo}
          disabled={isDemoLoading || isSubmitting}
          className="inline-flex items-center justify-center gap-2.5 px-5 py-3 rounded-lg bg-[#22c55e] hover:bg-[#16a34a] active:scale-[0.99] text-slate-950 font-semibold text-sm transition-all shadow-lg shadow-emerald-950/50 disabled:opacity-60 disabled:cursor-not-allowed shrink-0"
        >
          {isDemoLoading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Lancement du pipeline démo...</span>
            </>
          ) : (
            <>
              <Sparkles className="w-4 h-4" />
              <span>Tester avec un match démo</span>
            </>
          )}
        </button>
      </div>

      <form
        id="form-submit-match"
        onSubmit={handleSubmitForm}
        className="mt-5 grid grid-cols-1 md:grid-cols-12 gap-3 items-end"
      >
        <div className="md:col-span-5">
          <label
            htmlFor="input-video-url"
            className="block text-xs font-medium text-slate-300 mb-1.5"
          >
            Lien Veo (avec ou sans #t=MM:SS) ou URL .mp4
          </label>
          <div className="relative">
            <Video className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              id="input-video-url"
              type="text"
              value={videoUrl}
              onChange={(e) => setVideoUrl(e.target.value)}
              placeholder="https://app.veo.co/matches/mon-match/#t=15:30"
              className="w-full pl-9 pr-3 py-2.5 rounded-lg bg-[#090d16] border border-slate-800 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-[#22c55e] transition-colors"
            />
          </div>
        </div>

        <div className="md:col-span-2">
          <label
            htmlFor="input-opponent"
            className="block text-xs font-medium text-slate-300 mb-1.5"
          >
            Adversaire
          </label>
          <input
            id="input-opponent"
            type="text"
            value={opponent}
            onChange={(e) => setOpponent(e.target.value)}
            placeholder="Adversaire"
            className="w-full px-3 py-2.5 rounded-lg bg-[#090d16] border border-slate-800 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-[#22c55e] transition-colors"
          />
        </div>

        <div className="md:col-span-2">
          <label
            htmlFor="select-defense-side"
            className="block text-xs font-medium text-slate-300 mb-1.5"
          >
            Mon équipe (Maillot / Côté)
          </label>
          <select
            id="select-defense-side"
            value={defenseSide}
            onChange={(e) =>
              setDefenseSide(
                e.target.value as
                  | "auto"
                  | "left"
                  | "right"
                  | "dark_kit"
                  | "vivid_kit"
              )
            }
            className="w-full px-2.5 py-2.5 rounded-lg bg-[#090d16] border border-slate-800 text-sm text-slate-100 focus:outline-none focus:border-[#22c55e]"
          >
            <option value="auto">Auto (Détection kit)</option>
            <option value="dark_kit">Maillot Sombre (Noir / Marine)</option>
            <option value="vivid_kit">Maillot Clair / Vif (Rouge / Blanc)</option>
            <option value="left">Côté Gauche à l&apos;écran</option>
            <option value="right">Côté Droit à l&apos;écran</option>
          </select>
        </div>

        <div className="md:col-span-1">
          <label
            htmlFor="select-clip-duration"
            className="block text-xs font-medium text-slate-300 mb-1.5"
          >
            Durée
          </label>
          <select
            id="select-clip-duration"
            value={clipDuration}
            onChange={(e) => setClipDuration(Number(e.target.value))}
            className="w-full px-2 py-2.5 rounded-lg bg-[#090d16] border border-slate-800 text-sm text-slate-100 focus:outline-none focus:border-[#22c55e]"
          >
            <option value={30}>30s</option>
            <option value={60}>60s</option>
            <option value={90}>90s</option>
            <option value={600}>10 premières minutes (1 extrait/min)</option>
          </select>
        </div>

        <div className="md:col-span-2">
          <button
            type="submit"
            id="btn-submit-match"
            disabled={isSubmitting || isDemoLoading}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 font-medium text-sm transition-colors disabled:opacity-60"
          >
            {isSubmitting ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin text-[#22c55e]" />
                <span>Envoi...</span>
              </>
            ) : (
              <>
                <UploadCloud className="w-4 h-4 text-[#22c55e]" />
                <span>Analyser</span>
              </>
            )}
          </button>
        </div>
      </form>

      {errorMsg && (
        <div
          role="alert"
          className="mt-4 px-3.5 py-2.5 rounded-lg bg-red-950/50 border border-red-800/60 text-xs text-red-200 flex items-center gap-2"
        >
          <Play className="w-3.5 h-3.5 text-red-400 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}
    </section>
  );
}
