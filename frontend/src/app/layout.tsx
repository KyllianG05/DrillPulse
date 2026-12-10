import type { Metadata } from "next";
import { JetBrains_Mono, Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";
import { Navbar } from "@/components/Navbar";

const jakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  variable: "--font-sans",
  display: "swap",
  weight: ["400", "500", "600", "700"],
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  display: "swap",
  weight: ["400", "500", "600"],
});

export const metadata: Metadata = {
  title: "DrillPulse — Analyse Tactique Rugby 5 FPS & Prescription d'Ateliers IA",
  description:
    "Veo filme le match, DrillPulse prescrit l'entraînement du mardi. Analyse géométrique du rideau défensif par Computer Vision (YOLOv11 + Homographie 2D) et génération automatique de 3 fiches d'ateliers.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="fr" className={`dark ${jakarta.variable} ${jetbrainsMono.variable}`}>
      <body className="font-sans bg-[#090d16] text-slate-100 selection:bg-[#22c55e]/25 selection:text-emerald-200">
        <div className="min-h-screen flex flex-col">
          <Navbar />
          <main className="flex-1 w-full max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
            {children}
          </main>
          <footer className="no-print border-t border-slate-800/70 bg-[#090d16]/90 py-5 mt-12">
            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-slate-400">
              <div className="flex items-center gap-2">
                <span className="inline-block w-2 h-2 rounded-full bg-[#22c55e]" />
                <span className="font-medium text-slate-300">DrillPulse MVP</span>
                <span>— Veo filme le match, DrillPulse prescrit l&apos;entraînement.</span>
              </div>
              <div className="font-mono text-[11px] text-slate-400">
                Batch 5 FPS • YOLOv11 + ByteTrack • Homographie 100m×70m • FinOps &lt; 1,50 €/match
              </div>
            </div>
          </footer>
        </div>
      </body>
    </html>
  );
}
