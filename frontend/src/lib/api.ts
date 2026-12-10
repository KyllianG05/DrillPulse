import type {
  HealthStatus,
  MatchCreateInput,
  MatchDetail,
  MatchListItem,
} from "@/types/drillpulse";

function getApiBase(): string {
  const configured = (process.env.NEXT_PUBLIC_API_URL || "").trim();
  if (!configured) {
    return "";
  }
  return configured.endsWith("/") ? configured.slice(0, -1) : configured;
}

async function parseResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = errBody?.detail || JSON.stringify(errBody);
    } catch {
      detail = await res.text();
    }
    throw new Error(detail || `Erreur API (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${getApiBase()}/api/health`, {
    cache: "no-store",
  });
  return parseResponse<HealthStatus>(res);
}

export async function fetchMatches(): Promise<MatchListItem[]> {
  const res = await fetch(`${getApiBase()}/api/matches`, {
    cache: "no-store",
  });
  return parseResponse<MatchListItem[]>(res);
}

export async function fetchMatchDetail(matchId: string): Promise<MatchDetail> {
  const res = await fetch(`${getApiBase()}/api/matches/${matchId}`, {
    cache: "no-store",
  });
  return parseResponse<MatchDetail>(res);
}

export async function createMatch(payload: MatchCreateInput): Promise<MatchDetail> {
  const res = await fetch(`${getApiBase()}/api/matches`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseResponse<MatchDetail>(res);
}

export async function createDemoMatch(): Promise<MatchDetail> {
  const res = await fetch(`${getApiBase()}/api/matches/demo`, {
    method: "POST",
  });
  return parseResponse<MatchDetail>(res);
}

export async function reanalyzeMatch(matchId: string): Promise<MatchDetail> {
  const res = await fetch(`${getApiBase()}/api/matches/${matchId}/reanalyze`, {
    method: "POST",
  });
  return parseResponse<MatchDetail>(res);
}

export function formatDurationMinSec(totalSec: number): string {
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins} min ${secs.toString().padStart(2, "0")} s`;
}

export function formatZoneLabel(zone: string): string {
  return zone
    .replace("22m_defensifs", "22m Défensifs")
    .replace("40m_defensifs", "40m Défensifs")
    .replace("milieu_terrain", "Milieu Terrain")
    .replace("40m_offensifs", "40m Offensifs")
    .replace("22m_offensifs", "22m Offensifs")
    .replace("couloir_15m_gauche", "• Couloir 15m Gauche")
    .replace("couloir_15m_droit", "• Couloir 15m Droit")
    .replace("centre_gauche", "• Centre Gauche")
    .replace("centre_droit", "• Centre Droit")
    .replace("axe_central", "• Axe Central")
    .replace(/_/g, " ");
}

export function formatCategoryLabel(category: string): string {
  const map: Record<string, string> = {
    realignment_speed: "Vitesse de Replacement",
    defensive_spacing: "Espacement & Intervalles",
    line_synchronization: "Alignement & Montée Rideau",
    wide_channel_coverage: "Couverture Extérieurs & 3e Rideau",
    transition_fatigue: "Lucidité sous Fatigue",
  };
  return map[category] || category.replace(/_/g, " ");
}
