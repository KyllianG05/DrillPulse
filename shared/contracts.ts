/**
 * Shared TypeScript interfaces mirroring shared/contracts.py
 * Used across the Next.js Coach Dashboard & SVG Tactical Pitch Viewer.
 */

export type MatchStatus = "PENDING" | "PROCESSING" | "COMPLETED" | "FAILED";

export interface PlayerNode2D {
  track_id: number;
  jersey_number: number;
  role: string;
  team: "defense" | "attack";
  x: number;
  y: number;
  in_first_curtain: boolean;
  is_breach_edge: boolean;
  is_desync: boolean;
  line_offset_m: number;
}

export interface BreachZone2D {
  left_defender_number: number;
  right_defender_number: number;
  x_center: number;
  left_x?: number | null;
  right_x?: number | null;
  y_start: number;
  y_end: number;
  gap_meters: number;
  zone_label: string;
}

export interface PitchSnapshot2D {
  snapshot_id: string;
  timestamp: string;
  match_second: number;
  event_type: "critical_gap" | "slow_realignment" | "desync_rush";
  headline: string;
  tactical_note: string;
  zone: string;
  ball_x: number;
  ball_y: number;
  ruck_x: number;
  ruck_y: number;
  median_line_x: number;
  severity_value: number;
  severity_unit: string;
  players: PlayerNode2D[];
  breaches: BreachZone2D[];
  frame_jpeg_data_url?: string | null;
  defense_kit_hex?: string | null;
  attack_kit_hex?: string | null;
  officials_count?: number;
  phase_type?: "open_play" | "set_piece";
}

export interface DefensiveGapEvent {
  timestamp: string;
  match_second: number;
  gap_meters: number;
  zone: string;
  defenders_involved: string;
  snapshot_id: string;
}

export interface DesyncRushEvent {
  timestamp: string;
  match_second: number;
  offset_meters: number;
  direction: "rush_ahead" | "lag_behind";
  defender_label: string;
  zone: string;
  snapshot_id: string;
}

export interface SlowRealignmentPhase {
  timestamp: string;
  match_second: number;
  duration_sec: number;
  aligned_defenders_count: number;
  context: string;
  zone: string;
  snapshot_id: string;
}

export interface DefensiveLineMetrics {
  avg_spacing_meters: number;
  max_gap_meters: number;
  critical_gaps_count: number;
  worst_gaps: DefensiveGapEvent[];
  desync_rushes_count: number;
  desync_events: DesyncRushEvent[];
  line_integrity_score: number;
}

export interface RealignmentSpeedMetrics {
  avg_realignment_sec: number;
  target_benchmark_sec: number;
  phases_measured_count: number;
  slow_phases_count: number;
  slowest_phases: SlowRealignmentPhase[];
}

export interface DiagnosticMetricsPayload {
  match_id: string;
  pipeline_mode: "real_cv_yolo11" | "synthetic_homography_sim";
  device_used: string;
  sample_fps: number;
  sampled_frames_count: number;
  effective_play_duration_sec: number;
  dead_time_filtered_sec: number;
  homography_reprojection_error_m: number;
  metrics: {
    defensive_line: DefensiveLineMetrics;
    realignment_speed: RealignmentSpeedMetrics;
  };
  timeline_snapshots: PitchSnapshot2D[];
}
