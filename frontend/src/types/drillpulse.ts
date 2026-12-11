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
    defensive_line: {
      avg_spacing_meters: number;
      max_gap_meters: number;
      critical_gaps_count: number;
      worst_gaps: DefensiveGapEvent[];
      desync_rushes_count: number;
      desync_events: DesyncRushEvent[];
      line_integrity_score: number;
    };
    realignment_speed: {
      avg_realignment_sec: number;
      target_benchmark_sec: number;
      phases_measured_count: number;
      slow_phases_count: number;
      slowest_phases: SlowRealignmentPhase[];
    };
  };
  timeline_snapshots: PitchSnapshot2D[];
}

export interface TacticalDiagnostic {
  id: string;
  match_id: string;
  effective_play_duration_sec: number;
  sampled_frames_count: number;
  avg_spacing_meters: number;
  max_gap_meters: number;
  critical_gaps_count: number;
  desync_rushes_count: number;
  line_integrity_score: number;
  avg_realignment_sec: number;
  target_benchmark_sec: number;
  tactical_summary: string;
  priority_focus: string;
  prescription_source: string;
  metrics_json: DiagnosticMetricsPayload;
  created_at: string;
}

export interface TrainingDrill {
  id: string;
  match_id: string;
  diagnostic_id: string;
  priority_order: number;
  category: string;
  title: string;
  duration_min: number;
  intensity: string;
  players_involved: string;
  equipment: string[];
  objective: string;
  target_metric_reference: string;
  setup: string;
  instructions: string;
  key_coaching_points: string[];
  success_criteria: string;
  created_at: string;
}

export interface MatchKPIPreview {
  avg_spacing_meters: number;
  critical_gaps_count: number;
  desync_rushes_count: number;
  avg_realignment_sec: number;
  line_integrity_score: number;
  drills_count: number;
}

export interface MatchListItem {
  id: string;
  club_id: string;
  club_name: string;
  club_division: string;
  title: string;
  opponent: string;
  competition: string;
  match_date: string;
  video_url: string;
  is_demo: boolean;
  status: MatchStatus;
  progress_pct: number;
  current_stage: string;
  celery_task_id: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  kpis: MatchKPIPreview | null;
}

export interface MatchDetail extends Omit<MatchListItem, "kpis"> {
  diagnostic: TacticalDiagnostic | null;
  drills: TrainingDrill[];
}

export interface MatchCreateInput {
  title?: string;
  opponent?: string;
  competition?: string;
  video_url: string;
  is_demo?: boolean;
  club_name?: string;
  clip_duration_sec?: number;
  defense_side?: "auto" | "left" | "right" | "dark_kit" | "vivid_kit";
}

export interface HealthStatus {
  status: string;
  service: string;
  version: string;
  database: string;
  redis: string;
  timestamp: string;
}
