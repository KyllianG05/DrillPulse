# =============================================================================
# DrillPulse MVP — Script PowerShell de Validation End-to-End (Windows)
# Usage : .\scripts\test_e2e.ps1
# =============================================================================
$ErrorActionPreference = "Stop"

$BackendUrl = "http://localhost:8000"
$FrontendUrl = "http://localhost:3000"

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "DrillPulse MVP — Validation End-to-End PowerShell" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

# 1. Santé Backend + Postgres + Redis
$health = Invoke-RestMethod -Uri "$BackendUrl/api/health" -Method Get
if ($health.status -ne "ok") {
    throw "Backend health non-ok : $($health | ConvertTo-Json -Compress)"
}
Write-Host "[PASS] 1/5 Santé API : status=$($health.status), db=$($health.database), redis=$($health.redis)" -ForegroundColor Green

# 2. Soumission d'un match démo
$body = @{
    title       = "Validation PowerShell — RC Valbonne vs Stade Niçois (Veo 180°)"
    opponent    = "Stade Niçois Espoirs"
    competition = "Fédérale 2 — Poule 4"
    video_url   = "https://app.veo.co/matches/demo-powershell-1080p.mp4"
    is_demo     = $true
} | ConvertTo-Json -Depth 4

$created = Invoke-RestMethod -Uri "$BackendUrl/api/matches" -Method Post -ContentType "application/json; charset=utf-8" -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
$matchId = $created.id
Write-Host "[PASS] 2/5 Match créé : id=$matchId (celery_task_id=$($created.celery_task_id))" -ForegroundColor Green

# 3. Attente de la fin du worker Celery
$maxAttempts = 40
$detail = $null
for ($i = 1; $i -le $maxAttempts; $i++) {
    $detail = Invoke-RestMethod -Uri "$BackendUrl/api/matches/$matchId" -Method Get
    Write-Host "       -> Statut Celery : $($detail.status) ($($detail.progress_pct)%) - $($detail.current_stage)"
    if ($detail.status -eq "COMPLETED") { break }
    if ($detail.status -eq "FAILED") { throw "Échec Celery : $($detail.error_message)" }
    Start-Sleep -Milliseconds 900
}

if ($detail.status -ne "COMPLETED") {
    throw "Timeout : le match $matchId n'est pas passé à COMPLETED."
}

# 4. Vérification du diagnostic tactique et des 3 fiches d'ateliers
$diag = $detail.diagnostic
$drillsCount = $detail.drills.Count
if ($null -eq $diag -or $drillsCount -ne 3) {
    throw "Diagnostic ou 3 fiches ateliers manquants (drills=$drillsCount)"
}
Write-Host "[PASS] 3/5 Diagnostic enregistré : espacement=$($diag.avg_spacing_meters)m, brèches=$($diag.critical_gaps_count), replacement=$($diag.avg_realignment_sec)s" -ForegroundColor Green
Write-Host "[PASS] 4/5 3 Fiches d'ateliers générées : $($detail.drills[0].title) | $($detail.drills[1].title) | $($detail.drills[2].title)" -ForegroundColor Green

# 5. Vérification HTTP 200 OK du Frontend Next.js
$feResp = Invoke-WebRequest -Uri "$FrontendUrl/" -UseBasicParsing
$feMatchResp = Invoke-WebRequest -Uri "$FrontendUrl/matches/$matchId" -UseBasicParsing
if ($feResp.StatusCode -ne 200 -or $feMatchResp.StatusCode -ne 200) {
    throw "Le frontend n'a pas répondu 200 OK"
}
Write-Host "[PASS] 5/5 Frontend Next.js opérationnel (HTTP 200 OK sur / et /matches/$matchId)" -ForegroundColor Green
Write-Host "SUCCÈS TOTAL : DrillPulse MVP validé de bout en bout !" -ForegroundColor Cyan
