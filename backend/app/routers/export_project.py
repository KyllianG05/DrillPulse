"""Endpoints to export the complete DrillPulse repository as ZIP or self-extracting Windows PowerShell installer."""

from __future__ import annotations

import base64
import io
import os
import zipfile
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response

router = APIRouter(prefix="/api/export", tags=["export"])

WORKSPACE_SRC = Path(os.environ.get("WORKSPACE_SRC_DIR", "/workspace_src"))

INCLUDE_ITEMS: list[str] = [
    "docker-compose.yml",
    ".env",
    ".env.example",
    ".gitattributes",
    ".gitignore",
    "README.md",
    "ANTIGRAVITY_BRIEF.md",
    "shared",
    "backend",
    "worker_cv",
    "frontend",
    "scripts",
]

EXCLUDED_DIRS: set[str] = {
    "__pycache__",
    "node_modules",
    ".next",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    "postgres_data",
    "redis_data",
}

EXCLUDED_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo", ".zip", ".log")


def build_project_zip_bytes() -> tuple[bytes, int]:
    """Build an in-memory ZIP archive with top-level `DrillPulse/` folder ready for `E:\\Projet Perso`."""
    root = WORKSPACE_SRC if WORKSPACE_SRC.exists() else Path("/app")
    buf = io.BytesIO()
    files_count = 0

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for item_name in INCLUDE_ITEMS:
            target = root / item_name
            if not target.exists():
                continue
            if target.is_file():
                zf.write(target, arcname=f"DrillPulse/{item_name}")
                files_count += 1
            elif target.is_dir():
                for dirpath, dirnames, filenames in os.walk(target):
                    dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
                    for fname in sorted(filenames):
                        if fname.endswith(EXCLUDED_SUFFIXES):
                            continue
                        full_p = Path(dirpath) / fname
                        rel_p = full_p.relative_to(root).as_posix()
                        zf.write(full_p, arcname=f"DrillPulse/{rel_p}")
                        files_count += 1

    return buf.getvalue(), files_count


def build_powershell_installer_script(zip_bytes: bytes) -> str:
    """Create a standalone Windows PowerShell installer writing directly to E:\\Projet Perso\\DrillPulse."""
    b64_payload = base64.b64encode(zip_bytes).decode("ascii")
    return (
        '# =============================================================================\n'
        '# DrillPulse MVP — Installateur Autonome Windows PowerShell\n'
        '# Crée automatiquement "E:\\Projet Perso\\DrillPulse" avec l\'intégralité du projet\n'
        '# =============================================================================\n'
        'param(\n'
        '    [string]$ParentDir = "E:\\Projet Perso"\n'
        ')\n'
        '$ErrorActionPreference = "Stop"\n\n'
        'if (-not (Test-Path -LiteralPath $ParentDir)) {\n'
        '    New-Item -ItemType Directory -Path $ParentDir -Force | Out-Null\n'
        '}\n\n'
        '$TargetDir = Join-Path $ParentDir "DrillPulse"\n'
        '$TempZip = Join-Path $env:TEMP "DrillPulse_export.zip"\n\n'
        '$Base64Zip = @"\n'
        f'{b64_payload}\n'
        '"@\n\n'
        '[System.IO.File]::WriteAllBytes($TempZip, [System.Convert]::FromBase64String($Base64Zip.Trim()))\n'
        'Expand-Archive -LiteralPath $TempZip -DestinationPath $ParentDir -Force\n'
        'Remove-Item -LiteralPath $TempZip -Force -ErrorAction SilentlyContinue\n\n'
        'Write-Host "Projet DrillPulse installé avec succès dans : $TargetDir" -ForegroundColor Green\n'
        'Write-Host "Pour lancer la stack Docker :" -ForegroundColor Cyan\n'
        'Write-Host "  Set-Location `"$TargetDir`""\n'
        'Write-Host "  docker compose up -d --build"\n'
        'Write-Host "  .\\scripts\\test_e2e.ps1"\n'
    )


@router.get("/zip")
def download_project_zip() -> Response:
    """Download complete DrillPulse.zip ready to extract into E:\\Projet Perso."""
    zip_bytes, _ = build_project_zip_bytes()
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="DrillPulse.zip"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/install-script")
def download_powershell_installer() -> Response:
    """Download standalone Install-DrillPulse.ps1 script targeting E:\\Projet Perso\\DrillPulse."""
    zip_bytes, _ = build_project_zip_bytes()
    ps1_text = build_powershell_installer_script(zip_bytes)
    return Response(
        content=ps1_text.encode("utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="Install-DrillPulse.ps1"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/bundle-json")
def get_export_bundle_json() -> JSONResponse:
    """Return Base64 ZIP + PowerShell auto-installer for 1-click browser copy/download."""
    zip_bytes, files_count = build_project_zip_bytes()
    ps1_text = build_powershell_installer_script(zip_bytes)
    return JSONResponse(
        content={
            "target_windows_path": r"E:\Projet Perso\DrillPulse",
            "files_count": files_count,
            "zip_size_bytes": len(zip_bytes),
            "zip_base64": base64.b64encode(zip_bytes).decode("ascii"),
            "ps1_script": ps1_text,
        }
    )
