# 🏉 DrillPulse MVP — Analyse Tactique Rugby 5 FPS & Prescription d'Ateliers IA

> *« Veo filme le match, DrillPulse prescrit l'entraînement du mardi. »*

**DrillPulse** est une plateforme SaaS B2B destinée aux staffs de rugby (Fédérale, Espoirs, Amateur). Elle analyse automatiquement les vidéos panoramiques 180° (type Veo / MP4 1080p) par **Computer Vision asynchrone à 5 FPS**, projette les joueurs en 2D sur un terrain normalisé ($100\text{m} \times 70\text{m}$) par homographie, mesure les **brèches du rideau défensif ($> 5\text{ m}$)** ainsi que la **vitesse de replacement collectif**, et prescrit **3 fiches d'ateliers d'entraînement imprimables** pour la séance du mardi soir.

---

## 🏗️ Architecture du Monorepo

```text
.
├── docker-compose.yml              # Orchestration : PostgreSQL 16, Redis 7, Backend, Worker CV, Frontend
├── .env.example / .env             # Configuration locale prête à l'emploi
├── .gitattributes                  # Normalisation stricte LF pour compatibilité Windows Docker Desktop
├── shared/                         # Contrats Pydantic v2 / TypeScript & constantes géométriques rugby
├── backend/                        # API REST FastAPI + SQLAlchemy 2.0 + Producteur Celery
├── worker_cv/                      # Worker Celery : FFmpeg 5 FPS, YOLOv11+ByteTrack, Homographie 2D, Prescripteur IA + Fallback RAG
├── frontend/                       # Interface Coach Next.js 15 (App Router, TypeScript, Tailwind Dark Mode, Terrain SVG 2D)
└── scripts/
    ├── test_e2e.py                 # Suite de validation End-to-End multiplateforme (Python stdlib)
    └── test_e2e.ps1                # Suite de validation End-to-End Windows PowerShell (Invoke-RestMethod)
```

---

## 🚀 Démarrage Rapide (Windows PowerShell / Docker Desktop)

```powershell
# 1. Copier la configuration par défaut si nécessaire
Copy-Item -Path .env.example -Destination .env -Force

# 2. Construire et démarrer l'intégralité de la stack
docker compose up -d --build

# 3. Vérifier l'état des 5 conteneurs
docker compose ps

# 4. Exécuter le test de validation End-to-End
.\scripts\test_e2e.ps1
# (ou avec Python multiplateforme : python scripts/test_e2e.py)
```

---

## 🌐 Services & URLs Locales

| Service | URL Locale | Description |
| :--- | :--- | :--- |
| **Frontend Coach (Next.js)** | http://localhost:3000 | Dashboard des matchs, lancement démo 1-clic, Terrain SVG 2D interactif & 3 fiches imprimables |
| **Backend API (FastAPI)** | http://localhost:8000 | API REST (`/api/matches`, `/api/health`, `/api/clubs`) |
| **Documentation Swagger** | http://localhost:8000/docs | Interface OpenAPI interactive |
| **PostgreSQL 16** | `localhost:5432` | Base relationnelle (`clubs`, `matches`, `tactical_diagnostics`, `training_drills`) |
| **Redis 7** | `localhost:6379` | Broker & Result Backend Celery |

---

## 🧠 Prescription IA & Fallback Déterministe Local

* Si `GEMINI_API_KEY` ou `OPENAI_API_KEY` est renseignée dans `.env`, `worker_cv/pipeline/prescriber.py` interroge l'API LLM en lui transmettant **uniquement** le condensé métrique JSON (~3 Ko, zéro vidéo envoyée au LLM pour respecter l'impératif FinOps `< 1,50 € / match`) + le catalogue RAG `worker_cv/data/drills_kb.json`.
* Si aucune clé API n'est renseignée (mode local par défaut), le **moteur RAG déterministe local** prend automatiquement le relais et génère une synthèse tactique chiffrée ainsi que **3 fiches d'ateliers rugby complètes** calibrées sur les brèches et temps de replacement mesurés.
* Pour tester le générateur synthétique en ligne de commande dans le conteneur worker :
  ```powershell
  docker compose exec worker python -m pipeline.synthetic_generator --mock-video
  ```
