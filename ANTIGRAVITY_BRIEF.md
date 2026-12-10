# 🏉 DrillPulse — Cahier des Charges Technique & Guide d'Implémentation (MVP)

> **Contexte pour l'agent IA (Antigravity) :** Ce document contient l'intégralité de l'architecture, des règles métier, de la stack technique et des étapes d'exécution pour initialiser et développer le MVP de **DrillPulse**, un SaaS B2B d'analyse tactique rugby par Computer Vision et prescription d'entraînements par IA.

---

## 1. Vision & Proposition de Valeur du Produit

* **Problème :** Les clubs de rugby amateurs et fédéraux filment leurs matchs via des caméras panoramiques (type Veo), mais plus de 70 % des rushs restent inexploités faute de temps des coachs bénévoles (1 journée de travail pour analyser 80 min).
* **Solution :** *"Veo filme le match, DrillPulse prescrit l'entraînement."*
* **Workflow Utilisateur :**
  1. Le dimanche soir, le coach importe le lien vidéo ou le fichier `.mp4` (1080p) de son match.
  2. Le système exécute un pipeline de **Computer Vision asynchrone (Batch)** à **5 FPS** uniquement sur les phases de jeu effectif (~35 min / 10 500 frames) pour extraire des métriques tactiques géométriques (JSON léger).
  3. Un **LLM (via API)** traduit ce JSON en un diagnostic clair et génère **3 fiches d'ateliers d'entraînement prioritaires** adaptées aux failles détectées pour la séance du mardi soir.
* **Modèle Économique & Contrainte FinOps :**
  * Abonnements : **39 €/mois** (Équipe) et **69 €/mois** (Club).
  * **Impératif d'architecture :** Coût d'infrastructure **< 1,50 € par match**. Zéro serveur GPU allumé en continu ; utilisation exclusive de workers GPU éphémères (Spot / Serverless) et d'appels API LLM sur du texte JSON (jamais d'envoi de vidéo au LLM).

---

## 2. Périmètre Fonctionnel du MVP (Chirurgical)

Ne pas chercher à détecter les actions complexes au sol (rucks fermés, mêlées). Le MVP se concentre sur la **géométrie du terrain** (vues larges à 180°) via 2 métriques clés :

1. **Alignement & Espacement du Rideau Défensif :**
   * Détection des joueurs et projection de leurs coordonnées 2D sur un terrain virtuel normalisé ($100\text{m} \times 70\text{m}$) via matrice d'homographie.
   * Identification des **trous d'espacement** ($> 5\text{ mètres}$ entre deux défenseurs adjacents de la première ligne) et des **montées désynchronisées** (un joueur sortant de la ligne avec $> 1,5\text{m}$ d'avance ou de retard).
2. **Vitesse de Replacement Collectif :**
   * Chronométrage du temps écoulé (en secondes) entre un point de fixation (regroupement / arrêt de progression) et la reformation d'une ligne défensive alignée d'au moins 8 joueurs.

---

## 3. Stack Technique Recommandée

### Frontend (Dashboard Coach)
* **Framework :** Next.js 15+ (App Router), TypeScript, Tailwind CSS, Shadcn/UI.
* **Visualisation :** Recharts / Canvas HTML5 pour afficher le schéma tactique 2D du terrain et les timestamps cliquables.
* **Design System :** Dark mode par défaut (`#090d16` fond, `#111827` cartes, `#22c55e` vert émeraude accent).

### Backend & Orchestration
* **API :** Python 3.11+ avec **FastAPI** (Pydantic v2, SQLAlchemy asynchrone).
* **Base de données :** **PostgreSQL** (utilisateurs, clubs, matchs, diagnostics JSON, catalogue d'ateliers).
* **File d'attente (Queue) :** **Redis + Celery** (ou BullMQ) pour découpler l'upload web du traitement vidéo asynchrone.
* **Stockage Objet :** **Cloudflare R2** ou **MinIO** en local (compatible S3, zéro frais d'egress).

### Pipeline IA & Computer Vision (Worker GPU)
* **Extraction & Décodage :** `FFmpeg` (échantillonnage strict à **5 FPS**, redimensionnement 1280x720).
* **Détection & Tracking :** `Ultralytics YOLOv11s` (exporté en ONNX / TensorRT FP16) couplé à `ByteTrack` pour maintenir l'ID des joueurs entre les frames.
* **Géométrie :** `OpenCV` (`cv2.findHomography`, `cv2.perspectiveTransform`) pour passer de la perspective caméra grand-angle aux coordonnées métriques réelles du terrain.
* **Génération Prescriptive (LLM) :** SDK officiel **Google Gemini (`gemini-2.5-flash`)** ou OpenAI (`gpt-4o-mini`) avec **Structured Outputs (JSON Schema)** strict.

---

## 4. Structure du Monorepo à Initialiser

Crée l'arborescence suivante dès l'initialisation du projet :

```text
drillpulse/
├── docker-compose.yml          # PostgreSQL, Redis, MinIO (S3 local)
├── .env.example                # Variables d'environnement documentées
├── README.md
│
├── apps/
│   ├── web/                    # Frontend Next.js (App Router + Tailwind)
│   │   ├── src/app/            # Pages : Dashboard, Upload Match, Rapport & Ateliers
│   │   ├── src/components/     # TacticalPitch2D.tsx, DrillCard.tsx, VideoTimestamps.tsx
│   │   └── package.json
│   │
│   └── api/                    # Backend FastAPI
│       ├── app/
│       │   ├── main.py
│       │   ├── core/           # Config, DB session, S3 client
│       │   ├── models/         # SQLAlchemy (Club, Match, AnalysisReport, Drill)
│       │   ├── schemas/        # Pydantic schemas
│       │   ├── routers/        # /auth, /matches, /reports
│       │   └── tasks/          # Producteurs Celery
│       └── requirements.txt
│
└── workers/
    └── vision_pipeline/        # Worker asynchrone de traitement vidéo
        ├── worker.py           # Consommateur Celery
        ├── pipeline/
        │   ├── preprocessor.py # Découpage FFmpeg 5 FPS + filtrage temps morts
        │   ├── tracker.py      # Inférence YOLOv11 + ByteTrack
        │   ├── homography.py   # Calibration terrain & projection 2D (mètres)
        │   ├── metrics.py      # Calcul trous défensifs (>5m) & temps replacement
        │   └── prescriber.py   # Appel API LLM (JSON -> 3 fiches ateliers)
        ├── data/
        │   └── drills_kb.json  # Base de connaissances d'exercices rugby validés
        └── requirements.txt
```

---

## 5. Architecture des Données (Contrats JSON)

### A. Sortie du Pipeline Vision (`diagnostic_metrics.json`)
C'est **uniquement** ce fichier léger (~5 Ko) qui est transmis au LLM :

```json
{
  "match_id": "uuid-match-123",
  "effective_play_duration_sec": 2140,
  "metrics": {
    "defensive_line": {
      "avg_spacing_meters": 4.2,
      "critical_gaps_count": 14,
      "worst_gaps": [
        { "timestamp": "14:22", "gap_meters": 6.8, "zone": "22m_defensifs_centre" },
        { "timestamp": "38:05", "gap_meters": 6.1, "zone": "milieu_terrain_aile_gauche" }
      ],
      "desync_rushes_count": 9
    },
    "realignment_speed": {
      "avg_realignment_sec": 4.9,
      "target_benchmark_sec": 3.5,
      "slowest_phases": [
        { "timestamp": "27:10", "duration_sec": 7.4, "context": "apres_ruck_enchainement_3_temps" }
      ]
    }
  }
}
```

### B. Sortie du LLM (`training_prescription.json`)
Le LLM doit retourner un JSON strictement typé pour alimenter directement les composants UI :

```json
{
  "tactical_summary": "Votre rideau défensif affiche une bonne densité globale (4,2m), mais se fracture après le 3ème temps de jeu avec un temps de replacement moyen de 4,9s (contre 3,5s attendus) et 14 brèches critiques de plus de 6m dans l'axe.",
  "priority_focus": "Vitesse de replacement collectif et communication sur les extérieurs après point de fixation.",
  "prescribed_drills": [
    {
      "title": "Le Bouclier Mobile (Replacement sous fatigue)",
      "duration_min": 20,
      "objective": "Réduire le temps de reformation de la ligne sous les 3,5 secondes après un ruck.",
      "setup": "Terrain 30m x 25m, 8 défenseurs contre 10 attaquants avec 2 boucliers de percussion.",
      "instructions": "Au coup de sifflet, 2 défenseurs plaquent le bouclier au sol, les 6 autres doivent reculer derrière la ligne de hors-jeu et annoncer leur numéro avant la passe.",
      "key_coaching_points": ["Communication verbale immédiate (intérieur vers extérieur)", "Course de replacement en reculant sans tourner le dos au ballon"]
    }
  ]
}
```

---

## 6. Plan d'Exécution Étape par Étape pour Antigravity

Suis scrupuleusement cet ordre d'implémentation pour livrer un MVP fonctionnel et testable rapidement :

### Étape 1 : Infrastructure & Squelette Backend
1. Générer le `docker-compose.yml` avec **PostgreSQL 16**, **Redis 7**, et **MinIO** (avec création automatique du bucket `drillpulse-videos`).
2. Initialiser l'application **FastAPI** dans `apps/api` avec les modèles SQLAlchemy (`Match`, `AnalysisReport`) et les endpoints :
   * `POST /api/matches/upload` (génère une URL présignée S3/MinIO ou reçoit le fichier et crée une entrée en base avec statut `PENDING`).
   * `GET /api/matches/{id}` (retourne l'état d'avancement : `PENDING` -> `PROCESSING` -> `COMPLETED` + le rapport complet).
   * `POST /api/matches/{id}/demo` (endpoint critique permettant de lancer une simulation complète sur une vidéo de test sans attendre un upload lourd).

### Étape 2 : Pipeline Computer Vision (`workers/vision_pipeline`)
1. Implémenter `preprocessor.py` : utilisation de `ffmpeg-python` pour extraire les frames à **5 FPS** et filtrer les séquences statiques (temps morts) via différence d'histogrammes / mouvement optique global.
2. Implémenter `tracker.py` : chargement de `yolo11s.pt` avec tracking `ByteTrack` configuré sur la classe `person` (ID 0 COCO) + clustering couleur basique (K-Means sur le torse des bounding boxes) pour séparer Équipe A / Équipe B / Arbitre.
3. Implémenter `homography.py` : module de transformation projective permettant de convertir les coordonnées $(x, y)$ en pixels de la base des joueurs en coordonnées $(X, Y)$ en mètres sur un plan 2D ($100 \times 70$). Prévoir un mode de calibration par 4 points de référence (coins des 22m / ligne médiane).
4. Implémenter `metrics.py` : algorithme géométrique calculant les distances euclidiennes entre défenseurs adjacents de la première ligne et mesurant le delta temporel de reformation après regroupement.

### Étape 3 : Module Prescripteur LLM (`prescriber.py`)
1. Créer la base de connaissances `data/drills_kb.json` contenant 12 exercices de rugby catégorisés par problème tactique (espacement, montée inversée, replacement lent, jeu au pied).
2. Implémenter l'appel API LLM en utilisant du RAG léger (injection des exercices pertinents de `drills_kb.json` + `diagnostic_metrics.json` dans le prompt système) avec validation Pydantic du JSON de sortie.
3. Ajouter un **fallback déterministe local** : si l'API LLM est indisponible ou dépasse le timeout, sélectionner automatiquement les 3 fiches correspondantes dans `drills_kb.json` via des règles `if/else` sur les seuils métriques.

### Étape 4 : Interface Coach (`apps/web`)
1. Créer la page d'accueil / Dashboard listant les matchs analysés et un bouton **"Importer un match Veo"** (lien ou MP4) + un bouton **"Tester avec un match démo"**.
2. Créer la vue **Rapport Tactique (`/matches/[id]`)** comprenant :
   * En-tête avec le résumé exécutif généré par l'IA et les 2 KPIs majeurs (Espacement moyen & Temps de replacement).
   * Un composant visuel **Terrain 2D interactif** affichant les séquences critiques détectées avec timestamps cliquables.
   * Les **3 cartes d'ateliers d'entraînement** imprimables / exportables en PDF pour le terrain le mardi soir.

---

## 7. Règles de Qualité & Contraintes Strictes

* **Mode Dégradé / CPU Local :** Le code du worker vision doit détecter automatiquement la présence de CUDA (`torch.cuda.is_available()`). S'il tourne sur CPU en local lors du développement, il doit basculer proprement sur CPU sans crasher et permettre de tester le pipeline sur un extrait court de 30 secondes.
* **Zéro fuite de coûts :** Ne jamais stocker de vidéos intermédiaires non compressées. Nettoyer le dossier `/tmp/frames_{match_id}` dès que `diagnostic_metrics.json` est généré.
* **Code propre & Typé :** Typage strict Python (`mypy` / annotations de types partout) et TypeScript strict côté Next.js.