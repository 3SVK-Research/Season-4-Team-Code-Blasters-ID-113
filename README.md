# NearMiss Atlas

**Detect the danger before the crash.**

NearMiss Atlas is an AI-powered road safety intelligence platform that analyses recorded road videos, built-in sample scenes, and live camera feeds to surface *potential* conflict events between pedestrians and two-wheelers — with explainable risk scoring, evidence snapshots, and exportable reports.

> **3SVK National Research & Cloud Innovation Challenge — Season 4**
> **Team:** Code Blasters (ID 113) · **Team Leader:** Tanya Garg

---

## Problem

Road crashes are rare and under-reported, but **traffic conflicts** — moments where road users nearly collide — happen constantly and are leading indicators of crash risk. NearMiss Atlas watches ordinary monocular video (CCTV stills, dashcam footage, webcam streams) and flags these precursors automatically, so practitioners can review *where* and *why* risky interactions occur instead of waiting for crash reports.

## Solution

A fully client-side computer-vision pipeline plus a lightweight persistence backend:

```
Video / Sample Scene / Webcam
        │
        ▼
COCO-SSD detection (TensorFlow.js, browser)
  classes: person · motorcycle · bicycle · car · bus · truck
        │
        ▼
ByteTrackLite tracker (IoU + velocity prediction + occlusion recovery)
        │
        ▼
Explainable Conflict Engine
  proximity · gated TTC · gated PET · heading-change · cooldown dedup
        │
        ▼
Express + SQLite → Dashboard · Events · Heatmap · Zones · CSV/PDF reports
```

## Features & Implementation Status

| Feature | Status |
|---|---|
| MP4/WebM/MOV upload → annotated WebM download | ✅ Implemented |
| Live webcam analysis with real-time alerts | ✅ Implemented |
| 3 built-in Indian road sample scenes | ✅ Implemented |
| Explainable conflict events (reason strings, TTC/PET notes) | ✅ Implemented |
| Risk heatmap + polygon conflict-zone editor | ✅ Implemented |
| CSV + PDF report export | ✅ Implemented |
| SQLite persistence (jobs, events, snapshots, zones) | ✅ Implemented |
| Optional Python backend (FastAPI + YOLOv8 + ByteTrack + OpenCV) | ✅ Reference implementation in `src/backend/` |
| Calibrated metric distance/speed | ❌ Not implemented (image-plane metrics only — see Limitations) |
| Labelled-dataset accuracy evaluation | ❌ Validation plan documented in `paper.md` |

## Technology Stack

- **Frontend:** React 19 · Vite 8 · TypeScript · Tailwind CSS v4 · Recharts · jsPDF
- **Detection:** TensorFlow.js + pretrained COCO-SSD (WebGL backend, CPU fallback)
- **Tracking:** custom two-stage ByteTrack-inspired tracker (`src/vision/tracker.ts`)
- **Conflict engine:** explainable rule+kinematics engine (`src/vision/conflictEngine.ts`)
- **Backend:** Express 4 · Node.js `node:sqlite` (WAL)
- **Optional backend:** Python · FastAPI · Ultralytics YOLOv8 · ByteTrack · OpenCV
- **Adaption Labs:** **not integrated** (stated explicitly per submission rules)

## Repository Structure

```
Season-4-Team-Code-Blasters-ID-113/
├── README.md                  # this file
├── LICENSE                    # official 3SVK repository licence (preserved)
├── paper.md                   # research paper
├── .gitignore
├── .env.example
├── index.html                 # Vite entry
├── package.json / package-lock.json / bun.lock
├── tsconfig.json · vite.config.ts · postcss.config.mjs
├── server.ts                  # Express API + SQLite + static hosting
├── src/                       # React frontend + vision pipeline
│   ├── App.tsx · main.tsx · index.css
│   ├── pages/                 # Landing, Dashboard, Video Analysis,
│   │                          #   Heatmap, Conflict Events, Reports, Settings
│   ├── vision/                # detector · tracker · conflictEngine ·
│   │                          #   videoProcessor · overlayRenderer
│   ├── services/              # API client · PDF exporter
│   ├── components/ · layouts/ · data/ · types/
│   ├── assets/images/         # sample scenes & hero image
│   ├── backend/               # optional Python FastAPI + YOLOv8 backend
│   └── tests/                 # node:test smoke tests (npx tsx --test src/tests/)
└── assets/
    ├── architecture/          # system-architecture.md
    ├── screenshots/           # real captures from the live deployment
    └── results/               # evaluation notes & validation plan
```

> **Structure note:** the web app keeps the standard Vite layout (`src/` at repo root) so all imports and build commands work unchanged. The optional Python backend lives at `src/backend/`. Tests live at `src/tests/`.

## Installation & Run

### Web application (recommended — no Python needed)

```bash
npm install
npm run dev
# opens on http://localhost:3000
```

Production build:

```bash
npm run build
NODE_ENV=production npm start   # Linux/Mac
# Windows PowerShell: $env:NODE_ENV="production"; npm start
```

Requires **Node.js ≥ 22.5** (uses built-in `node:sqlite`). `npm start` runs `node server.ts` — Node ≥ 22.18 runs TypeScript natively; otherwise use `npx tsx server.ts`.

### Optional Python reference backend

```bash
cd src/backend
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## Environment Variables

See `.env.example`:

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Optional Gemini integration (not required for core CV pipeline) |
| `APP_URL` | Public URL of deployment (self-referential links) |
| `PORT` | Server port (default `3000`) |
| `NODE_ENV` | Set `production` to serve the built `dist/` bundle |

**Never commit `.env` or real API keys** — `.gitignore` excludes them.

## Testing

```bash
# Unit smoke tests for tracker / polygon math / conflict engine
npx tsx --test src/tests/

# Type check
npm run lint        # tsc --noEmit
```

Manual scenario checklist (see `assets/architecture/system-architecture.md`): normal crossing, motorcycle pass, converging approach, multi-user occlusion, empty-road baseline.

## Sample Video Sources & Licence

- **Built-in scenes:** three photorealistic Indian-road images ship in `src/assets/images/` (generated for this project, all rights reserved to the team).
- **User uploads:** any MP4/WebM/MOV the reviewer supplies; the platform does not redistribute footage.
- **Recommended public sources for demo:** BDD100K, Cityscapes, or UA-DETRAC clips (each under its own research licence — verify terms before redistribution).

## Screenshots

Real captures from the live deployment (https://nearmiss-atlas-ai-powered-road-safety.onrender.com/):

![Landing page](assets/screenshots/landing-page.png)
![Dashboard](assets/screenshots/dashboard.png)
![Video Analysis](assets/screenshots/video-analysis.png)
![Conflict Events](assets/screenshots/conflict-events.png)
![Risk Heatmap](assets/screenshots/heatmap.png)
![Reports](assets/screenshots/reports.png)
![Settings](assets/screenshots/settings.png)

## Demo

Demo video link: *(to be added — placeholder)*.

## Known Limitations

1. **Uncalibrated monocular video** — distances are frame-diagonal fractions/pixels; TTC and PET are image-plane estimates, not metres or km/h.
2. **Potential conflicts, not confirmed incidents** — every event requires human review of the stored JPEG snapshot.
3. **COCO-SSD class coverage** — auto-rickshaws, e-rickshaws, cattle and mixed encroachments are not detected; fine-tuning is future work.
4. **No authentication** — intended for local/research deployment; add an access-control layer before public exposure.
5. **Privacy** — snapshots may contain faces/plates; apply blurring and define retention policy for operational use.

## Future Scope

Homography calibration for metric measurements · Indian-road fine-tuned detector · frontend↔Python backend integration · multi-camera stitching + geographic maps · privacy-preserving anonymisation · labelled-dataset evaluation (plan in `paper.md`).

## Team

**Code Blasters — ID 113**
Team Leader: Tanya Garg — [GitHub](https://github.com/Tanya-garg10)

## License

This repository's licence is the official **3SVK Season 4 workspace licence** (see `LICENSE`, preserved unchanged). Project source code is provided for the challenge submission under that licence.
