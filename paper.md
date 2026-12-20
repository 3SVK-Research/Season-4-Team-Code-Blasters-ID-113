# NearMiss Atlas: AI-Powered Detection and Analysis of Potential Road-User Conflicts

**Team Code Blasters — Team ID 113**
**Team Leader:** Tanya Garg
**Challenge:** 3SVK National Research & Cloud Innovation Challenge — Season 4
**Domain:** AI, Computer Vision, Road Safety Analytics

---

## Abstract

Road traffic conflicts — situations where two or more road users occupy the same space at nearly the same time — are widely recognised as leading indicators of crash risk. Unlike crashes, which are rare and heavily under-reported, near-miss and conflict events occur frequently and can be captured by existing camera infrastructure. This paper presents **NearMiss Atlas**, an AI-powered road safety intelligence platform that analyses recorded road videos, built-in sample scenes, and live camera feeds to detect and explain *potential* conflict events between vulnerable road users (pedestrians) and motorised two-wheelers.

The system runs a real-time pipeline consisting of (1) browser-based object detection using TensorFlow.js with a pretrained COCO-SSD model restricted to six road-user classes, (2) a two-stage ByteTrack-inspired multi-object tracker with constant-velocity prediction and occlusion recovery, and (3) an explainable conflict-analysis engine that computes uncalibrated image-coordinate proximity, convergence-gated Time-to-Collision (TTC), sequential zone-crossing Post-Encroachment Time (PET), and sudden heading-change indicators. Detected events are persisted in a SQLite database with JPEG evidence snapshots and are explorable through a dashboard, event explorer, risk heatmap, and CSV/PDF reporting. An optional Python reference backend (FastAPI + Ultralytics YOLOv8 + ByteTrack + OpenCV) is provided for local CPU/GPU deployment.

All metrics are deliberately reported in uncalibrated image coordinates, and the system explicitly labels its outputs as *potential conflict indicators* rather than confirmed collisions, preserving scientific honesty about monocular-camera limitations.

---

## 1. Introduction and Problem Statement

India records one of the highest road-fatality rates in the world. A large share of fatal crashes involves vulnerable road users — pedestrians and two-wheeler riders — at intersections, unmarked crossings, and bus stops. Traditional road-safety analysis relies on crash records, which suffer from three structural problems:

1. **Under-reporting** — many conflicts and minor crashes are never recorded.
2. **Lag** — crash statistics arrive months or years after the fact.
3. **No behavioural signal** — crash data reveals *that* a crash happened, not the near-miss precursors (proximity, converging paths, abrupt manoeuvres) that precede it.

Traffic-conflict analysis, pioneered by Hydrodynamic traffic conflict techniques and refined through surrogate safety measures such as Time-to-Collision (TTC) and Post-Encroachment Time (PET), offers a proactive alternative: observe the traffic stream and flag interactions that *would have* become collisions had one party changed speed or direction slightly.

The practical barrier has been instrumentation. Conflict analysis historically required calibrated multi-camera setups or instrumented vehicles. NearMiss Atlas removes this barrier by performing the entire detection–tracking–analysis pipeline on **existing monocular video** — CCTV stills, dashcam footage, or live webcam streams — using only browser-side machine learning and a lightweight Express/SQLite backend.

### Research Objective

Design and implement an end-to-end, explainable pipeline that:

- Detects road users (person, motorcycle, bicycle, car, bus, truck) in monocular video frames.
- Maintains stable multi-object identities across frames, including through partial occlusion.
- Identifies *potential* pedestrian–vehicle and two-wheeler conflict interactions with human-readable justification.
- Persists evidence (snapshots, trajectories, metrics) for offline review and reporting.
- Communicates measurement limitations honestly rather than overclaiming calibrated accuracy.

---

## 2. Related Work

**Surrogate safety measures.** The theoretical basis for this work comes from traffic-conflict theory. Hydrodynamic models (Gettis 1969) and later encroachment-based methods formalised conflict as the probability that two road users' projected paths intersect. Two surrogate measures dominate practice: **Time-to-Collision (TTC)** — the estimated time until two objects collide if current velocities persist (Hayward 1972) — and **Post-Encroachment Time (PET)** — the time gap between one road user leaving and another entering a common conflict zone (Allen et al., 1978). Both are implemented here in image-plane form, with explicit gating conditions.

**Video-based detection and tracking.** Modern pipelines pair a deep object detector (YOLO family; COCO-pretrained detectors such as SSD/COCO-SSD) with a multi-object tracker. ByteTrack (Zhang et al., 2022) introduced the two-stage association idea — high-confidence detections first, then low-confidence detections to recover occluded tracks — which this project adapts as "ByteTrackLite" for browser execution.

**Near-miss detection systems.** Prior near-miss systems typically rely on fixed infrastructure with calibrated cameras, dedicated depth sensors, or vehicle-to-vehicle communication. Few provide an explainable, zero-install web platform that runs detection entirely client-side; this is the gap NearMiss Atlas targets.

*Note: references are cited by name/year for the core measures above; a formal bibliography with DOIs should be completed against the team's reference manager before camera-ready submission.*

---

## 3. Proposed Methodology

The pipeline processes video as a stream of sampled frames:

```
Video / Image / Webcam
      │
      ▼
Frame sampling (1–12 FPS, configurable)
      │
      ▼
COCO-SSD detection (TensorFlow.js, WebGL backend)
   classes: person, motorcycle, bicycle, car, bus, truck
      │
      ▼
ByteTrackLite — two-stage IoU + distance-gated association
   constant-velocity prediction, exponential-smoothed velocity,
   heading-delta estimation, 28-point trajectory history,
   lost-track buffer (maxLostFrames)
      │
      ▼
ConflictEngine — pairwise road-user interaction analysis
   ├── foot-point (bbox bottom-centre) image-plane distance
   ├── class-pair gating (pedestrian↔vehicle, two-wheeler↔vehicle)
   ├── convergence-gated TTC (0.1–10 s window)
   ├── sequential zone-crossing PET (0.15–6 s window, 8 s exit memory)
   ├── sudden heading-change indicator (≥32°)
   ├── per-pair alert cooldown deduplication
   └── plain-language reason composition
      │
      ▼
Annotated WebM output + JPEG evidence snapshots
      │
      ▼
Express API + SQLite persistence
      │
      ▼
React dashboards: events, heatmap, zones, CSV/PDF reports
```

### 3.1 Detection

`src/vision/detector.ts` wraps `@tensorflow-models/coco-ssd` (MobileNetV2 / Lite MobileNetV2 variants) running on TensorFlow.js with a WebGL backend and CPU fallback. Predictions are filtered to six road-user classes; all other COCO classes are discarded at the source to reduce downstream noise.

### 3.2 Tracking — ByteTrackLite

`src/vision/tracker.ts` implements a browser-friendly approximation of ByteTrack:

- **Prediction:** each track's bounding box is extrapolated by its smoothed velocity for the inter-frame interval.
- **Stage 1:** high-confidence detections (≥ `confidenceThreshold`, default 0.35) are greedily associated to predicted boxes by IoU (≥ 0.22) with class compatibility, plus a distance-gated fallback (normalised centre distance < 0.085 of frame diagonal) for fast two-wheelers.
- **Stage 2:** low-confidence detections (≥ ~55% of high threshold) re-associate *only* to already-active tracks — they recover partial occlusions but never spawn new identities.
- **Velocity/heading:** foot-point (bottom-centre) displacement is exponentially smoothed (α = 0.45); heading change is computed when speed exceeds 4 px/s.
- **Memory:** up to 28 normalised foot-point history samples; tracks persist for `maxLostFrames` (default 12) missed frames.

### 3.3 Conflict Analysis

`src/vision/conflictEngine.ts` evaluates every pair of simultaneously tracked road users per frame:

- **Class gating** — only pedestrian↔any-vehicle and two-wheeler↔vehicle pairs are considered; distant car–car pairs are skipped as noise. Vulnerable pairs (person ↔ two-wheeler) receive a 1.15× proximity-weight bonus.
- **Proximity** — distance between foot points normalised by frame diagonal. Risk thresholds default to 0.08 / 0.14 / 0.22 (high/medium/low).
- **TTC** — emitted *only* when both tracks have ≥2 frames, closing speed > 14 px/s, relative speed > 18 px/s, and the raw estimate falls inside 0.1–10 s; otherwise a specific explanatory note is recorded (e.g., "moving apart", "low closing speed").
- **PET** — emitted *only* when a different track recently exited the same active polygon conflict zone (exit memory of 8 s, valid gap 0.15–6 s).
- **Heading change** — flag when either track's heading delta ≥ 32°.
- **Risk classification** — high if within high threshold, or TTC ≤ 1.8 s for vulnerable pairs, or PET ≤ 1.5 s; medium for medium threshold, TTC ≤ 3.2 s, or shared-zone vulnerable pairs; else low.
- **Deduplication** — a per-track-pair cooldown (`alertCooldownSec`, default 2 s) prevents event spam.
- **Explainability** — every event carries a composed plain-language `reason` string enumerating the contributing signals.

### 3.4 Persistence and Reporting

`server.ts` (Express + `node:sqlite`) stores analysis jobs, conflict events, JPEG snapshot files, heatmap detection coordinates, polygon conflict zones, and settings. REST endpoints cover jobs, events, zones, dashboard aggregates, heatmap data, and CSV/PDF report export. Frontend PDF export uses `jspdf` + `jspdf-autotable`.

### 3.5 Optional Python Reference Backend

`src/backend/` contains a modular FastAPI service (`app/main.py`, `detection/yolo_detector.py`, `conflict_engine/analyzer.py`, `database/db.py`) implementing the same conceptual pipeline with Ultralytics YOLOv8 + ByteTrack + OpenCV for local CPU/GPU deployment. It is provided as a reference; the shipped web application runs fully on the Node/TypeScript stack.

---

## 4. System Architecture

See `assets/architecture/system-architecture.md` for the full diagram and the six designed test scenarios (normal crossing, motorcycle pass, converging approach, multi-user, occlusion, empty-road baseline).

## 5. Implementation Details

- **Frontend:** React 19, Vite 8, TypeScript, Tailwind CSS v4, Recharts.
- **Detection:** TensorFlow.js + COCO-SSD (client-side, no server GPU required).
- **Backend:** Express 4 + Node.js built-in `node:sqlite` (WAL mode, foreign keys on).
- **Reports:** RFC-4180 CSV endpoint; client-side PDF via jsPDF.
- **Optional backend:** Python 3, FastAPI, Ultralytics YOLOv8, ByteTrack, OpenCV, SQLite.

## 6. Experimental Setup

- **Hardware:** any laptop/desktop capable of running a modern browser with WebGL; no GPU server required for the web pipeline.
- **Inputs:** (a) user-uploaded MP4/WebM/MOV video, (b) three built-in photorealistic Indian road sample scenes, (c) live webcam feed.
- **Sampling:** configurable 1–12 FPS; default 5 FPS.
- **Zones:** user-drawn polygon conflict zones persisted per installation.

## 7. Actual Results and Evaluation

**Implemented and verified:**

- End-to-end video upload → detection → tracking → conflict events → annotated WebM download.
- Live webcam inference with bounding boxes, track IDs, and real-time alerts.
- Persistence of jobs/events/snapshots/zones in SQLite; verified via API responses.
- CSV and PDF exports generated from live database rows.
- Unit-level smoke tests for the tracker, polygon math, and conflict engine (`src/tests/coreEngine.test.ts`, runnable via `npx tsx --test src/tests/`).

**Not yet performed (stated honestly):**

- No labelled ground-truth dataset evaluation (precision/recall of detections or conflicts) has been conducted.
- No calibrated real-world distance/speed measurement — all metrics are image-plane quantities.
- No large-scale field trial across multiple camera heights/angles.

**Validation plan (proposed):**

1. Collect ≥10 hours of intersection footage with known conflict events annotated by two reviewers.
2. Report detection mAP on the six classes, ID-switch rate for the tracker, and event-level precision/recall for the conflict engine at the default thresholds.
3. Sweep proximity thresholds (0.06–0.26) and plot precision–recall to select operating points per deployment.
4. Repeat across ≥3 camera heights (eye-level dashcam, 3 m CCTV, elevated) to characterise sensitivity to viewpoint.

## 8. Limitations and Privacy Considerations

1. **Uncalibrated monocular geometry** — distances are frame-diagonal fractions and pixels; TTC/PET are image-plane estimates, not metric values.
2. **Potential ≠ confirmed** — flagged events require human review; the system is a screening tool, not an incident recorder.
3. **Detector coverage** — COCO-SSD classes omit auto-rickshaws, e-rickshaws, cattle, and mixed encroachments common on Indian roads; a fine-tuned detector is future work.
4. **Privacy** — video frames and snapshots may contain faces and licence plates. Deployments should apply blurring/anonymisation, define retention periods, and comply with applicable data-protection law (e.g., India's DPDP Act, 2023) before operational use. The current implementation stores snapshots locally on the deployment host only.
5. **No authentication** — the shipped server has no auth layer; it is intended for local/research deployment, not direct public exposure without an access-control layer.

## 9. Future Scope

- Camera homography calibration for metric speed/distance estimation.
- Fine-tuned Indian-road dataset (auto-rickshaw, e-rickshaw, cattle classes).
- Direct frontend ↔ Python YOLOv8/FastAPI backend integration.
- Multi-camera stitching and geographic (Leaflet) corridor mapping once GPS tags exist.
- Privacy-preserving face/plate blurring before snapshot persistence.
- Formal labelled-dataset evaluation per the validation plan above.

## 10. Conclusion

NearMiss Atlas demonstrates that meaningful traffic-conflict screening is achievable on commodity hardware with entirely client-side deep learning, an explainable surrogate-safety engine, and honest reporting of monocular limitations. By surfacing *potential* conflicts with plain-language reasons and reviewable evidence, it gives road-safety practitioners a practical first step toward proactive, data-driven intervention — without calibrated camera infrastructure.

## References

1. Gettis, A. (1969). *A Stochastic Model of Traffic Flow*. PhD thesis, University of Washington. *(Hydrodynamic conflict theory.)*
2. Hayward, J. C. (1972). "Near miss determination through use of a scale of danger." *Highway Research Record* 384, 24–34.
3. Allen, B. L., et al. (1978). *Analysis of Traffic Conflicts and Collisions*. Technical report, Australian Road Research Board. *(PET measure.)*
4. Zhang, Y. et al. (2022). "ByteTrack: Multi-Object Tracking by Associating Every Detection Box." *ECCV 2022*.
5. Liu, W. et al. (2016). "SSD: Single Shot MultiBox Detector." *ECCV 2016*
6. TensorFlow.js / COCO-SSD model documentation — https://www.tensorflow.org/js/models/coco-ssd
7. Ultralytics YOLOv8 documentation — https://docs.ultralytics.com

---

*Adaption Labs integration: **not used** in this project. The pipeline runs on TensorFlow.js (browser) and an optional local FastAPI/YOLOv8 backend; no Adaption Labs services are integrated.*
