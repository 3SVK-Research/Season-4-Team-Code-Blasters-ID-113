# NearMiss Atlas — Demo Walkthrough

Suggested 3–5 minute screen recording flow. Capture each step with real output — do not stage or fake results.

## 1. Landing (0:00–0:30)
- Open `http://localhost:3000` (or deployed URL).
- Show tagline, problem/solution section, pipeline walkthrough, measurement caveats.

## 2. Built-in sample scene (0:30–1:30)
- Go to **Video Analysis** → select a built-in Indian road sample scene (e.g., "Pedestrian Crossing & Approaching Motorcycle").
- Show real COCO-SSD detections: bounding boxes, class labels, tracking IDs.
- Draw/select a polygon conflict zone if demonstrating zone filtering.
- Show detected conflict events with risk badges and plain-language reasons.

## 3. Video upload (1:30–2:30)
- Upload a short MP4/WebM clip (≤ 1 min recommended for demo).
- Show frame-by-frame processing, annotated playback, and downloadable WebM output.

## 4. Live webcam (2:30–3:15) *(optional — needs camera permission)*
- Start live mode; walk a hand/object through frame to show tracking + alert, or point camera at a screen playing road footage.

## 5. Dashboards & reports (3:15–4:30)
- **Dashboard:** totals, risk distribution chart, recent jobs/events.
- **Conflict Events:** filters (risk/type/zone/search), open an event → JPEG evidence snapshot + TTC/PET notes.
- **Heatmap:** switch reference frame, show risk heatmap + zone stats.
- **Reports:** export CSV and PDF; show the monocular-camera disclaimer inside the report.

## 6. Persistence (4:30–5:00)
- Restart the server (`Ctrl+C`, `npm start`) and show data persists in `data/nearmiss_atlas.sqlite`.

## Recording checklist
- [ ] Real detections visible (no static/mock screens)
- [ ] Event `reason` strings readable
- [ ] CSV + PDF exports opened on camera
- [ ] Limitations slide/voiceover mentioned (uncalibrated image-plane metrics)

**Demo video link:** *(add YouTube/unlisted link here after recording)*
