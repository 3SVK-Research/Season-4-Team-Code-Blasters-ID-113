# Evaluation Notes & Validation Plan

## Current status (honest)

No formal labelled-dataset evaluation has been performed yet. What exists today:

| Check | Status | Evidence |
|---|---|---|
| End-to-end pipeline runs on real video/images | ✅ Verified manually | Video upload → WebM output; sample scenes → live detections |
| Persistence works | ✅ Verified via API | `data/nearmiss_atlas.sqlite` stores jobs/events/snapshots |
| CSV + PDF export | ✅ Verified | Generated from live DB rows |
| Unit smoke tests | ✅ `src/tests/coreEngine.test.ts` | `npx tsx --test src/tests/` |
| Labelled ground-truth evaluation | ❌ Not done | — |
| Calibrated metric accuracy | ❌ Not applicable | System reports image-plane metrics only |

## Validation plan (proposed)

1. **Dataset:** ≥10 h of intersection footage (dashcam + CCTV mix); two annotators label conflict events independently; compute inter-annotator agreement (Cohen's κ).
2. **Detection:** per-class precision/recall for the six COCO-SSD classes on the collected footage.
3. **Tracking:** ID-switch count and mostly-lost rate per minute of footage.
4. **Conflict engine:** event-level precision/recall vs. annotator labels at default thresholds; sweep `low/medium/highRiskDistanceNorm` (0.06–0.26) for a precision–recall curve.
5. **Viewpoint sensitivity:** repeat at three camera heights (eye-level dashcam, ~3 m CCTV, elevated).
6. **Report:** confusion matrix + per-scenario breakdown; publish raw counts, not just percentages.

## Placeholder for results

`results/evaluation-table.md` will contain the quantitative table once the validation plan is executed. No numbers are fabricated in this submission.
