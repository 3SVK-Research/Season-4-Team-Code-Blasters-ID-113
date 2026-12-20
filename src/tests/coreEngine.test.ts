import test from 'node:test';
import assert from 'node:assert/strict';

import { ByteTrackLite, pointInPolygon } from '../vision/tracker';
import { ConflictEngine } from '../vision/conflictEngine';
import { DEFAULT_SETTINGS } from '../types/atlas';
import type { ConflictZone, DetectionBox, TrackedObject } from '../types/atlas';

const FRAME_W = 640;
const FRAME_H = 480;

function makeDetection(partial: Partial<DetectionBox>): DetectionBox {
  return { x: 0, y: 0, w: 40, h: 80, className: 'person', confidence: 0.9, ...partial };
}

function makeTrack(partial: Partial<TrackedObject>): TrackedObject {
  return {
    trackId: 1,
    className: 'person',
    confidence: 0.9,
    bbox: { x: 100, y: 300, w: 40, h: 80 },
    center: { x: 120, y: 340 },
    centerNorm: { x: 0.1875, y: 0.708 },
    footPoint: { x: 120, y: 380 },
    footPointNorm: { x: 0.1875, y: 0.79 },
    velocityPx: { vx: 0, vy: 0 },
    speedNormPerSec: 0,
    headingRad: 0,
    prevHeadingRad: null,
    headingDeltaDeg: 0,
    framesSeen: 3,
    framesLost: 0,
    lastSeenSec: 1.0,
    history: [],
    zoneIds: [],
    ...partial,
  };
}

test('pointInPolygon: point inside square returns true, outside returns false', () => {
  const square = [
    { x: 0.1, y: 0.1 },
    { x: 0.9, y: 0.1 },
    { x: 0.9, y: 0.9 },
    { x: 0.1, y: 0.9 },
  ];
  assert.equal(pointInPolygon({ x: 0.5, y: 0.5 }, square), true);
  assert.equal(pointInPolygon({ x: 0.05, y: 0.05 }, square), false);
  assert.equal(pointInPolygon({ x: 0.5, y: 0.5 }, square.slice(0, 2)), false);
});

test('ByteTrackLite: stable track ID across consecutive frames', () => {
  const tracker = new ByteTrackLite();
  const opts = {
    highThresh: 0.4,
    maxLostFrames: 5,
    zones: [] as ConflictZone[],
  };

  const f1 = tracker.update([makeDetection({ x: 100, y: 300 })], 0.0, FRAME_W, FRAME_H, opts);
  const f2 = tracker.update([makeDetection({ x: 122, y: 298 })], 0.2, FRAME_W, FRAME_H, opts);
  const f3 = tracker.update([makeDetection({ x: 144, y: 296 })], 0.4, FRAME_W, FRAME_H, opts);

  assert.equal(f1.length, 1);
  assert.equal(f2.length, 1);
  assert.equal(f3.length, 1);
  assert.equal(f1[0].trackId, f2[0].trackId);
  assert.equal(f2[0].trackId, f3[0].trackId);
});

test('ByteTrackLite: low-confidence detection does not spawn a new track', () => {
  const tracker = new ByteTrackLite();
  const opts = {
    highThresh: 0.4,
    maxLostFrames: 5,
    zones: [] as ConflictZone[],
  };

  tracker.update([makeDetection({ x: 100, y: 300, confidence: 0.9 })], 0.0, FRAME_W, FRAME_H, opts);
  const second = tracker.update(
    [makeDetection({ x: 400, y: 300, confidence: 0.2 })],
    0.2,
    FRAME_W,
    FRAME_H,
    opts
  );
  assert.equal(second.length, 0);
});

test('ConflictEngine: close pedestrian + motorcycle pair emits an explainable event', () => {
  const engine = new ConflictEngine();
  engine.reset();

  const ped = makeTrack({
    trackId: 1,
    className: 'person',
    footPoint: { x: 300, y: 380 },
    footPointNorm: { x: 300 / FRAME_W, y: 380 / FRAME_H },
    velocityPx: { vx: 0, vy: 0 },
  });
  const bike = makeTrack({
    trackId: 2,
    className: 'motorcycle',
    footPoint: { x: 340, y: 382 },
    footPointNorm: { x: 340 / FRAME_W, y: 382 / FRAME_H },
    velocityPx: { vx: -60, vy: 0 },
  });

  const { events } = engine.analyzeFrame(
    [ped, bike],
    [],
    DEFAULT_SETTINGS,
    'job-test',
    1.0,
    FRAME_W,
    FRAME_H
  );

  assert.equal(events.length, 1);
  assert.equal(events[0].primaryTrackId, 1);
  assert.equal(events[0].secondaryTrackId, 2);
  assert.ok(['low', 'medium', 'high'].includes(events[0].riskLevel));
  assert.ok(events[0].reason.length > 0);
  assert.equal(events[0].minDistancePx, 40);
});

test('ConflictEngine: distant car-car pair is ignored', () => {
  const engine = new ConflictEngine();
  engine.reset();

  const carA = makeTrack({
    trackId: 1,
    className: 'car',
    footPoint: { x: 100, y: 380 },
    footPointNorm: { x: 100 / FRAME_W, y: 380 / FRAME_H },
  });
  const carB = makeTrack({
    trackId: 2,
    className: 'car',
    footPoint: { x: 600, y: 380 },
    footPointNorm: { x: 600 / FRAME_W, y: 380 / FRAME_H },
  });

  const { events } = engine.analyzeFrame(
    [carA, carB],
    [],
    DEFAULT_SETTINGS,
    'job-test',
    1.0,
    FRAME_W,
    FRAME_H
  );
  assert.equal(events.length, 0);
});
