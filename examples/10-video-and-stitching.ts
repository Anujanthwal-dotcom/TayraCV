import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import cv, {
  CAP_PROP_FRAME_COUNT,
  CV_8UC3,
  FILLED,
  Mat,
  STITCHER_PANORAMA,
  TM_CCOEFF_NORMED,
  VideoCapture,
  VideoWriter,
} from '../dist/index.js';

// 10. VideoWriter + VideoCapture round-trip, matchTemplate tracking, Stitcher, Highgui check
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tayracv-ex10-'));
const aviPath = path.join(tmpDir, 'motion.avi');

try {
  const writer = new VideoWriter(aviPath, VideoWriter.fourcc('MJPG'), 15, [96, 64]);
  assert.equal(writer.isOpened(), true);

  for (let i = 0; i < 4; i++) {
    const frame = Mat.zeros(64, 96, CV_8UC3);
    frame.rectangle([10 + i * 12, 20, 16, 16], [0, 200, 255], FILLED);
    await writer.writeAsync(frame);
    frame.release();
  }
  writer.release();

  const cap = new VideoCapture(aviPath);
  assert.equal(cap.isOpened(), true);
  assert.equal(cap.get(CAP_PROP_FRAME_COUNT), 4);

  const [ok1, frame1]: [boolean, Mat | null] = cap.read();
  assert.equal(ok1, true);
  assert.ok(frame1 !== null);

  const templ = frame1.roi([6, 16, 24, 24]).clone();
  const [ok2, frame2] = await cap.readAsync();
  assert.equal(ok2, true);
  assert.ok(frame2 !== null);

  const scoreMap = await cv.matchTemplateAsync(frame2, templ, TM_CCOEFF_NORMED);
  const [, maxVal, , maxLoc] = scoreMap.minMaxLoc();
  assert.ok(maxVal > 0.9);
  assert.ok(Math.abs(maxLoc.x - 18) <= 2);

  [frame1, templ, frame2, scoreMap].forEach((m) => m.release());
  cap.release();
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

const stitcher = cv.Stitcher.create(STITCHER_PANORAMA);
assert.equal(typeof cv.hasHighgui, 'boolean');
stitcher.release();

console.log(`10-video-and-stitching.ts: OK (hasHighgui=${cv.hasHighgui})`);
