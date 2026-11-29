import assert from 'node:assert/strict';
import cv, {
  CV_32FC1,
  CV_8UC1,
  CV_8UC3,
  FILLED,
  INPAINT_TELEA,
  Mat,
  type Point,
} from '../dist/index.js';

// 8. Photo filters/inpainting, optical flow (Farneback + PyrLK), MOG2, KalmanFilter
const photo: Mat = new Mat(48, 48, CV_8UC3, [100, 140, 180]);
photo.circle([24, 24], 10, [40, 200, 90], FILLED);
const mask: Mat = Mat.zeros(48, 48, CV_8UC1);
mask.rectangle([20, 20, 8, 8], 255, FILLED);

const inpainted = await cv.inpaintAsync(photo, mask, 3, INPAINT_TELEA);
const [sketchGray, sketchColor] = cv.pencilSketch(photo);
const styled = cv.stylization(photo);
const enhanced = cv.detailEnhance(photo);
assert.deepEqual(inpainted.shape, [48, 48, 3]);
assert.equal(sketchGray.channels, 1);

// Optical flow + BackgroundSubtractor
const f1 = Mat.zeros(64, 64, CV_8UC1);
f1.rectangle([16, 16, 16, 16], 255, FILLED);
const f2 = Mat.zeros(64, 64, CV_8UC1);
f2.rectangle([20, 18, 16, 16], 255, FILLED);

const prevPts: Point[] = cv.goodFeaturesToTrack(f1, 10, 0.01, 4);
assert.ok(prevPts.length >= 4);
const [nextPts, status] = cv.calcOpticalFlowPyrLK(f1, f2, prevPts);
assert.equal(nextPts.length, prevPts.length);
assert.ok(status.some((s) => s === 1));

const denseFlow = await cv.calcOpticalFlowFarnebackAsync(f1, f2);
assert.deepEqual(denseFlow.shape, [64, 64, 2]);

const mog2 = cv.createBackgroundSubtractorMOG2();
const fg1 = mog2.apply(f1);
const fg2 = await mog2.applyAsync(f2);
assert.ok(fg2.countNonZero() > 0);

// 1D constant-velocity KalmanFilter
const kf = new cv.KalmanFilter(2, 1, 0, CV_32FC1);
kf.transitionMatrix = Mat.fromBuffer(2, 2, CV_32FC1, new Float32Array([1, 1, 0, 1]));
kf.measurementMatrix = Mat.fromBuffer(1, 2, CV_32FC1, new Float32Array([1, 0]));
for (let step = 1; step <= 5; step++) {
  kf.predict().release();
  const meas = Mat.fromBuffer(1, 1, CV_32FC1, new Float32Array([step * 2]));
  const est = kf.correct(meas);
  if (step === 5) {
    assert.ok((est.at(0, 0) as number) > 6);
  }
  meas.release();
  est.release();
}

[
  photo,
  mask,
  inpainted,
  sketchGray,
  sketchColor,
  styled,
  enhanced,
  f1,
  f2,
  denseFlow,
  fg1,
  fg2,
].forEach((m) => m.release());
mog2.release();
console.log('08-photo-and-optical-flow.ts: OK');
