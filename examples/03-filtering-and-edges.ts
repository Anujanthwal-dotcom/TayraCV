import assert from 'node:assert/strict';
import cv, {
  COLOR_BGR2GRAY,
  CV_32F,
  CV_8UC3,
  FILLED,
  MORPH_CLOSE,
  MORPH_RECT,
  Mat,
  THRESH_BINARY,
  THRESH_OTSU,
} from '../dist/index.js';

// 3. Color conversion, blurring, gradients, Canny edges, Otsu threshold, morphology
const scene: Mat = Mat.zeros(100, 100, CV_8UC3);
scene.rectangle([25, 25, 50, 50], [200, 220, 240], FILLED);

const gray: Mat = await cv.cvtColorAsync(scene, COLOR_BGR2GRAY);
const blurred: Mat = await cv.GaussianBlurAsync(gray, [5, 5], 1.4);
const bilat: Mat = await cv.bilateralFilterAsync(scene, 5, 50, 50);
const sobelX: Mat = cv.Sobel(blurred, CV_32F, 1, 0, 3);
const edges: Mat = await cv.CannyAsync(blurred, 40, 120);

const [otsuThresh, binary]: [number, Mat] = await cv.thresholdAsync(
  blurred,
  0,
  255,
  THRESH_BINARY | THRESH_OTSU
);
assert.ok(otsuThresh > 0);
assert.ok(edges.countNonZero() > 0);

const kernel: Mat = cv.getStructuringElement(MORPH_RECT, [5, 5]);
const closed: Mat = await cv.morphologyExAsync(binary, MORPH_CLOSE, kernel);
assert.ok(closed.countNonZero() >= binary.countNonZero());

[scene, gray, blurred, bilat, sobelX, edges, binary, kernel, closed].forEach((m) =>
  m.release()
);
console.log(`03-filtering-and-edges.ts: OK (otsuThresh=${otsuThresh.toFixed(1)})`);
