import assert from 'node:assert/strict';
import cv, {
  CHAIN_APPROX_SIMPLE,
  COLOR_GRAY2BGR,
  CV_8UC1,
  FILLED,
  Mat,
  RETR_EXTERNAL,
  type Moments,
  type Point,
  type RotatedRect,
} from '../dist/index.js';

// 4. Contours, polygon approximation, bounding geometry, moments, connected components
const mask: Mat = Mat.zeros(120, 120, CV_8UC1);
mask.rectangle([20, 20, 40, 30], 255, FILLED);
mask.circle([90, 85], 15, 255, FILLED);

const [contours, hierarchy] = await cv.findContoursAsync(
  mask,
  RETR_EXTERNAL,
  CHAIN_APPROX_SIMPLE
);
assert.equal(contours.length, 2);
assert.equal(hierarchy.length, 2);

const areas: number[] = contours.map((c) => cv.contourArea(c)).sort((a, b) => b - a);
assert.ok(areas[0]! > 1000);

const rectContour: Point[] | undefined = contours.find((c) => cv.contourArea(c) > 1000);
assert.ok(rectContour);
const approx: Point[] = cv.approxPolyDP(rectContour, 2.0, true);
assert.equal(approx.length, 4);
assert.deepEqual(cv.boundingRect(rectContour), { x: 20, y: 20, width: 40, height: 30 });

const rrect: RotatedRect = cv.minAreaRect(rectContour);
assert.ok(rrect.size.width > 25);
const [, radius]: [Point, number] = cv.minEnclosingCircle(rectContour);
assert.ok(radius > 20);
const hull: Point[] = cv.convexHull(rectContour);
assert.ok(hull.length >= 4);

const m: Moments = cv.moments(mask, true);
assert.ok(m.m00 > 1500);

const [numLabels, labels, stats, centroids] = cv.connectedComponentsWithStats(mask);
assert.equal(numLabels, 3); // background + rectangle + circle

const vis: Mat = cv.cvtColor(mask, COLOR_GRAY2BGR);
cv.drawContours(vis, contours, -1, [0, 255, 0], 2);

[mask, labels, stats, centroids, vis].forEach((mat) => mat.release());
console.log(
  `04-contours-and-geometry.ts: OK (contours=${contours.length}, labels=${numLabels})`
);
