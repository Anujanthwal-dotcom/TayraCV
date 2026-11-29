import assert from 'node:assert/strict';
import cv, {
  CV_16S,
  CV_32FC1,
  CV_64FC1,
  CV_8UC1,
  FILLED,
  INTER_LINEAR,
  Mat,
  type Point2f,
  type Point3f,
} from '../dist/index.js';

// 6. Camera pose (Rodrigues, projectPoints, solvePnP), undistort/remap, and StereoBM
const K: Mat = Mat.fromBuffer(
  3,
  3,
  CV_64FC1,
  new Float64Array([500, 0, 160, 0, 500, 120, 0, 0, 1])
);
const dist: Mat = Mat.zeros(1, 5, CV_64FC1);
const trueRvec: Mat = Mat.fromBuffer(
  3,
  1,
  CV_64FC1,
  new Float64Array([0.1, -0.2, 0.3])
);
const trueTvec: Mat = Mat.fromBuffer(
  3,
  1,
  CV_64FC1,
  new Float64Array([0.5, -0.3, 6.0])
);

const [R, jac] = cv.Rodrigues(trueRvec);
assert.deepEqual(R.shape, [3, 3]);
assert.equal(jac.cols, 9);

const objPts: Point3f[] = [
  { x: 0, y: 0, z: 0 },
  { x: 1, y: 0, z: 0 },
  { x: 1, y: 1, z: 0 },
  { x: 0, y: 1, z: 0 },
  { x: 0.5, y: 0.5, z: 0.5 },
  { x: -0.5, y: 0.5, z: 0.2 },
];
const [projMat] = cv.projectPoints(objPts, trueRvec, trueTvec, K, dist);
const imgPts: Point2f[] = [];
for (let i = 0; i < objPts.length; i++) {
  const [px, py] = projMat.at(i, 0) as number[];
  imgPts.push({ x: px!, y: py! });
}

const [okPnp, estRvec, estTvec] = cv.solvePnP(objPts, imgPts, K, dist);
assert.equal(okPnp, true);
assert.ok(Math.abs((estTvec.at(2, 0) as number) - 6.0) < 1e-3);

const [map1, map2] = cv.initUndistortRectifyMap(K, dist, null, K, [64, 64], CV_32FC1);
const rawImg = Mat.zeros(64, 64, CV_8UC1);
rawImg.rectangle([16, 16, 32, 32], 255, FILLED);
const remapped = await cv.remapAsync(rawImg, map1, map2, INTER_LINEAR);
assert.deepEqual(remapped.shape, [64, 64]);

const left = Mat.zeros(64, 96, CV_8UC1);
const right = Mat.zeros(64, 96, CV_8UC1);
left.rectangle([30, 20, 20, 20], 200, FILLED);
right.rectangle([26, 20, 20, 20], 200, FILLED);
const stereo = cv.StereoBM.create(16, 5);
const disp = await stereo.computeAsync(left, right);
assert.equal(disp.type, CV_16S);

[
  K,
  dist,
  trueRvec,
  trueTvec,
  R,
  jac,
  projMat,
  estRvec,
  estTvec,
  map1,
  map2,
  rawImg,
  remapped,
  left,
  right,
  disp,
].forEach((m) => m.release());
stereo.release();
console.log('06-camera-calibration-and-stereo.ts: OK');
