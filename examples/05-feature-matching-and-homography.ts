import assert from 'node:assert/strict';
import cv, {
  CV_8UC1,
  FILLED,
  FONT_HERSHEY_SIMPLEX,
  Mat,
  NORM_HAMMING,
  RANSAC,
  type DMatch,
  type KeyPoint,
  type Point2f,
} from '../dist/index.js';

// 5. ORB & SIFT feature detection, BF/FLANN matching + Lowe ratio test, homography estimation
function makeScene(dx = 0, dy = 0): Mat {
  const img = Mat.zeros(220, 220, CV_8UC1);
  img.rectangle([25 + dx, 25 + dy, 45, 30], 220, FILLED);
  img.circle([130 + dx, 55 + dy], 22, 180, 3);
  img.ellipse([80 + dx, 145 + dy], [38, 18], 25, 0, 360, 200, 2);
  img.line([20 + dx, 175 + dy], [160 + dx, 40 + dy], 255, 2);
  img.putText('TAYRACV', [30 + dx, 105 + dy], FONT_HERSHEY_SIMPLEX, 0.85, 240, 2);
  return img;
}

const img1: Mat = makeScene(0, 0);
const img2: Mat = makeScene(8, 5);

const sift = cv.SIFT.create(200);
const [skp1, sdes1]: [KeyPoint[], Mat] = await sift.detectAndComputeAsync(img1);
const [skp2, sdes2]: [KeyPoint[], Mat] = await sift.detectAndComputeAsync(img2);
assert.ok(skp1.length > 15 && skp2.length > 15);

const flann = cv.FlannBasedMatcher.create();
const knn: DMatch[][] = await flann.knnMatchAsync(sdes1, sdes2, 2);
const goodMatches: DMatch[] = knn
  .filter((pair) => pair.length === 2 && pair[0]!.distance < 0.75 * pair[1]!.distance)
  .map((pair) => pair[0]!);
assert.ok(goodMatches.length >= 8);

const srcPts: Point2f[] = goodMatches.map((m) => skp1[m.queryIdx]!.pt);
const dstPts: Point2f[] = goodMatches.map((m) => skp2[m.trainIdx]!.pt);
const [H, inlierMask] = cv.findHomography(srcPts, dstPts, RANSAC, 3.0);
assert.deepEqual(H.shape, [3, 3]);
assert.ok(Math.abs((H.at(0, 2) as number) - 8) < 1.0);
assert.ok(Math.abs((H.at(1, 2) as number) - 5) < 1.0);

const orb = cv.ORB.create(200);
const [okp1, odes1] = orb.detectAndCompute(img1);
const [okp2, odes2] = orb.detectAndCompute(img2);
const bf = cv.BFMatcher.create(NORM_HAMMING, true);
const bfMatches: DMatch[] = bf.match(odes1, odes2);
assert.ok(bfMatches.length >= 6);

const kpVis = cv.drawKeypoints(img1, okp1);
const matchVis = cv.drawMatches(img1, skp1, img2, skp2, goodMatches.slice(0, 10));
assert.equal(matchVis.cols, 440);

[img1, img2, sdes1, sdes2, H, inlierMask, odes1, odes2, kpVis, matchVis].forEach((m) =>
  m.release()
);
[sift, flann, orb, bf].forEach((o) => o.release());
console.log(
  `05-feature-matching-and-homography.ts: OK (goodMatches=${goodMatches.length}, bf=${bfMatches.length})`
);
