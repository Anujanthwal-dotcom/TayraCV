import { describe, expect, it } from 'vitest';
import cv, {
  CV_32FC1,
  CV_64FC1,
  CV_8UC1,
  FILLED,
  Mat,
  NORM_HAMMING,
} from '../src/index.js';

function createTexturedImage(shiftX = 0, shiftY = 0): Mat {
  const img = Mat.zeros(128, 128, CV_8UC1);
  img.rectangle([20 + shiftX, 20 + shiftY, 35, 35], 220, FILLED);
  img.circle([80 + shiftX, 75 + shiftY], 18, 180, FILLED);
  img.line([15 + shiftX, 100 + shiftY], [105 + shiftX, 30 + shiftY], 255, 3);
  img.rectangle([50 + shiftX, 25 + shiftY, 15, 40], 140, 2);
  return img;
}

describe('Features2D and Calib3D modules', () => {
  it('detects ORB/SIFT keypoints and matches them with BFMatcher & FlannBasedMatcher', async () => {
    const img1 = createTexturedImage(0, 0);
    const img2 = createTexturedImage(4, 3);

    const orb = cv.ORB.create(200);
    const [kp1, des1] = await orb.detectAndComputeAsync(img1);
    const [kp2, des2] = orb.detectAndCompute(img2);
    expect(kp1.length).toBeGreaterThan(10);
    expect(des1.empty).toBe(false);

    const bf = cv.BFMatcher.create(NORM_HAMMING, true);
    const matches = await bf.matchAsync(des1, des2);
    expect(matches.length).toBeGreaterThan(5);

    const vis = cv.drawMatches(img1, kp1, img2, kp2, matches.slice(0, 5));
    expect(vis.cols).toBe(256);

    const sift = cv.SIFT.create(50);
    const [skp1, sdes1] = sift.detectAndCompute(img1);
    const [, sdes2] = sift.detectAndCompute(img2);
    expect(skp1.length).toBeGreaterThan(5);
    const flann = cv.FlannBasedMatcher.create();
    const knn = flann.knnMatch(sdes1, sdes2, 2);
    expect(knn.length).toBeGreaterThan(0);

    [img1, img2, des1, des2, vis, sdes1, sdes2].forEach((m) => m.release());
    orb.release();
    bf.release();
    sift.release();
    flann.release();
  });

  it('computes Rodrigues, findHomography, undistort, and StereoBM', async () => {
    const rvec = Mat.fromBuffer(3, 1, CV_64FC1, new Float64Array([0, 0, Math.PI / 2]));
    const [R, jac] = cv.Rodrigues(rvec);
    expect(R.shape).toEqual([3, 3]);
    expect(R.at(0, 1)).toBeCloseTo(-1, 5);
    expect(R.at(1, 0)).toBeCloseTo(1, 5);
    expect(jac.rows).toBe(3);
    expect(jac.cols).toBe(9);

    const srcPts = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    const dstPts = srcPts.map((p) => ({ x: p.x + 5, y: p.y + 7 }));
    const [H, hMask] = cv.findHomography(srcPts, dstPts);
    expect(H.shape).toEqual([3, 3]);
    expect(H.at(0, 2)).toBeCloseTo(5, 3);
    expect(H.at(1, 2)).toBeCloseTo(7, 3);

    const K = Mat.fromBuffer(
      3,
      3,
      CV_64FC1,
      new Float64Array([100, 0, 16, 0, 100, 16, 0, 0, 1])
    );
    const dist = Mat.zeros(1, 5, CV_64FC1);
    const img = Mat.zeros(32, 32, CV_8UC1);
    const und = cv.undistort(img, K, dist);
    expect(und.shape).toEqual([32, 32]);

    const stereo = cv.StereoBM.create(16, 5);
    const left = createTexturedImage(0, 0);
    const right = createTexturedImage(-3, 0);
    const disp = await stereo.computeAsync(left, right);
    expect(disp.shape).toEqual([128, 128]);

    const objPts = Mat.fromBuffer(
      4,
      3,
      CV_32FC1,
      new Float32Array([0, 0, 5, 1, 0, 5, 1, 1, 5, 0, 1, 5])
    );
    const [proj] = cv.projectPoints(objPts, Mat.zeros(3, 1, CV_64FC1), Mat.zeros(3, 1, CV_64FC1), K);
    expect(proj.rows).toBe(4);

    [rvec, R, jac, H, hMask, K, dist, img, und, left, right, disp, objPts, proj].forEach(
      (m) => m.release()
    );
    stereo.release();
  });
});
