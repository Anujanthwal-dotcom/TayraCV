import { describe, expect, it } from 'vitest';
import cv, {
  COLORMAP_JET,
  CV_32FC1,
  CV_8UC1,
  CV_8UC3,
  FILLED,
  KMEANS_PP_CENTERS,
  Mat,
  NORM_MINMAX,
  TERM_CRITERIA_COUNT,
  TERM_CRITERIA_EPS,
} from '../src/index.js';

describe('Additional core and imgproc Python-parity APIs', () => {
  it('supports normalize, inRange, convertScaleAbs, gemm, solve, invert, and kmeans', async () => {
    const m = Mat.fromBuffer(2, 2, CV_32FC1, new Float32Array([0, 5, 10, 20]));
    const norm = cv.normalize(m, 0, 1, NORM_MINMAX);
    expect(norm.at(0, 0)).toBeCloseTo(0);
    expect(norm.at(1, 1)).toBeCloseTo(1);

    const mask = cv.inRange(m, 4, 15);
    expect(mask.at(0, 0)).toBe(0);
    expect(mask.at(0, 1)).toBe(255);
    expect(mask.at(1, 0)).toBe(255);
    expect(mask.at(1, 1)).toBe(0);

    const a = Mat.fromBuffer(2, 2, CV_32FC1, new Float32Array([2, 1, 1, 3]));
    const b = Mat.fromBuffer(2, 1, CV_32FC1, new Float32Array([1, 2]));
    const [okSolve, x] = cv.solve(a, b);
    expect(okSolve).toBe(true);
    expect(x.at(0, 0)).toBeCloseTo(0.2, 4);
    expect(x.at(1, 0)).toBeCloseTo(0.6, 4);

    const [invVal, inv] = cv.invert(a);
    expect(invVal).not.toBe(0);
    expect(cv.determinant(a)).toBeCloseTo(5, 4);
    const prod = cv.gemm(a, inv, 1);
    expect(prod.at(0, 0)).toBeCloseTo(1, 4);
    expect(prod.at(0, 1)).toBeCloseTo(0, 4);

    const pts = Mat.fromBuffer(
      4,
      2,
      CV_32FC1,
      new Float32Array([0, 0, 0.1, 0.1, 10, 10, 10.1, 10.1])
    );
    const [compactness, labels, centers] = await cv.kmeansAsync(
      pts,
      2,
      null,
      [TERM_CRITERIA_EPS + TERM_CRITERIA_COUNT, 20, 0.01],
      3,
      KMEANS_PP_CENTERS
    );
    expect(compactness).toBeGreaterThanOrEqual(0);
    expect(labels.rows).toBe(4);
    expect(centers.rows).toBe(2);

    [m, norm, mask, a, b, x, inv, prod, pts, labels, centers].forEach((mat) =>
      mat.release()
    );
  });

  it('supports connectedComponentsWithStats, minAreaRect, convexHull, moments, and applyColorMap', () => {
    const img = Mat.zeros(50, 50, CV_8UC1);
    img.rectangle([5, 5, 10, 10], 255, FILLED);
    img.rectangle([30, 30, 12, 8], 255, FILLED);

    const [count, labels, stats, centroids] = cv.connectedComponentsWithStats(img);
    expect(count).toBe(3); // background + 2 boxes
    expect(labels.shape).toEqual([50, 50]);
    expect(stats.rows).toBe(3);
    expect(centroids.rows).toBe(3);

    const m = cv.moments(img, true);
    expect(m.m00).toBe(10 * 10 + 12 * 8);

    const rr = cv.minAreaRect([
      [0, 0],
      [10, 0],
      [10, 5],
      [0, 5],
    ]);
    expect(rr.center.x).toBeCloseTo(5);
    expect(rr.center.y).toBeCloseTo(2.5);

    const hull = cv.convexHull([
      [0, 0],
      [5, 2],
      [10, 0],
      [10, 10],
      [0, 10],
    ]);
    expect(hull.length).toBe(4);

    const colored = cv.applyColorMap(img, COLORMAP_JET);
    expect(colored.type).toBe(CV_8UC3);

    [img, labels, stats, centroids, colored].forEach((mat) => mat.release());
  });
});
