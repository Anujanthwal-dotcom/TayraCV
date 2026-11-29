import { describe, expect, it } from 'vitest';
import cv, {
  CV_8UC1,
  CV_8UC3,
  Mat,
  NORM_L1,
  ROTATE_90_CLOCKWISE,
} from '../src/index.js';

describe('Core matrix operations (sync & async, Python tuple parity)', () => {
  it('splits, merges, concatenates, flips, rotates, and transposes', async () => {
    const bgr = new Mat(2, 2, CV_8UC3, [10, 20, 30]);
    const channels = cv.split(bgr);
    expect(channels).toHaveLength(3);
    expect(channels[0]!.at(0, 0)).toBe(10);
    expect(channels[1]!.at(0, 0)).toBe(20);
    expect(channels[2]!.at(0, 0)).toBe(30);

    const merged = await cv.mergeAsync(channels);
    expect(merged.at(1, 1)).toEqual([10, 20, 30]);

    const left = Mat.fromBuffer(2, 2, CV_8UC1, new Uint8Array([1, 2, 3, 4]));
    const right = Mat.fromBuffer(2, 2, CV_8UC1, new Uint8Array([5, 6, 7, 8]));

    const h = cv.hconcat([left, right]);
    expect(h.shape).toEqual([2, 4]);
    expect(h.at(0, 2)).toBe(5);

    const v = await cv.vconcatAsync([left, right]);
    expect(v.shape).toEqual([4, 2]);
    expect(v.at(2, 1)).toBe(6);

    const flipped = cv.flip(left, 1);
    expect(flipped.at(0, 0)).toBe(2);
    expect(flipped.at(0, 1)).toBe(1);

    const rotated = await cv.rotateAsync(left, ROTATE_90_CLOCKWISE);
    expect(rotated.at(0, 0)).toBe(3);
    expect(rotated.at(0, 1)).toBe(1);

    const transposed = cv.transpose(left);
    expect(transposed.at(0, 1)).toBe(3);
    expect(transposed.at(1, 0)).toBe(2);

    [bgr, ...channels, merged, left, right, h, v, flipped, rotated, transposed].forEach(
      (m) => m.release()
    );
  });

  it('performs arithmetic, weighted blending, absdiff, and bitwise ops (including snake_case aliases)', async () => {
    const a = Mat.fromBuffer(1, 4, CV_8UC1, new Uint8Array([10, 20, 30, 40]));
    const b = Mat.fromBuffer(1, 4, CV_8UC1, new Uint8Array([1, 2, 3, 4]));

    const sum = cv.add(a, b);
    expect(Array.from(sum.toBuffer())).toEqual([11, 22, 33, 44]);

    const diff = await cv.subtractAsync(a, 5);
    expect(Array.from(diff.toBuffer())).toEqual([5, 15, 25, 35]);

    const prod = cv.multiply(b, 2);
    expect(Array.from(prod.toBuffer())).toEqual([2, 4, 6, 8]);

    const quot = await cv.divideAsync(a, b);
    expect(Array.from(quot.toBuffer())).toEqual([10, 10, 10, 10]);

    const blended = cv.addWeighted(a, 0.5, b, 0.5, 0);
    expect(Array.from(blended.toBuffer())).toEqual([6, 11, 16, 22]);

    const abs = await cv.absdiffAsync(b, a);
    expect(Array.from(abs.toBuffer())).toEqual([9, 18, 27, 36]);

    const band = cv.bitwise_and(a, 0x0f);
    expect(Array.from(band.toBuffer())).toEqual([10, 4, 14, 8]);

    const bor = cv.bitwise_or(b, 0x10);
    expect(Array.from(bor.toBuffer())).toEqual([17, 18, 19, 20]);

    const bxor = cv.bitwise_xor(b, 0xff);
    const bnot = await cv.bitwise_notAsync(b);
    expect(Array.from(bxor.toBuffer())).toEqual(Array.from(bnot.toBuffer()));

    [a, b, sum, diff, prod, quot, blended, abs, band, bor, bxor, bnot].forEach((m) =>
      m.release()
    );
  });

  it('computes minMaxLoc, mean, meanStdDev, norm, and countNonZero as strict tuples', async () => {
    const m = Mat.fromBuffer(2, 2, CV_8UC1, new Uint8Array([0, 10, 20, 30]));

    const [minVal, maxVal, minLoc, maxLoc] = cv.minMaxLoc(m);
    expect(minVal).toBe(0);
    expect(maxVal).toBe(30);
    expect(minLoc).toEqual({ x: 0, y: 0 });
    expect(maxLoc).toEqual({ x: 1, y: 1 });

    const avg = await cv.meanAsync(m);
    expect(avg[0]).toBeCloseTo(15);

    const [meanArr, stddevArr] = cv.meanStdDev(m);
    expect(meanArr[0]).toBeCloseTo(15);
    expect(stddevArr[0]).toBeCloseTo(Math.sqrt(125));

    expect(await cv.normAsync(m, NORM_L1)).toBe(60);
    expect(cv.countNonZero(m)).toBe(3);

    m.release();
  });
});
