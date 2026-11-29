import { describe, expect, it } from 'vitest';
import cv, {
  CV_32FC1,
  CV_64FC1,
  CV_8UC1,
  CV_8UC3,
  Mat,
} from '../src/index.js';

describe('Mat lifecycle and data access', () => {
  it('creates zeros, ones, and eye matrices with expected shape and dtype', () => {
    const z = Mat.zeros(4, 5, CV_8UC3);
    expect(z.rows).toBe(4);
    expect(z.cols).toBe(5);
    expect(z.channels).toBe(3);
    expect(z.shape).toEqual([4, 5, 3]);
    expect(z.dtype).toBe('uint8');
    expect(z.empty).toBe(false);
    expect(z.at(0, 0)).toEqual([0, 0, 0]);
    z.release();
    expect(z.empty).toBe(true);

    const o = Mat.ones(2, 3, CV_32FC1);
    expect(o.shape).toEqual([2, 3]);
    expect(o.dtype).toBe('float32');
    expect(o.at(1, 2)).toBeCloseTo(1.0);
    o.release();

    const eye = Mat.eye(3, 3, CV_64FC1);
    expect(eye.dtype).toBe('float64');
    expect(eye.at(0, 0)).toBe(1);
    expect(eye.at(0, 1)).toBe(0);
    expect(eye.at(2, 2)).toBe(1);
    eye.release();
  });

  it('round-trips Buffer and TypedArray data via fromBuffer / toBuffer / toTypedArray', () => {
    const src = new Uint8Array([10, 20, 30, 40, 50, 60]);
    const mat = Mat.fromBuffer(2, 3, CV_8UC1, src);
    expect(mat.at(0, 1)).toBe(20);
    expect(mat.at(1, 2)).toBe(60);

    mat.set(1, 0, 99);
    expect(mat.at(1, 0)).toBe(99);

    const buf = mat.toBuffer();
    expect(Buffer.isBuffer(buf)).toBe(true);
    expect(Array.from(buf)).toEqual([10, 20, 30, 99, 50, 60]);

    const f32 = mat.convertTo(CV_32FC1, 0.5, 1.0);
    const typed = f32.toTypedArray();
    expect(typed).toBeInstanceOf(Float32Array);
    expect(Array.from(typed)).toEqual([6, 11, 16, 50.5, 26, 31]);

    mat.release();
    f32.release();
  });

  it('rejects mismatched buffer sizes in Mat.fromBuffer', () => {
    expect(() =>
      Mat.fromBuffer(2, 2, CV_8UC3, Buffer.alloc(4))
    ).toThrow(/does not match/);
  });

  it('supports ROI views (non-continuous export), clone, reshape, and Symbol.dispose', () => {
    const img = Mat.zeros(4, 4, CV_8UC1);
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        img.set(r, c, r * 10 + c);
      }
    }

    const sub = img.roi({ x: 1, y: 1, width: 2, height: 2 });
    expect(sub.rows).toBe(2);
    expect(sub.cols).toBe(2);
    expect(sub.isContinuous).toBe(false);
    expect(Array.from(sub.toBuffer())).toEqual([11, 12, 21, 22]);

    const cloned = sub.clone();
    expect(cloned.isContinuous).toBe(true);
    cloned.set(0, 0, 255);
    expect(img.at(1, 1)).toBe(11);

    const flat = cloned.reshape(1, 1);
    expect(flat.shape).toEqual([1, 4]);

    {
      using scoped = new cv.Mat(2, 2, CV_8UC1, 7);
      expect(scoped.at(0, 0)).toBe(7);
    }

    sub.release();
    cloned.release();
    flat.release();
    img.release();
  });
});
