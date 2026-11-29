import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import cv, {
  CAP_PROP_FRAME_COUNT,
  CV_8UC3,
  FILLED,
  Mat,
  VideoCapture,
  VideoWriter,
} from '../src/index.js';

describe('VideoIO and Highgui modules', () => {
  it('writes and reads back an MJPEG AVI video via VideoWriter & VideoCapture', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tayracv-vid-'));
    const aviPath = path.join(tmpDir, 'test.avi');
    try {
      const fourcc = VideoWriter.fourcc('M', 'J', 'P', 'G');
      const writer = new VideoWriter(aviPath, fourcc, 10, [64, 48]);
      expect(writer.isOpened()).toBe(true);

      for (let i = 0; i < 3; i++) {
        const frame = Mat.zeros(48, 64, CV_8UC3);
        frame.rectangle([5 + i * 5, 10, 15, 15], [0, 255, 0], FILLED);
        writer.write(frame);
        frame.release();
      }
      writer.release();

      const cap = new VideoCapture(aviPath);
      expect(cap.isOpened()).toBe(true);
      expect(typeof cap.getBackendName()).toBe('string');
      expect(cap.getBackendName().length).toBeGreaterThan(0);
      expect(cap.get(CAP_PROP_FRAME_COUNT)).toBe(3);

      const capWithParams = new VideoCapture();
      expect(typeof capWithParams.open(aviPath, cv.CAP_ANY, [])).toBe('boolean');
      capWithParams.release();

      const [ok1, f1] = cap.read();
      expect(ok1).toBe(true);
      expect(f1).not.toBeNull();
      expect(f1!.shape).toEqual([48, 64, 3]);
      f1!.release();

      const [ok2, f2] = await cap.readAsync();
      expect(ok2).toBe(true);
      expect(f2).not.toBeNull();
      f2!.release();

      cap.release();
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('exposes highgui API and reports build capability flag', () => {
    expect(typeof cv.hasHighgui).toBe('boolean');
    expect(typeof cv.imshow).toBe('function');
    expect(typeof cv.namedWindow).toBe('function');
    expect(typeof cv.waitKey).toBe('function');
    expect(typeof cv.destroyAllWindows).toBe('function');
    expect(typeof cv.createTrackbar).toBe('function');
    expect(typeof cv.setMouseCallback).toBe('function');
    expect(typeof cv.selectROI).toBe('function');
  });
});
