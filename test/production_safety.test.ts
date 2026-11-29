import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { Worker } from 'node:worker_threads';
import { describe, expect, it } from 'vitest';
import cv, {
  CV_8UC1,
  CV_8UC3,
  FILLED,
  Mat,
  STITCHER_PANORAMA,
  VideoCapture,
  VideoWriter,
} from '../src/index.js';

function runWorkerScript(moduleUrl: string): Promise<{ shape: number[]; meanVal: number }> {
  return new Promise((resolve, reject) => {
    const code = `
      import { parentPort, workerData } from 'node:worker_threads';
      const mod = await import(workerData.moduleUrl);
      const cv = mod.default;
      const img = new cv.Mat(24, 24, cv.CV_8UC3, [10, 20, 30]);
      const blurred = cv.GaussianBlur(img, [5, 5], 1.0);
      const blob = cv.dnn.blobFromImage(blurred, 1 / 255, [12, 12], [0, 0, 0], true);
      const meanScalar = cv.mean(blurred);
      const out = { shape: blob.shape, meanVal: meanScalar[0] };
      img.release();
      blurred.release();
      blob.release();
      parentPort.postMessage(out);
    `;
    const worker = new Worker(code, {
      eval: true,
      workerData: { moduleUrl },
    });
    worker.once('message', resolve);
    worker.once('error', reject);
    worker.once('exit', (exitCode) => {
      if (exitCode !== 0) {
        reject(new Error(`Worker exited with code ${exitCode}`));
      }
    });
  });
}

describe('Production safety guarantees', () => {
  it('returns accurate 4D Mat.shape for DNN blobs alongside 2D and 3D Mats', () => {
    const img = new Mat(32, 48, CV_8UC3, [100, 150, 200]);
    expect(img.dims).toBe(2);
    expect(img.shape).toEqual([32, 48, 3]);

    const blob = cv.dnn.blobFromImage(img, 1.0 / 255.0, [16, 20], [0, 0, 0], true);
    expect(blob.dims).toBe(4);
    expect(blob.shape).toEqual([1, 3, 20, 16]);

    img.release();
    blob.release();
  });

  it('rejects empty strings in VideoWriter.fourcc cleanly', () => {
    expect(() => VideoWriter.fourcc('')).toThrow();
    expect(() => VideoWriter.fourcc('', 'J', 'P', 'G')).toThrow();
  });

  it('completes unretained *Async operations safely without dangling C++ this', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tayracv-gc-'));
    const aviPath = path.join(tmpDir, 'gc.avi');
    try {
      const writer = new VideoWriter(aviPath, VideoWriter.fourcc('M', 'J', 'P', 'G'), 10, [32, 24]);
      const frame = new Mat(24, 32, CV_8UC3, [1, 2, 3]);
      const writePromise = writer.writeAsync(frame);
      await writePromise;
      writer.release();

      // Start unretained async calls and drop wrapper references before awaiting
      const readPromise = (() => {
        const cap = new VideoCapture(aviPath);
        return cap.readAsync();
      })();

      const fgPromise = (() => {
        const bgSub = cv.createBackgroundSubtractorMOG2();
        const gray = Mat.zeros(24, 32, CV_8UC1);
        gray.rectangle([4, 4, 8, 8], 255, FILLED);
        return bgSub.applyAsync(gray).finally(() => gray.release());
      })();

      const stitchPromise = (() => {
        const stitcher = cv.Stitcher.create(STITCHER_PANORAMA);
        const a = new Mat(24, 24, CV_8UC3, [10, 20, 30]);
        const b = new Mat(24, 24, CV_8UC3, [10, 20, 30]);
        return stitcher.stitchAsync([a, b]).finally(() => {
          a.release();
          b.release();
        });
      })();

      const cascadePromise = (() => {
        const cc = new cv.CascadeClassifier();
        const gray = Mat.zeros(24, 24, CV_8UC1);
        return cc.detectMultiScaleAsync(gray).catch((err) => err);
      })();

      // Allocate transient arrays to encourage GC pressure while workers execute
      for (let i = 0; i < 1000; i++) {
        void Buffer.alloc(4096);
      }
      if (typeof globalThis.gc === 'function') {
        globalThis.gc();
      }

      const [readResult, fgMask, stitchResult, cascadeResult] = await Promise.all([
        readPromise,
        fgPromise,
        stitchPromise,
        cascadePromise,
      ]);

      expect(readResult[0]).toBe(true);
      readResult[1]?.release();
      expect(fgMask.shape).toEqual([24, 32]);
      fgMask.release();
      expect(typeof stitchResult[0]).toBe('number');
      expect(cascadeResult).toBeInstanceOf(Error);

      frame.release();
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('loads and executes safely across concurrent Node.js worker_threads', async () => {
    const distUrl = pathToFileURL(path.resolve(process.cwd(), 'dist/index.js')).href;
    const results = await Promise.all([
      runWorkerScript(distUrl),
      runWorkerScript(distUrl),
      runWorkerScript(distUrl),
    ]);
    for (const res of results) {
      expect(res.shape).toEqual([1, 3, 12, 12]);
      expect(res.meanVal).toBeCloseTo(10, 0);
    }
  });
});
