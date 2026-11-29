import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import cv, {
  CV_8UC3,
  FILLED,
  FONT_HERSHEY_SIMPLEX,
  IMREAD_GRAYSCALE,
  IMWRITE_JPEG_QUALITY,
  LINE_AA,
  Mat,
} from '../dist/index.js';

// 2. Drawing, in-memory PNG/JPEG/WebP encode/decode, and file I/O (sync + async)
assert.equal(cv.imread('/tmp/non-existent-tayracv-example.png'), null);

const canvas: Mat = Mat.zeros(120, 180, CV_8UC3);
canvas
  .rectangle([15, 15, 150, 90], [255, 128, 0], 2)
  .circle([90, 60], 25, [0, 255, 0], FILLED)
  .putText('TayraCV', [45, 112], FONT_HERSHEY_SIMPLEX, 0.7, [255, 255, 255], 2, LINE_AA);

const [okPng, pngBuf]: [boolean, Buffer] = cv.imencode('.png', canvas);
assert.equal(okPng, true);
assert.ok(pngBuf.length > 100);

const [okJpg, jpgBuf] = await cv.imencodeAsync('.jpg', canvas, [IMWRITE_JPEG_QUALITY, 90]);
assert.equal(okJpg, true);

const [okWebp, webpBuf] = cv.imencode('.webp', canvas);
assert.equal(okWebp, true);

const decoded: Mat | null = await cv.imdecodeAsync(pngBuf);
assert.ok(decoded !== null);
assert.deepEqual(decoded.shape, [120, 180, 3]);
assert.deepEqual(decoded.at(60, 90), [0, 255, 0]);

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tayracv-ex02-'));
try {
  const outPath = path.join(tmpDir, 'out.png');
  assert.equal(await cv.imwriteAsync(outPath, canvas), true);
  const gray = await cv.imreadAsync(outPath, IMREAD_GRAYSCALE);
  assert.ok(gray !== null);
  assert.deepEqual(gray.shape, [120, 180]);
  gray.release();
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

[canvas, decoded].forEach((m) => m.release());
console.log(
  `02-image-io-and-codecs.ts: OK (png=${pngBuf.length}B, jpg=${jpgBuf.length}B, webp=${webpBuf.length}B)`
);
