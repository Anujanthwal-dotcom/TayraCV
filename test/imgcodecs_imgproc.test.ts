import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import cv, {
  ADAPTIVE_THRESH_MEAN_C,
  CHAIN_APPROX_SIMPLE,
  COLOR_BGR2GRAY,
  COLOR_GRAY2BGR,
  CV_32F,
  CV_8UC1,
  CV_8UC3,
  FILLED,
  FONT_HERSHEY_SIMPLEX,
  IMREAD_GRAYSCALE,
  IMWRITE_JPEG_QUALITY,
  INTER_NEAREST,
  MORPH_CLOSE,
  MORPH_RECT,
  Mat,
  RETR_EXTERNAL,
  THRESH_BINARY,
  THRESH_OTSU,
  TM_CCOEFF_NORMED,
} from '../src/index.js';

describe('Imgcodecs and Imgproc operations (strict Python parity)', () => {
  it('encodes, decodes, writes, reads, and returns null on missing files', async () => {
    expect(cv.imread('/tmp/definitely-missing-tayracv-file-12345.png')).toBeNull();
    expect(await cv.imreadAsync('/tmp/definitely-missing-tayracv-file-12345.png')).toBeNull();
    expect(cv.imdecode(Buffer.from([1, 2, 3, 4]))).toBeNull();

    const img = Mat.zeros(32, 48, CV_8UC3);
    img.rectangle({ x: 8, y: 8, width: 20, height: 16 }, [0, 255, 0], FILLED);

    const [okPng, pngBuf] = cv.imencode('.png', img);
    expect(okPng).toBe(true);
    expect(Buffer.isBuffer(pngBuf)).toBe(true);
    expect(pngBuf.length).toBeGreaterThan(20);

    const decoded = await cv.imdecodeAsync(pngBuf);
    expect(decoded).not.toBeNull();
    expect(decoded!.shape).toEqual([32, 48, 3]);
    expect(decoded!.at(12, 12)).toEqual([0, 255, 0]);

    const [okJpg, jpgBuf] = await cv.imencodeAsync('.jpg', img, [
      IMWRITE_JPEG_QUALITY,
      90,
    ]);
    expect(okJpg).toBe(true);
    expect(jpgBuf.length).toBeGreaterThan(20);

    const [okWebp, webpBuf] = cv.imencode('.webp', img);
    expect(okWebp).toBe(true);
    expect(webpBuf.length).toBeGreaterThan(20);

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tayracv-test-'));
    try {
      const filePath = path.join(tmpDir, 'sample.png');
      expect(await cv.imwriteAsync(filePath, img)).toBe(true);
      const readGray = await cv.imreadAsync(filePath, IMREAD_GRAYSCALE);
      expect(readGray).not.toBeNull();
      expect(readGray!.shape).toEqual([32, 48]);
      readGray!.release();
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }

    img.release();
    decoded!.release();
  });

  it('supports color conversion, resize, warpAffine, and warpPerspective', async () => {
    const bgr = new Mat(20, 20, CV_8UC3, [100, 150, 200]);
    const gray = cv.cvtColor(bgr, COLOR_BGR2GRAY);
    expect(gray.channels).toBe(1);

    const resized = await cv.resizeAsync(gray, [10, 10], 0, 0, INTER_NEAREST);
    expect(resized.shape).toEqual([10, 10]);

    const rotMat = cv.getRotationMatrix2D({ x: 10, y: 10 }, 90, 1.0);
    const warped = cv.warpAffine(bgr, rotMat, { width: 20, height: 20 });
    expect(warped.shape).toEqual([20, 20, 3]);

    const perspMat = Mat.eye(3, 3, CV_32F);
    const perspOut = await cv.warpPerspectiveAsync(bgr, perspMat, [20, 20]);
    expect(perspOut.shape).toEqual([20, 20, 3]);

    [bgr, gray, resized, rotMat, warped, perspMat, perspOut].forEach((m) =>
      m.release()
    );
  });

  it('supports filters, gradients, Canny, thresholding, and morphology', async () => {
    const img = Mat.zeros(40, 40, CV_8UC1);
    img.rectangle({ x: 10, y: 10, width: 20, height: 20 }, 255, FILLED);

    const gBlur = cv.GaussianBlur(img, [5, 5], 1.5);
    const boxBlur = cv.blur(img, [3, 3]);
    const medBlur = await cv.medianBlurAsync(img, 3);
    const bilat = await cv.bilateralFilterAsync(img, 5, 50, 50);
    const sobel = cv.Sobel(img, CV_32F, 1, 0, 3);
    const lap = await cv.LaplacianAsync(img, CV_32F);
    const edges = await cv.CannyAsync(img, 50, 150);

    expect(edges.countNonZero()).toBeGreaterThan(0);

    const [otsuThresh, otsuDst] = await cv.thresholdAsync(
      gBlur,
      0,
      255,
      THRESH_BINARY | THRESH_OTSU
    );
    expect(otsuThresh).toBeGreaterThan(0);
    expect(otsuDst.shape).toEqual([40, 40]);

    const adapt = cv.adaptiveThreshold(
      gBlur,
      255,
      ADAPTIVE_THRESH_MEAN_C,
      THRESH_BINARY,
      5,
      2
    );

    const kernel = cv.getStructuringElement(MORPH_RECT, [3, 3]);
    const eroded = cv.erode(img, kernel);
    const dilated = cv.dilate(img, kernel);
    const closed = await cv.morphologyExAsync(img, MORPH_CLOSE, kernel);

    expect(eroded.countNonZero()).toBeLessThan(img.countNonZero());
    expect(dilated.countNonZero()).toBeGreaterThan(img.countNonZero());
    expect(closed.countNonZero()).toBe(img.countNonZero());

    [
      img,
      gBlur,
      boxBlur,
      medBlur,
      bilat,
      sobel,
      lap,
      edges,
      otsuDst,
      adapt,
      kernel,
      eroded,
      dilated,
      closed,
    ].forEach((m) => m.release());
  });

  it('finds contours, measures geometry, draws primitives, histograms, and template matching', async () => {
    const binary = Mat.zeros(60, 60, CV_8UC1);
    binary.rectangle([15, 15, 30, 20], 255, FILLED);

    const [contours, hierarchy] = await cv.findContoursAsync(
      binary,
      RETR_EXTERNAL,
      CHAIN_APPROX_SIMPLE
    );
    expect(contours.length).toBe(1);
    expect(hierarchy.length).toBe(1);

    const rectContour = contours[0]!;
    expect(cv.contourArea(rectContour)).toBeGreaterThan(500);
    expect(cv.arcLength(rectContour, true)).toBeGreaterThan(80);
    expect(cv.boundingRect(rectContour)).toEqual({
      x: 15,
      y: 15,
      width: 30,
      height: 20,
    });
    expect(cv.approxPolyDP(rectContour, 2.0, true).length).toBe(4);

    const canvas = cv.cvtColor(binary, COLOR_GRAY2BGR);
    cv.drawContours(canvas, contours, -1, [0, 0, 255], 1);
    canvas
      .line([0, 0], [59, 59], [255, 0, 0], 1)
      .circle([30, 30], 5, [0, 255, 0], 1)
      .ellipse([30, 30], [10, 5], 0, 0, 360, [255, 255, 0], 1)
      .polylines([[[5, 5], [10, 5], [10, 10]]], true, [255, 0, 255], 1)
      .putText('OK', [5, 50], FONT_HERSHEY_SIMPLEX, 0.4, [255, 255, 255], 1);

    const eq = await cv.equalizeHistAsync(binary);
    expect(eq.shape).toEqual([60, 60]);

    const hist = await cv.calcHistAsync([binary], [0], null, [16], [0, 256]);
    expect(hist.rows).toBe(16);

    const templ = binary.roi([10, 10, 16, 16]).clone();
    const match = await cv.matchTemplateAsync(binary, templ, TM_CCOEFF_NORMED);
    const [, maxVal, , maxLoc] = match.minMaxLoc();
    expect(maxVal).toBeGreaterThan(0.95);
    expect(maxLoc).toEqual({ x: 10, y: 10 });

    [binary, canvas, eq, hist, templ, match].forEach((m) => m.release());
  });

  it('propagates cv::Exception cleanly as a JS Error', async () => {
    const empty = new Mat();
    expect(() => cv.cvtColor(empty, COLOR_BGR2GRAY)).toThrow();
    await expect(cv.cvtColorAsync(empty, COLOR_BGR2GRAY)).rejects.toThrow();
    empty.release();
  });
});
