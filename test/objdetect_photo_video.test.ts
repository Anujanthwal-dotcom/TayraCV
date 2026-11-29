import { describe, expect, it } from 'vitest';
import cv, {
  BORDER_CONSTANT,
  CV_32FC1,
  CV_8UC1,
  CV_8UC3,
  FILLED,
  INPAINT_TELEA,
  Mat,
} from '../src/index.js';

describe('Objdetect (ArUco/QR/HOG), Photo, and Video modules', () => {
  it('generates and detects ArUco markers', async () => {
    const dict = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50);
    const marker = cv.aruco.generateImageMarker(dict, 7, 100);
    const padded = cv.copyMakeBorder(
      marker,
      30,
      30,
      30,
      30,
      BORDER_CONSTANT,
      255
    );

    const detector = new cv.aruco.ArucoDetector(dict);
    const [corners, ids] = await detector.detectMarkersAsync(padded);
    expect(corners.length).toBe(1);
    expect(ids).not.toBeNull();
    expect(ids!.at(0, 0)).toBe(7);

    const vis = cv.cvtColor(padded, cv.COLOR_GRAY2BGR);
    cv.aruco.drawDetectedMarkers(vis, corners, ids);
    expect(vis.shape).toEqual([160, 160, 3]);

    [marker, padded, ids!, vis].forEach((m) => m.release());
  });

  it('supports QRCodeDetector, HOGDescriptor, and groupRectangles', () => {
    const qr = new cv.QRCodeDetector();
    const blank = Mat.zeros(64, 64, CV_8UC1);
    const [text] = qr.detectAndDecode(blank);
    expect(text).toBe('');

    const hog = new cv.HOGDescriptor();
    const people = cv.HOGDescriptor.getDefaultPeopleDetector();
    expect(people.length).toBeGreaterThan(1000);
    hog.setSVMDetector(people);

    const [grouped] = cv.groupRectangles(
      [
        [10, 10, 20, 20],
        [11, 11, 20, 20],
        [100, 100, 20, 20],
      ],
      1,
      0.2
    );
    expect(grouped.length).toBe(1);

    blank.release();
  });

  it('supports photo filtering, denoising, and inpainting', async () => {
    const img = new Mat(32, 32, CV_8UC3, [120, 130, 140]);
    const mask = Mat.zeros(32, 32, CV_8UC1);
    mask.rectangle([10, 10, 6, 6], 255, FILLED);

    const inpainted = await cv.inpaintAsync(img, mask, 3, INPAINT_TELEA);
    expect(inpainted.shape).toEqual([32, 32, 3]);

    const denoised = await cv.fastNlMeansDenoisingAsync(mask);
    expect(denoised.shape).toEqual([32, 32]);

    const stylized = cv.stylization(img);
    expect(stylized.shape).toEqual([32, 32, 3]);

    const [sketchGray, sketchColor] = cv.pencilSketch(img);
    expect(sketchGray.channels).toBe(1);
    expect(sketchColor.channels).toBe(3);

    [img, mask, inpainted, denoised, stylized, sketchGray, sketchColor].forEach((m) =>
      m.release()
    );
  });

  it('supports optical flow, BackgroundSubtractorMOG2, and KalmanFilter', async () => {
    const f1 = Mat.zeros(40, 40, CV_8UC1);
    f1.rectangle([10, 10, 12, 12], 255, FILLED);
    const f2 = Mat.zeros(40, 40, CV_8UC1);
    f2.rectangle([14, 12, 12, 12], 255, FILLED);

    const flow = await cv.calcOpticalFlowFarnebackAsync(f1, f2);
    expect(flow.shape).toEqual([40, 40, 2]);

    const bgSub = cv.createBackgroundSubtractorMOG2();
    const fg1 = bgSub.apply(f1);
    const fg2 = await bgSub.applyAsync(f2);
    expect(fg1.shape).toEqual([40, 40]);
    expect(fg2.countNonZero()).toBeGreaterThan(0);

    const kf = new cv.KalmanFilter(2, 1, 0, CV_32FC1);
    kf.transitionMatrix = Mat.fromBuffer(
      2,
      2,
      CV_32FC1,
      new Float32Array([1, 1, 0, 1])
    );
    kf.measurementMatrix = Mat.fromBuffer(1, 2, CV_32FC1, new Float32Array([1, 0]));
    const pred = kf.predict();
    expect(pred.rows).toBe(2);
    const meas = Mat.fromBuffer(1, 1, CV_32FC1, new Float32Array([5]));
    const corr = kf.correct(meas);
    expect(corr.rows).toBe(2);

    [f1, f2, flow, fg1, fg2, pred, meas, corr].forEach((m) => m.release());
    bgSub.release();
  });
});
