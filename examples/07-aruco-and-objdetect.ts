import assert from 'node:assert/strict';
import cv, {
  BORDER_CONSTANT,
  COLOR_GRAY2BGR,
  CV_8UC1,
  Mat,
  type Rect,
} from '../dist/index.js';

// 7. ArUco marker generation & detection, QRCodeDetector, HOGDescriptor, groupRectangles
const dict = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_5X5_50);
const marker1: Mat = cv.aruco.generateImageMarker(dict, 12, 100);
const marker2: Mat = cv.aruco.generateImageMarker(dict, 24, 100);

const padded1 = cv.copyMakeBorder(marker1, 20, 20, 20, 20, BORDER_CONSTANT, 255);
const padded2 = cv.copyMakeBorder(marker2, 20, 20, 20, 20, BORDER_CONSTANT, 255);
const board = cv.hconcat([padded1, padded2]);

const detector = new cv.aruco.ArucoDetector(dict);
const [corners, ids, rejected] = await detector.detectMarkersAsync(board);
assert.equal(corners.length, 2);
assert.ok(ids !== null);
const detectedIds = [ids.at(0, 0) as number, ids.at(1, 0) as number].sort(
  (a, b) => a - b
);
assert.deepEqual(detectedIds, [12, 24]);

const vis = cv.cvtColor(board, COLOR_GRAY2BGR);
cv.aruco.drawDetectedMarkers(vis, corners, ids);

const qr = new cv.QRCodeDetector();
const emptyGray = Mat.zeros(64, 64, CV_8UC1);
const [qrText] = await qr.detectAndDecodeAsync(emptyGray);
assert.equal(qrText, '');

const hog = new cv.HOGDescriptor();
hog.setSVMDetector(cv.HOGDescriptor.getDefaultPeopleDetector());
const [boxes]: [Rect[], number[]] = hog.detectMultiScale(board);
assert.ok(Array.isArray(boxes));

const [grouped] = cv.groupRectangles(
  [
    [10, 10, 30, 30],
    [12, 11, 30, 30],
  ],
  1
);
assert.equal(grouped.length, 1);

[marker1, marker2, padded1, padded2, board, ids, vis, emptyGray].forEach((m) =>
  m.release()
);
console.log(
  `07-aruco-and-objdetect.ts: OK (detectedIds=${detectedIds.join(',')}, rejected=${rejected.length})`
);
