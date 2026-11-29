# API Reference

Every module below can be imported via named exports (`import { Mat, Canny } from 'tayra-cv'`) or via the default Python-style namespace (`import cv from 'tayra-cv'`). Most image and reduction operations have both standalone functions and `Mat` methods, plus `*Async()` libuv worker variants.

---

## 1. Core Arithmetic, Channels & Linear Algebra (`src/cv.ts`)

```ts
import cv, {
  CV_32FC1,
  CV_8UC1,
  KMEANS_PP_CENTERS,
  Mat,
  TERM_CRITERIA_COUNT,
  TERM_CRITERIA_EPS,
} from 'tayra-cv';

using a = new Mat(4, 4, CV_32FC1, 2.0);
using b = new Mat(4, 4, CV_32FC1, 3.0);
using sum = await cv.addAsync(a, b);
const [minVal, maxVal, minLoc, maxLoc] = sum.minMaxLoc();
const [mean4, std4] = sum.meanStdDev();
const det = cv.determinant(sum);

// Splitting / stacking
const planes = cv.split(new Mat(8, 8, cv.CV_8UC3, [1, 2, 3]));
using merged = cv.merge(planes);
using sideBySide = cv.hconcat([planes[0]!, planes[1]!]);
planes.forEach((p) => p.release());

// K-means clustering
using samples = Mat.fromBuffer(
  4,
  2,
  CV_32FC1,
  new Float32Array([0, 0, 0.2, 0.2, 10, 10, 10.2, 10.2])
);
const [compactness, labels, centers] = await cv.kmeansAsync(
  samples,
  2,
  null,
  [TERM_CRITERIA_COUNT + TERM_CRITERIA_EPS, 20, 0.01],
  3,
  KMEANS_PP_CENTERS
);
console.log({ minVal, maxVal, minLoc, maxLoc, mean4, std4, det, compactness });
labels.release();
centers.release();
```

Additional exports: `split`, `merge`, `hconcat`, `vconcat`, `flip`, `rotate`, `transpose`, `add`, `subtract`, `multiply`, `divide`, `addWeighted`, `absdiff`, `bitwiseAnd` (`bitwise_and`), `bitwiseOr` (`bitwise_or`), `bitwiseXor` (`bitwise_xor`), `bitwiseNot` (`bitwise_not`), `norm`, `countNonZero`, `normalize`, `convertScaleAbs`, `inRange`, `LUT`, `min`, `max`, `compare`, `reduce`, `gemm`, `solve`, `invert`, `eigen`, `SVDecomp`, `trace`, `PCACompute`, `randu`, `randn`, `setRNGSeed`.

---

## 2. Image Codecs (`src/cv.ts`)

```ts
import cv, { CV_8UC3, IMREAD_GRAYSCALE, IMWRITE_JPEG_QUALITY, Mat } from 'tayra-cv';

using img = new Mat(60, 80, CV_8UC3, [50, 100, 200]);

// Memory encode/decode (PNG, JPEG, WebP)
const [okPng, pngBuf] = cv.imencode('.png', img);
const [okJpg, jpgBuf] = await cv.imencodeAsync('.jpg', img, [IMWRITE_JPEG_QUALITY, 90]);
const decoded = await cv.imdecodeAsync(pngBuf); // Mat | null

// File I/O (imread returns null on unreadable paths)
await cv.imwriteAsync('out.jpg', img, [IMWRITE_JPEG_QUALITY, 90]);
const grayFromDisk = await cv.imreadAsync('out.jpg', IMREAD_GRAYSCALE);

console.log({
  okPng,
  okJpg,
  jpgBytes: jpgBuf.length,
  hasPngReader: cv.haveImageReader('out.png'),
  hasJpgWriter: cv.haveImageWriter('out.jpg'),
});
decoded?.release();
grayFromDisk?.release();
```

---

## 3. Filtering, Thresholding, Contours & Drawing (`src/cv.ts`, `src/mat.ts`)

```ts
import cv, {
  CHAIN_APPROX_SIMPLE,
  COLOR_BGR2GRAY,
  CV_32F,
  CV_8UC3,
  FILLED,
  FONT_HERSHEY_SIMPLEX,
  LINE_AA,
  MORPH_CLOSE,
  MORPH_RECT,
  Mat,
  RETR_EXTERNAL,
  THRESH_BINARY,
  THRESH_OTSU,
} from 'tayra-cv';

using canvas = Mat.zeros(160, 240, CV_8UC3);
canvas
  .rectangle([30, 30, 80, 60], [200, 220, 240], FILLED)
  .circle([170, 90], 30, [0, 255, 128], FILLED)
  .putText('TayraCV', [20, 145], FONT_HERSHEY_SIMPLEX, 0.7, [255, 255, 255], 2, LINE_AA);

using gray = await cv.cvtColorAsync(canvas, COLOR_BGR2GRAY);
using blurred = await cv.GaussianBlurAsync(gray, [5, 5], 1.4);
using sobelX = cv.Sobel(blurred, CV_32F, 1, 0, 3);
using edges = await cv.CannyAsync(blurred, 40, 120);

const [otsuThresh, binary] = await cv.thresholdAsync(
  blurred,
  0,
  255,
  THRESH_BINARY | THRESH_OTSU
);
using kernel = cv.getStructuringElement(MORPH_RECT, [5, 5]);
using closed = await cv.morphologyExAsync(binary, MORPH_CLOSE, kernel);

const [contours, hierarchy] = await cv.findContoursAsync(
  closed,
  RETR_EXTERNAL,
  CHAIN_APPROX_SIMPLE
);
const [numLabels, labels, stats, centroids] = cv.connectedComponentsWithStats(closed);

console.log({
  otsuThresh,
  contourCount: contours.length,
  hierarchyLen: hierarchy.length,
  bbox0: contours[0] ? cv.boundingRect(contours[0]) : null,
  numLabels,
});
[binary, labels, stats, centroids].forEach((m) => m.release());
```

Additional exports: `resize`, `getRotationMatrix2D`, `warpAffine`, `warpPerspective`, `remap`, `getAffineTransform`, `getPerspectiveTransform`, `invertAffineTransform`, `pyrUp`, `pyrDown`, `blur`, `medianBlur`, `bilateralFilter`, `Scharr`, `Laplacian`, `boxFilter`, `filter2D`, `copyMakeBorder`, `adaptiveThreshold`, `erode`, `dilate`, `equalizeHist`, `calcHist`, `applyColorMap`, `matchTemplate`, `drawContours`, `contourArea`, `arcLength`, `approxPolyDP`, `moments`, `minAreaRect`, `minEnclosingCircle`, `convexHull`, `convexityDefects`, `pointPolygonTest`, `distanceTransform`, `connectedComponents`, `watershed`, `grabCut`, `HoughLines`, `HoughLinesP`, `HoughCircles`, `goodFeaturesToTrack`, `cornerHarris`, `cornerSubPix`.

---

## 4. Features2D & FLANN (`src/features2d.ts`)

```ts
import cv, { CV_8UC1, FILLED, Mat, NORM_HAMMING, RANSAC } from 'tayra-cv';

using img1 = Mat.zeros(200, 200, CV_8UC1);
img1.rectangle([30, 30, 60, 40], 220, FILLED).circle([130, 110], 25, 200, 3);
using img2 = img1.clone();

// ORB + BFMatcher
using orb = cv.ORB.create(200);
const [kp1, des1] = orb.detectAndCompute(img1);
const [kp2, des2] = orb.detectAndCompute(img2);
using bf = cv.BFMatcher.create(NORM_HAMMING, true);
const matches = bf.match(des1, des2);

// SIFT + FLANN + Homography
using sift = cv.SIFT.create(200);
const [skp1, sdes1] = await sift.detectAndComputeAsync(img1);
const [skp2, sdes2] = await sift.detectAndComputeAsync(img2);
using flann = cv.FlannBasedMatcher.create();
const knn = await flann.knnMatchAsync(sdes1, sdes2, 2);
const good = knn
  .filter((pair) => pair.length === 2 && pair[0]!.distance < 0.75 * pair[1]!.distance)
  .map((pair) => pair[0]!);

if (good.length >= 4) {
  const srcPts = good.map((m) => skp1[m.queryIdx]!.pt);
  const dstPts = good.map((m) => skp2[m.trainIdx]!.pt);
  const [H, inliers] = cv.findHomography(srcPts, dstPts, RANSAC, 3.0);
  H.release();
  inliers.release();
}

using matchVis = cv.drawMatches(img1, kp1, img2, kp2, matches.slice(0, 10));
[des1, des2, sdes1, sdes2].forEach((m) => m.release());
```

Also available: `AKAZE`, `BRISK`, `FastFeatureDetector`, `AgastFeatureDetector`, `MSER`, `SimpleBlobDetector`, `drawKeypoints`, `drawMatchesKnn`.

---

## 5. Camera Calibration, Pose & Stereo (`src/calib3d.ts`)

```ts
import cv, { CV_64FC1, CV_8UC1, FILLED, INTER_LINEAR, CV_32FC1, Mat, type Point3f } from 'tayra-cv';

using K = Mat.fromBuffer(3, 3, CV_64FC1, new Float64Array([500, 0, 160, 0, 500, 120, 0, 0, 1]));
using dist = Mat.zeros(1, 5, CV_64FC1);
using rvec = Mat.fromBuffer(3, 1, CV_64FC1, new Float64Array([0.1, -0.2, 0.3]));
using tvec = Mat.fromBuffer(3, 1, CV_64FC1, new Float64Array([0.5, -0.3, 6.0]));

const [R, jacobian] = cv.Rodrigues(rvec);
const objPts: Point3f[] = [
  { x: 0, y: 0, z: 0 },
  { x: 1, y: 0, z: 0 },
  { x: 1, y: 1, z: 0 },
  { x: 0, y: 1, z: 0 },
  { x: 0.5, y: 0.5, z: 0.5 },
  { x: -0.5, y: 0.5, z: 0.2 },
];
const [proj] = cv.projectPoints(objPts, rvec, tvec, K, dist);
const imgPts = objPts.map((_, i) => {
  const [x, y] = proj.at(i, 0) as number[];
  return { x: x!, y: y! };
});
const [ok, estRvec, estTvec] = cv.solvePnP(objPts, imgPts, K, dist);

// Undistort remap + StereoBM
const [map1, map2] = cv.initUndistortRectifyMap(K, dist, null, K, [64, 64], CV_32FC1);
using left = Mat.zeros(64, 96, CV_8UC1);
using right = Mat.zeros(64, 96, CV_8UC1);
left.rectangle([30, 20, 20, 20], 200, FILLED);
right.rectangle([26, 20, 20, 20], 200, FILLED);

using stereo = cv.StereoBM.create(16, 5);
using disparity = await stereo.computeAsync(left, right);

console.log({ ok, tz: estTvec.at(2, 0), dispType: disparity.type });
[R, jacobian, proj, estRvec, estTvec, map1, map2].forEach((m) => m.release());
```

Also available: `findChessboardCorners`, `drawChessboardCorners`, `calibrateCamera`, `getOptimalNewCameraMatrix`, `undistort`, `undistortPoints`, `findFundamentalMat`, `findEssentialMat`, `recoverPose`, `solvePnPRansac`, `perspectiveTransform`, `triangulatePoints`, `StereoSGBM`, `fisheye`.

---

## 6. Object Detection & ArUco (`src/objdetect.ts`)

```ts
import cv, { BORDER_CONSTANT, COLOR_GRAY2BGR, CV_8UC1, Mat } from 'tayra-cv';

// ArUco marker generation + async detection
const dict = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_5X5_50);
using rawMarker = cv.aruco.generateImageMarker(dict, 12, 100);
using padded = cv.copyMakeBorder(rawMarker, 25, 25, 25, 25, BORDER_CONSTANT, 255);

const detector = new cv.aruco.ArucoDetector(dict);
const [corners, ids, rejected] = await detector.detectMarkersAsync(padded);

using vis = cv.cvtColor(padded, COLOR_GRAY2BGR);
cv.aruco.drawDetectedMarkers(vis, corners, ids);

// QR, HOG people detector, and CascadeClassifier
const qr = new cv.QRCodeDetector();
const [qrText] = await qr.detectAndDecodeAsync(padded);

const hog = new cv.HOGDescriptor();
hog.setSVMDetector(cv.HOGDescriptor.getDefaultPeopleDetector());
const [rects, weights] = hog.detectMultiScale(padded);

const [grouped] = cv.groupRectangles([[10, 10, 30, 30], [12, 11, 30, 30]], 1);

console.log({ detected: ids?.at(0, 0), rejected: rejected.length, qrText, rects, weights, grouped });
ids?.release();
```

`CascadeClassifier` example:

```ts
const cascade = new cv.CascadeClassifier('haarcascade_frontalface_default.xml');
const [faces] = await cascade.detectMultiScaleAsync(padded, 1.1, 3);
console.log('Faces:', faces.length);
```

---

## 7. Computational Photography (`src/photo.ts`)

```ts
import cv, { CV_8UC1, CV_8UC3, FILLED, INPAINT_TELEA, Mat } from 'tayra-cv';

using src = new Mat(64, 64, CV_8UC3, [100, 140, 180]);
src.circle([32, 32], 12, [40, 200, 90], FILLED);

using mask = Mat.zeros(64, 64, CV_8UC1);
mask.rectangle([28, 28, 8, 8], 255, FILLED);

using inpainted = await cv.inpaintAsync(src, mask, 3, INPAINT_TELEA);
using denoised = await cv.fastNlMeansDenoisingAsync(mask);
using styled = cv.stylization(src);
using enhanced = cv.detailEnhance(src);
const [sketchGray, sketchColor] = cv.pencilSketch(src);

[sketchGray, sketchColor].forEach((m) => m.release());
```

Also available: `fastNlMeansDenoisingColored`, `edgePreservingFilter`, `decolor`, `seamlessClone`, `colorChange`, `illuminationChange`, `textureFlattening`, `createMergeMertens`, `createTonemapDrago`, `createTonemapReinhard`.

---

## 8. Optical Flow, Background Subtraction & Tracking (`src/video.ts`)

```ts
import cv, { CV_32FC1, CV_8UC1, FILLED, Mat } from 'tayra-cv';

using f1 = Mat.zeros(64, 64, CV_8UC1);
f1.rectangle([16, 16, 16, 16], 255, FILLED);
using f2 = Mat.zeros(64, 64, CV_8UC1);
f2.rectangle([20, 18, 16, 16], 255, FILLED);

// Sparse & dense optical flow
const pts1 = cv.goodFeaturesToTrack(f1, 10, 0.01, 4);
const [pts2, status] = cv.calcOpticalFlowPyrLK(f1, f2, pts1);
using flow = await cv.calcOpticalFlowFarnebackAsync(f1, f2);

// Background subtractor
using mog2 = cv.createBackgroundSubtractorMOG2();
using fg1 = mog2.apply(f1);
using fg2 = await mog2.applyAsync(f2);

// KalmanFilter
const kf = new cv.KalmanFilter(2, 1, 0, CV_32FC1);
kf.transitionMatrix = Mat.fromBuffer(2, 2, CV_32FC1, new Float32Array([1, 1, 0, 1]));
kf.measurementMatrix = Mat.fromBuffer(1, 2, CV_32FC1, new Float32Array([1, 0]));
using predicted = kf.predict();
using measurement = Mat.fromBuffer(1, 1, CV_32FC1, new Float32Array([5]));
using corrected = kf.correct(measurement);

console.log({ pts2: pts2.length, status, flowShape: flow.shape, motionPx: fg2.countNonZero() });
```

Also available: `createBackgroundSubtractorKNN`, `findTransformECC`, `CamShift`, `meanShift`, `TrackerMIL` / `TrackerMIL_create`.

---

## 9. Video I/O & HighGUI (`src/videoio.ts`, `src/highgui.ts`)

```ts
import cv, { CV_8UC3, Mat, VideoCapture, VideoWriter } from 'tayra-cv';

const fourcc = VideoWriter.fourcc('M', 'J', 'P', 'G');
using writer = new VideoWriter('clip.avi', fourcc, 15, [64, 48]);
if (writer.isOpened()) {
  using frame = new Mat(48, 64, CV_8UC3, [0, 128, 255]);
  await writer.writeAsync(frame);
}

using cap = new VideoCapture('clip.avi');
const [ok, frame] = await cap.readAsync();
if (ok && frame && cv.hasHighgui) {
  cv.namedWindow('Clip', cv.WINDOW_AUTOSIZE);
  cv.imshow('Clip', frame);
  cv.waitKey(10);
  cv.destroyAllWindows();
}
frame?.release();
```

See [Video & USB Cameras](./video-and-cameras.md) for live USB/V4L2 camera capture.

---

## 10. Machine Learning (`src/ml.ts`)

```ts
import cv, { CV_32FC1, CV_32SC1, Mat } from 'tayra-cv';

using samples = Mat.fromBuffer(
  4,
  2,
  CV_32FC1,
  new Float32Array([0, 0, 0.2, 0.2, 10, 10, 10.2, 10.2])
);
using labels = Mat.fromBuffer(4, 1, CV_32SC1, new Int32Array([0, 0, 1, 1]));
using query = Mat.fromBuffer(2, 2, CV_32FC1, new Float32Array([0.1, 0.1, 9.9, 9.9]));

const svm = cv.ml.SVM.create();
svm.setType(cv.ml.SVM_C_SVC);
svm.setKernel(cv.ml.SVM_LINEAR);
svm.train(samples, cv.ml.ROW_SAMPLE, labels);

const [, pred] = svm.predict(query);
console.log('Predictions:', pred.at(0, 0), pred.at(1, 0));
pred.release();
```

Models in `cv.ml`: `SVM`, `KNearest`, `RTrees`, `DTrees`, `Boost`, `ANN_MLP`, `LogisticRegression`, `NormalBayesClassifier`, `EM`.

---

## 11. Panorama Stitching (`src/stitching.ts`)

```ts
import cv, { STITCHER_OK, STITCHER_PANORAMA } from 'tayra-cv';

using img1 = cv.imread('left.jpg');
using img2 = cv.imread('right.jpg');
using stitcher = cv.Stitcher.create(STITCHER_PANORAMA);

if (img1 && img2) {
  const [status, pano] = await stitcher.stitchAsync([img1, img2]);
  if (status === STITCHER_OK && pano) {
    await cv.imwriteAsync('panorama.jpg', pano);
    pano.release();
  }
}
```

---

## 12. Deep Neural Networks (`src/dnn.ts`)

```ts
import cv, { CV_8UC3, Mat } from 'tayra-cv';

using img = new Mat(64, 64, CV_8UC3, [120, 160, 200]);

// Create 4D NCHW blob [1, 3, 224, 224]
using blob = cv.dnn.blobFromImage(img, 1 / 255, [224, 224], [0, 0, 0], true, false);
console.log('Blob shape:', blob.shape); // [1, 3, 224, 224]

// Run ONNX model asynchronously
const net = cv.dnn.readNetFromONNX('model.onnx');
net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV);
net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU);
net.setInput(blob);
using output = await net.forwardAsync();

// Non-maximum suppression
const kept = cv.dnn.NMSBoxes(
  [
    [10, 10, 40, 40],
    [12, 12, 40, 40],
    [100, 100, 40, 40],
  ],
  [0.95, 0.85, 0.75],
  0.5,
  0.4
);
console.log('Kept box indices:', kept);
```

Also supported: `dnn.blobFromImages`, `dnn.readNet`, `dnn.readNetFromTensorflow`, `dnn.readNetFromCaffe`, and `net.forwardAsync(['out1', 'out2'])`.
