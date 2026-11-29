<div align="center">
  <img src="./assets/tayracv-logo.png" alt="TayraCV Logo" width="176" />

  <h1>TayraCV (<code>tayra-cv</code>)</h1>

  <p>
    <strong>Self-contained, production-ready OpenCV 4.10.0 bindings for Node.js &amp; TypeScript.</strong><br />
    Named after the agile neotropical <em>Eira barbara</em> — zero system OpenCV setup, Python <code>cv2</code> ergonomics, and N-API v8 safety.
  </p>

  <p>
    <a href="https://github.com/Anujanthwal-dotcom/TayraCV"><img src="https://img.shields.io/badge/GitHub-TayraCV-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub TayraCV" /></a>
    <img src="https://img.shields.io/badge/OpenCV-4.10.0%20static-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV 4.10.0" />
    <img src="https://img.shields.io/badge/Node.js-%3E%3D18.0.0-339933?style=flat-square&logo=nodedotjs&logoColor=white" alt="Node.js >= 18" />
    <img src="https://img.shields.io/badge/N--API-v8-06B6D4?style=flat-square" alt="N-API v8" />
    <img src="https://img.shields.io/badge/TypeScript-ESM%20%2B%20CJS%20%2B%20.d.ts-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" />
    <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=flat-square" alt="MIT License" />
  </p>

  <p>
    <a href="https://github.com/Anujanthwal-dotcom/TayraCV">Repository</a> ·
    <a href="https://github.com/Anujanthwal-dotcom/TayraCV/releases">Releases</a> ·
    <a href="https://github.com/Anujanthwal-dotcom/TayraCV/issues">Issues</a> ·
    <a href="./docs/README.md">Developer Docs</a>
  </p>
</div>

---

## Why TayraCV?

- **Zero System OpenCV Required**: Statically links OpenCV `4.10.0` plus bundled `zlib`, `libjpeg-turbo`, `libpng`, `libwebp`, `protobuf`, `flatbuffers`, and `quirc` directly into `tayra-cv.node` with hidden internal symbols (`-Wl,--exclude-libs=ALL` on Linux).
- **Server & Container Ready**: Default Linux prebuilds compile headless (`TAYRACV_HEADLESS=1`) with **zero GTK3, X11, Wayland, or `libdc1394` runtime dependencies** — opt into desktop GUI windows on Linux anytime with `TAYRACV_GUI=1`.
- **Verified Prebuild Distribution**: GitHub Release archives are verified against `SHA256SUMS.txt` before extraction during `install`, falling back to static CMake compilation if no prebuild matches.
- **Python `cv2` Ergonomics + TypeScript Safety**: Familiar tuple returns (`[ok, buf]`, `[contours, hierarchy]`, `[thresh, dst]`), 2D/3D/4D `Mat.shape`, named & default `cv` exports, plus deterministic `[Symbol.dispose]()` (`using`) cleanup.
- **Async & `worker_threads` Safe**: Heavy work runs on libuv threads via `*Async()` using `std::shared_ptr<State>` ownership, with per-`Napi::Env` instance isolation across Node.js `worker_threads`.

---

## Installation

```bash
npm install tayra-cv
# or
pnpm add tayra-cv
```

On Linux desktops where you want `cv.imshow()` / GTK3 windows, set `TAYRACV_GUI=1`:

```bash
TAYRACV_GUI=1 npm install tayra-cv
```

---

## Quick Start

### Image Processing & In-Memory Codecs

```ts
import {
  Mat,
  CV_8UC3,
  COLOR_BGR2GRAY,
  FILLED,
  cvtColor,
  GaussianBlurAsync,
  CannyAsync,
  imencodeAsync,
} from 'tayra-cv';

using img = new Mat(240, 320, CV_8UC3, [20, 40, 60]);
img.rectangle([40, 40, 140, 120], [0, 200, 255], FILLED);

using gray = cvtColor(img, COLOR_BGR2GRAY);
using blurred = await GaussianBlurAsync(gray, [5, 5], 1.5);
using edges = await CannyAsync(blurred, 50, 150);

const [ok, png] = await imencodeAsync('.png', edges);
console.log({ ok, shape: edges.shape, bytes: png.length });
```

### USB / V4L2 Camera Capture

```ts
import cv, {
  VideoCapture,
  VideoWriter,
  CAP_ANY,
  CAP_V4L2,
  CAP_PROP_FOURCC,
  CAP_PROP_FRAME_WIDTH,
  CAP_PROP_FRAME_HEIGHT,
} from 'tayra-cv';

const backend = process.platform === 'linux' ? CAP_V4L2 : CAP_ANY;
using cap = new VideoCapture(0, backend);

if (cap.isOpened()) {
  cap.set(CAP_PROP_FOURCC, VideoWriter.fourcc('M', 'J', 'P', 'G'));
  cap.set(CAP_PROP_FRAME_WIDTH, 1280);
  cap.set(CAP_PROP_FRAME_HEIGHT, 720);

  const [ok, frame] = await cap.readAsync();
  if (ok && frame) {
    console.log({ backend: cap.getBackendName(), shape: frame.shape, gui: cv.hasHighgui });
    frame.release();
  }
}
```

### 4D DNN Blobs & Non-Maximum Suppression

```ts
import cv, { CV_8UC3, Mat } from 'tayra-cv';

using img = new Mat(256, 256, CV_8UC3, [120, 160, 200]);
using blob = cv.dnn.blobFromImage(img, 1 / 255, [224, 224], [0, 0, 0], true);

console.log('4D NCHW shape:', blob.shape); // [1, 3, 224, 224]

const kept = cv.dnn.NMSBoxes(
  [
    [10, 10, 50, 50],
    [12, 12, 50, 50],
    [150, 150, 50, 50],
  ],
  [0.95, 0.85, 0.75],
  0.5,
  0.4
);
console.log('Kept detections:', kept); // [0, 2]
```

---

## Included OpenCV Modules

| Module | Highlights |
| --- | --- |
| **`core`** | `Mat` (2D/3D/4D `shape`, `roi`, `Buffer`/`TypedArray`), arithmetic, channels, `minMaxLoc`, `kmeans`, `SVDecomp`, `eigen`, `PCACompute` |
| **`imgcodecs`** | `imread`, `imwrite`, `imdecode`, `imencode` (PNG, JPEG, WebP), `haveImageReader`, `haveImageWriter` |
| **`imgproc`** | `cvtColor`, `resize`, `GaussianBlur`, `Sobel`, `Canny`, `threshold`, `morphologyEx`, `findContours`, `connectedComponentsWithStats`, `Hough*`, drawing |
| **`features2d` + `flann`** | `ORB`, `SIFT`, `AKAZE`, `BRISK`, `FAST`, `MSER`, `SimpleBlobDetector`, `BFMatcher`, `FlannBasedMatcher`, `drawMatches` |
| **`calib3d`** | `calibrateCamera`, `solvePnP`, `solvePnPRansac`, `findHomography`, `undistort`, `Rodrigues`, `StereoBM`, `StereoSGBM`, `fisheye` |
| **`objdetect`** | `aruco` (`ArucoDetector`, markers & pose), `QRCodeDetector`, `HOGDescriptor`, `CascadeClassifier`, `groupRectangles` |
| **`photo`** | `inpaint`, `fastNlMeansDenoising`, `stylization`, `pencilSketch`, `detailEnhance`, `seamlessClone`, HDR merge/tonemapping |
| **`video`** | `calcOpticalFlowPyrLK`, `calcOpticalFlowFarneback`, `createBackgroundSubtractorMOG2`/`KNN`, `KalmanFilter`, `TrackerMIL` |
| **`videoio` + `highgui`** | `VideoCapture`, `VideoWriter`, V4L2/USB camera control, MJPEG `.avi`, optional GTK3/Cocoa/Win32 `imshow` (`hasHighgui`) |
| **`ml`** | `SVM`, `KNearest`, `RTrees`, `DTrees`, `Boost`, `ANN_MLP`, `LogisticRegression`, `NormalBayesClassifier`, `EM` |
| **`stitching`** | `Stitcher.create()` + `stitch` / `stitchAsync` |
| **`dnn`** | `blobFromImage`, `blobFromImages`, `NMSBoxes`, `readNet`, `readNetFromONNX`, `readNetFromTensorflow`, `readNetFromCaffe` |

---

## Environment Variables

| Variable | Stage | Behavior |
| --- | --- | --- |
| `TAYRACV_GUI=1` | Install / Build | Linux: fetch `-gui` prebuild or force `-DWITH_GTK=ON` |
| `TAYRACV_HEADLESS=1` | Build | Force headless OpenCV (`highgui` omitted, `-DWITH_GTK=OFF`) |
| `TAYRACV_SKIP_INSTALL=1` | Install | Skip prebuild download and native compilation |
| `TAYRACV_PREBUILD_PATH` | Runtime | Load an explicit `.node` binary path |
| `TAYRACV_PREBUILD_MIRROR` | Install | Base URL serving release `.tar.gz` archives and `SHA256SUMS.txt` |

---

## Developer Documentation & Examples

Complete guides with terminal commands and code snippets live in [`docs/`](./docs/README.md):

- [**Getting Started**](./docs/getting-started.md) — Prebuild verification, headless vs GUI mode, ESM/CJS/TS configuration
- [**Mat & Memory Model**](./docs/mat-and-memory.md) — `Mat` API, 4D tensors, `.release()` / `using`, async lifecycle, `worker_threads`
- [**API Reference**](./docs/api-reference.md) — Code examples for all 12 functional areas
- [**Video & USB Cameras**](./docs/video-and-cameras.md) — V4L2 setup, MJPG tuning, `readAsync()`, and live preview
- [**Architecture & Contributing**](./docs/architecture.md) — C++ N-API patterns (`QueueAsync`, `TayraCVInstanceData`), static OpenCV flags, CI/publishing

Try any of the 11 runnable scripts in [`examples/`](./examples):

```bash
pnpm exec tsx examples/01-mat-and-pixels.ts
pnpm exec tsx examples/05-feature-matching-and-homography.ts
pnpm exec tsx examples/11-usb-camera.ts --device 1 --frames 15 --headless
```

---

## Development

```bash
git clone https://github.com/Anujanthwal-dotcom/TayraCV.git
cd TayraCV
pnpm install
HOME=/tmp pnpm build        # static OpenCV + tayra-cv.node + dist/ ESM/CJS/.d.ts
pnpm typecheck              # tsc --noEmit
NODE_OPTIONS="--expose-gc" pnpm test
pnpm prebuild               # stage prebuilds/<platform>-<arch>/tayra-cv.node & verify ldd/otool
```

---

## License

[MIT](./LICENSE) © Anujanthwal-dotcom
