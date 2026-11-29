# `Mat` & Memory Management

OpenCV stores pixel arrays outside V8's heap. This guide covers `Mat` construction, 2D/3D/4D shapes, zero-copy views (`roi`), serialization (`Buffer` / `TypedArray`), deterministic disposal, `*Async()`, and `worker_threads`.

## 1. Creating `Mat` Instances

```ts
import {
  Mat,
  CV_8UC1,
  CV_8UC3,
  CV_32FC1,
  type MatShape,
  type TypedArray,
} from 'tayra-cv';

// Blank, constant, identity, and filled matrices
const empty = new Mat();
const zeros = Mat.zeros(4, 5, CV_8UC3);
const ones = Mat.ones(3, 3, CV_32FC1);
const eye = Mat.eye(4, 4, CV_32FC1);
const filled = new Mat(2, 2, CV_8UC1, 42);

// From TypedArray or Node Buffer (copies raw bytes into a contiguous cv::Mat)
const bytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9]);
const mat3x3 = Mat.fromBuffer(3, 3, CV_8UC1, bytes);
const matTyped = Mat.fromTypedArray(3, 3, CV_8UC1, bytes);

[empty, zeros, ones, eye, filled, mat3x3, matTyped].forEach((m) => m.release());
```

## 2. Inspecting Shapes (2D, 3D, 4D) & DTypes

`Mat.shape` handles grayscale 2D images, multi-channel 2D images, and N-dimensional tensors such as 4D DNN blobs:

```ts
import cv, { Mat, CV_8UC1, CV_8UC3 } from 'tayra-cv';

const gray = Mat.zeros(48, 64, CV_8UC1);
console.log(gray.dims, gray.shape, gray.dtype); // 2, [48, 64], 'uint8'

const bgr = new Mat(48, 64, CV_8UC3, [100, 150, 200]);
console.log(bgr.dims, bgr.shape); // 2, [48, 64, 3]

// 4D DNN NCHW tensor
const blob = cv.dnn.blobFromImage(bgr, 1 / 255, [20, 16], [0, 0, 0], true);
console.log(blob.dims, blob.shape, blob.dtype); // 4, [1, 3, 16, 20], 'float32'

[gray, bgr, blob].forEach((m) => m.release());
```

## 3. Pixel Access, ROIs, Reshaping, and Buffer Extraction

```ts
import { Mat, CV_8UC1, CV_8UC3, CV_32FC1 } from 'tayra-cv';

// Pixel reads & in-place writes
const bgr = Mat.zeros(4, 5, CV_8UC3);
bgr.set(1, 2, [10, 20, 30]);
const pixel = bgr.at(1, 2); // [10, 20, 30]

// ROI header shares backing memory with parent Mat (zero copy)
const src = Mat.fromBuffer(3, 3, CV_8UC1, new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9]));
const roi = src.roi({ x: 1, y: 1, width: 2, height: 2 });
console.log(Array.from(roi.toBuffer())); // [5, 6, 8, 9]

// Deep clone, type scaling, and reshaping
const cloned = roi.clone();
const scaled = src.convertTo(CV_32FC1, 0.5, 1.0);
const typed = scaled.toTypedArray(); // Float32Array [1.5, 2.0, ..., 5.5]
const rowVec = scaled.clone().reshape(1, 1); // shape: [1, 9]

console.log({ pixel, isFloat32: typed instanceof Float32Array, rowShape: rowVec.shape });
[bgr, src, roi, cloned, scaled, rowVec].forEach((m) => m.release());
```

## 4. Deterministic Memory Cleanup (`using` and `.release()`)

Every `Mat` and stateful wrapper implements `.release()` and `[Symbol.dispose]()`. Use `using` or `try`/`finally` in request handlers and frame loops:

```ts
import { Mat, CV_8UC3, COLOR_BGR2GRAY, cvtColor, imencode } from 'tayra-cv';

export function pngThumbnail(bgr: Mat, width: number, height: number): Buffer {
  using resized = bgr.resize([width, height]);
  using gray = cvtColor(resized, COLOR_BGR2GRAY);
  const [ok, png] = imencode('.png', gray);
  if (!ok) throw new Error('PNG encoding failed');
  return png;
}
```

Manual loop disposal pattern (when variables outlive an inner block):

```ts
const mat = Mat.zeros(720, 1280, CV_8UC3);
try {
  // ... process mat
} finally {
  mat.release();
}
```

## 5. Libuv Thread Pool (`*Async()`) & GC Safety

CPU-intensive calls execute on libuv worker threads via `*Async()`. Stateful wrappers (`VideoCapture`, `VideoWriter`, `BackgroundSubtractor`, `CascadeClassifier`, `Stitcher`, `dnn.Net`) hold an internal `std::shared_ptr<State>` captured by the background worker, so dropping a JS wrapper reference before `await` completes cannot cause use-after-free:

```ts
import cv, { CV_8UC1, FILLED, Mat } from 'tayra-cv';

// Safe even if the BackgroundSubtractor wrapper goes out of scope immediately
function detectMotionOnce(frame: Mat): Promise<Mat> {
  const bgSub = cv.createBackgroundSubtractorMOG2();
  return bgSub.applyAsync(frame);
}

using img = Mat.zeros(64, 64, CV_8UC1);
img.rectangle([10, 10, 20, 20], 255, FILLED);
using fg = await detectMotionOnce(img);
console.log('Foreground pixels:', fg.countNonZero());
```

## 6. Scaling Across Node.js `worker_threads`

`tayra-cv` stores per-`Napi::Env` metadata (`MatWrap` constructor reference and `highgui` callbacks) on `TayraCVInstanceData`, allowing safe parallel execution in `node:worker_threads`:

```ts
// worker-pool.ts
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import cv, { CV_8UC3 } from 'tayra-cv';

if (isMainThread) {
  const results = await Promise.all(
    [0, 1, 2].map(
      (id) =>
        new Promise((resolve, reject) => {
          const w = new Worker(new URL(import.meta.url), { workerData: { id } });
          w.once('message', resolve);
          w.once('error', reject);
        })
    )
  );
  console.log('Worker results:', results);
} else {
  using img = new cv.Mat(64, 64, CV_8UC3, [10, 20, 30]);
  using blurred = cv.GaussianBlur(img, [5, 5], 1.2);
  using blob = cv.dnn.blobFromImage(blurred, 1 / 255, [32, 32], [0, 0, 0], true);
  parentPort?.postMessage({ id: workerData.id, shape: blob.shape });
}
```

Run worker code with Node ESM/tsx:

```bash
pnpm exec tsx worker-pool.ts
```
