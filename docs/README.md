# TayraCV Developer Documentation

Developer guides and API snippets for **TayraCV** (`tayra-cv`), native Node.js / TypeScript bindings for statically linked OpenCV 4.10.0 via N-API v8 (`node-addon-api`).

## Documentation Map

| Guide | What You Will Learn |
| --- | --- |
| [Getting Started](./getting-started.md) | Package installation commands, headless vs GTK3 GUI prebuilds, ESM/CJS/TS setups, runtime overrides |
| [Mat & Memory Model](./mat-and-memory.md) | Creating `Mat` instances, Buffer/TypedArray interop, 2D/3D/4D `shape`, `using` / `.release()`, `worker_threads` |
| [API Reference](./api-reference.md) | Copy-pasteable TypeScript code snippets and exports for all 13 OpenCV modules |
| [Video & USB Cameras](./video-and-cameras.md) | USB/V4L2 camera selection, `MJPG` tuning, `readAsync()`, `VideoWriter`, and `highgui` live windows |
| [Architecture & Contributing](./architecture.md) | C++ N-API patterns (`QueueAsync`, `TayraCVInstanceData`), static OpenCV build commands, `ldd` checks, CI/releases |

## Quick Verification Commands

```bash
# Install and compile (in a source checkout)
pnpm install
HOME=/tmp pnpm build

# Run TypeScript type checks and all 29 Vitest tests
pnpm typecheck
NODE_OPTIONS="--expose-gc" pnpm test

# Run any TypeScript example directly
pnpm exec tsx examples/01-mat-and-pixels.ts
pnpm exec tsx examples/11-usb-camera.ts --device 1 --frames 15 --headless
```

## Minimal End-to-End Example

```ts
import {
  Mat,
  CV_8UC3,
  COLOR_BGR2GRAY,
  FILLED,
  cvtColor,
  GaussianBlur,
  Canny,
  imencode,
} from 'tayra-cv';

using img = new Mat(240, 320, CV_8UC3, [20, 40, 60]);
img.rectangle([40, 40, 120, 100], [0, 220, 255], FILLED);

using gray = cvtColor(img, COLOR_BGR2GRAY);
using blurred = GaussianBlur(gray, [5, 5], 1.4);
using edges = Canny(blurred, 50, 150);

const [ok, pngBuffer] = imencode('.png', edges);
console.log({ ok, bytes: pngBuffer.length, shape: edges.shape });
```
