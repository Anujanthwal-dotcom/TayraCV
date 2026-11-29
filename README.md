# tayra

Node.js / TypeScript OpenCV 4.10.0 bindings built directly on N-API (`node-addon-api`) with a self-contained statically linked OpenCV build—no system OpenCV installation required.

## Highlights

- **Zero runtime OpenCV dependencies**: Static OpenCV 4.10.0 compiled directly into `tayra.node` with bundled JPEG, PNG, WebP, Zlib, Protobuf, Flatbuffers, and Quirc.
- **Full TypeScript API (`ESM` + `CJS` + `.d.ts`)**: `Mat`, `imgproc`, `imgcodecs`, `videoio` (USB/RTSP/V4L2/file capture & writer), `features2d`, `calib3d`, `objdetect` (QR, HOG, Haar cascade), `photo`, `video` (optical flow, background subtraction), `ml` (SVM, KNearest), `stitching`, `dnn`, and optional `highgui`.
- **Production-ready async & worker support**: Context-aware N-API addon compatible with `worker_threads`, libuv thread-pool `*Async()` operations, explicit `.release()` and `[Symbol.dispose]()` (`using`), and verified SHA-256 prebuild downloads.
- **Headless server friendly**: Default Linux prebuilds are compiled without GTK3 / X11 / Wayland / libdc1394 dependencies (`TAYRA_GUI=1` opts into GTK3 `highgui` on Linux desktops).

## Requirements & Installation

```bash
npm install tayra
# or
pnpm add tayra
```

Prebuilt N-API v8 binaries are downloaded automatically during `install` from GitHub Releases and verified against `SHA256SUMS.txt`. If no prebuild is available for your platform/arch, `scripts/install.mjs` falls back to compiling OpenCV 4.10.0 statically from source via CMake (`cmake`, C++17 compiler, Python 3).

### Environment Flags

| Variable | Effect |
| --- | --- |
| `TAYRA_GUI=1` | Linux: prefer `-gui` prebuild or force GTK3 `highgui` during source build |
| `TAYRA_HEADLESS=1` | Force headless build (no `highgui` / GTK3) |
| `TAYRA_SKIP_INSTALL=1` | Skip native binary download/build during install |
| `TAYRA_PREBUILD_PATH` | Override path to `tayra.node` at runtime |
| `TAYRA_PREBUILD_MIRROR` | Custom base URL hosting prebuild tarballs and `SHA256SUMS.txt` |

## Quick Start

```ts
import { Mat, CV_8UC3, imwrite, cvtColor, COLOR_BGR2GRAY, GaussianBlur, Canny } from 'tayra';

using img = new Mat(240, 320, CV_8UC3, [20, 80, 200]);
using gray = cvtColor(img, COLOR_BGR2GRAY);
using blurred = GaussianBlur(gray, [5, 5], 1.5);
using edges = Canny(blurred, 50, 150);

imwrite('edges.png', edges);
```

### USB Camera Capture (`videoio`)

```ts
import { VideoCapture, CAP_V4L2, CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT } from 'tayra';

using cap = new VideoCapture(0, CAP_V4L2);
cap.set(CAP_PROP_FRAME_WIDTH, 1280);
cap.set(CAP_PROP_FRAME_HEIGHT, 720);

if (cap.isOpened()) {
  const [ok, frame] = await cap.readAsync();
  if (ok && frame) {
    console.log('Backend:', cap.getBackendName(), 'Shape:', frame.shape);
    frame.release();
  }
}
```

### Async & Worker Threads

All native OpenCV buffers live outside V8's heap, so call `.release()` (or use TypeScript `using`) promptly in tight loops. Long-running `*Async()` calls execute on libuv worker threads and hold internal state via `std::shared_ptr`, making fire-and-forget or unretained promises safe even across GC cycles. Both main threads and Node.js `worker_threads` are supported.

## Development & Scripts

```bash
pnpm install
HOME=/tmp pnpm build   # compiles OpenCV + tayra.node + dist/ bundle
pnpm typecheck          # tsc --noEmit
pnpm test               # vitest suite
pnpm prebuild           # copies tayra.node into prebuilds/<platform>-<arch> & checks ldd/otool
```

## Documentation

Detailed developer guides live in [`docs/`](./docs/README.md):

- [Getting Started](./docs/getting-started.md) — installation, SHA-256 prebuild verification, headless vs GUI builds
- [Mat & Memory Model](./docs/mat-and-memory.md) — `Mat`, 4D blobs, `.release()` / `using`, `*Async()`, `worker_threads`
- [API Reference](./docs/api-reference.md) — all OpenCV modules and TypeScript signatures
- [Video & USB Cameras](./docs/video-and-cameras.md) — V4L2/USB capture, async frame loops, optional `highgui`
- [Architecture & Contributing](./docs/architecture.md) — C++ N-API layout, static OpenCV CMake build, safety rules

## License

[MIT](./LICENSE)
