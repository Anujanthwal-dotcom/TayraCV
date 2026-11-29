# Getting Started

## Requirements

- **Node.js `>=18.0.0`** (N-API v8; verified on Node 22/26).
- **No system OpenCV installation required**: OpenCV 4.10.0 and codecs (`zlib`, `libjpeg-turbo`, `libpng`, `libwebp`, `protobuf`, `flatbuffers`, `quirc`) are statically linked into `tayra-cv.node`.
- Source fallback builds (only needed when no prebuild matches) require `cmake`, a C++17 compiler, and `python3`.

## 1. Installation Commands

### Standard Headless Server / Container Install

Default Linux prebuilds are compiled headless (`TAYRACV_HEADLESS=1`: no GTK3, X11, Wayland, or `libdc1394` runtime dependencies):

```bash
npm install tayra-cv
# or
pnpm add tayra-cv
```

Verify the native addon loads and inspect capabilities:

```bash
node -e "import('tayra-cv').then(({ default: cv }) => console.log({ version: cv.opencvVersion, hasHighgui: cv.hasHighgui }))"
```

### Linux Desktop GUI (`imshow` / Windows)

Pass `TAYRACV_GUI=1` during installation so `scripts/install.mjs` selects the `-gui` Linux prebuild (requires runtime GTK3 shared libraries) or compiles OpenCV with `-DWITH_GTK=ON`:

```bash
TAYRACV_GUI=1 npm install tayra-cv
# or force local install script
TAYRACV_GUI=1 TAYRACV_FORCE_INSTALL=1 node scripts/install.mjs
```

### Private Mirrors, Offline Installs, and Overrides

```bash
# Host prebuild .tar.gz archives + SHA256SUMS.txt on an internal mirror
TAYRACV_PREBUILD_MIRROR="https://artifacts.internal.example.com/tayra/v0.1.2" npm install tayra-cv

# Skip install-time download/compile (e.g. multi-stage Docker COPY)
TAYRACV_SKIP_INSTALL=1 npm install tayra-cv

# Point directly to a custom binary at runtime
TAYRACV_PREBUILD_PATH="/opt/native/tayra-cv.node" node dist/app.js
```

## 2. How `scripts/install.mjs` & `src/native.ts` Work

`scripts/install.mjs` executes on package install:

1. Exits if `TAYRACV_SKIP_INSTALL=1`, or if `src/` exists unless `TAYRACV_FORCE_INSTALL=1`.
2. Reuses `prebuilds/<platform>-<arch>/tayra-cv.node` if already present.
3. Fetches `SHA256SUMS.txt` from GitHub Releases (or `TAYRACV_PREBUILD_MIRROR`), downloads `tayra-cv-v<version>-napi-v8-<platform>-<arch>.tar.gz` (or `-gui.tar.gz` on Linux when `TAYRACV_GUI=1`), verifies the SHA-256 digest before extraction, and aborts with an error if the hash mismatches.
4. Falls back to static OpenCV + `cmake-js` compilation (`node scripts/build-opencv.mjs && cmake-js compile`) if no prebuild is published for the host.

At runtime, `src/native.ts` resolves the addon in priority order:

```ts
// Resolution order inside loadNativeAddon():
// 1. process.env.TAYRACV_PREBUILD_PATH
// 2. <pkgRoot>/prebuilds/<platform>-<arch>/tayra-cv.node
// 3. <pkgRoot>/build/Release/tayra-cv.node
// 4. <pkgRoot>/build/Debug/tayra-cv.node
```

## 3. TypeScript, ESM, and CommonJS Imports

Configure `tsconfig.json` cleanly when using TypeScript 5.2+ `using` disposal:

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "NodeNext",
    "moduleResolution": "NodeNext",
    "lib": ["ES2022", "ESNext.Disposable"],
    "strict": true
  }
}
```

### ESM / TypeScript

```ts
import cv, {
  Mat,
  CV_8UC3,
  imreadAsync,
  CannyAsync,
  imencodeAsync,
} from 'tayra-cv';

const img = await imreadAsync('input.jpg');
if (!img) {
  throw new Error('Failed to decode input.jpg');
}

try {
  using edges = await CannyAsync(img, 50, 150);
  const [ok, png] = await imencodeAsync('.png', edges);
  console.log({ ok, version: cv.CV_VERSION, bytes: png.length });
} finally {
  img.release();
}
```

### CommonJS

```cjs
const { default: cv, Mat, CV_8UC3, imencode } = require('tayra-cv');

const mat = new Mat(100, 100, CV_8UC3, [0, 128, 255]);
const [ok, jpg] = imencode('.jpg', mat);
console.log({ version: cv.opencvVersion, ok, bytes: jpg.length });
mat.release();
```
