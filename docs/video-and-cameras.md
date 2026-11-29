# Video I/O & USB Cameras

`tayra-cv` compiles OpenCV `videoio` with V4L2 on Linux (`-DWITH_V4L=ON`, `-DWITH_1394=OFF`), AVFoundation on macOS, and Windows Media Foundation/DirectShow, plus built-in Motion JPEG (`.avi` / `MJPG`) container I/O without requiring FFmpeg or GStreamer.

## 1. Discovering Connected Linux Cameras (CLI + TypeScript)

Inspect available V4L2 nodes from the terminal:

```bash
ls -la /dev/video*
# or read friendly device names:
for f in /sys/class/video4linux/video*/name; do echo "$f: $(cat "$f")"; done
```

Probe openable cameras cleanly in TypeScript:

```ts
import { VideoCapture, CAP_ANY, CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT } from 'tayra-cv';

for (let idx = 0; idx < 8; idx++) {
  using cap = new VideoCapture(idx, CAP_ANY);
  if (cap.isOpened()) {
    console.log({
      index: idx,
      backend: cap.getBackendName(),
      width: cap.get(CAP_PROP_FRAME_WIDTH),
      height: cap.get(CAP_PROP_FRAME_HEIGHT),
    });
  }
}
```

## 2. Opening a USB Camera & Negotiating MJPG Resolution/FPS

Many USB 2.0 webcams default to uncompressed YUYV at low FPS unless `MJPG` is requested explicitly:

```ts
import {
  VideoCapture,
  VideoWriter,
  CAP_ANY,
  CAP_V4L2,
  CAP_PROP_FOURCC,
  CAP_PROP_FRAME_WIDTH,
  CAP_PROP_FRAME_HEIGHT,
  CAP_PROP_FPS,
} from 'tayra-cv';

const backend = process.platform === 'linux' ? CAP_V4L2 : CAP_ANY;
using cap = new VideoCapture(1, backend);

if (!cap.isOpened()) {
  throw new Error('Failed to open USB camera');
}

cap.set(CAP_PROP_FOURCC, VideoWriter.fourcc('M', 'J', 'P', 'G'));
cap.set(CAP_PROP_FRAME_WIDTH, 1280);
cap.set(CAP_PROP_FRAME_HEIGHT, 720);
cap.set(CAP_PROP_FPS, 30);

console.log({
  backend: cap.getBackendName(),
  width: cap.get(CAP_PROP_FRAME_WIDTH),
  height: cap.get(CAP_PROP_FRAME_HEIGHT),
  fps: cap.get(CAP_PROP_FPS),
});
```

Passing explicit OpenCV capture parameters (`cv::VideoCapture::open(index, apiPref, params)`) is also supported:

```ts
import { VideoCapture, CAP_V4L2, CAP_PROP_CONVERT_RGB } from 'tayra-cv';

using cap = new VideoCapture(0, CAP_V4L2, [CAP_PROP_CONVERT_RGB, 1]);
```

## 3. Production Async Capture Loop (Headless or GUI)

Always use `readAsync()` in async services and release every `frame` in `finally`:

```ts
import cv, {
  VideoCapture,
  VideoWriter,
  CAP_V4L2,
  CAP_PROP_FOURCC,
  CAP_PROP_FRAME_WIDTH,
  CAP_PROP_FRAME_HEIGHT,
  FONT_HERSHEY_SIMPLEX,
  LINE_AA,
} from 'tayra-cv';

using cap = new VideoCapture(1, CAP_V4L2);
cap.set(CAP_PROP_FOURCC, VideoWriter.fourcc('M', 'J', 'P', 'G'));
cap.set(CAP_PROP_FRAME_WIDTH, 640);
cap.set(CAP_PROP_FRAME_HEIGHT, 480);

const showGui = cv.hasHighgui && !process.argv.includes('--headless');
if (showGui) {
  cv.namedWindow('TayraCV USB Camera', cv.WINDOW_AUTOSIZE);
}

try {
  for (let i = 0; i < 60; i++) {
    const [ok, frame] = await cap.readAsync();
    if (!ok || !frame) break;

    try {
      frame.putText(`Frame #${i}`, [16, 32], FONT_HERSHEY_SIMPLEX, 0.8, [0, 255, 0], 2, LINE_AA);

      if (showGui) {
        cv.imshow('TayraCV USB Camera', frame);
        const key = cv.waitKey(1);
        if (key === 27 || key === 113) break; // ESC or 'q'
      } else if (i % 15 === 0) {
        const [, jpg] = await cv.imencodeAsync('.jpg', frame);
        console.log(`Captured frame ${i}: shape=${frame.shape.join('x')}, jpg=${jpg.length}B`);
      }
    } finally {
      frame.release();
    }
  }
} finally {
  if (showGui) cv.destroyAllWindows();
}
```

## 4. Interactive Example Script

Run the built-in interactive camera selector and test different flags:

```bash
# Interactive terminal prompt to pick camera index + live window (if GTK/Cocoa/Win32 enabled)
pnpm exec tsx examples/11-usb-camera.ts

# Headless benchmark capturing 15 frames from device 1
pnpm exec tsx examples/11-usb-camera.ts --device 1 --frames 15 --headless

# Auto-select camera 1 non-interactively via stdin
printf "1\n" | pnpm exec tsx examples/11-usb-camera.ts --frames 5 --headless
```

## 5. Recording Video to `.avi` (`VideoWriter`)

```ts
import { VideoWriter, Mat, CV_8UC3, FILLED } from 'tayra-cv';

using writer = new VideoWriter(
  'recording.avi',
  VideoWriter.fourcc('M', 'J', 'P', 'G'),
  15,
  [320, 240]
);

if (!writer.isOpened()) {
  throw new Error('Could not open VideoWriter');
}

for (let i = 0; i < 30; i++) {
  using frame = Mat.zeros(240, 320, CV_8UC3);
  frame.circle([20 + i * 8, 120], 20, [0, 255, 255], FILLED);
  await writer.writeAsync(frame);
}
```
