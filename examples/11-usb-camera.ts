import fs from 'node:fs';
import readline from 'node:readline/promises';
import cv, {
  CAP_ANY,
  CAP_PROP_FOURCC,
  CAP_PROP_FPS,
  CAP_PROP_FRAME_HEIGHT,
  CAP_PROP_FRAME_WIDTH,
  FONT_HERSHEY_SIMPLEX,
  LINE_AA,
  VideoCapture,
  VideoWriter,
  type Mat,
} from '../dist/index.js';

// 11. Interactive USB camera selector + live feed
// Usage:
//   pnpm exec tsx examples/11-usb-camera.ts
//   pnpm exec tsx examples/11-usb-camera.ts --device 1 --frames 15 --headless

interface CameraDevice {
  index: number;
  label: string;
}

function getArg(name: string): string | undefined {
  const idx = process.argv.indexOf(`--${name}`);
  return idx !== -1 && idx + 1 < process.argv.length ? process.argv[idx + 1] : undefined;
}

function readLinuxDeviceName(index: number): string {
  const namePath = `/sys/class/video4linux/video${index}/name`;
  try {
    return fs.readFileSync(namePath, 'utf8').trim();
  } catch {
    return `Camera #${index}`;
  }
}

function discoverCameras(maxProbe = 8): CameraDevice[] {
  const indices: number[] = [];

  if (process.platform === 'linux' && fs.existsSync('/sys/class/video4linux')) {
    for (const entry of fs.readdirSync('/sys/class/video4linux')) {
      const match = /^video(\d+)$/.exec(entry);
      if (match) {
        indices.push(Number(match[1]));
      }
    }
    indices.sort((a, b) => a - b);
  } else {
    for (let i = 0; i < maxProbe; i++) {
      indices.push(i);
    }
  }

  const found: CameraDevice[] = [];
  for (const idx of indices) {
    const probe = new VideoCapture(idx, CAP_ANY);
    if (probe.isOpened()) {
      const w = probe.get(CAP_PROP_FRAME_WIDTH);
      const h = probe.get(CAP_PROP_FRAME_HEIGHT);
      const baseName =
        process.platform === 'linux' ? readLinuxDeviceName(idx) : `Camera #${idx}`;
      found.push({
        index: idx,
        label: w > 0 && h > 0 ? `${baseName} (${w}x${h})` : baseName,
      });
    }
    probe.release();
  }
  return found;
}

async function selectCameraInteractively(): Promise<number | string> {
  const explicit = getArg('device');
  if (explicit !== undefined) {
    return /^\d+$/.test(explicit) ? Number(explicit) : explicit;
  }

  console.log('Scanning available video cameras...');
  const cameras = discoverCameras();
  if (cameras.length === 0) {
    console.error('No openable video cameras detected.');
    process.exit(1);
  }

  console.log('\nAvailable cameras:');
  for (const cam of cameras) {
    console.log(`  [${cam.index}] ${cam.label}`);
  }

  const defaultCam = cameras[0]!;
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  try {
    const answer = (
      await rl.question(`\nSelect camera index or path [default: ${defaultCam.index}]: `)
    ).trim();
    if (!answer) {
      return defaultCam.index;
    }
    return /^\d+$/.test(answer) ? Number(answer) : answer;
  } finally {
    rl.close();
  }
}

async function main(): Promise<void> {
  const source = await selectCameraInteractively();
  const width = Number(getArg('width') ?? '640');
  const height = Number(getArg('height') ?? '480');
  const fps = Number(getArg('fps') ?? '30');
  const maxFrames = Number(getArg('frames') ?? '0'); // 0 = run until 'q' or Esc
  const headless =
    process.argv.includes('--headless') ||
    !cv.hasHighgui ||
    (!process.env.DISPLAY && !process.env.WAYLAND_DISPLAY);

  const cap = new VideoCapture(source, CAP_ANY);
  if (!cap.isOpened()) {
    console.error(
      `Could not open camera source=${String(source)}. Check connection/permissions.`
    );
    process.exit(1);
  }

  if (process.argv.includes('--mjpg')) {
    cap.set(CAP_PROP_FOURCC, VideoWriter.fourcc('MJPG'));
  }
  cap.set(CAP_PROP_FRAME_WIDTH, width);
  cap.set(CAP_PROP_FRAME_HEIGHT, height);
  cap.set(CAP_PROP_FPS, fps);

  const actualW = cap.get(CAP_PROP_FRAME_WIDTH);
  const actualH = cap.get(CAP_PROP_FRAME_HEIGHT);
  const actualFps = cap.get(CAP_PROP_FPS);
  console.log(
    `Opened camera ${String(source)} at ${actualW}x${actualH} @ ${actualFps}fps (gui=${!headless})`
  );

  const windowName = 'TayraCV USB Camera (press q or Esc to quit)';
  let count = 0;
  const startMs = performance.now();

  try {
    if (!headless) {
      cv.namedWindow(windowName, cv.WINDOW_AUTOSIZE);
    }

    while (maxFrames === 0 || count < maxFrames) {
      const [ok, frame]: [boolean, Mat | null] = await cap.readAsync();
      if (!ok || !frame) {
        console.warn('Empty frame received; stopping.');
        break;
      }

      count++;
      const elapsedSec = Math.max((performance.now() - startMs) / 1000, 1e-6);
      const measuredFps = (count / elapsedSec).toFixed(1);

      if (!headless) {
        frame.putText(
          `Cam ${String(source)} | Frame ${count} | ${measuredFps} FPS`,
          [12, 28],
          FONT_HERSHEY_SIMPLEX,
          0.7,
          [0, 255, 0],
          2,
          LINE_AA
        );
        cv.imshow(windowName, frame);
        const key = cv.waitKey(1) & 0xff;
        if (key === 'q'.charCodeAt(0) || key === 27) {
          frame.release();
          break;
        }
      }

      frame.release();
    }
  } finally {
    cap.release();
    if (!headless) {
      cv.destroyAllWindows();
    }
  }

  const totalSec = Math.max((performance.now() - startMs) / 1000, 1e-6);
  console.log(
    `11-usb-camera.ts: captured ${count} frames in ${totalSec.toFixed(2)}s (${(count / totalSec).toFixed(1)} FPS)`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
