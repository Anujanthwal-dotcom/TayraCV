import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import { createWriteStream } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

const OPENCV_VERSION = '4.10.0';
const OPENCV_URL = `https://github.com/opencv/opencv/archive/refs/tags/${OPENCV_VERSION}.tar.gz`;

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const opencvRoot = path.join(rootDir, '.opencv');
const archivePath = path.join(opencvRoot, `opencv-${OPENCV_VERSION}.tar.gz`);
const srcBaseDir = path.join(opencvRoot, 'src');
const srcDir = path.join(srcBaseDir, `opencv-${OPENCV_VERSION}`);
const buildDir = path.join(opencvRoot, 'build');
const installDir = path.join(opencvRoot, 'install');

function hasGtk3Dev() {
  if (process.platform !== 'linux') return false;
  const res = spawnSync('pkg-config', ['--exists', 'gtk+-3.0'], { stdio: 'ignore' });
  return res.status === 0;
}

const explicitHeadless =
  process.env.TAYRACV_HEADLESS === '1' ||
  process.env.ENABLE_HEADLESS === '1' ||
  process.argv.includes('--headless');

const explicitGui =
  process.env.TAYRACV_GUI === '1' ||
  process.argv.includes('--gui');

const headless = explicitHeadless
  ? true
  : explicitGui
    ? false
    : process.platform === 'linux'
      ? !hasGtk3Dev()
      : false;

const modeTag = headless ? 'headless' : 'gui';
const markerPath = path.join(installDir, `.tayracv-opencv-${OPENCV_VERSION}-${modeTag}-full`);

function findOpenCVConfig(dir) {
  const candidates = [
    path.join(dir, 'lib', 'cmake', 'opencv4', 'OpenCVConfig.cmake'),
    path.join(dir, 'lib64', 'cmake', 'opencv4', 'OpenCVConfig.cmake'),
    path.join(dir, 'OpenCVConfig.cmake'),
    path.join(dir, 'x64', 'vc17', 'staticlib', 'OpenCVConfig.cmake'),
    path.join(dir, 'x64', 'vc16', 'staticlib', 'OpenCVConfig.cmake'),
  ];
  return candidates.some((p) => fs.existsSync(p));
}

function run(cmd, args, cwd = rootDir) {
  console.log(`[tayracv:opencv] > ${cmd} ${args.join(' ')}`);
  const res = spawnSync(cmd, args, { cwd, stdio: 'inherit' });
  if (res.status !== 0) {
    throw new Error(`Command failed (${res.status}): ${cmd} ${args.join(' ')}`);
  }
}

async function downloadTarball(url, dest) {
  console.log(`[tayracv:opencv] Downloading OpenCV ${OPENCV_VERSION} from ${url}`);
  const response = await fetch(url, { redirect: 'follow' });
  if (!response.ok || !response.body) {
    throw new Error(`Failed to download OpenCV ${OPENCV_VERSION}: HTTP ${response.status} ${response.statusText}`);
  }
  const tmpDest = `${dest}.tmp`;
  await pipeline(Readable.fromWeb(response.body), createWriteStream(tmpDest));
  fs.renameSync(tmpDest, dest);
}

async function main() {
  const force = process.argv.includes('--force') || process.env.TAYRACV_FORCE_OPENCV === '1';
  const redownload = process.argv.includes('--redownload');

  if (!force && !redownload && fs.existsSync(markerPath) && findOpenCVConfig(installDir)) {
    console.log(`[tayracv:opencv] Using cached OpenCV ${OPENCV_VERSION} (${modeTag}) at ${installDir}`);
    return;
  }

  fs.mkdirSync(opencvRoot, { recursive: true });
  fs.mkdirSync(srcBaseDir, { recursive: true });

  if (!fs.existsSync(archivePath) || redownload) {
    await downloadTarball(OPENCV_URL, archivePath);
  }

  if (!fs.existsSync(path.join(srcDir, 'CMakeLists.txt')) || redownload) {
    console.log(`[tayracv:opencv] Extracting ${archivePath} -> ${srcBaseDir}`);
    execFileSync('tar', ['-xzf', archivePath, '-C', srcBaseDir], { stdio: 'inherit' });
  }

  fs.rmSync(installDir, { recursive: true, force: true });
  fs.rmSync(buildDir, { recursive: true, force: true });
  fs.mkdirSync(buildDir, { recursive: true });
  fs.mkdirSync(installDir, { recursive: true });

  const modules = [
    'core',
    'flann',
    'imgproc',
    'imgcodecs',
    'videoio',
    'features2d',
    'calib3d',
    'objdetect',
    'photo',
    'video',
    'ml',
    'stitching',
    'dnn',
  ];
  if (!headless) {
    modules.push('highgui');
  }

  const cmakeArgs = [
    '-S', srcDir,
    '-B', buildDir,
    '-DCMAKE_BUILD_TYPE=Release',
    `-DCMAKE_INSTALL_PREFIX=${installDir}`,
    '-DCMAKE_POSITION_INDEPENDENT_CODE=ON',
    '-DBUILD_SHARED_LIBS=OFF',
    `-DBUILD_LIST=${modules.join(',')}`,
    '-DWITH_JPEG=ON',
    '-DWITH_PNG=ON',
    '-DWITH_WEBP=ON',
    '-DBUILD_ZLIB=ON',
    '-DBUILD_JPEG=ON',
    '-DBUILD_PNG=ON',
    '-DBUILD_WEBP=ON',
    '-DWITH_PROTOBUF=ON',
    '-DBUILD_PROTOBUF=ON',
    '-DPROTOBUF_UPDATE_FILES=OFF',
    '-DWITH_FLATBUFFERS=ON',
    '-DWITH_QUIRC=ON',
    '-DBUILD_QUIRC=ON',
    '-DWITH_TIFF=OFF',
    '-DWITH_OPENEXR=OFF',
    '-DWITH_OPENJPEG=OFF',
    '-DWITH_JASPER=OFF',
    '-DWITH_AVIF=OFF',
    '-DWITH_SPNG=OFF',
    '-DWITH_GDAL=OFF',
    '-DWITH_GDCM=OFF',
    '-DWITH_LAPACK=OFF',
    '-DWITH_VA=OFF',
    '-DWITH_VA_INTEL=OFF',
    '-DBUILD_TIFF=OFF',
    '-DBUILD_OPENEXR=OFF',
    '-DBUILD_OPENJPEG=OFF',
    '-DBUILD_JASPER=OFF',
    '-DWITH_IPP=OFF',
    '-DWITH_TBB=OFF',
    '-DWITH_OPENMP=OFF',
    '-DWITH_CUDA=OFF',
    '-DWITH_OPENCL=OFF',
    '-DWITH_EIGEN=OFF',
    `-DWITH_GTK=${!headless && process.platform === 'linux' ? 'ON' : 'OFF'}`,
    '-DWITH_QT=OFF',
    '-DWITH_FFMPEG=OFF',
    '-DWITH_GSTREAMER=OFF',
    '-DWITH_1394=OFF',
    '-DWITH_OBSENSOR=OFF',
    '-DOBSENSOR_USE_ORBBEC_SDK=OFF',
    '-DWITH_VTK=OFF',
    `-DWITH_V4L=${process.platform === 'linux' ? 'ON' : 'OFF'}`,
    '-DWITH_ADE=OFF',
    '-DBUILD_TESTS=OFF',
    '-DBUILD_PERF_TESTS=OFF',
    '-DBUILD_EXAMPLES=OFF',
    '-DBUILD_DOCS=OFF',
    '-DBUILD_opencv_apps=OFF',
    '-DBUILD_JAVA=OFF',
    '-DBUILD_opencv_python2=OFF',
    '-DBUILD_opencv_python3=OFF',
    '-DOPENCV_GENERATE_PKGCONFIG=OFF',
  ];

  if (process.platform === 'win32') {
    cmakeArgs.push('-DBUILD_WITH_STATIC_CRT=OFF');
  }

  if (process.platform === 'darwin' && process.env.CMAKE_OSX_ARCHITECTURES) {
    cmakeArgs.push(`-DCMAKE_OSX_ARCHITECTURES=${process.env.CMAKE_OSX_ARCHITECTURES}`);
  }

  const jobs = Math.max(1, os.cpus().length);
  run('cmake', cmakeArgs);
  run('cmake', ['--build', buildDir, '--config', 'Release', '--parallel', String(jobs)]);
  run('cmake', ['--install', buildDir, '--config', 'Release']);

  fs.writeFileSync(markerPath, `${OPENCV_VERSION}-${modeTag}\n`, 'utf8');
  console.log(`[tayracv:opencv] OpenCV ${OPENCV_VERSION} (${modeTag}) static build installed at ${installDir}`);
}

main().catch((err) => {
  console.error('[tayracv:opencv] Error:', err);
  process.exit(1);
});
