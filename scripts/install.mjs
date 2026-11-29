import { execFileSync, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { createWriteStream } from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const pkg = JSON.parse(fs.readFileSync(path.join(rootDir, 'package.json'), 'utf8'));

const platform = process.platform;
const arch = process.arch;
const prebuildDir = path.join(rootDir, 'prebuilds', `${platform}-${arch}`);
const prebuildNode = path.join(prebuildDir, 'tayra.node');

function getBaseReleaseUrl() {
  const base =
    process.env.TAYRA_PREBUILD_MIRROR ||
    `https://github.com/Anujanthwal-dotcom/Tayra/releases/download/v${pkg.version}`;
  return base.replace(/\/$/, '');
}

function getCandidateFilenames() {
  if (platform === 'linux' && process.env.TAYRA_GUI === '1' && process.env.TAYRA_HEADLESS !== '1') {
    return [
      `tayra-v${pkg.version}-napi-v8-${platform}-${arch}-gui.tar.gz`,
      `tayra-v${pkg.version}-napi-v8-${platform}-${arch}.tar.gz`,
    ];
  }
  return [`tayra-v${pkg.version}-napi-v8-${platform}-${arch}.tar.gz`];
}

function parseSha256Sums(text) {
  const sums = new Map();
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const match = line.match(/^([0-9a-fA-F]{64})\s+\*?(.+)$/);
    if (match) {
      sums.set(path.basename(match[2].trim()), match[1].toLowerCase());
    }
  }
  return sums;
}

function sha256File(filePath) {
  const hash = createHash('sha256');
  hash.update(fs.readFileSync(filePath));
  return hash.digest('hex').toLowerCase();
}

async function fetchChecksumMap(baseUrl) {
  const sumsUrl = `${baseUrl}/SHA256SUMS.txt`;
  try {
    const res = await fetch(sumsUrl, { redirect: 'follow' });
    if (!res.ok) {
      return null;
    }
    return parseSha256Sums(await res.text());
  } catch {
    return null;
  }
}

async function tryDownloadPrebuild() {
  const baseUrl = getBaseReleaseUrl();
  const checksums = await fetchChecksumMap(baseUrl);
  if (!checksums || checksums.size === 0) {
    console.warn(`[tayra:install] SHA256SUMS.txt unavailable at ${baseUrl}; skipping prebuild download.`);
    return false;
  }

  for (const filename of getCandidateFilenames()) {
    const expectedHash = checksums.get(filename);
    if (!expectedHash) {
      continue;
    }
    const url = `${baseUrl}/${filename}`;
    const tmpTar = path.join(prebuildDir, `${filename}.tmp`);
    try {
      console.log(`[tayra:install] Downloading prebuilt binary: ${url}`);
      const res = await fetch(url, { redirect: 'follow' });
      if (!res.ok || !res.body) {
        continue;
      }
      fs.mkdirSync(prebuildDir, { recursive: true });
      await pipeline(Readable.fromWeb(res.body), createWriteStream(tmpTar));

      const actualHash = sha256File(tmpTar);
      if (actualHash !== expectedHash) {
        fs.rmSync(tmpTar, { force: true });
        throw new Error(
          `SHA-256 mismatch for ${filename}: expected ${expectedHash}, got ${actualHash}`
        );
      }
      console.log(`[tayra:install] Verified SHA-256 for ${filename}`);

      execFileSync('tar', ['-xzf', path.basename(tmpTar)], {
        cwd: prebuildDir,
        stdio: 'inherit',
      });
      fs.rmSync(tmpTar, { force: true });
      return fs.existsSync(prebuildNode);
    } catch (err) {
      fs.rmSync(tmpTar, { force: true });
      if (err.message.includes('SHA-256 mismatch')) {
        throw err;
      }
      console.warn(`[tayra:install] Prebuild download unavailable (${err.message})`);
    }
  }
  return false;
}

function buildFromSource() {
  console.log('[tayra:install] Falling back to static OpenCV + cmake-js source build...');
  const buildOpencv = spawnSync(process.execPath, [path.join(__dirname, 'build-opencv.mjs')], {
    cwd: rootDir,
    stdio: 'inherit',
  });
  if (buildOpencv.status !== 0) {
    throw new Error(`build-opencv.mjs failed with exit code ${buildOpencv.status}`);
  }

  const cmakeJsBin = path.join(
    rootDir,
    'node_modules',
    '.bin',
    process.platform === 'win32' ? 'cmake-js.cmd' : 'cmake-js'
  );
  const cmd = fs.existsSync(cmakeJsBin) ? cmakeJsBin : 'cmake-js';
  const res = spawnSync(cmd, ['compile'], {
    cwd: rootDir,
    stdio: 'inherit',
    shell: process.platform === 'win32',
  });
  if (res.status !== 0) {
    throw new Error(`cmake-js compile failed with exit code ${res.status}`);
  }
}

async function main() {
  if (process.env.TAYRA_SKIP_INSTALL === '1') {
    console.log('[tayra:install] Skipping install hook (TAYRA_SKIP_INSTALL=1).');
    return;
  }

  // In a local source checkout (where src/ exists), let `pnpm build` drive native compilation
  // unless TAYRA_FORCE_INSTALL=1 is set.
  if (fs.existsSync(path.join(rootDir, 'src')) && process.env.TAYRA_FORCE_INSTALL !== '1') {
    console.log('[tayra:install] Local development checkout detected; run "pnpm build" to compile.');
    return;
  }

  if (fs.existsSync(prebuildNode)) {
    console.log(`[tayra:install] Found local prebuild: ${prebuildNode}`);
    return;
  }

  if (await tryDownloadPrebuild()) {
    console.log(`[tayra:install] Installed prebuild at ${prebuildNode}`);
    return;
  }

  buildFromSource();
}

main().catch((err) => {
  console.error('[tayra:install] Failed:', err);
  process.exit(1);
});
