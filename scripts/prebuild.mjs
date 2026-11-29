import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const pkg = JSON.parse(fs.readFileSync(path.join(rootDir, 'package.json'), 'utf8'));

const platform = process.env.TAYRACV_PREBUILD_PLATFORM || process.platform;
const arch = process.env.TAYRACV_PREBUILD_ARCH || process.arch;
const releaseNodePath = path.join(rootDir, 'build', 'Release', 'tayra-cv.node');
const prebuildDir = path.join(rootDir, 'prebuilds', `${platform}-${arch}`);
const prebuildNodePath = path.join(prebuildDir, 'tayra-cv.node');

const explicitHeadless =
  process.env.TAYRACV_HEADLESS === '1' ||
  process.env.ENABLE_HEADLESS === '1' ||
  process.argv.includes('--headless');

const explicitGui =
  process.env.TAYRACV_GUI === '1' ||
  process.argv.includes('--gui');

const variant = platform === 'linux' && explicitGui && !explicitHeadless ? '-gui' : '';
const headless = platform === 'linux' && (explicitHeadless || variant === '');

function verifyStaticOpenCVLinkage(nodeBinary) {
  if (platform === 'linux') {
    const out = execFileSync('ldd', [nodeBinary], { encoding: 'utf8' });
    if (/libopencv_|libprotobuf|libdc1394/i.test(out)) {
      throw new Error(`Unexpected shared dependency detected in ${nodeBinary}:\n${out}`);
    }
    if (explicitHeadless && /libgtk|libgdk|libX11|libwayland/i.test(out)) {
      throw new Error(`Headless prebuild must not link GUI libraries in ${nodeBinary}:\n${out}`);
    }
    console.log(`[tayracv:prebuild] Verified zero libopencv_*/libprotobuf/libdc1394 shared dependencies (ldd)`);
  } else if (platform === 'darwin') {
    const out = execFileSync('otool', ['-L', nodeBinary], { encoding: 'utf8' });
    const selfName = path.basename(nodeBinary);
    const deps = out
      .split(/\r?\n/)
      .slice(1)
      .map((line) => line.trim().replace(/\s+\(compatibility version.*\)$/, ''))
      .filter((dep) => dep && dep !== `@rpath/${selfName}` && dep !== selfName);
    const bad = deps.filter((dep) =>
      /libopencv_|libprotobuf|libOrbbecSDK|@loader_path|@rpath|\/opt\/homebrew\/|\/usr\/local\//i.test(
        dep
      )
    );
    if (bad.length > 0) {
      throw new Error(`Unexpected dynamic library linkage detected in ${nodeBinary}:\n${out}`);
    }
    console.log(`[tayracv:prebuild] Verified zero unexpected dylib dependencies (otool -L)`);
  } else {
    console.log(`[tayracv:prebuild] Skipping ldd/otool check on ${platform}`);
  }
}

function main() {
  if (!fs.existsSync(releaseNodePath)) {
    throw new Error(`Missing compiled addon at ${releaseNodePath}. Run "pnpm build" first.`);
  }

  fs.mkdirSync(prebuildDir, { recursive: true });
  fs.copyFileSync(releaseNodePath, prebuildNodePath);
  console.log(`[tayracv:prebuild] Packaged ${prebuildNodePath}`);

  verifyStaticOpenCVLinkage(prebuildNodePath);

  if (process.argv.includes('--pack')) {
    const tarballName = `tayra-cv-v${pkg.version}-napi-v8-${platform}-${arch}${variant}.tar.gz`;
    const relPrebuildDir = path.relative(rootDir, prebuildDir);
    execFileSync('tar', ['-czf', tarballName, '-C', relPrebuildDir, 'tayra-cv.node'], {
      cwd: rootDir,
      stdio: 'inherit',
    });
    console.log(`[tayracv:prebuild] Created release archive ${tarballName}`);
  }
}

try {
  main();
} catch (err) {
  console.error('[tayracv:prebuild] Error:', err);
  process.exit(1);
}
