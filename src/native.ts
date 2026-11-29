import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export interface NativeMatWrap {
  readonly rows: number;
  readonly cols: number;
  readonly channels: number;
  readonly type: number;
  readonly depth: number;
  readonly dims: number;
  readonly sizes: number[];
  readonly elemSize: number;
  readonly step: number;
  readonly total: number;
  readonly empty: boolean;
  readonly isContinuous: boolean;
  toBuffer(): Buffer;
  toTypedArray():
    | Uint8Array
    | Int8Array
    | Uint16Array
    | Int16Array
    | Int32Array
    | Float32Array
    | Float64Array;
  at(row: number, col: number): number | number[];
  set(row: number, col: number, value: number | number[]): NativeMatWrap;
  roi(rect: unknown): NativeMatWrap;
  clone(): NativeMatWrap;
  copyTo(dst?: NativeMatWrap, mask?: NativeMatWrap): NativeMatWrap;
  convertTo(rtype: number, alpha?: number, beta?: number): NativeMatWrap;
  reshape(cn: number, rows?: number): NativeMatWrap;
  release(): void;
}

export interface NativeMatWrapConstructor {
  new (): NativeMatWrap;
  new (rows: number, cols: number, type: number, fill?: unknown): NativeMatWrap;
  zeros(rows: number, cols: number, type: number): NativeMatWrap;
  ones(rows: number, cols: number, type: number): NativeMatWrap;
  eye(rows: number, cols: number, type: number): NativeMatWrap;
  fromBuffer(rows: number, cols: number, type: number, data: Buffer | ArrayBufferView): NativeMatWrap;
}

export interface NativeAddon {
  MatWrap: NativeMatWrapConstructor;
  CV_VERSION: string;
  opencvVersion: string;
  [key: string]: any;
}

function findPackageRoot(startDir: string): string {
  let dir = startDir;
  for (let i = 0; i < 6; i++) {
    if (fs.existsSync(path.join(dir, 'package.json'))) {
      return dir;
    }
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return startDir;
}

function loadNativeAddon(): NativeAddon {
  const currentDir = path.dirname(fileURLToPath(import.meta.url));
  const pkgRoot = findPackageRoot(currentDir);
  const req = createRequire(import.meta.url);

  const candidates: string[] = [];
  if (process.env.TAYRACV_PREBUILD_PATH) {
    candidates.push(path.resolve(process.env.TAYRACV_PREBUILD_PATH));
  }
  candidates.push(
    path.join(pkgRoot, 'prebuilds', `${process.platform}-${process.arch}`, 'tayra-cv.node'),
    path.join(pkgRoot, 'build', 'Release', 'tayra-cv.node'),
    path.join(pkgRoot, 'build', 'Debug', 'tayra-cv.node')
  );

  const errors: string[] = [];
  for (const candidate of candidates) {
    if (!fs.existsSync(candidate)) {
      continue;
    }
    try {
      return req(candidate) as NativeAddon;
    } catch (err) {
      errors.push(`${candidate}: ${(err as Error).message}`);
    }
  }

  throw new Error(
    `Failed to load native tayra-cv.node addon. Checked:\n${candidates.map((c) => `  - ${c}`).join('\n')}` +
      (errors.length ? `\nLoad errors:\n${errors.join('\n')}` : '\nRun "pnpm build" to compile the native addon.')
  );
}

export const native: NativeAddon = loadNativeAddon();
