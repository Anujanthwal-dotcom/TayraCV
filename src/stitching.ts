import * as constants from './constants.js';
import { Mat, unwrapMat } from './mat.js';
import { native } from './native.js';

export class Stitcher implements Disposable {
  /** @internal */
  readonly _wrap: any;

  constructor(wrap: any) {
    this._wrap = wrap;
  }

  static create(mode = constants.STITCHER_PANORAMA): Stitcher {
    return new Stitcher(native.Stitcher_create(mode));
  }

  stitch(images: Mat[]): [number, Mat | null] {
    const [status, pano] = this._wrap.stitch(images.map(unwrapMat));
    return [status, pano ? new Mat(pano) : null];
  }

  async stitchAsync(images: Mat[]): Promise<[number, Mat | null]> {
    const [status, pano] = await this._wrap.stitchAsync(images.map(unwrapMat));
    return [status, pano ? new Mat(pano) : null];
  }

  release(): void {
    this._wrap.release();
  }

  [Symbol.dispose](): void {
    this.release();
  }
}

export function Stitcher_create(mode = constants.STITCHER_PANORAMA): Stitcher {
  return Stitcher.create(mode);
}
