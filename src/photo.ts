import * as constants from './constants.js';
import { Mat, unwrapMat } from './mat.js';
import { native } from './native.js';
import type { Point2d } from './types.js';

export class MergeMertens {
  /** @internal */
  readonly _wrap: any;
  constructor(wrap: any) {
    this._wrap = wrap;
  }
  process(src: Mat[]): Mat {
    return new Mat(this._wrap.process(src.map(unwrapMat)));
  }
}

export class Tonemap {
  /** @internal */
  readonly _wrap: any;
  constructor(wrap: any) {
    this._wrap = wrap;
  }
  process(src: Mat): Mat {
    return new Mat(this._wrap.process(src._wrap));
  }
}

export function inpaint(
  src: Mat,
  inpaintMask: Mat,
  inpaintRadius: number,
  flags: number
): Mat {
  return new Mat(native.inpaint(src._wrap, inpaintMask._wrap, inpaintRadius, flags));
}

export async function inpaintAsync(
  src: Mat,
  inpaintMask: Mat,
  inpaintRadius: number,
  flags: number
): Promise<Mat> {
  return new Mat(
    await native.inpaintAsync(src._wrap, inpaintMask._wrap, inpaintRadius, flags)
  );
}

export function fastNlMeansDenoising(
  src: Mat,
  h = 3.0,
  templateWindowSize = 7,
  searchWindowSize = 21
): Mat {
  return new Mat(
    native.fastNlMeansDenoising(src._wrap, h, templateWindowSize, searchWindowSize)
  );
}

export async function fastNlMeansDenoisingAsync(
  src: Mat,
  h = 3.0,
  templateWindowSize = 7,
  searchWindowSize = 21
): Promise<Mat> {
  return new Mat(
    await native.fastNlMeansDenoisingAsync(
      src._wrap,
      h,
      templateWindowSize,
      searchWindowSize
    )
  );
}

export function fastNlMeansDenoisingColored(
  src: Mat,
  h = 3.0,
  hColor = 3.0,
  templateWindowSize = 7,
  searchWindowSize = 21
): Mat {
  return new Mat(
    native.fastNlMeansDenoisingColored(
      src._wrap,
      h,
      hColor,
      templateWindowSize,
      searchWindowSize
    )
  );
}

export function detailEnhance(src: Mat, sigma_s = 10, sigma_r = 0.15): Mat {
  return new Mat(native.detailEnhance(src._wrap, sigma_s, sigma_r));
}

export function edgePreservingFilter(
  src: Mat,
  flags = constants.RECURS_FILTER,
  sigma_s = 60,
  sigma_r = 0.4
): Mat {
  return new Mat(native.edgePreservingFilter(src._wrap, flags, sigma_s, sigma_r));
}

export function pencilSketch(
  src: Mat,
  sigma_s = 60,
  sigma_r = 0.07,
  shade_factor = 0.02
): [Mat, Mat] {
  const [dst1, dst2] = native.pencilSketch(src._wrap, sigma_s, sigma_r, shade_factor);
  return [new Mat(dst1), new Mat(dst2)];
}

export function stylization(src: Mat, sigma_s = 60, sigma_r = 0.45): Mat {
  return new Mat(native.stylization(src._wrap, sigma_s, sigma_r));
}

export function seamlessClone(
  src: Mat,
  dst: Mat,
  mask: Mat,
  p: Point2d,
  flags: number
): Mat {
  return new Mat(native.seamlessClone(src._wrap, dst._wrap, mask._wrap, p, flags));
}

export function colorChange(
  src: Mat,
  mask: Mat,
  red_mul = 1.0,
  green_mul = 1.0,
  blue_mul = 1.0
): Mat {
  return new Mat(native.colorChange(src._wrap, mask._wrap, red_mul, green_mul, blue_mul));
}

export function illuminationChange(
  src: Mat,
  mask: Mat,
  alpha = 0.2,
  beta = 0.4
): Mat {
  return new Mat(native.illuminationChange(src._wrap, mask._wrap, alpha, beta));
}

export function textureFlattening(
  src: Mat,
  mask: Mat,
  low_threshold = 30,
  high_threshold = 45,
  kernel_size = 3
): Mat {
  return new Mat(
    native.textureFlattening(
      src._wrap,
      mask._wrap,
      low_threshold,
      high_threshold,
      kernel_size
    )
  );
}

export function decolor(src: Mat): [Mat, Mat] {
  const [g, c] = native.decolor(src._wrap);
  return [new Mat(g), new Mat(c)];
}

export function createMergeMertens(
  contrast_weight = 1.0,
  saturation_weight = 1.0,
  exposure_weight = 0.0
): MergeMertens {
  return new MergeMertens(
    native.createMergeMertens(contrast_weight, saturation_weight, exposure_weight)
  );
}

export function createTonemapDrago(
  gamma = 1.0,
  saturation = 1.0,
  bias = 0.85
): Tonemap {
  return new Tonemap(native.createTonemapDrago(gamma, saturation, bias));
}

export function createTonemapReinhard(
  gamma = 1.0,
  intensity = 0.0,
  light_adapt = 1.0,
  color_adapt = 0.0
): Tonemap {
  return new Tonemap(
    native.createTonemapReinhard(gamma, intensity, light_adapt, color_adapt)
  );
}
