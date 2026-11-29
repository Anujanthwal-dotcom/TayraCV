import * as constants from './constants.js';
import {
  Mat,
  getRotationMatrix2D,
  unwrapMat,
  unwrapMatOrScalar,
  unwrapOptionalMat,
  wrapMat,
} from './mat.js';
import { native, type NativeMatWrap } from './native.js';
import type {
  Contour,
  FindContoursResult,
  MeanStdDevResult,
  MinMaxLocResult,
  Moments,
  Point,
  Point2d,
  Point2f,
  Rect,
  RectInput,
  RotatedRect,
  Scalar,
  SizeInput,
  TermCriteriaInput,
  ThresholdResult,
  TypedArray,
} from './types.js';

export const CV_VERSION: string = native.CV_VERSION;
export const opencvVersion: string = native.opencvVersion;
export { getRotationMatrix2D };

// --- Imgcodecs ---

export function imread(filename: string, flags = constants.IMREAD_COLOR): Mat | null {
  const wrap = native.imread(filename, flags) as NativeMatWrap | null;
  return wrap ? new Mat(wrap) : null;
}

export async function imreadAsync(
  filename: string,
  flags = constants.IMREAD_COLOR
): Promise<Mat | null> {
  const wrap = (await native.imreadAsync(filename, flags)) as NativeMatWrap | null;
  return wrap ? new Mat(wrap) : null;
}

export function imwrite(filename: string, img: Mat, params?: number[]): boolean {
  return native.imwrite(filename, img._wrap, params);
}

export async function imwriteAsync(
  filename: string,
  img: Mat,
  params?: number[]
): Promise<boolean> {
  return native.imwriteAsync(filename, img._wrap, params);
}

export function imdecode(
  buf: Buffer | TypedArray,
  flags = constants.IMREAD_COLOR
): Mat | null {
  const wrap = native.imdecode(buf, flags) as NativeMatWrap | null;
  return wrap ? new Mat(wrap) : null;
}

export async function imdecodeAsync(
  buf: Buffer | TypedArray,
  flags = constants.IMREAD_COLOR
): Promise<Mat | null> {
  const wrap = (await native.imdecodeAsync(buf, flags)) as NativeMatWrap | null;
  return wrap ? new Mat(wrap) : null;
}

export function imencode(
  ext: string,
  img: Mat,
  params?: number[]
): [boolean, Buffer] {
  return native.imencode(ext, img._wrap, params);
}

export async function imencodeAsync(
  ext: string,
  img: Mat,
  params?: number[]
): Promise<[boolean, Buffer]> {
  return native.imencodeAsync(ext, img._wrap, params);
}

export function haveImageReader(filename: string): boolean {
  return native.haveImageReader(filename);
}

export function haveImageWriter(filename: string): boolean {
  return native.haveImageWriter(filename);
}

export function imcount(filename: string, flags = constants.IMREAD_ANYCOLOR): number {
  return native.imcount(filename, flags);
}

// --- Core Ops ---

export function split(src: Mat): Mat[] {
  return (native.split(src._wrap) as NativeMatWrap[]).map(wrapMat);
}

export async function splitAsync(src: Mat): Promise<Mat[]> {
  return ((await native.splitAsync(src._wrap)) as NativeMatWrap[]).map(wrapMat);
}

export function merge(mats: Mat[]): Mat {
  return new Mat(native.merge(mats.map(unwrapMat)));
}

export async function mergeAsync(mats: Mat[]): Promise<Mat> {
  return new Mat(await native.mergeAsync(mats.map(unwrapMat)));
}

export function hconcat(mats: Mat[]): Mat {
  return new Mat(native.hconcat(mats.map(unwrapMat)));
}

export async function hconcatAsync(mats: Mat[]): Promise<Mat> {
  return new Mat(await native.hconcatAsync(mats.map(unwrapMat)));
}

export function vconcat(mats: Mat[]): Mat {
  return new Mat(native.vconcat(mats.map(unwrapMat)));
}

export async function vconcatAsync(mats: Mat[]): Promise<Mat> {
  return new Mat(await native.vconcatAsync(mats.map(unwrapMat)));
}

export function flip(src: Mat, flipCode: number): Mat {
  return new Mat(native.flip(src._wrap, flipCode));
}

export async function flipAsync(src: Mat, flipCode: number): Promise<Mat> {
  return new Mat(await native.flipAsync(src._wrap, flipCode));
}

export function rotate(src: Mat, rotateCode: number): Mat {
  return new Mat(native.rotate(src._wrap, rotateCode));
}

export async function rotateAsync(src: Mat, rotateCode: number): Promise<Mat> {
  return new Mat(await native.rotateAsync(src._wrap, rotateCode));
}

export function transpose(src: Mat): Mat {
  return new Mat(native.transpose(src._wrap));
}

export async function transposeAsync(src: Mat): Promise<Mat> {
  return new Mat(await native.transposeAsync(src._wrap));
}

export function add(src1: Mat, src2: Mat | Scalar, mask?: Mat, dtype = -1): Mat {
  return new Mat(
    native.add(src1._wrap, unwrapMatOrScalar(src2), unwrapOptionalMat(mask), dtype)
  );
}

export async function addAsync(
  src1: Mat,
  src2: Mat | Scalar,
  mask?: Mat,
  dtype = -1
): Promise<Mat> {
  return new Mat(
    await native.addAsync(
      src1._wrap,
      unwrapMatOrScalar(src2),
      unwrapOptionalMat(mask),
      dtype
    )
  );
}

export function subtract(
  src1: Mat,
  src2: Mat | Scalar,
  mask?: Mat,
  dtype = -1
): Mat {
  return new Mat(
    native.subtract(src1._wrap, unwrapMatOrScalar(src2), unwrapOptionalMat(mask), dtype)
  );
}

export async function subtractAsync(
  src1: Mat,
  src2: Mat | Scalar,
  mask?: Mat,
  dtype = -1
): Promise<Mat> {
  return new Mat(
    await native.subtractAsync(
      src1._wrap,
      unwrapMatOrScalar(src2),
      unwrapOptionalMat(mask),
      dtype
    )
  );
}

export function multiply(
  src1: Mat,
  src2: Mat | Scalar,
  scale = 1.0,
  dtype = -1
): Mat {
  return new Mat(
    native.multiply(src1._wrap, unwrapMatOrScalar(src2), scale, dtype)
  );
}

export async function multiplyAsync(
  src1: Mat,
  src2: Mat | Scalar,
  scale = 1.0,
  dtype = -1
): Promise<Mat> {
  return new Mat(
    await native.multiplyAsync(src1._wrap, unwrapMatOrScalar(src2), scale, dtype)
  );
}

export function divide(
  src1: Mat,
  src2: Mat | Scalar,
  scale = 1.0,
  dtype = -1
): Mat {
  return new Mat(native.divide(src1._wrap, unwrapMatOrScalar(src2), scale, dtype));
}

export async function divideAsync(
  src1: Mat,
  src2: Mat | Scalar,
  scale = 1.0,
  dtype = -1
): Promise<Mat> {
  return new Mat(
    await native.divideAsync(src1._wrap, unwrapMatOrScalar(src2), scale, dtype)
  );
}

export function addWeighted(
  src1: Mat,
  alpha: number,
  src2: Mat,
  beta: number,
  gamma: number,
  dtype = -1
): Mat {
  return new Mat(
    native.addWeighted(src1._wrap, alpha, src2._wrap, beta, gamma, dtype)
  );
}

export async function addWeightedAsync(
  src1: Mat,
  alpha: number,
  src2: Mat,
  beta: number,
  gamma: number,
  dtype = -1
): Promise<Mat> {
  return new Mat(
    await native.addWeightedAsync(src1._wrap, alpha, src2._wrap, beta, gamma, dtype)
  );
}

export function absdiff(src1: Mat, src2: Mat | Scalar): Mat {
  return new Mat(native.absdiff(src1._wrap, unwrapMatOrScalar(src2)));
}

export async function absdiffAsync(src1: Mat, src2: Mat | Scalar): Promise<Mat> {
  return new Mat(await native.absdiffAsync(src1._wrap, unwrapMatOrScalar(src2)));
}

export function bitwiseAnd(src1: Mat, src2: Mat | Scalar, mask?: Mat): Mat {
  return new Mat(
    native.bitwiseAnd(src1._wrap, unwrapMatOrScalar(src2), unwrapOptionalMat(mask))
  );
}
export const bitwise_and = bitwiseAnd;

export async function bitwiseAndAsync(
  src1: Mat,
  src2: Mat | Scalar,
  mask?: Mat
): Promise<Mat> {
  return new Mat(
    await native.bitwiseAndAsync(
      src1._wrap,
      unwrapMatOrScalar(src2),
      unwrapOptionalMat(mask)
    )
  );
}
export const bitwise_andAsync = bitwiseAndAsync;

export function bitwiseOr(src1: Mat, src2: Mat | Scalar, mask?: Mat): Mat {
  return new Mat(
    native.bitwiseOr(src1._wrap, unwrapMatOrScalar(src2), unwrapOptionalMat(mask))
  );
}
export const bitwise_or = bitwiseOr;

export async function bitwiseOrAsync(
  src1: Mat,
  src2: Mat | Scalar,
  mask?: Mat
): Promise<Mat> {
  return new Mat(
    await native.bitwiseOrAsync(
      src1._wrap,
      unwrapMatOrScalar(src2),
      unwrapOptionalMat(mask)
    )
  );
}
export const bitwise_orAsync = bitwiseOrAsync;

export function bitwiseXor(src1: Mat, src2: Mat | Scalar, mask?: Mat): Mat {
  return new Mat(
    native.bitwiseXor(src1._wrap, unwrapMatOrScalar(src2), unwrapOptionalMat(mask))
  );
}
export const bitwise_xor = bitwiseXor;

export async function bitwiseXorAsync(
  src1: Mat,
  src2: Mat | Scalar,
  mask?: Mat
): Promise<Mat> {
  return new Mat(
    await native.bitwiseXorAsync(
      src1._wrap,
      unwrapMatOrScalar(src2),
      unwrapOptionalMat(mask)
    )
  );
}
export const bitwise_xorAsync = bitwiseXorAsync;

export function bitwiseNot(src: Mat, mask?: Mat): Mat {
  return new Mat(native.bitwiseNot(src._wrap, unwrapOptionalMat(mask)));
}
export const bitwise_not = bitwiseNot;

export async function bitwiseNotAsync(src: Mat, mask?: Mat): Promise<Mat> {
  return new Mat(await native.bitwiseNotAsync(src._wrap, unwrapOptionalMat(mask)));
}
export const bitwise_notAsync = bitwiseNotAsync;

export function minMaxLoc(src: Mat, mask?: Mat): MinMaxLocResult {
  return native.minMaxLoc(src._wrap, unwrapOptionalMat(mask));
}

export async function minMaxLocAsync(
  src: Mat,
  mask?: Mat
): Promise<MinMaxLocResult> {
  return native.minMaxLocAsync(src._wrap, unwrapOptionalMat(mask));
}

export function mean(src: Mat, mask?: Mat): [number, number, number, number] {
  return native.mean(src._wrap, unwrapOptionalMat(mask));
}

export async function meanAsync(
  src: Mat,
  mask?: Mat
): Promise<[number, number, number, number]> {
  return native.meanAsync(src._wrap, unwrapOptionalMat(mask));
}

export function meanStdDev(src: Mat, mask?: Mat): MeanStdDevResult {
  return native.meanStdDev(src._wrap, unwrapOptionalMat(mask));
}

export async function meanStdDevAsync(
  src: Mat,
  mask?: Mat
): Promise<MeanStdDevResult> {
  return native.meanStdDevAsync(src._wrap, unwrapOptionalMat(mask));
}

export function norm(src1: Mat, normType?: number, mask?: Mat): number;
export function norm(src1: Mat, src2: Mat, normType?: number, mask?: Mat): number;
export function norm(
  src1: Mat,
  src2OrNormType?: Mat | number,
  normTypeOrMask?: number | Mat,
  mask?: Mat
): number {
  if (src2OrNormType instanceof Mat) {
    return native.norm(
      src1._wrap,
      src2OrNormType._wrap,
      typeof normTypeOrMask === 'number' ? normTypeOrMask : constants.NORM_L2,
      unwrapOptionalMat(mask)
    );
  }
  return native.norm(
    src1._wrap,
    typeof src2OrNormType === 'number' ? src2OrNormType : constants.NORM_L2,
    normTypeOrMask instanceof Mat ? normTypeOrMask._wrap : undefined
  );
}

export function normAsync(src1: Mat, normType?: number, mask?: Mat): Promise<number>;
export function normAsync(
  src1: Mat,
  src2: Mat,
  normType?: number,
  mask?: Mat
): Promise<number>;
export async function normAsync(
  src1: Mat,
  src2OrNormType?: Mat | number,
  normTypeOrMask?: number | Mat,
  mask?: Mat
): Promise<number> {
  if (src2OrNormType instanceof Mat) {
    return native.normAsync(
      src1._wrap,
      src2OrNormType._wrap,
      typeof normTypeOrMask === 'number' ? normTypeOrMask : constants.NORM_L2,
      unwrapOptionalMat(mask)
    );
  }
  return native.normAsync(
    src1._wrap,
    typeof src2OrNormType === 'number' ? src2OrNormType : constants.NORM_L2,
    normTypeOrMask instanceof Mat ? normTypeOrMask._wrap : undefined
  );
}

export function countNonZero(src: Mat): number {
  return native.countNonZero(src._wrap);
}

export async function countNonZeroAsync(src: Mat): Promise<number> {
  return native.countNonZeroAsync(src._wrap);
}

export function normalize(
  src: Mat,
  alpha = 1.0,
  beta = 0.0,
  normType = constants.NORM_L2,
  dtype = -1,
  mask?: Mat
): Mat {
  return new Mat(
    native.normalize(src._wrap, alpha, beta, normType, dtype, unwrapOptionalMat(mask))
  );
}

export async function normalizeAsync(
  src: Mat,
  alpha = 1.0,
  beta = 0.0,
  normType = constants.NORM_L2,
  dtype = -1,
  mask?: Mat
): Promise<Mat> {
  return new Mat(
    await native.normalizeAsync(
      src._wrap,
      alpha,
      beta,
      normType,
      dtype,
      unwrapOptionalMat(mask)
    )
  );
}

export function convertScaleAbs(src: Mat, alpha = 1.0, beta = 0.0): Mat {
  return new Mat(native.convertScaleAbs(src._wrap, alpha, beta));
}

export function inRange(src: Mat, lowerb: Mat | Scalar, upperb: Mat | Scalar): Mat {
  return new Mat(
    native.inRange(src._wrap, unwrapMatOrScalar(lowerb), unwrapMatOrScalar(upperb))
  );
}

export function LUT(src: Mat, lut: Mat): Mat {
  return new Mat(native.LUT(src._wrap, lut._wrap));
}

export function min(src1: Mat, src2: Mat | Scalar): Mat {
  return new Mat(native.min(src1._wrap, unwrapMatOrScalar(src2)));
}

export function max(src1: Mat, src2: Mat | Scalar): Mat {
  return new Mat(native.max(src1._wrap, unwrapMatOrScalar(src2)));
}

export function compare(src1: Mat, src2: Mat | Scalar, cmpop: number): Mat {
  return new Mat(native.compare(src1._wrap, unwrapMatOrScalar(src2), cmpop));
}

export function reduce(src: Mat, dim: number, rtype: number, dtype = -1): Mat {
  return new Mat(native.reduce(src._wrap, dim, rtype, dtype));
}

export function gemm(
  src1: Mat,
  src2: Mat,
  alpha: number,
  src3?: Mat | null,
  beta = 0.0,
  flags = 0
): Mat {
  return new Mat(
    native.gemm(src1._wrap, src2._wrap, alpha, unwrapOptionalMat(src3), beta, flags)
  );
}

export function solve(
  src1: Mat,
  src2: Mat,
  flags = constants.DECOMP_LU
): [boolean, Mat] {
  const [ok, dst] = native.solve(src1._wrap, src2._wrap, flags);
  return [ok, new Mat(dst)];
}

export function invert(src: Mat, flags = constants.DECOMP_LU): [number, Mat] {
  const [det, dst] = native.invert(src._wrap, flags);
  return [det, new Mat(dst)];
}

export function eigen(src: Mat): [boolean, Mat, Mat] {
  const [ok, evals, evecs] = native.eigen(src._wrap);
  return [ok, new Mat(evals), new Mat(evecs)];
}

export function SVDecomp(src: Mat, flags = 0): [Mat, Mat, Mat] {
  const [w, u, vt] = native.SVDecomp(src._wrap, flags);
  return [new Mat(w), new Mat(u), new Mat(vt)];
}

export function determinant(src: Mat): number {
  return native.determinant(src._wrap);
}

export function trace(src: Mat): [number, number, number, number] {
  return native.trace(src._wrap);
}

export function kmeans(
  data: Mat,
  K: number,
  bestLabels: Mat | null | undefined,
  criteria: TermCriteriaInput,
  attempts: number,
  flags: number
): [number, Mat, Mat] {
  const [comp, labels, centers] = native.kmeans(
    data._wrap,
    K,
    unwrapOptionalMat(bestLabels),
    criteria,
    attempts,
    flags
  );
  return [comp, new Mat(labels), new Mat(centers)];
}

export async function kmeansAsync(
  data: Mat,
  K: number,
  bestLabels: Mat | null | undefined,
  criteria: TermCriteriaInput,
  attempts: number,
  flags: number
): Promise<[number, Mat, Mat]> {
  const [comp, labels, centers] = await native.kmeansAsync(
    data._wrap,
    K,
    unwrapOptionalMat(bestLabels),
    criteria,
    attempts,
    flags
  );
  return [comp, new Mat(labels), new Mat(centers)];
}

export function PCACompute(
  data: Mat,
  meanMat?: Mat | null,
  maxComponents = 0
): [Mat, Mat] {
  const [m, evecs] = native.PCACompute(
    data._wrap,
    unwrapOptionalMat(meanMat),
    maxComponents
  );
  return [new Mat(m), new Mat(evecs)];
}

export function randu(dst: Mat, low: Mat | Scalar, high: Mat | Scalar): Mat {
  native.randu(dst._wrap, unwrapMatOrScalar(low), unwrapMatOrScalar(high));
  return dst;
}

export function randn(dst: Mat, meanVal: Mat | Scalar, stddev: Mat | Scalar): Mat {
  native.randn(dst._wrap, unwrapMatOrScalar(meanVal), unwrapMatOrScalar(stddev));
  return dst;
}

export function setRNGSeed(seed: number): void {
  native.setRNGSeed(seed);
}

// --- Imgproc ---

export function cvtColor(src: Mat, code: number, dstCn = 0): Mat {
  return new Mat(native.cvtColor(src._wrap, code, dstCn));
}

export async function cvtColorAsync(
  src: Mat,
  code: number,
  dstCn = 0
): Promise<Mat> {
  return new Mat(await native.cvtColorAsync(src._wrap, code, dstCn));
}

export function resize(
  src: Mat,
  dsize: SizeInput | null,
  fx = 0,
  fy = 0,
  interpolation = constants.INTER_LINEAR
): Mat {
  return new Mat(native.resize(src._wrap, dsize, fx, fy, interpolation));
}

export async function resizeAsync(
  src: Mat,
  dsize: SizeInput | null,
  fx = 0,
  fy = 0,
  interpolation = constants.INTER_LINEAR
): Promise<Mat> {
  return new Mat(await native.resizeAsync(src._wrap, dsize, fx, fy, interpolation));
}

export function warpAffine(
  src: Mat,
  M: Mat,
  dsize: SizeInput,
  flags = constants.INTER_LINEAR,
  borderMode = constants.BORDER_CONSTANT,
  borderValue: Scalar = 0
): Mat {
  return new Mat(
    native.warpAffine(src._wrap, M._wrap, dsize, flags, borderMode, borderValue)
  );
}

export async function warpAffineAsync(
  src: Mat,
  M: Mat,
  dsize: SizeInput,
  flags = constants.INTER_LINEAR,
  borderMode = constants.BORDER_CONSTANT,
  borderValue: Scalar = 0
): Promise<Mat> {
  return new Mat(
    await native.warpAffineAsync(
      src._wrap,
      M._wrap,
      dsize,
      flags,
      borderMode,
      borderValue
    )
  );
}

export function warpPerspective(
  src: Mat,
  M: Mat,
  dsize: SizeInput,
  flags = constants.INTER_LINEAR,
  borderMode = constants.BORDER_CONSTANT,
  borderValue: Scalar = 0
): Mat {
  return new Mat(
    native.warpPerspective(src._wrap, M._wrap, dsize, flags, borderMode, borderValue)
  );
}

export async function warpPerspectiveAsync(
  src: Mat,
  M: Mat,
  dsize: SizeInput,
  flags = constants.INTER_LINEAR,
  borderMode = constants.BORDER_CONSTANT,
  borderValue: Scalar = 0
): Promise<Mat> {
  return new Mat(
    await native.warpPerspectiveAsync(
      src._wrap,
      M._wrap,
      dsize,
      flags,
      borderMode,
      borderValue
    )
  );
}

export function GaussianBlur(
  src: Mat,
  ksize: SizeInput,
  sigmaX: number,
  sigmaY = 0,
  borderType = constants.BORDER_DEFAULT
): Mat {
  return new Mat(native.GaussianBlur(src._wrap, ksize, sigmaX, sigmaY, borderType));
}

export async function GaussianBlurAsync(
  src: Mat,
  ksize: SizeInput,
  sigmaX: number,
  sigmaY = 0,
  borderType = constants.BORDER_DEFAULT
): Promise<Mat> {
  return new Mat(
    await native.GaussianBlurAsync(src._wrap, ksize, sigmaX, sigmaY, borderType)
  );
}

export function blur(
  src: Mat,
  ksize: SizeInput,
  anchor: Point2d = [-1, -1],
  borderType = constants.BORDER_DEFAULT
): Mat {
  return new Mat(native.blur(src._wrap, ksize, anchor, borderType));
}

export async function blurAsync(
  src: Mat,
  ksize: SizeInput,
  anchor: Point2d = [-1, -1],
  borderType = constants.BORDER_DEFAULT
): Promise<Mat> {
  return new Mat(await native.blurAsync(src._wrap, ksize, anchor, borderType));
}

export function medianBlur(src: Mat, ksize: number): Mat {
  return new Mat(native.medianBlur(src._wrap, ksize));
}

export async function medianBlurAsync(src: Mat, ksize: number): Promise<Mat> {
  return new Mat(await native.medianBlurAsync(src._wrap, ksize));
}

export function bilateralFilter(
  src: Mat,
  d: number,
  sigmaColor: number,
  sigmaSpace: number,
  borderType = constants.BORDER_DEFAULT
): Mat {
  return new Mat(
    native.bilateralFilter(src._wrap, d, sigmaColor, sigmaSpace, borderType)
  );
}

export async function bilateralFilterAsync(
  src: Mat,
  d: number,
  sigmaColor: number,
  sigmaSpace: number,
  borderType = constants.BORDER_DEFAULT
): Promise<Mat> {
  return new Mat(
    await native.bilateralFilterAsync(src._wrap, d, sigmaColor, sigmaSpace, borderType)
  );
}

export function Sobel(
  src: Mat,
  ddepth: number,
  dx: number,
  dy: number,
  ksize = 3,
  scale = 1,
  delta = 0,
  borderType = constants.BORDER_DEFAULT
): Mat {
  return new Mat(
    native.Sobel(src._wrap, ddepth, dx, dy, ksize, scale, delta, borderType)
  );
}

export async function SobelAsync(
  src: Mat,
  ddepth: number,
  dx: number,
  dy: number,
  ksize = 3,
  scale = 1,
  delta = 0,
  borderType = constants.BORDER_DEFAULT
): Promise<Mat> {
  return new Mat(
    await native.SobelAsync(src._wrap, ddepth, dx, dy, ksize, scale, delta, borderType)
  );
}

export function Laplacian(
  src: Mat,
  ddepth: number,
  ksize = 1,
  scale = 1,
  delta = 0,
  borderType = constants.BORDER_DEFAULT
): Mat {
  return new Mat(
    native.Laplacian(src._wrap, ddepth, ksize, scale, delta, borderType)
  );
}

export async function LaplacianAsync(
  src: Mat,
  ddepth: number,
  ksize = 1,
  scale = 1,
  delta = 0,
  borderType = constants.BORDER_DEFAULT
): Promise<Mat> {
  return new Mat(
    await native.LaplacianAsync(src._wrap, ddepth, ksize, scale, delta, borderType)
  );
}

export function Canny(
  src: Mat,
  threshold1: number,
  threshold2: number,
  apertureSize = 3,
  L2gradient = false
): Mat {
  return new Mat(
    native.Canny(src._wrap, threshold1, threshold2, apertureSize, L2gradient)
  );
}

export async function CannyAsync(
  src: Mat,
  threshold1: number,
  threshold2: number,
  apertureSize = 3,
  L2gradient = false
): Promise<Mat> {
  return new Mat(
    await native.CannyAsync(src._wrap, threshold1, threshold2, apertureSize, L2gradient)
  );
}

export function threshold(
  src: Mat,
  thresh: number,
  maxval: number,
  type: number
): ThresholdResult<Mat> {
  const [retval, dst] = native.threshold(src._wrap, thresh, maxval, type);
  return [retval, new Mat(dst)];
}

export async function thresholdAsync(
  src: Mat,
  thresh: number,
  maxval: number,
  type: number
): Promise<ThresholdResult<Mat>> {
  const [retval, dst] = await native.thresholdAsync(src._wrap, thresh, maxval, type);
  return [retval, new Mat(dst)];
}

export function adaptiveThreshold(
  src: Mat,
  maxValue: number,
  adaptiveMethod: number,
  thresholdType: number,
  blockSize: number,
  C: number
): Mat {
  return new Mat(
    native.adaptiveThreshold(
      src._wrap,
      maxValue,
      adaptiveMethod,
      thresholdType,
      blockSize,
      C
    )
  );
}

export async function adaptiveThresholdAsync(
  src: Mat,
  maxValue: number,
  adaptiveMethod: number,
  thresholdType: number,
  blockSize: number,
  C: number
): Promise<Mat> {
  return new Mat(
    await native.adaptiveThresholdAsync(
      src._wrap,
      maxValue,
      adaptiveMethod,
      thresholdType,
      blockSize,
      C
    )
  );
}

export function getStructuringElement(
  shape: number,
  ksize: SizeInput,
  anchor: Point2d = [-1, -1]
): Mat {
  return new Mat(native.getStructuringElement(shape, ksize, anchor));
}

export function erode(
  src: Mat,
  kernel?: Mat | null,
  anchor: Point2d = [-1, -1],
  iterations = 1,
  borderType = constants.BORDER_CONSTANT
): Mat {
  return new Mat(
    native.erode(src._wrap, unwrapOptionalMat(kernel), anchor, iterations, borderType)
  );
}

export async function erodeAsync(
  src: Mat,
  kernel?: Mat | null,
  anchor: Point2d = [-1, -1],
  iterations = 1,
  borderType = constants.BORDER_CONSTANT
): Promise<Mat> {
  return new Mat(
    await native.erodeAsync(
      src._wrap,
      unwrapOptionalMat(kernel),
      anchor,
      iterations,
      borderType
    )
  );
}

export function dilate(
  src: Mat,
  kernel?: Mat | null,
  anchor: Point2d = [-1, -1],
  iterations = 1,
  borderType = constants.BORDER_CONSTANT
): Mat {
  return new Mat(
    native.dilate(src._wrap, unwrapOptionalMat(kernel), anchor, iterations, borderType)
  );
}

export async function dilateAsync(
  src: Mat,
  kernel?: Mat | null,
  anchor: Point2d = [-1, -1],
  iterations = 1,
  borderType = constants.BORDER_CONSTANT
): Promise<Mat> {
  return new Mat(
    await native.dilateAsync(
      src._wrap,
      unwrapOptionalMat(kernel),
      anchor,
      iterations,
      borderType
    )
  );
}

export function morphologyEx(
  src: Mat,
  op: number,
  kernel?: Mat | null,
  anchor: Point2d = [-1, -1],
  iterations = 1,
  borderType = constants.BORDER_CONSTANT
): Mat {
  return new Mat(
    native.morphologyEx(
      src._wrap,
      op,
      unwrapOptionalMat(kernel),
      anchor,
      iterations,
      borderType
    )
  );
}

export async function morphologyExAsync(
  src: Mat,
  op: number,
  kernel?: Mat | null,
  anchor: Point2d = [-1, -1],
  iterations = 1,
  borderType = constants.BORDER_CONSTANT
): Promise<Mat> {
  return new Mat(
    await native.morphologyExAsync(
      src._wrap,
      op,
      unwrapOptionalMat(kernel),
      anchor,
      iterations,
      borderType
    )
  );
}

export function findContours(
  image: Mat,
  mode: number,
  method: number,
  offset: Point2d = [0, 0]
): FindContoursResult {
  return native.findContours(image._wrap, mode, method, offset);
}

export async function findContoursAsync(
  image: Mat,
  mode: number,
  method: number,
  offset: Point2d = [0, 0]
): Promise<FindContoursResult> {
  return native.findContoursAsync(image._wrap, mode, method, offset);
}

export function drawContours(
  image: Mat,
  contours: Contour[],
  contourIdx: number,
  color: Scalar,
  thickness = 1,
  lineType = constants.LINE_8,
  offset: Point2d = [0, 0]
): Mat {
  native.drawContours(
    image._wrap,
    contours,
    contourIdx,
    color,
    thickness,
    lineType,
    offset
  );
  return image;
}

export function contourArea(contour: Contour, oriented = false): number {
  return native.contourArea(contour, oriented);
}

export function arcLength(curve: Contour, closed: boolean): number {
  return native.arcLength(curve, closed);
}

export function boundingRect(points: Contour): Rect {
  return native.boundingRect(points);
}

export function approxPolyDP(
  curve: Contour,
  epsilon: number,
  closed: boolean
): Point[] {
  return native.approxPolyDP(curve, epsilon, closed);
}

export function line(
  img: Mat,
  pt1: Point2d,
  pt2: Point2d,
  color: Scalar,
  thickness = 1,
  lineType = constants.LINE_8,
  shift = 0
): Mat {
  native.line(img._wrap, pt1, pt2, color, thickness, lineType, shift);
  return img;
}

export function rectangle(
  img: Mat,
  rect: RectInput,
  color: Scalar,
  thickness?: number,
  lineType?: number,
  shift?: number
): Mat;
export function rectangle(
  img: Mat,
  pt1: Point2d,
  pt2: Point2d,
  color: Scalar,
  thickness?: number,
  lineType?: number,
  shift?: number
): Mat;
export function rectangle(
  img: Mat,
  pt1OrRect: Point2d | RectInput,
  pt2OrColor: Point2d | Scalar,
  colorOrThickness?: Scalar | number,
  thicknessOrLineType?: number,
  lineTypeOrShift?: number,
  shift = 0
): Mat {
  native.rectangle(
    img._wrap,
    pt1OrRect,
    pt2OrColor,
    colorOrThickness,
    thicknessOrLineType,
    lineTypeOrShift,
    shift
  );
  return img;
}

export function circle(
  img: Mat,
  center: Point2d,
  radius: number,
  color: Scalar,
  thickness = 1,
  lineType = constants.LINE_8,
  shift = 0
): Mat {
  native.circle(img._wrap, center, radius, color, thickness, lineType, shift);
  return img;
}

export function ellipse(
  img: Mat,
  center: Point2d,
  axes: SizeInput,
  angle: number,
  startAngle: number,
  endAngle: number,
  color: Scalar,
  thickness = 1,
  lineType = constants.LINE_8,
  shift = 0
): Mat {
  native.ellipse(
    img._wrap,
    center,
    axes,
    angle,
    startAngle,
    endAngle,
    color,
    thickness,
    lineType,
    shift
  );
  return img;
}

export function polylines(
  img: Mat,
  pts: Contour[],
  isClosed: boolean,
  color: Scalar,
  thickness = 1,
  lineType = constants.LINE_8,
  shift = 0
): Mat {
  native.polylines(img._wrap, pts, isClosed, color, thickness, lineType, shift);
  return img;
}

export function putText(
  img: Mat,
  text: string,
  org: Point2d,
  fontFace: number,
  fontScale: number,
  color: Scalar,
  thickness = 1,
  lineType = constants.LINE_8,
  bottomLeftOrigin = false
): Mat {
  native.putText(
    img._wrap,
    text,
    org,
    fontFace,
    fontScale,
    color,
    thickness,
    lineType,
    bottomLeftOrigin
  );
  return img;
}

export function equalizeHist(src: Mat): Mat {
  return new Mat(native.equalizeHist(src._wrap));
}

export async function equalizeHistAsync(src: Mat): Promise<Mat> {
  return new Mat(await native.equalizeHistAsync(src._wrap));
}

export function calcHist(
  images: Mat[],
  channels: number[],
  mask: Mat | null | undefined,
  histSize: number[],
  ranges: number[] | number[][],
  uniform = true,
  accumulate = false
): Mat {
  return new Mat(
    native.calcHist(
      images.map(unwrapMat),
      channels,
      unwrapOptionalMat(mask),
      histSize,
      ranges,
      uniform,
      accumulate
    )
  );
}

export async function calcHistAsync(
  images: Mat[],
  channels: number[],
  mask: Mat | null | undefined,
  histSize: number[],
  ranges: number[] | number[][],
  uniform = true,
  accumulate = false
): Promise<Mat> {
  return new Mat(
    await native.calcHistAsync(
      images.map(unwrapMat),
      channels,
      unwrapOptionalMat(mask),
      histSize,
      ranges,
      uniform,
      accumulate
    )
  );
}

export function matchTemplate(
  image: Mat,
  templ: Mat,
  method: number,
  mask?: Mat
): Mat {
  return new Mat(
    native.matchTemplate(image._wrap, templ._wrap, method, unwrapOptionalMat(mask))
  );
}

export async function matchTemplateAsync(
  image: Mat,
  templ: Mat,
  method: number,
  mask?: Mat
): Promise<Mat> {
  return new Mat(
    await native.matchTemplateAsync(
      image._wrap,
      templ._wrap,
      method,
      unwrapOptionalMat(mask)
    )
  );
}

// --- Additional Imgproc Functions ---

export function remap(
  src: Mat,
  map1: Mat,
  map2: Mat,
  interpolation: number,
  borderMode = constants.BORDER_CONSTANT,
  borderValue: Scalar = 0
): Mat {
  return new Mat(
    native.remap(src._wrap, map1._wrap, map2._wrap, interpolation, borderMode, borderValue)
  );
}

export async function remapAsync(
  src: Mat,
  map1: Mat,
  map2: Mat,
  interpolation: number,
  borderMode = constants.BORDER_CONSTANT,
  borderValue: Scalar = 0
): Promise<Mat> {
  return new Mat(
    await native.remapAsync(
      src._wrap,
      map1._wrap,
      map2._wrap,
      interpolation,
      borderMode,
      borderValue
    )
  );
}

export function getAffineTransform(src: Point2f[], dst: Point2f[]): Mat {
  return new Mat(native.getAffineTransform(src, dst));
}

export function getPerspectiveTransform(
  src: Point2f[],
  dst: Point2f[],
  solveMethod = constants.DECOMP_LU
): Mat {
  return new Mat(native.getPerspectiveTransform(src, dst, solveMethod));
}

export function invertAffineTransform(M: Mat): Mat {
  return new Mat(native.invertAffineTransform(M._wrap));
}

export function HoughLines(
  image: Mat,
  rho: number,
  theta: number,
  thresh: number,
  srn = 0,
  stn = 0,
  minTheta = 0,
  maxTheta = Math.PI
): [number, number][] {
  return native.HoughLines(image._wrap, rho, theta, thresh, srn, stn, minTheta, maxTheta);
}

export function HoughLinesP(
  image: Mat,
  rho: number,
  theta: number,
  thresh: number,
  minLineLength = 0,
  maxLineGap = 0
): [number, number, number, number][] {
  return native.HoughLinesP(image._wrap, rho, theta, thresh, minLineLength, maxLineGap);
}

export function HoughCircles(
  image: Mat,
  method: number,
  dp: number,
  minDist: number,
  param1 = 100,
  param2 = 100,
  minRadius = 0,
  maxRadius = 0
): [number, number, number][] {
  return native.HoughCircles(
    image._wrap,
    method,
    dp,
    minDist,
    param1,
    param2,
    minRadius,
    maxRadius
  );
}

export function goodFeaturesToTrack(
  image: Mat,
  maxCorners: number,
  qualityLevel: number,
  minDistance: number,
  mask?: Mat | null,
  blockSize = 3,
  useHarrisDetector = false,
  k = 0.04
): Point[] {
  return native.goodFeaturesToTrack(
    image._wrap,
    maxCorners,
    qualityLevel,
    minDistance,
    unwrapOptionalMat(mask),
    blockSize,
    useHarrisDetector,
    k
  );
}

export function cornerHarris(
  src: Mat,
  blockSize: number,
  ksize: number,
  k: number,
  borderType = constants.BORDER_DEFAULT
): Mat {
  return new Mat(native.cornerHarris(src._wrap, blockSize, ksize, k, borderType));
}

export function cornerSubPix(
  image: Mat,
  corners: Point2f[],
  winSize: SizeInput,
  zeroZone: SizeInput,
  criteria: TermCriteriaInput
): Point[] {
  return native.cornerSubPix(image._wrap, corners, winSize, zeroZone, criteria);
}

export function distanceTransform(
  src: Mat,
  distanceType: number,
  maskSize: number,
  dstType = constants.CV_32F
): Mat {
  return new Mat(native.distanceTransform(src._wrap, distanceType, maskSize, dstType));
}

export function connectedComponents(
  image: Mat,
  connectivity = 8,
  ltype = constants.CV_32S
): [number, Mat] {
  const [count, labels] = native.connectedComponents(image._wrap, connectivity, ltype);
  return [count, new Mat(labels)];
}

export function connectedComponentsWithStats(
  image: Mat,
  connectivity = 8,
  ltype = constants.CV_32S
): [number, Mat, Mat, Mat] {
  const [count, labels, stats, centroids] = native.connectedComponentsWithStats(
    image._wrap,
    connectivity,
    ltype
  );
  return [count, new Mat(labels), new Mat(stats), new Mat(centroids)];
}

export function watershed(image: Mat, markers: Mat): Mat {
  native.watershed(image._wrap, markers._wrap);
  return markers;
}

export function grabCut(
  img: Mat,
  mask: Mat,
  rect: RectInput,
  bgdModel: Mat,
  fgdModel: Mat,
  iterCount: number,
  mode = constants.GC_EVAL
): [Mat, Mat, Mat] {
  native.grabCut(
    img._wrap,
    mask._wrap,
    rect,
    bgdModel._wrap,
    fgdModel._wrap,
    iterCount,
    mode
  );
  return [mask, bgdModel, fgdModel];
}

export function moments(array: Mat | Contour, binaryImage = false): Moments {
  return native.moments(array instanceof Mat ? array._wrap : array, binaryImage);
}

export function minAreaRect(points: Contour): RotatedRect {
  return native.minAreaRect(points);
}

export function minEnclosingCircle(points: Contour): [Point, number] {
  return native.minEnclosingCircle(points);
}

export function convexHull(points: Contour, clockwise?: boolean, returnPoints?: true): Point[];
export function convexHull(points: Contour, clockwise: boolean, returnPoints: false): number[];
export function convexHull(
  points: Contour,
  clockwise = false,
  returnPoints = true
): Point[] | number[] {
  return native.convexHull(points, clockwise, returnPoints);
}

export function convexityDefects(
  contour: Contour,
  convexhull: number[]
): [number, number, number, number][] {
  return native.convexityDefects(contour, convexhull);
}

export function pointPolygonTest(
  contour: Contour,
  pt: Point2f,
  measureDist: boolean
): number {
  return native.pointPolygonTest(contour, pt, measureDist);
}

export function pyrUp(
  src: Mat,
  dstsize?: SizeInput | null,
  borderType = constants.BORDER_DEFAULT
): Mat {
  return new Mat(native.pyrUp(src._wrap, dstsize, borderType));
}

export function pyrDown(
  src: Mat,
  dstsize?: SizeInput | null,
  borderType = constants.BORDER_DEFAULT
): Mat {
  return new Mat(native.pyrDown(src._wrap, dstsize, borderType));
}

export function Scharr(
  src: Mat,
  ddepth: number,
  dx: number,
  dy: number,
  scale = 1,
  delta = 0,
  borderType = constants.BORDER_DEFAULT
): Mat {
  return new Mat(native.Scharr(src._wrap, ddepth, dx, dy, scale, delta, borderType));
}

export function boxFilter(
  src: Mat,
  ddepth: number,
  ksize: SizeInput,
  anchor: Point2d = [-1, -1],
  normalizeFlag = true,
  borderType = constants.BORDER_DEFAULT
): Mat {
  return new Mat(
    native.boxFilter(src._wrap, ddepth, ksize, anchor, normalizeFlag, borderType)
  );
}

export function filter2D(
  src: Mat,
  ddepth: number,
  kernel: Mat,
  anchor: Point2d = [-1, -1],
  delta = 0,
  borderType = constants.BORDER_DEFAULT
): Mat {
  return new Mat(
    native.filter2D(src._wrap, ddepth, kernel._wrap, anchor, delta, borderType)
  );
}

export function copyMakeBorder(
  src: Mat,
  top: number,
  bottom: number,
  left: number,
  right: number,
  borderType: number,
  value: Scalar = 0
): Mat {
  return new Mat(
    native.copyMakeBorder(src._wrap, top, bottom, left, right, borderType, value)
  );
}

export function applyColorMap(src: Mat, colormap: number): Mat {
  return new Mat(native.applyColorMap(src._wrap, colormap));
}
