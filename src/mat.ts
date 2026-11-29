import * as constants from './constants.js';
import { native, type NativeMatWrap } from './native.js';
import type {
  Contour,
  FindContoursResult,
  MatDType,
  MatShape,
  MeanStdDevResult,
  MinMaxLocResult,
  Point2d,
  Point2f,
  RectInput,
  Scalar,
  Size,
  SizeInput,
  ThresholdResult,
  TypedArray,
} from './types.js';

const DEPTH_TO_DTYPE: Record<number, MatDType> = {
  [constants.CV_8U]: 'uint8',
  [constants.CV_8S]: 'int8',
  [constants.CV_16U]: 'uint16',
  [constants.CV_16S]: 'int16',
  [constants.CV_32S]: 'int32',
  [constants.CV_32F]: 'float32',
  [constants.CV_64F]: 'float64',
};

export function unwrapMat(mat: Mat): NativeMatWrap {
  return mat._wrap;
}

export function unwrapOptionalMat(mat?: Mat | null): NativeMatWrap | undefined {
  return mat ? mat._wrap : undefined;
}

export function unwrapMatOrScalar(val: Mat | Scalar): NativeMatWrap | Scalar {
  return val instanceof Mat ? val._wrap : val;
}

export function wrapMat(wrap: NativeMatWrap): Mat {
  return Mat.fromNative(wrap);
}

export class Mat implements Disposable {
  /** @internal */
  readonly _wrap: NativeMatWrap;

  constructor(
    rowsOrWrap?: number | NativeMatWrap,
    cols?: number,
    type?: number,
    fill?: Scalar
  ) {
    if (rowsOrWrap !== undefined && typeof rowsOrWrap !== 'number') {
      this._wrap = rowsOrWrap;
      return;
    }
    if (rowsOrWrap !== undefined && cols !== undefined && type !== undefined) {
      this._wrap = new native.MatWrap(rowsOrWrap, cols, type, fill);
      return;
    }
    this._wrap = new native.MatWrap();
  }

  static fromNative(wrap: NativeMatWrap): Mat {
    return new Mat(wrap);
  }

  static zeros(rows: number, cols: number, type: number): Mat {
    return new Mat(native.MatWrap.zeros(rows, cols, type));
  }

  static ones(rows: number, cols: number, type: number): Mat {
    return new Mat(native.MatWrap.ones(rows, cols, type));
  }

  static eye(rows: number, cols: number, type: number): Mat {
    return new Mat(native.MatWrap.eye(rows, cols, type));
  }

  static fromBuffer(
    rows: number,
    cols: number,
    type: number,
    data: Buffer | TypedArray
  ): Mat {
    return new Mat(native.MatWrap.fromBuffer(rows, cols, type, data));
  }

  static fromTypedArray(
    rows: number,
    cols: number,
    type: number,
    data: TypedArray
  ): Mat {
    return Mat.fromBuffer(rows, cols, type, data);
  }

  get rows(): number {
    return this._wrap.rows;
  }

  get cols(): number {
    return this._wrap.cols;
  }

  get channels(): number {
    return this._wrap.channels;
  }

  get type(): number {
    return this._wrap.type;
  }

  get depth(): number {
    return this._wrap.depth;
  }

  get dims(): number {
    return this._wrap.dims;
  }

  get elemSize(): number {
    return this._wrap.elemSize;
  }

  get step(): number {
    return this._wrap.step;
  }

  get total(): number {
    return this._wrap.total;
  }

  get empty(): boolean {
    return this._wrap.empty;
  }

  get isContinuous(): boolean {
    return this._wrap.isContinuous;
  }

  get size(): Size {
    return { width: this._wrap.cols, height: this._wrap.rows };
  }

  get shape(): MatShape {
    const ch = this._wrap.channels;
    if (this._wrap.dims > 2) {
      const dims = this._wrap.sizes;
      return ch === 1 ? dims : [...dims, ch];
    }
    return ch === 1
      ? [this._wrap.rows, this._wrap.cols]
      : [this._wrap.rows, this._wrap.cols, ch];
  }

  get dtype(): MatDType {
    return DEPTH_TO_DTYPE[this._wrap.depth] ?? 'unknown';
  }

  toBuffer(): Buffer {
    return this._wrap.toBuffer();
  }

  toTypedArray(): TypedArray {
    return this._wrap.toTypedArray();
  }

  at(row: number, col: number): number | number[] {
    return this._wrap.at(row, col);
  }

  set(row: number, col: number, value: number | number[]): this {
    this._wrap.set(row, col, value);
    return this;
  }

  roi(rect: RectInput): Mat {
    return new Mat(this._wrap.roi(rect));
  }

  clone(): Mat {
    return new Mat(this._wrap.clone());
  }

  copyTo(dst?: Mat, mask?: Mat): Mat {
    const out = this._wrap.copyTo(dst?._wrap, mask?._wrap);
    return dst ?? new Mat(out);
  }

  convertTo(rtype: number, alpha = 1.0, beta = 0.0): Mat {
    return new Mat(this._wrap.convertTo(rtype, alpha, beta));
  }

  reshape(cn: number, rows = 0): Mat {
    return new Mat(this._wrap.reshape(cn, rows));
  }

  release(): void {
    this._wrap.release();
  }

  [Symbol.dispose](): void {
    this.release();
  }

  // --- Fluent Core & Imgproc Methods ---

  split(): Mat[] {
    return (native.split(this._wrap) as NativeMatWrap[]).map(wrapMat);
  }

  async splitAsync(): Promise<Mat[]> {
    const res = (await native.splitAsync(this._wrap)) as NativeMatWrap[];
    return res.map(wrapMat);
  }

  flip(flipCode: number): Mat {
    return new Mat(native.flip(this._wrap, flipCode));
  }

  async flipAsync(flipCode: number): Promise<Mat> {
    return new Mat(await native.flipAsync(this._wrap, flipCode));
  }

  rotate(rotateCode: number): Mat {
    return new Mat(native.rotate(this._wrap, rotateCode));
  }

  async rotateAsync(rotateCode: number): Promise<Mat> {
    return new Mat(await native.rotateAsync(this._wrap, rotateCode));
  }

  transpose(): Mat {
    return new Mat(native.transpose(this._wrap));
  }

  async transposeAsync(): Promise<Mat> {
    return new Mat(await native.transposeAsync(this._wrap));
  }

  add(other: Mat | Scalar, mask?: Mat, dtype = -1): Mat {
    return new Mat(native.add(this._wrap, unwrapMatOrScalar(other), mask?._wrap, dtype));
  }

  async addAsync(other: Mat | Scalar, mask?: Mat, dtype = -1): Promise<Mat> {
    return new Mat(
      await native.addAsync(this._wrap, unwrapMatOrScalar(other), mask?._wrap, dtype)
    );
  }

  subtract(other: Mat | Scalar, mask?: Mat, dtype = -1): Mat {
    return new Mat(
      native.subtract(this._wrap, unwrapMatOrScalar(other), mask?._wrap, dtype)
    );
  }

  async subtractAsync(other: Mat | Scalar, mask?: Mat, dtype = -1): Promise<Mat> {
    return new Mat(
      await native.subtractAsync(this._wrap, unwrapMatOrScalar(other), mask?._wrap, dtype)
    );
  }

  multiply(other: Mat | Scalar, scale = 1.0, dtype = -1): Mat {
    return new Mat(
      native.multiply(this._wrap, unwrapMatOrScalar(other), scale, dtype)
    );
  }

  async multiplyAsync(other: Mat | Scalar, scale = 1.0, dtype = -1): Promise<Mat> {
    return new Mat(
      await native.multiplyAsync(this._wrap, unwrapMatOrScalar(other), scale, dtype)
    );
  }

  divide(other: Mat | Scalar, scale = 1.0, dtype = -1): Mat {
    return new Mat(native.divide(this._wrap, unwrapMatOrScalar(other), scale, dtype));
  }

  async divideAsync(other: Mat | Scalar, scale = 1.0, dtype = -1): Promise<Mat> {
    return new Mat(
      await native.divideAsync(this._wrap, unwrapMatOrScalar(other), scale, dtype)
    );
  }

  absdiff(other: Mat | Scalar): Mat {
    return new Mat(native.absdiff(this._wrap, unwrapMatOrScalar(other)));
  }

  async absdiffAsync(other: Mat | Scalar): Promise<Mat> {
    return new Mat(await native.absdiffAsync(this._wrap, unwrapMatOrScalar(other)));
  }

  bitwiseAnd(other: Mat | Scalar, mask?: Mat): Mat {
    return new Mat(native.bitwiseAnd(this._wrap, unwrapMatOrScalar(other), mask?._wrap));
  }

  async bitwiseAndAsync(other: Mat | Scalar, mask?: Mat): Promise<Mat> {
    return new Mat(
      await native.bitwiseAndAsync(this._wrap, unwrapMatOrScalar(other), mask?._wrap)
    );
  }

  bitwiseOr(other: Mat | Scalar, mask?: Mat): Mat {
    return new Mat(native.bitwiseOr(this._wrap, unwrapMatOrScalar(other), mask?._wrap));
  }

  async bitwiseOrAsync(other: Mat | Scalar, mask?: Mat): Promise<Mat> {
    return new Mat(
      await native.bitwiseOrAsync(this._wrap, unwrapMatOrScalar(other), mask?._wrap)
    );
  }

  bitwiseXor(other: Mat | Scalar, mask?: Mat): Mat {
    return new Mat(native.bitwiseXor(this._wrap, unwrapMatOrScalar(other), mask?._wrap));
  }

  async bitwiseXorAsync(other: Mat | Scalar, mask?: Mat): Promise<Mat> {
    return new Mat(
      await native.bitwiseXorAsync(this._wrap, unwrapMatOrScalar(other), mask?._wrap)
    );
  }

  bitwiseNot(mask?: Mat): Mat {
    return new Mat(native.bitwiseNot(this._wrap, mask?._wrap));
  }

  async bitwiseNotAsync(mask?: Mat): Promise<Mat> {
    return new Mat(await native.bitwiseNotAsync(this._wrap, mask?._wrap));
  }

  minMaxLoc(mask?: Mat): MinMaxLocResult {
    return native.minMaxLoc(this._wrap, mask?._wrap);
  }

  async minMaxLocAsync(mask?: Mat): Promise<MinMaxLocResult> {
    return native.minMaxLocAsync(this._wrap, mask?._wrap);
  }

  mean(mask?: Mat): [number, number, number, number] {
    return native.mean(this._wrap, mask?._wrap);
  }

  async meanAsync(mask?: Mat): Promise<[number, number, number, number]> {
    return native.meanAsync(this._wrap, mask?._wrap);
  }

  meanStdDev(mask?: Mat): MeanStdDevResult {
    return native.meanStdDev(this._wrap, mask?._wrap);
  }

  async meanStdDevAsync(mask?: Mat): Promise<MeanStdDevResult> {
    return native.meanStdDevAsync(this._wrap, mask?._wrap);
  }

  norm(normType = constants.NORM_L2, mask?: Mat): number {
    return native.norm(this._wrap, normType, mask?._wrap);
  }

  async normAsync(normType = constants.NORM_L2, mask?: Mat): Promise<number> {
    return native.normAsync(this._wrap, normType, mask?._wrap);
  }

  countNonZero(): number {
    return native.countNonZero(this._wrap);
  }

  async countNonZeroAsync(): Promise<number> {
    return native.countNonZeroAsync(this._wrap);
  }

  cvtColor(code: number, dstCn = 0): Mat {
    return new Mat(native.cvtColor(this._wrap, code, dstCn));
  }

  async cvtColorAsync(code: number, dstCn = 0): Promise<Mat> {
    return new Mat(await native.cvtColorAsync(this._wrap, code, dstCn));
  }

  resize(
    dsize: SizeInput | null,
    fx = 0,
    fy = 0,
    interpolation = constants.INTER_LINEAR
  ): Mat {
    return new Mat(native.resize(this._wrap, dsize, fx, fy, interpolation));
  }

  async resizeAsync(
    dsize: SizeInput | null,
    fx = 0,
    fy = 0,
    interpolation = constants.INTER_LINEAR
  ): Promise<Mat> {
    return new Mat(await native.resizeAsync(this._wrap, dsize, fx, fy, interpolation));
  }

  warpAffine(
    M: Mat,
    dsize: SizeInput,
    flags = constants.INTER_LINEAR,
    borderMode = constants.BORDER_CONSTANT,
    borderValue: Scalar = 0
  ): Mat {
    return new Mat(
      native.warpAffine(this._wrap, M._wrap, dsize, flags, borderMode, borderValue)
    );
  }

  async warpAffineAsync(
    M: Mat,
    dsize: SizeInput,
    flags = constants.INTER_LINEAR,
    borderMode = constants.BORDER_CONSTANT,
    borderValue: Scalar = 0
  ): Promise<Mat> {
    return new Mat(
      await native.warpAffineAsync(this._wrap, M._wrap, dsize, flags, borderMode, borderValue)
    );
  }

  warpPerspective(
    M: Mat,
    dsize: SizeInput,
    flags = constants.INTER_LINEAR,
    borderMode = constants.BORDER_CONSTANT,
    borderValue: Scalar = 0
  ): Mat {
    return new Mat(
      native.warpPerspective(this._wrap, M._wrap, dsize, flags, borderMode, borderValue)
    );
  }

  async warpPerspectiveAsync(
    M: Mat,
    dsize: SizeInput,
    flags = constants.INTER_LINEAR,
    borderMode = constants.BORDER_CONSTANT,
    borderValue: Scalar = 0
  ): Promise<Mat> {
    return new Mat(
      await native.warpPerspectiveAsync(
        this._wrap,
        M._wrap,
        dsize,
        flags,
        borderMode,
        borderValue
      )
    );
  }

  gaussianBlur(
    ksize: SizeInput,
    sigmaX: number,
    sigmaY = 0,
    borderType = constants.BORDER_DEFAULT
  ): Mat {
    return new Mat(native.GaussianBlur(this._wrap, ksize, sigmaX, sigmaY, borderType));
  }

  async gaussianBlurAsync(
    ksize: SizeInput,
    sigmaX: number,
    sigmaY = 0,
    borderType = constants.BORDER_DEFAULT
  ): Promise<Mat> {
    return new Mat(
      await native.GaussianBlurAsync(this._wrap, ksize, sigmaX, sigmaY, borderType)
    );
  }

  blur(
    ksize: SizeInput,
    anchor: Point2d = [-1, -1],
    borderType = constants.BORDER_DEFAULT
  ): Mat {
    return new Mat(native.blur(this._wrap, ksize, anchor, borderType));
  }

  async blurAsync(
    ksize: SizeInput,
    anchor: Point2d = [-1, -1],
    borderType = constants.BORDER_DEFAULT
  ): Promise<Mat> {
    return new Mat(await native.blurAsync(this._wrap, ksize, anchor, borderType));
  }

  medianBlur(ksize: number): Mat {
    return new Mat(native.medianBlur(this._wrap, ksize));
  }

  async medianBlurAsync(ksize: number): Promise<Mat> {
    return new Mat(await native.medianBlurAsync(this._wrap, ksize));
  }

  bilateralFilter(
    d: number,
    sigmaColor: number,
    sigmaSpace: number,
    borderType = constants.BORDER_DEFAULT
  ): Mat {
    return new Mat(
      native.bilateralFilter(this._wrap, d, sigmaColor, sigmaSpace, borderType)
    );
  }

  async bilateralFilterAsync(
    d: number,
    sigmaColor: number,
    sigmaSpace: number,
    borderType = constants.BORDER_DEFAULT
  ): Promise<Mat> {
    return new Mat(
      await native.bilateralFilterAsync(this._wrap, d, sigmaColor, sigmaSpace, borderType)
    );
  }

  sobel(
    ddepth: number,
    dx: number,
    dy: number,
    ksize = 3,
    scale = 1,
    delta = 0,
    borderType = constants.BORDER_DEFAULT
  ): Mat {
    return new Mat(
      native.Sobel(this._wrap, ddepth, dx, dy, ksize, scale, delta, borderType)
    );
  }

  async sobelAsync(
    ddepth: number,
    dx: number,
    dy: number,
    ksize = 3,
    scale = 1,
    delta = 0,
    borderType = constants.BORDER_DEFAULT
  ): Promise<Mat> {
    return new Mat(
      await native.SobelAsync(this._wrap, ddepth, dx, dy, ksize, scale, delta, borderType)
    );
  }

  laplacian(
    ddepth: number,
    ksize = 1,
    scale = 1,
    delta = 0,
    borderType = constants.BORDER_DEFAULT
  ): Mat {
    return new Mat(
      native.Laplacian(this._wrap, ddepth, ksize, scale, delta, borderType)
    );
  }

  async laplacianAsync(
    ddepth: number,
    ksize = 1,
    scale = 1,
    delta = 0,
    borderType = constants.BORDER_DEFAULT
  ): Promise<Mat> {
    return new Mat(
      await native.LaplacianAsync(this._wrap, ddepth, ksize, scale, delta, borderType)
    );
  }

  canny(
    threshold1: number,
    threshold2: number,
    apertureSize = 3,
    L2gradient = false
  ): Mat {
    return new Mat(native.Canny(this._wrap, threshold1, threshold2, apertureSize, L2gradient));
  }

  async cannyAsync(
    threshold1: number,
    threshold2: number,
    apertureSize = 3,
    L2gradient = false
  ): Promise<Mat> {
    return new Mat(
      await native.CannyAsync(this._wrap, threshold1, threshold2, apertureSize, L2gradient)
    );
  }

  threshold(thresh: number, maxval: number, type: number): ThresholdResult<Mat> {
    const [retval, dst] = native.threshold(this._wrap, thresh, maxval, type);
    return [retval, new Mat(dst)];
  }

  async thresholdAsync(
    thresh: number,
    maxval: number,
    type: number
  ): Promise<ThresholdResult<Mat>> {
    const [retval, dst] = await native.thresholdAsync(this._wrap, thresh, maxval, type);
    return [retval, new Mat(dst)];
  }

  adaptiveThreshold(
    maxValue: number,
    adaptiveMethod: number,
    thresholdType: number,
    blockSize: number,
    C: number
  ): Mat {
    return new Mat(
      native.adaptiveThreshold(
        this._wrap,
        maxValue,
        adaptiveMethod,
        thresholdType,
        blockSize,
        C
      )
    );
  }

  async adaptiveThresholdAsync(
    maxValue: number,
    adaptiveMethod: number,
    thresholdType: number,
    blockSize: number,
    C: number
  ): Promise<Mat> {
    return new Mat(
      await native.adaptiveThresholdAsync(
        this._wrap,
        maxValue,
        adaptiveMethod,
        thresholdType,
        blockSize,
        C
      )
    );
  }

  erode(
    kernel?: Mat | null,
    anchor: Point2d = [-1, -1],
    iterations = 1,
    borderType = constants.BORDER_CONSTANT
  ): Mat {
    return new Mat(
      native.erode(this._wrap, kernel?._wrap, anchor, iterations, borderType)
    );
  }

  async erodeAsync(
    kernel?: Mat | null,
    anchor: Point2d = [-1, -1],
    iterations = 1,
    borderType = constants.BORDER_CONSTANT
  ): Promise<Mat> {
    return new Mat(
      await native.erodeAsync(this._wrap, kernel?._wrap, anchor, iterations, borderType)
    );
  }

  dilate(
    kernel?: Mat | null,
    anchor: Point2d = [-1, -1],
    iterations = 1,
    borderType = constants.BORDER_CONSTANT
  ): Mat {
    return new Mat(
      native.dilate(this._wrap, kernel?._wrap, anchor, iterations, borderType)
    );
  }

  async dilateAsync(
    kernel?: Mat | null,
    anchor: Point2d = [-1, -1],
    iterations = 1,
    borderType = constants.BORDER_CONSTANT
  ): Promise<Mat> {
    return new Mat(
      await native.dilateAsync(this._wrap, kernel?._wrap, anchor, iterations, borderType)
    );
  }

  morphologyEx(
    op: number,
    kernel?: Mat | null,
    anchor: Point2d = [-1, -1],
    iterations = 1,
    borderType = constants.BORDER_CONSTANT
  ): Mat {
    return new Mat(
      native.morphologyEx(this._wrap, op, kernel?._wrap, anchor, iterations, borderType)
    );
  }

  async morphologyExAsync(
    op: number,
    kernel?: Mat | null,
    anchor: Point2d = [-1, -1],
    iterations = 1,
    borderType = constants.BORDER_CONSTANT
  ): Promise<Mat> {
    return new Mat(
      await native.morphologyExAsync(
        this._wrap,
        op,
        kernel?._wrap,
        anchor,
        iterations,
        borderType
      )
    );
  }

  findContours(
    mode: number,
    method: number,
    offset: Point2d = [0, 0]
  ): FindContoursResult {
    return native.findContours(this._wrap, mode, method, offset);
  }

  async findContoursAsync(
    mode: number,
    method: number,
    offset: Point2d = [0, 0]
  ): Promise<FindContoursResult> {
    return native.findContoursAsync(this._wrap, mode, method, offset);
  }

  drawContours(
    contours: Contour[],
    contourIdx: number,
    color: Scalar,
    thickness = 1,
    lineType = constants.LINE_8,
    offset: Point2d = [0, 0]
  ): this {
    native.drawContours(this._wrap, contours, contourIdx, color, thickness, lineType, offset);
    return this;
  }

  line(
    pt1: Point2d,
    pt2: Point2d,
    color: Scalar,
    thickness = 1,
    lineType = constants.LINE_8,
    shift = 0
  ): this {
    native.line(this._wrap, pt1, pt2, color, thickness, lineType, shift);
    return this;
  }

  rectangle(
    rect: RectInput,
    color: Scalar,
    thickness?: number,
    lineType?: number,
    shift?: number
  ): this;
  rectangle(
    pt1: Point2d,
    pt2: Point2d,
    color: Scalar,
    thickness?: number,
    lineType?: number,
    shift?: number
  ): this;
  rectangle(
    pt1OrRect: Point2d | RectInput,
    pt2OrColor: Point2d | Scalar,
    colorOrThickness?: Scalar | number,
    thicknessOrLineType?: number,
    lineTypeOrShift?: number,
    shift = 0
  ): this {
    native.rectangle(
      this._wrap,
      pt1OrRect,
      pt2OrColor,
      colorOrThickness,
      thicknessOrLineType,
      lineTypeOrShift,
      shift
    );
    return this;
  }

  circle(
    center: Point2d,
    radius: number,
    color: Scalar,
    thickness = 1,
    lineType = constants.LINE_8,
    shift = 0
  ): this {
    native.circle(this._wrap, center, radius, color, thickness, lineType, shift);
    return this;
  }

  ellipse(
    center: Point2d,
    axes: SizeInput,
    angle: number,
    startAngle: number,
    endAngle: number,
    color: Scalar,
    thickness = 1,
    lineType = constants.LINE_8,
    shift = 0
  ): this {
    native.ellipse(
      this._wrap,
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
    return this;
  }

  polylines(
    pts: Contour[],
    isClosed: boolean,
    color: Scalar,
    thickness = 1,
    lineType = constants.LINE_8,
    shift = 0
  ): this {
    native.polylines(this._wrap, pts, isClosed, color, thickness, lineType, shift);
    return this;
  }

  putText(
    text: string,
    org: Point2d,
    fontFace: number,
    fontScale: number,
    color: Scalar,
    thickness = 1,
    lineType = constants.LINE_8,
    bottomLeftOrigin = false
  ): this {
    native.putText(
      this._wrap,
      text,
      org,
      fontFace,
      fontScale,
      color,
      thickness,
      lineType,
      bottomLeftOrigin
    );
    return this;
  }

  equalizeHist(): Mat {
    return new Mat(native.equalizeHist(this._wrap));
  }

  async equalizeHistAsync(): Promise<Mat> {
    return new Mat(await native.equalizeHistAsync(this._wrap));
  }

  imencode(ext: string, params?: number[]): [boolean, Buffer] {
    return native.imencode(ext, this._wrap, params);
  }

  async imencodeAsync(ext: string, params?: number[]): Promise<[boolean, Buffer]> {
    return native.imencodeAsync(ext, this._wrap, params);
  }

  imwrite(filename: string, params?: number[]): boolean {
    return native.imwrite(filename, this._wrap, params);
  }

  async imwriteAsync(filename: string, params?: number[]): Promise<boolean> {
    return native.imwriteAsync(filename, this._wrap, params);
  }
}

export function getRotationMatrix2D(center: Point2f, angle: number, scale = 1.0): Mat {
  return new Mat(native.getRotationMatrix2D(center, angle, scale));
}
