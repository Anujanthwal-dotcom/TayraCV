import * as constants from './constants.js';
import { Mat, unwrapOptionalMat } from './mat.js';
import { native } from './native.js';
import type {
  Point,
  Point2f,
  Rect,
  RectInput,
  RotatedRect,
  SizeInput,
  TermCriteriaInput,
} from './types.js';

export class BackgroundSubtractor implements Disposable {
  /** @internal */
  readonly _wrap: any;

  constructor(wrap: any) {
    this._wrap = wrap;
  }

  apply(image: Mat, learningRate = -1): Mat {
    return new Mat(this._wrap.apply(image._wrap, learningRate));
  }

  async applyAsync(image: Mat, learningRate = -1): Promise<Mat> {
    return new Mat(await this._wrap.applyAsync(image._wrap, learningRate));
  }

  getBackgroundImage(): Mat {
    return new Mat(this._wrap.getBackgroundImage());
  }

  release(): void {
    this._wrap.release();
  }

  [Symbol.dispose](): void {
    this.release();
  }
}

export class KalmanFilter {
  /** @internal */
  readonly _wrap: any;

  constructor(
    dynamParams: number,
    measureParams: number,
    controlParams = 0,
    type = constants.CV_32F
  ) {
    this._wrap = new native.KalmanFilter(
      dynamParams,
      measureParams,
      controlParams,
      type
    );
  }

  predict(control?: Mat | null): Mat {
    return new Mat(this._wrap.predict(unwrapOptionalMat(control)));
  }

  correct(measurement: Mat): Mat {
    return new Mat(this._wrap.correct(measurement._wrap));
  }

  get statePre(): Mat {
    return new Mat(this._wrap.statePre);
  }
  set statePre(val: Mat) {
    this._wrap.statePre = val._wrap;
  }

  get statePost(): Mat {
    return new Mat(this._wrap.statePost);
  }
  set statePost(val: Mat) {
    this._wrap.statePost = val._wrap;
  }

  get transitionMatrix(): Mat {
    return new Mat(this._wrap.transitionMatrix);
  }
  set transitionMatrix(val: Mat) {
    this._wrap.transitionMatrix = val._wrap;
  }

  get measurementMatrix(): Mat {
    return new Mat(this._wrap.measurementMatrix);
  }
  set measurementMatrix(val: Mat) {
    this._wrap.measurementMatrix = val._wrap;
  }

  get processNoiseCov(): Mat {
    return new Mat(this._wrap.processNoiseCov);
  }
  set processNoiseCov(val: Mat) {
    this._wrap.processNoiseCov = val._wrap;
  }

  get measurementNoiseCov(): Mat {
    return new Mat(this._wrap.measurementNoiseCov);
  }
  set measurementNoiseCov(val: Mat) {
    this._wrap.measurementNoiseCov = val._wrap;
  }

  get errorCovPost(): Mat {
    return new Mat(this._wrap.errorCovPost);
  }
  set errorCovPost(val: Mat) {
    this._wrap.errorCovPost = val._wrap;
  }
}

export class Tracker implements Disposable {
  /** @internal */
  readonly _wrap: any;

  constructor(wrap: any) {
    this._wrap = wrap;
  }

  init(image: Mat, boundingBox: RectInput): void {
    this._wrap.init(image._wrap, boundingBox);
  }

  update(image: Mat): [boolean, Rect] {
    return this._wrap.update(image._wrap);
  }

  release(): void {
    this._wrap.release();
  }

  [Symbol.dispose](): void {
    this.release();
  }
}

export function calcOpticalFlowPyrLK(
  prevImg: Mat,
  nextImg: Mat,
  prevPts: Point2f[],
  nextPts?: Point2f[] | null,
  winSize: SizeInput = [21, 21],
  maxLevel = 3,
  criteria?: TermCriteriaInput,
  flags = 0,
  minEigThreshold = 1e-4
): [Point[], number[], number[]] {
  return native.calcOpticalFlowPyrLK(
    prevImg._wrap,
    nextImg._wrap,
    prevPts,
    nextPts,
    winSize,
    maxLevel,
    criteria,
    flags,
    minEigThreshold
  );
}

export function calcOpticalFlowFarneback(
  prev: Mat,
  next: Mat,
  flow?: Mat | null,
  pyr_scale = 0.5,
  levels = 3,
  winsize = 15,
  iterations = 3,
  poly_n = 5,
  poly_sigma = 1.2,
  flags = 0
): Mat {
  return new Mat(
    native.calcOpticalFlowFarneback(
      prev._wrap,
      next._wrap,
      unwrapOptionalMat(flow),
      pyr_scale,
      levels,
      winsize,
      iterations,
      poly_n,
      poly_sigma,
      flags
    )
  );
}

export async function calcOpticalFlowFarnebackAsync(
  prev: Mat,
  next: Mat,
  flow?: Mat | null,
  pyr_scale = 0.5,
  levels = 3,
  winsize = 15,
  iterations = 3,
  poly_n = 5,
  poly_sigma = 1.2,
  flags = 0
): Promise<Mat> {
  return new Mat(
    await native.calcOpticalFlowFarnebackAsync(
      prev._wrap,
      next._wrap,
      unwrapOptionalMat(flow),
      pyr_scale,
      levels,
      winsize,
      iterations,
      poly_n,
      poly_sigma,
      flags
    )
  );
}

export function findTransformECC(
  templateImage: Mat,
  inputImage: Mat,
  warpMatrix: Mat,
  motionType = constants.MOTION_AFFINE,
  criteria?: TermCriteriaInput,
  inputMask?: Mat | null,
  gaussFiltSize = 5
): [number, Mat] {
  const [cc, warp] = native.findTransformECC(
    templateImage._wrap,
    inputImage._wrap,
    warpMatrix._wrap,
    motionType,
    criteria,
    unwrapOptionalMat(inputMask),
    gaussFiltSize
  );
  return [cc, new Mat(warp)];
}

export function CamShift(
  probImage: Mat,
  window: RectInput,
  criteria: TermCriteriaInput
): [RotatedRect, Rect] {
  return native.CamShift(probImage._wrap, window, criteria);
}

export function meanShift(
  probImage: Mat,
  window: RectInput,
  criteria: TermCriteriaInput
): [number, Rect] {
  return native.meanShift(probImage._wrap, window, criteria);
}

export function createBackgroundSubtractorMOG2(
  history = 500,
  varThreshold = 16,
  detectShadows = true
): BackgroundSubtractor {
  return new BackgroundSubtractor(
    native.createBackgroundSubtractorMOG2(history, varThreshold, detectShadows)
  );
}

export function createBackgroundSubtractorKNN(
  history = 500,
  dist2Threshold = 400.0,
  detectShadows = true
): BackgroundSubtractor {
  return new BackgroundSubtractor(
    native.createBackgroundSubtractorKNN(history, dist2Threshold, detectShadows)
  );
}

export function TrackerMIL_create(): Tracker {
  return new Tracker(native.TrackerMIL_create());
}

export const TrackerMIL = { create: TrackerMIL_create };
