import * as constants from './constants.js';
import { Mat, unwrapMat, unwrapOptionalMat } from './mat.js';
import { native } from './native.js';
import type { DMatch, KeyPoint, Scalar } from './types.js';

export class Feature2D implements Disposable {
  /** @internal */
  readonly _wrap: any;

  constructor(wrap: any) {
    this._wrap = wrap;
  }

  detect(image: Mat, mask?: Mat): KeyPoint[] {
    return this._wrap.detect(image._wrap, unwrapOptionalMat(mask));
  }

  detectAsync(image: Mat, mask?: Mat): Promise<KeyPoint[]> {
    return this._wrap.detectAsync(image._wrap, unwrapOptionalMat(mask));
  }

  compute(image: Mat, keypoints: KeyPoint[]): [KeyPoint[], Mat] {
    const [kps, desc] = this._wrap.compute(image._wrap, keypoints);
    return [kps, new Mat(desc)];
  }

  async computeAsync(image: Mat, keypoints: KeyPoint[]): Promise<[KeyPoint[], Mat]> {
    const [kps, desc] = await this._wrap.computeAsync(image._wrap, keypoints);
    return [kps, new Mat(desc)];
  }

  detectAndCompute(image: Mat, mask?: Mat): [KeyPoint[], Mat] {
    const [kps, desc] = this._wrap.detectAndCompute(
      image._wrap,
      unwrapOptionalMat(mask)
    );
    return [kps, new Mat(desc)];
  }

  async detectAndComputeAsync(image: Mat, mask?: Mat): Promise<[KeyPoint[], Mat]> {
    const [kps, desc] = await this._wrap.detectAndComputeAsync(
      image._wrap,
      unwrapOptionalMat(mask)
    );
    return [kps, new Mat(desc)];
  }

  descriptorSize(): number {
    return this._wrap.descriptorSize();
  }

  descriptorType(): number {
    return this._wrap.descriptorType();
  }

  defaultNorm(): number {
    return this._wrap.defaultNorm();
  }

  empty(): boolean {
    return this._wrap.empty();
  }

  release(): void {
    this._wrap.release();
  }

  [Symbol.dispose](): void {
    this.release();
  }
}

export class DescriptorMatcher implements Disposable {
  /** @internal */
  readonly _wrap: any;

  constructor(wrap: any) {
    this._wrap = wrap;
  }

  match(queryDescriptors: Mat, trainDescriptors: Mat, mask?: Mat): DMatch[] {
    return this._wrap.match(
      queryDescriptors._wrap,
      trainDescriptors._wrap,
      unwrapOptionalMat(mask)
    );
  }

  matchAsync(
    queryDescriptors: Mat,
    trainDescriptors: Mat,
    mask?: Mat
  ): Promise<DMatch[]> {
    return this._wrap.matchAsync(
      queryDescriptors._wrap,
      trainDescriptors._wrap,
      unwrapOptionalMat(mask)
    );
  }

  knnMatch(
    queryDescriptors: Mat,
    trainDescriptors: Mat,
    k: number,
    mask?: Mat,
    compactResult = false
  ): DMatch[][] {
    return this._wrap.knnMatch(
      queryDescriptors._wrap,
      trainDescriptors._wrap,
      k,
      unwrapOptionalMat(mask),
      compactResult
    );
  }

  knnMatchAsync(
    queryDescriptors: Mat,
    trainDescriptors: Mat,
    k: number,
    mask?: Mat,
    compactResult = false
  ): Promise<DMatch[][]> {
    return this._wrap.knnMatchAsync(
      queryDescriptors._wrap,
      trainDescriptors._wrap,
      k,
      unwrapOptionalMat(mask),
      compactResult
    );
  }

  radiusMatch(
    queryDescriptors: Mat,
    trainDescriptors: Mat,
    maxDistance: number,
    mask?: Mat,
    compactResult = false
  ): DMatch[][] {
    return this._wrap.radiusMatch(
      queryDescriptors._wrap,
      trainDescriptors._wrap,
      maxDistance,
      unwrapOptionalMat(mask),
      compactResult
    );
  }

  add(descriptors: Mat[]): void {
    this._wrap.add(descriptors.map(unwrapMat));
  }

  clear(): void {
    this._wrap.clear();
  }

  empty(): boolean {
    return this._wrap.empty();
  }

  release(): void {
    this._wrap.release();
  }

  [Symbol.dispose](): void {
    this.release();
  }
}

export function ORB_create(
  nfeatures = 500,
  scaleFactor = 1.2,
  nlevels = 8,
  edgeThreshold = 31,
  firstLevel = 0,
  WTA_K = 2,
  scoreType = 0,
  patchSize = 31,
  fastThreshold = 20
): Feature2D {
  return new Feature2D(
    native.ORB_create(
      nfeatures,
      scaleFactor,
      nlevels,
      edgeThreshold,
      firstLevel,
      WTA_K,
      scoreType,
      patchSize,
      fastThreshold
    )
  );
}

export function SIFT_create(
  nfeatures = 0,
  nOctaveLayers = 3,
  contrastThreshold = 0.04,
  edgeThreshold = 10,
  sigma = 1.6
): Feature2D {
  return new Feature2D(
    native.SIFT_create(nfeatures, nOctaveLayers, contrastThreshold, edgeThreshold, sigma)
  );
}

export function AKAZE_create(
  descriptorType = 5,
  descriptorSize = 0,
  descriptorChannels = 3,
  threshold = 0.001,
  nOctaves = 4,
  nOctaveLayers = 4,
  diffusivity = 1
): Feature2D {
  return new Feature2D(
    native.AKAZE_create(
      descriptorType,
      descriptorSize,
      descriptorChannels,
      threshold,
      nOctaves,
      nOctaveLayers,
      diffusivity
    )
  );
}

export function BRISK_create(
  thresh = 30,
  octaves = 3,
  patternScale = 1.0
): Feature2D {
  return new Feature2D(native.BRISK_create(thresh, octaves, patternScale));
}

export function FastFeatureDetector_create(
  threshold = 10,
  nonmaxSuppression = true,
  type = 2
): Feature2D {
  return new Feature2D(
    native.FastFeatureDetector_create(threshold, nonmaxSuppression, type)
  );
}

export function AgastFeatureDetector_create(
  threshold = 10,
  nonmaxSuppression = true,
  type = 3
): Feature2D {
  return new Feature2D(
    native.AgastFeatureDetector_create(threshold, nonmaxSuppression, type)
  );
}

export function MSER_create(
  delta = 5,
  minArea = 60,
  maxArea = 14400
): Feature2D {
  return new Feature2D(native.MSER_create(delta, minArea, maxArea));
}

export interface SimpleBlobParams {
  minThreshold?: number;
  maxThreshold?: number;
  filterByArea?: boolean;
  minArea?: number;
  maxArea?: number;
}

export function SimpleBlobDetector_create(params?: SimpleBlobParams): Feature2D {
  return new Feature2D(native.SimpleBlobDetector_create(params));
}

export function BFMatcher_create(
  normType = constants.NORM_L2,
  crossCheck = false
): DescriptorMatcher {
  return new DescriptorMatcher(native.BFMatcher_create(normType, crossCheck));
}

export function FlannBasedMatcher_create(): DescriptorMatcher {
  return new DescriptorMatcher(native.FlannBasedMatcher_create());
}

export const ORB = { create: ORB_create };
export const SIFT = { create: SIFT_create };
export const AKAZE = { create: AKAZE_create };
export const BRISK = { create: BRISK_create };
export const FastFeatureDetector = { create: FastFeatureDetector_create };
export const AgastFeatureDetector = { create: AgastFeatureDetector_create };
export const MSER = { create: MSER_create };
export const SimpleBlobDetector = { create: SimpleBlobDetector_create };
export const BFMatcher = { create: BFMatcher_create };
export const FlannBasedMatcher = { create: FlannBasedMatcher_create };

export function drawKeypoints(
  image: Mat,
  keypoints: KeyPoint[],
  outImage?: Mat | null,
  color: Scalar = [-1, -1, -1, -1],
  flags = constants.DRAW_MATCHES_FLAGS_DEFAULT
): Mat {
  return new Mat(
    native.drawKeypoints(
      image._wrap,
      keypoints,
      unwrapOptionalMat(outImage),
      color,
      flags
    )
  );
}

export function drawMatches(
  img1: Mat,
  keypoints1: KeyPoint[],
  img2: Mat,
  keypoints2: KeyPoint[],
  matches1to2: DMatch[],
  outImg?: Mat | null,
  matchColor: Scalar = [-1, -1, -1, -1],
  singlePointColor: Scalar = [-1, -1, -1, -1],
  flags = constants.DRAW_MATCHES_FLAGS_DEFAULT
): Mat {
  return new Mat(
    native.drawMatches(
      img1._wrap,
      keypoints1,
      img2._wrap,
      keypoints2,
      matches1to2,
      unwrapOptionalMat(outImg),
      matchColor,
      singlePointColor,
      flags
    )
  );
}

export function drawMatchesKnn(
  img1: Mat,
  keypoints1: KeyPoint[],
  img2: Mat,
  keypoints2: KeyPoint[],
  matches1to2: DMatch[][],
  outImg?: Mat | null,
  matchColor: Scalar = [-1, -1, -1, -1],
  singlePointColor: Scalar = [-1, -1, -1, -1],
  flags = constants.DRAW_MATCHES_FLAGS_DEFAULT
): Mat {
  return new Mat(
    native.drawMatchesKnn(
      img1._wrap,
      keypoints1,
      img2._wrap,
      keypoints2,
      matches1to2,
      unwrapOptionalMat(outImg),
      matchColor,
      singlePointColor,
      flags
    )
  );
}
