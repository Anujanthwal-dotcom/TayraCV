import * as constants from './constants.js';
import { Mat, unwrapOptionalMat } from './mat.js';
import { native } from './native.js';
import type { Point, Point2f, Point3f, Rect, SizeInput, TermCriteriaInput } from './types.js';

export class StereoMatcher implements Disposable {
  /** @internal */
  readonly _wrap: any;

  constructor(wrap: any) {
    this._wrap = wrap;
  }

  compute(left: Mat, right: Mat): Mat {
    return new Mat(this._wrap.compute(left._wrap, right._wrap));
  }

  async computeAsync(left: Mat, right: Mat): Promise<Mat> {
    return new Mat(await this._wrap.computeAsync(left._wrap, right._wrap));
  }

  release(): void {
    this._wrap.release();
  }

  [Symbol.dispose](): void {
    this.release();
  }
}

export function StereoBM_create(numDisparities = 0, blockSize = 21): StereoMatcher {
  return new StereoMatcher(native.StereoBM_create(numDisparities, blockSize));
}

export function StereoSGBM_create(
  minDisparity = 0,
  numDisparities = 16,
  blockSize = 3,
  P1 = 0,
  P2 = 0,
  disp12MaxDiff = 0,
  preFilterCap = 0,
  uniquenessRatio = 0,
  speckleWindowSize = 0,
  speckleRange = 0,
  mode = 0
): StereoMatcher {
  return new StereoMatcher(
    native.StereoSGBM_create(
      minDisparity,
      numDisparities,
      blockSize,
      P1,
      P2,
      disp12MaxDiff,
      preFilterCap,
      uniquenessRatio,
      speckleWindowSize,
      speckleRange,
      mode
    )
  );
}

export const StereoBM = { create: StereoBM_create };
export const StereoSGBM = { create: StereoSGBM_create };

export function Rodrigues(src: Mat): [Mat, Mat] {
  const [dst, jacobian] = native.Rodrigues(src._wrap);
  return [new Mat(dst), new Mat(jacobian)];
}

export function findHomography(
  srcPoints: Mat | Point2f[],
  dstPoints: Mat | Point2f[],
  method = 0,
  ransacReprojThreshold = 3.0,
  maxIters = 2000,
  confidence = 0.995
): [Mat, Mat] {
  const [H, mask] = native.findHomography(
    srcPoints instanceof Mat ? srcPoints._wrap : srcPoints,
    dstPoints instanceof Mat ? dstPoints._wrap : dstPoints,
    method,
    ransacReprojThreshold,
    maxIters,
    confidence
  );
  return [new Mat(H), new Mat(mask)];
}

export function findFundamentalMat(
  points1: Mat | Point2f[],
  points2: Mat | Point2f[],
  method = constants.FM_RANSAC,
  ransacReprojThreshold = 3.0,
  confidence = 0.99,
  maxIters = 1000
): [Mat, Mat] {
  const [F, mask] = native.findFundamentalMat(
    points1 instanceof Mat ? points1._wrap : points1,
    points2 instanceof Mat ? points2._wrap : points2,
    method,
    ransacReprojThreshold,
    confidence,
    maxIters
  );
  return [new Mat(F), new Mat(mask)];
}

export function findEssentialMat(
  points1: Mat | Point2f[],
  points2: Mat | Point2f[],
  cameraMatrix: Mat,
  method = constants.RANSAC,
  prob = 0.999,
  threshold = 1.0
): [Mat, Mat] {
  const [E, mask] = native.findEssentialMat(
    points1 instanceof Mat ? points1._wrap : points1,
    points2 instanceof Mat ? points2._wrap : points2,
    cameraMatrix._wrap,
    method,
    prob,
    threshold
  );
  return [new Mat(E), new Mat(mask)];
}

export function recoverPose(
  E: Mat,
  points1: Mat | Point2f[],
  points2: Mat | Point2f[],
  cameraMatrix: Mat,
  mask?: Mat
): [number, Mat, Mat, Mat] {
  const [inliers, R, t, outMask] = native.recoverPose(
    E._wrap,
    points1 instanceof Mat ? points1._wrap : points1,
    points2 instanceof Mat ? points2._wrap : points2,
    cameraMatrix._wrap,
    unwrapOptionalMat(mask)
  );
  return [inliers, new Mat(R), new Mat(t), new Mat(outMask)];
}

export function solvePnP(
  objectPoints: Mat | Point3f[],
  imagePoints: Mat | Point2f[],
  cameraMatrix: Mat,
  distCoeffs?: Mat | null,
  useExtrinsicGuess = false,
  flags = constants.SOLVEPNP_ITERATIVE
): [boolean, Mat, Mat] {
  const [ok, rvec, tvec] = native.solvePnP(
    objectPoints instanceof Mat ? objectPoints._wrap : objectPoints,
    imagePoints instanceof Mat ? imagePoints._wrap : imagePoints,
    cameraMatrix._wrap,
    unwrapOptionalMat(distCoeffs),
    useExtrinsicGuess,
    flags
  );
  return [ok, new Mat(rvec), new Mat(tvec)];
}

export function solvePnPRansac(
  objectPoints: Mat | Point3f[],
  imagePoints: Mat | Point2f[],
  cameraMatrix: Mat,
  distCoeffs?: Mat | null,
  useExtrinsicGuess = false,
  iterationsCount = 100,
  reprojectionError = 8.0,
  confidence = 0.99,
  flags = constants.SOLVEPNP_ITERATIVE
): [boolean, Mat, Mat, Mat] {
  const [ok, rvec, tvec, inliers] = native.solvePnPRansac(
    objectPoints instanceof Mat ? objectPoints._wrap : objectPoints,
    imagePoints instanceof Mat ? imagePoints._wrap : imagePoints,
    cameraMatrix._wrap,
    unwrapOptionalMat(distCoeffs),
    useExtrinsicGuess,
    iterationsCount,
    reprojectionError,
    confidence,
    flags
  );
  return [ok, new Mat(rvec), new Mat(tvec), new Mat(inliers)];
}

export function projectPoints(
  objectPoints: Mat | Point3f[],
  rvec: Mat,
  tvec: Mat,
  cameraMatrix: Mat,
  distCoeffs?: Mat | null
): [Mat, Mat] {
  const [imgPts, jac] = native.projectPoints(
    objectPoints instanceof Mat ? objectPoints._wrap : objectPoints,
    rvec._wrap,
    tvec._wrap,
    cameraMatrix._wrap,
    unwrapOptionalMat(distCoeffs)
  );
  return [new Mat(imgPts), new Mat(jac)];
}

export function calibrateCamera(
  objectPoints: Point3f[][],
  imagePoints: Point2f[][],
  imageSize: SizeInput,
  cameraMatrix?: Mat | null,
  distCoeffs?: Mat | null,
  flags = 0,
  criteria?: TermCriteriaInput
): [number, Mat, Mat, Mat[], Mat[]] {
  const [rms, cam, dist, rvecs, tvecs] = native.calibrateCamera(
    objectPoints,
    imagePoints,
    imageSize,
    unwrapOptionalMat(cameraMatrix),
    unwrapOptionalMat(distCoeffs),
    flags,
    criteria
  );
  return [
    rms,
    new Mat(cam),
    new Mat(dist),
    (rvecs as any[]).map((w) => new Mat(w)),
    (tvecs as any[]).map((w) => new Mat(w)),
  ];
}

export function getOptimalNewCameraMatrix(
  cameraMatrix: Mat,
  distCoeffs: Mat | null | undefined,
  imageSize: SizeInput,
  alpha: number,
  newImgSize?: SizeInput,
  centerPrincipalPoint = false
): [Mat, Rect] {
  const [mat, roi] = native.getOptimalNewCameraMatrix(
    cameraMatrix._wrap,
    unwrapOptionalMat(distCoeffs),
    imageSize,
    alpha,
    newImgSize,
    centerPrincipalPoint
  );
  return [new Mat(mat), roi];
}

export function undistort(
  src: Mat,
  cameraMatrix: Mat,
  distCoeffs?: Mat | null,
  newCameraMatrix?: Mat | null
): Mat {
  return new Mat(
    native.undistort(
      src._wrap,
      cameraMatrix._wrap,
      unwrapOptionalMat(distCoeffs),
      unwrapOptionalMat(newCameraMatrix)
    )
  );
}

export function undistortPoints(
  src: Mat | Point2f[],
  cameraMatrix: Mat,
  distCoeffs?: Mat | null,
  R?: Mat | null,
  P?: Mat | null
): Mat {
  return new Mat(
    native.undistortPoints(
      src instanceof Mat ? src._wrap : src,
      cameraMatrix._wrap,
      unwrapOptionalMat(distCoeffs),
      unwrapOptionalMat(R),
      unwrapOptionalMat(P)
    )
  );
}

export function initUndistortRectifyMap(
  cameraMatrix: Mat,
  distCoeffs: Mat | null | undefined,
  R: Mat | null | undefined,
  newCameraMatrix: Mat,
  size: SizeInput,
  m1type: number
): [Mat, Mat] {
  const [m1, m2] = native.initUndistortRectifyMap(
    cameraMatrix._wrap,
    unwrapOptionalMat(distCoeffs),
    unwrapOptionalMat(R),
    newCameraMatrix._wrap,
    size,
    m1type
  );
  return [new Mat(m1), new Mat(m2)];
}

export function findChessboardCorners(
  image: Mat,
  patternSize: SizeInput,
  flags = constants.CALIB_CB_ADAPTIVE_THRESH | constants.CALIB_CB_NORMALIZE_IMAGE
): [boolean, Point[]] {
  return native.findChessboardCorners(image._wrap, patternSize, flags);
}

export function drawChessboardCorners(
  image: Mat,
  patternSize: SizeInput,
  corners: Point2f[],
  patternWasFound: boolean
): Mat {
  native.drawChessboardCorners(image._wrap, patternSize, corners, patternWasFound);
  return image;
}

export function perspectiveTransform(src: Mat | Point2f[], m: Mat): Mat {
  return new Mat(
    native.perspectiveTransform(src instanceof Mat ? src._wrap : src, m._wrap)
  );
}

export function triangulatePoints(
  projMatr1: Mat,
  projMatr2: Mat,
  projPoints1: Mat | Point2f[],
  projPoints2: Mat | Point2f[]
): Mat {
  return new Mat(
    native.triangulatePoints(
      projMatr1._wrap,
      projMatr2._wrap,
      projPoints1 instanceof Mat ? projPoints1._wrap : projPoints1,
      projPoints2 instanceof Mat ? projPoints2._wrap : projPoints2
    )
  );
}

export const fisheye = {
  undistortImage(
    distorted: Mat,
    K: Mat,
    D: Mat,
    Knew?: Mat | null,
    newSize?: SizeInput
  ): Mat {
    return new Mat(
      native.fisheye.undistortImage(
        distorted._wrap,
        K._wrap,
        D._wrap,
        unwrapOptionalMat(Knew),
        newSize
      )
    );
  },
  initUndistortRectifyMap(
    K: Mat,
    D: Mat,
    R: Mat | null | undefined,
    P: Mat,
    size: SizeInput,
    m1type: number
  ): [Mat, Mat] {
    const [m1, m2] = native.fisheye.initUndistortRectifyMap(
      K._wrap,
      D._wrap,
      unwrapOptionalMat(R),
      P._wrap,
      size,
      m1type
    );
    return [new Mat(m1), new Mat(m2)];
  },
};
