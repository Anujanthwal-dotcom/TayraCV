import { Mat, unwrapOptionalMat } from './mat.js';
import { native } from './native.js';
import type { Point, Point2d, Rect, RectInput, Scalar, SizeInput } from './types.js';

export class CascadeClassifier {
  /** @internal */
  readonly _wrap: any;

  constructor(filename?: string) {
    this._wrap = filename
      ? new native.CascadeClassifier(filename)
      : new native.CascadeClassifier();
  }

  load(filename: string): boolean {
    return this._wrap.load(filename);
  }

  empty(): boolean {
    return this._wrap.empty();
  }

  detectMultiScale(
    image: Mat,
    scaleFactor = 1.1,
    minNeighbors = 3,
    flags = 0,
    minSize?: SizeInput,
    maxSize?: SizeInput
  ): Rect[] {
    return this._wrap.detectMultiScale(
      image._wrap,
      scaleFactor,
      minNeighbors,
      flags,
      minSize,
      maxSize
    );
  }

  detectMultiScaleAsync(
    image: Mat,
    scaleFactor = 1.1,
    minNeighbors = 3,
    flags = 0,
    minSize?: SizeInput,
    maxSize?: SizeInput
  ): Promise<Rect[]> {
    return this._wrap.detectMultiScaleAsync(
      image._wrap,
      scaleFactor,
      minNeighbors,
      flags,
      minSize,
      maxSize
    );
  }
}

export class HOGDescriptor {
  /** @internal */
  readonly _wrap: any;

  constructor(
    winSize?: SizeInput,
    blockSize?: SizeInput,
    blockStride?: SizeInput,
    cellSize?: SizeInput,
    nbins = 9
  ) {
    this._wrap =
      winSize && blockSize && blockStride && cellSize
        ? new native.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)
        : new native.HOGDescriptor();
  }

  static getDefaultPeopleDetector(): number[] {
    return native.HOGDescriptor.getDefaultPeopleDetector();
  }

  static getDaimlerPeopleDetector(): number[] {
    return native.HOGDescriptor.getDaimlerPeopleDetector();
  }

  setSVMDetector(svmdetector: Mat | number[]): void {
    this._wrap.setSVMDetector(
      svmdetector instanceof Mat ? svmdetector._wrap : svmdetector
    );
  }

  detectMultiScale(
    img: Mat,
    hitThreshold = 0,
    winStride?: SizeInput,
    padding?: SizeInput,
    scale = 1.05,
    groupThreshold = 2,
    useMeanshiftGrouping = false
  ): [Rect[], number[]] {
    return this._wrap.detectMultiScale(
      img._wrap,
      hitThreshold,
      winStride,
      padding,
      scale,
      groupThreshold,
      useMeanshiftGrouping
    );
  }

  compute(
    img: Mat,
    winStride?: SizeInput,
    padding?: SizeInput,
    locations?: Point2d[]
  ): number[] {
    return this._wrap.compute(img._wrap, winStride, padding, locations);
  }
}

export class QRCodeDetector {
  /** @internal */
  readonly _wrap: any;

  constructor() {
    this._wrap = new native.QRCodeDetector();
  }

  detect(img: Mat): [boolean, Mat | null] {
    const [ok, pts] = this._wrap.detect(img._wrap);
    return [ok, pts ? new Mat(pts) : null];
  }

  decode(img: Mat, points: Mat): [string, Mat | null] {
    const [text, straight] = this._wrap.decode(img._wrap, points._wrap);
    return [text, straight ? new Mat(straight) : null];
  }

  detectAndDecode(img: Mat): [string, Mat | null, Mat | null] {
    const [text, pts, straight] = this._wrap.detectAndDecode(img._wrap);
    return [text, pts ? new Mat(pts) : null, straight ? new Mat(straight) : null];
  }

  async detectAndDecodeAsync(
    img: Mat
  ): Promise<[string, Mat | null, Mat | null]> {
    const [text, pts, straight] = await this._wrap.detectAndDecodeAsync(img._wrap);
    return [text, pts ? new Mat(pts) : null, straight ? new Mat(straight) : null];
  }

  detectMulti(img: Mat): [boolean, Mat | null] {
    const [ok, pts] = this._wrap.detectMulti(img._wrap);
    return [ok, pts ? new Mat(pts) : null];
  }

  detectAndDecodeMulti(img: Mat): [boolean, string[], Mat | null, Mat[]] {
    const [ok, texts, pts, straight] = this._wrap.detectAndDecodeMulti(img._wrap);
    return [
      ok,
      texts,
      pts ? new Mat(pts) : null,
      (straight as any[]).map((w) => new Mat(w)),
    ];
  }
}

export function groupRectangles(
  rectList: RectInput[],
  groupThreshold: number,
  eps = 0.2
): [Rect[], number[]] {
  return native.groupRectangles(rectList, groupThreshold, eps);
}

export class ArucoDictionary {
  /** @internal */
  readonly _wrap: any;

  constructor(wrap: any) {
    this._wrap = wrap;
  }

  generateImageMarker(id: number, sidePixels: number, borderBits = 1): Mat {
    return new Mat(this._wrap.generateImageMarker(id, sidePixels, borderBits));
  }
}

export class ArucoDetectorParameters {
  /** @internal */
  readonly _wrap: any;

  constructor() {
    this._wrap = new native.aruco.DetectorParameters();
  }
}

export class ArucoDetector {
  /** @internal */
  readonly _wrap: any;

  constructor(
    dictionary?: ArucoDictionary,
    detectorParams?: ArucoDetectorParameters
  ) {
    this._wrap = new native.aruco.ArucoDetector(
      dictionary?._wrap,
      detectorParams?._wrap
    );
  }

  detectMarkers(image: Mat): [Point[][], Mat | null, Point[][]] {
    const [corners, ids, rejected] = this._wrap.detectMarkers(image._wrap);
    return [corners, ids ? new Mat(ids) : null, rejected];
  }

  async detectMarkersAsync(
    image: Mat
  ): Promise<[Point[][], Mat | null, Point[][]]> {
    const [corners, ids, rejected] = await this._wrap.detectMarkersAsync(image._wrap);
    return [corners, ids ? new Mat(ids) : null, rejected];
  }
}

export const aruco = {
  DICT_4X4_50: native.aruco.DICT_4X4_50 as number,
  DICT_4X4_100: native.aruco.DICT_4X4_100 as number,
  DICT_4X4_250: native.aruco.DICT_4X4_250 as number,
  DICT_5X5_50: native.aruco.DICT_5X5_50 as number,
  DICT_5X5_100: native.aruco.DICT_5X5_100 as number,
  DICT_6X6_50: native.aruco.DICT_6X6_50 as number,
  DICT_6X6_250: native.aruco.DICT_6X6_250 as number,
  DICT_ARUCO_ORIGINAL: native.aruco.DICT_ARUCO_ORIGINAL as number,
  Dictionary: ArucoDictionary,
  DetectorParameters: ArucoDetectorParameters,
  ArucoDetector,
  getPredefinedDictionary(dict: number): ArucoDictionary {
    return new ArucoDictionary(native.aruco.getPredefinedDictionary(dict));
  },
  generateImageMarker(
    dictionary: ArucoDictionary,
    id: number,
    sidePixels: number,
    borderBits = 1
  ): Mat {
    return new Mat(
      native.aruco.generateImageMarker(dictionary._wrap, id, sidePixels, borderBits)
    );
  },
  drawDetectedMarkers(
    image: Mat,
    corners: Point[][],
    ids?: Mat | null,
    borderColor: Scalar = [0, 255, 0]
  ): Mat {
    native.aruco.drawDetectedMarkers(
      image._wrap,
      corners,
      unwrapOptionalMat(ids),
      borderColor
    );
    return image;
  },
};
