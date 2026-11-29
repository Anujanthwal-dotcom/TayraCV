export interface Point {
  x: number;
  y: number;
}

export type Point2d = Point | [number, number];
export type Point2f = Point | [number, number];

export interface Point3 {
  x: number;
  y: number;
  z: number;
}

export type Point3f = Point3 | [number, number, number];

export interface Size {
  width: number;
  height: number;
}

export type SizeInput = Size | [number, number];

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type RectInput = Rect | [number, number, number, number];

export interface RotatedRect {
  center: Point;
  size: Size;
  angle: number;
}

export interface TermCriteria {
  type: number;
  maxCount: number;
  epsilon: number;
}

export type TermCriteriaInput = TermCriteria | [number, number, number];

export interface KeyPoint {
  pt: Point;
  size: number;
  angle: number;
  response: number;
  octave: number;
  classId: number;
}

export interface DMatch {
  queryIdx: number;
  trainIdx: number;
  imgIdx: number;
  distance: number;
}

export interface Moments {
  m00: number;
  m10: number;
  m01: number;
  m20: number;
  m11: number;
  m02: number;
  m30: number;
  m21: number;
  m12: number;
  m03: number;
  mu20: number;
  mu11: number;
  mu02: number;
  mu30: number;
  mu21: number;
  mu12: number;
  mu03: number;
  nu20: number;
  nu11: number;
  nu02: number;
  nu30: number;
  nu21: number;
  nu12: number;
  nu03: number;
}

export type Scalar = number | number[] | { val: number[] };

export type TypedArray =
  | Uint8Array
  | Int8Array
  | Uint16Array
  | Int16Array
  | Int32Array
  | Float32Array
  | Float64Array;

export type MatDType =
  | 'uint8'
  | 'int8'
  | 'uint16'
  | 'int16'
  | 'int32'
  | 'float32'
  | 'float64'
  | 'unknown';

export type MatShape = number[];

export type Contour = Point2d[];

export type MinMaxLocResult = [number, number, Point, Point];

export type MeanStdDevResult = [
  [number, number, number, number],
  [number, number, number, number]
];

export type ThresholdResult<TMat = any> = [number, TMat];

export type FindContoursResult = [Point[][], [number, number, number, number][]];
