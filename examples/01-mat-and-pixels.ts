import assert from 'node:assert/strict';
import cv, {
  CV_32FC1,
  CV_8UC1,
  CV_8UC3,
  Mat,
  type MatShape,
  type TypedArray,
} from '../dist/index.js';

// 1. Matrix creation, pixel access, ROI slicing, type conversion, and disposal
const zeros: Mat = Mat.zeros(4, 5, CV_8UC3);
const shape: MatShape = zeros.shape;
assert.deepEqual(shape, [4, 5, 3]);
assert.equal(zeros.dtype, 'uint8');
zeros.set(1, 2, [10, 20, 30]);
assert.deepEqual(zeros.at(1, 2), [10, 20, 30]);

const bufMat: Mat = Mat.fromBuffer(
  3,
  3,
  CV_8UC1,
  new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9])
);
const centerRoi: Mat = bufMat.roi({ x: 1, y: 1, width: 2, height: 2 });
assert.deepEqual(Array.from(centerRoi.toBuffer()), [5, 6, 8, 9]);

const floatMat: Mat = bufMat.convertTo(CV_32FC1, 0.5, 1.0);
const typed: TypedArray = floatMat.toTypedArray();
assert.ok(typed instanceof Float32Array);
assert.equal(typed[0], 1.5);
assert.equal(typed[8], 5.5);

const reshaped: Mat = floatMat.clone().reshape(1, 1);
assert.deepEqual(reshaped.shape, [1, 9]);

{
  using scoped = new cv.Mat(2, 2, CV_8UC1, 42);
  assert.equal(scoped.at(0, 0), 42);
}

[zeros, bufMat, centerRoi, floatMat, reshaped].forEach((m) => m.release());
console.log('01-mat-and-pixels.ts: OK');
