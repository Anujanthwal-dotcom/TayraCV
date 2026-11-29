import assert from 'node:assert/strict';
import cv, {
  CV_32FC1,
  CV_32SC1,
  CV_8UC3,
  KMEANS_PP_CENTERS,
  Mat,
  TERM_CRITERIA_COUNT,
  TERM_CRITERIA_EPS,
} from '../dist/index.js';

// 9. Machine Learning (SVM, KNearest, kmeans) + DNN (blobFromImage, NMSBoxes)
const samples: Mat = Mat.fromBuffer(
  6,
  2,
  CV_32FC1,
  new Float32Array([0, 0, 0.5, 0.2, 0.2, 0.6, 10, 10, 10.5, 9.8, 9.7, 10.4])
);
const intLabels = Mat.fromBuffer(6, 1, CV_32SC1, new Int32Array([0, 0, 0, 1, 1, 1]));
const floatLabels = Mat.fromBuffer(
  6,
  1,
  CV_32FC1,
  new Float32Array([0, 0, 0, 1, 1, 1])
);

const svm = cv.ml.SVM.create();
svm.setType(cv.ml.SVM_C_SVC);
svm.setKernel(cv.ml.SVM_LINEAR);
assert.equal(svm.train(samples, cv.ml.ROW_SAMPLE, intLabels), true);

const query = Mat.fromBuffer(2, 2, CV_32FC1, new Float32Array([0.3, 0.3, 10.1, 10.2]));
const [, svmPred] = svm.predict(query);
assert.equal(svmPred.at(0, 0), 0);
assert.equal(svmPred.at(1, 0), 1);

const knn = cv.ml.KNearest.create();
assert.equal(knn.train(samples, cv.ml.ROW_SAMPLE, floatLabels), true);
const [, knnPred] = knn.findNearest(query, 3);
assert.equal(knnPred.at(0, 0), 0);
assert.equal(knnPred.at(1, 0), 1);

const [compactness, kLabels, centers] = await cv.kmeansAsync(
  samples,
  2,
  null,
  [TERM_CRITERIA_COUNT + TERM_CRITERIA_EPS, 20, 0.01],
  3,
  KMEANS_PP_CENTERS
);
assert.ok(compactness < 5.0);
assert.equal(centers.rows, 2);

const img = new Mat(64, 64, CV_8UC3, [120, 160, 200]);
const blob = cv.dnn.blobFromImage(img, 1 / 255, [32, 32], [0, 0, 0], true);
assert.equal(blob.dims, 4);

const kept: number[] = cv.dnn.NMSBoxes(
  [
    [10, 10, 40, 40],
    [12, 12, 40, 40],
    [100, 100, 40, 40],
  ],
  [0.95, 0.85, 0.75],
  0.5,
  0.4
);
assert.deepEqual(kept, [0, 2]);

[samples, intLabels, floatLabels, query, svmPred, knnPred, kLabels, centers, img, blob].forEach(
  (m) => m.release()
);
console.log(
  `09-ml-and-dnn.ts: OK (compactness=${compactness.toFixed(3)}, kept=${kept.join(',')})`
);
