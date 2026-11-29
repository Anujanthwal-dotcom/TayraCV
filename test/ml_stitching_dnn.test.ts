import { describe, expect, it } from 'vitest';
import cv, { CV_32FC1, CV_8UC3, Mat, STITCHER_PANORAMA } from '../src/index.js';

describe('ML, Stitching, and DNN modules', () => {
  it('trains and predicts with ml.SVM and ml.KNearest', () => {
    const samples = Mat.fromBuffer(
      4,
      2,
      CV_32FC1,
      new Float32Array([0, 0, 0.2, 0.2, 10, 10, 10.2, 10.2])
    );
    const responses = Mat.fromBuffer(4, 1, cv.CV_32SC1, new Int32Array([0, 0, 1, 1]));

    const svm = cv.ml.SVM.create();
    svm.setType(cv.ml.SVM_C_SVC);
    svm.setKernel(cv.ml.SVM_LINEAR);
    expect(svm.train(samples, cv.ml.ROW_SAMPLE, responses)).toBe(true);

    const query = Mat.fromBuffer(2, 2, CV_32FC1, new Float32Array([0.1, 0.1, 9.9, 9.9]));
    const [, pred] = svm.predict(query);
    expect(pred.at(0, 0)).toBeCloseTo(0);
    expect(pred.at(1, 0)).toBeCloseTo(1);

    const knn = cv.ml.KNearest.create();
    const fResponses = Mat.fromBuffer(4, 1, CV_32FC1, new Float32Array([0, 0, 1, 1]));
    expect(knn.train(samples, cv.ml.ROW_SAMPLE, fResponses)).toBe(true);
    const [, knnRes] = knn.findNearest(query, 1);
    expect(knnRes.at(0, 0)).toBeCloseTo(0);
    expect(knnRes.at(1, 0)).toBeCloseTo(1);

    [samples, responses, query, pred, fResponses, knnRes].forEach((m) => m.release());
  });

  it('creates Stitcher and runs stitchAsync cleanly', async () => {
    const stitcher = cv.Stitcher.create(STITCHER_PANORAMA);
    const img1 = new Mat(32, 32, CV_8UC3, [10, 20, 30]);
    const img2 = new Mat(32, 32, CV_8UC3, [10, 20, 30]);
    const [status] = await stitcher.stitchAsync([img1, img2]);
    // Flat featureless images return ERR_NEED_MORE_IMGS or ERR_HOMOGRAPHY_EST_FAIL (> 0)
    expect(typeof status).toBe('number');
    expect(status).not.toBe(cv.STITCHER_OK);
    img1.release();
    img2.release();
    stitcher.release();
  });

  it('creates DNN blobs and runs NMSBoxes', () => {
    const img = new Mat(32, 32, CV_8UC3, [100, 150, 200]);
    const blob = cv.dnn.blobFromImage(img, 1.0 / 255.0, [16, 16], [0, 0, 0], true);
    expect(blob.dims).toBe(4);
    expect(blob.empty).toBe(false);

    const kept = cv.dnn.NMSBoxes(
      [
        [10, 10, 50, 50],
        [12, 12, 50, 50],
        [200, 200, 50, 50],
      ],
      [0.9, 0.8, 0.7],
      0.5,
      0.4
    );
    expect(kept).toEqual([0, 2]);

    img.release();
    blob.release();
  });
});
