import { Mat } from './mat.js';
import { native } from './native.js';
import type { TermCriteriaInput } from './types.js';

export class StatModel {
  /** @internal */
  readonly _wrap: any;

  constructor(wrap: any) {
    this._wrap = wrap;
  }

  train(samples: Mat, layout: number, responses: Mat): boolean {
    return this._wrap.train(samples._wrap, layout, responses._wrap);
  }

  predict(samples: Mat, flags = 0): [number, Mat] {
    const [retval, results] = this._wrap.predict(samples._wrap, flags);
    return [retval, new Mat(results)];
  }

  findNearest(samples: Mat, k: number): [number, Mat, Mat, Mat] {
    const [retval, results, neighborResponses, dist] = this._wrap.findNearest(
      samples._wrap,
      k
    );
    return [
      retval,
      new Mat(results),
      new Mat(neighborResponses),
      new Mat(dist),
    ];
  }

  isTrained(): boolean {
    return this._wrap.isTrained();
  }

  isClassifier(): boolean {
    return this._wrap.isClassifier();
  }

  getVarCount(): number {
    return this._wrap.getVarCount();
  }

  save(filename: string): void {
    this._wrap.save(filename);
  }

  empty(): boolean {
    return this._wrap.empty();
  }

  setType(val: number): void {
    this._wrap.setType(val);
  }

  setKernel(val: number): void {
    this._wrap.setKernel(val);
  }

  setC(val: number): void {
    this._wrap.setC(val);
  }

  setGamma(val: number): void {
    this._wrap.setGamma(val);
  }

  setTermCriteria(criteria: TermCriteriaInput): void {
    this._wrap.setTermCriteria(criteria);
  }

  setDefaultK(k: number): void {
    this._wrap.setDefaultK(k);
  }

  setIsClassifier(val: boolean): void {
    this._wrap.setIsClassifier(val);
  }

  setMaxDepth(val: number): void {
    this._wrap.setMaxDepth(val);
  }

  setMinSampleCount(val: number): void {
    this._wrap.setMinSampleCount(val);
  }

  setLayerSizes(layerSizes: Mat | number[]): void {
    this._wrap.setLayerSizes(
      layerSizes instanceof Mat ? layerSizes._wrap : layerSizes
    );
  }

  setActivationFunction(type: number, param1 = 0, param2 = 0): void {
    this._wrap.setActivationFunction(type, param1, param2);
  }

  setTrainMethod(method: number, param1 = 0, param2 = 0): void {
    this._wrap.setTrainMethod(method, param1, param2);
  }
}

export const ml = {
  ROW_SAMPLE: native.ml.ROW_SAMPLE as number,
  COL_SAMPLE: native.ml.COL_SAMPLE as number,
  SVM_C_SVC: native.ml.SVM_C_SVC as number,
  SVM_NU_SVC: native.ml.SVM_NU_SVC as number,
  SVM_ONE_CLASS: native.ml.SVM_ONE_CLASS as number,
  SVM_EPS_SVR: native.ml.SVM_EPS_SVR as number,
  SVM_NU_SVR: native.ml.SVM_NU_SVR as number,
  SVM_LINEAR: native.ml.SVM_LINEAR as number,
  SVM_POLY: native.ml.SVM_POLY as number,
  SVM_RBF: native.ml.SVM_RBF as number,
  SVM_SIGMOID: native.ml.SVM_SIGMOID as number,
  ANN_MLP_SIGMOID_SYM: native.ml.ANN_MLP_SIGMOID_SYM as number,
  ANN_MLP_RELU: native.ml.ANN_MLP_RELU as number,
  ANN_MLP_BACKPROP: native.ml.ANN_MLP_BACKPROP as number,

  StatModel,
  SVM_create: (): StatModel => new StatModel(native.ml.SVM_create()),
  SVM_load: (filename: string): StatModel =>
    new StatModel(native.ml.SVM_load(filename)),
  KNearest_create: (): StatModel => new StatModel(native.ml.KNearest_create()),
  RTrees_create: (): StatModel => new StatModel(native.ml.RTrees_create()),
  RTrees_load: (filename: string): StatModel =>
    new StatModel(native.ml.RTrees_load(filename)),
  DTrees_create: (): StatModel => new StatModel(native.ml.DTrees_create()),
  Boost_create: (): StatModel => new StatModel(native.ml.Boost_create()),
  ANN_MLP_create: (): StatModel => new StatModel(native.ml.ANN_MLP_create()),
  ANN_MLP_load: (filename: string): StatModel =>
    new StatModel(native.ml.ANN_MLP_load(filename)),
  LogisticRegression_create: (): StatModel =>
    new StatModel(native.ml.LogisticRegression_create()),
  NormalBayesClassifier_create: (): StatModel =>
    new StatModel(native.ml.NormalBayesClassifier_create()),
  EM_create: (): StatModel => new StatModel(native.ml.EM_create()),

  SVM: {
    create: (): StatModel => new StatModel(native.ml.SVM_create()),
    load: (filename: string): StatModel =>
      new StatModel(native.ml.SVM_load(filename)),
  },
  KNearest: {
    create: (): StatModel => new StatModel(native.ml.KNearest_create()),
  },
  RTrees: {
    create: (): StatModel => new StatModel(native.ml.RTrees_create()),
    load: (filename: string): StatModel =>
      new StatModel(native.ml.RTrees_load(filename)),
  },
  DTrees: {
    create: (): StatModel => new StatModel(native.ml.DTrees_create()),
  },
  Boost: {
    create: (): StatModel => new StatModel(native.ml.Boost_create()),
  },
  ANN_MLP: {
    create: (): StatModel => new StatModel(native.ml.ANN_MLP_create()),
    load: (filename: string): StatModel =>
      new StatModel(native.ml.ANN_MLP_load(filename)),
  },
  LogisticRegression: {
    create: (): StatModel => new StatModel(native.ml.LogisticRegression_create()),
  },
  NormalBayesClassifier: {
    create: (): StatModel => new StatModel(native.ml.NormalBayesClassifier_create()),
  },
  EM: {
    create: (): StatModel => new StatModel(native.ml.EM_create()),
  },
};
