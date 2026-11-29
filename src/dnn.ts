import * as constants from './constants.js';
import { Mat, unwrapMat } from './mat.js';
import { native } from './native.js';
import type { RectInput, Scalar, SizeInput, TypedArray } from './types.js';

export class Net {
  /** @internal */
  readonly _wrap: any;

  constructor(wrap: any) {
    this._wrap = wrap;
  }

  setInput(blob: Mat, name = '', scalefactor = 1.0, mean: Scalar = 0): void {
    this._wrap.setInput(blob._wrap, name, scalefactor, mean);
  }

  forward(outputName?: string): Mat;
  forward(outBlobNames: string[]): Mat[];
  forward(outputOrNames?: string | string[]): Mat | Mat[] {
    if (Array.isArray(outputOrNames)) {
      return (this._wrap.forward(outputOrNames) as any[]).map((w) => new Mat(w));
    }
    return new Mat(this._wrap.forward(outputOrNames ?? ''));
  }

  async forwardAsync(outputName?: string): Promise<Mat>;
  async forwardAsync(outBlobNames: string[]): Promise<Mat[]>;
  async forwardAsync(outputOrNames?: string | string[]): Promise<Mat | Mat[]> {
    if (Array.isArray(outputOrNames)) {
      const mats = (await this._wrap.forwardAsync(outputOrNames)) as any[];
      return mats.map((w) => new Mat(w));
    }
    return new Mat(await this._wrap.forwardAsync(outputOrNames ?? ''));
  }

  getLayerNames(): string[] {
    return this._wrap.getLayerNames();
  }

  getUnconnectedOutLayers(): number[] {
    return this._wrap.getUnconnectedOutLayers();
  }

  getUnconnectedOutLayersNames(): string[] {
    return this._wrap.getUnconnectedOutLayersNames();
  }

  setPreferableBackend(backendId: number): void {
    this._wrap.setPreferableBackend(backendId);
  }

  setPreferableTarget(targetId: number): void {
    this._wrap.setPreferableTarget(targetId);
  }

  empty(): boolean {
    return this._wrap.empty();
  }

  dump(): string {
    return this._wrap.dump();
  }
}

export const dnn = {
  DNN_BACKEND_DEFAULT: native.dnn.DNN_BACKEND_DEFAULT as number,
  DNN_BACKEND_OPENCV: native.dnn.DNN_BACKEND_OPENCV as number,
  DNN_TARGET_CPU: native.dnn.DNN_TARGET_CPU as number,
  DNN_TARGET_CPU_FP16: native.dnn.DNN_TARGET_CPU_FP16 as number,
  Net,

  blobFromImage(
    image: Mat,
    scalefactor = 1.0,
    size: SizeInput = [0, 0],
    mean: Scalar = 0,
    swapRB = false,
    crop = false,
    ddepth = constants.CV_32F
  ): Mat {
    return new Mat(
      native.dnn.blobFromImage(
        image._wrap,
        scalefactor,
        size,
        mean,
        swapRB,
        crop,
        ddepth
      )
    );
  },

  blobFromImages(
    images: Mat[],
    scalefactor = 1.0,
    size: SizeInput = [0, 0],
    mean: Scalar = 0,
    swapRB = false,
    crop = false,
    ddepth = constants.CV_32F
  ): Mat {
    return new Mat(
      native.dnn.blobFromImages(
        images.map(unwrapMat),
        scalefactor,
        size,
        mean,
        swapRB,
        crop,
        ddepth
      )
    );
  },

  NMSBoxes(
    bboxes: RectInput[],
    scores: number[],
    scoreThreshold: number,
    nmsThreshold: number,
    eta = 1.0,
    topK = 0
  ): number[] {
    return native.dnn.NMSBoxes(
      bboxes,
      scores,
      scoreThreshold,
      nmsThreshold,
      eta,
      topK
    );
  },

  readNet(model: string, config = '', framework = ''): Net {
    return new Net(native.dnn.readNet(model, config, framework));
  },

  readNetFromONNX(onnxFileOrBuffer: string | Buffer | TypedArray): Net {
    return new Net(native.dnn.readNetFromONNX(onnxFileOrBuffer));
  },

  readNetFromTensorflow(model: string, config = ''): Net {
    return new Net(native.dnn.readNetFromTensorflow(model, config));
  },

  readNetFromCaffe(prototxt: string, caffeModel = ''): Net {
    return new Net(native.dnn.readNetFromCaffe(prototxt, caffeModel));
  },

  readNetFromDarknet(cfgFile: string, darknetModel = ''): Net {
    return new Net(native.dnn.readNetFromDarknet(cfgFile, darknetModel));
  },

  readNetFromTorch(model: string, isBinary = true, evaluate = true): Net {
    return new Net(native.dnn.readNetFromTorch(model, isBinary, evaluate));
  },
};
