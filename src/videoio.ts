import * as constants from './constants.js';
import { Mat } from './mat.js';
import { native } from './native.js';
import type { SizeInput } from './types.js';

export class VideoCapture implements Disposable {
  /** @internal */
  readonly _wrap: any;

  constructor(
    source?: number | string,
    apiPreference = constants.CAP_ANY,
    params?: number[]
  ) {
    if (source === undefined) {
      this._wrap = new native.VideoCapture();
    } else if (params !== undefined) {
      this._wrap = new native.VideoCapture(source, apiPreference, params);
    } else {
      this._wrap = new native.VideoCapture(source, apiPreference);
    }
  }

  open(
    source: number | string,
    apiPreference = constants.CAP_ANY,
    params?: number[]
  ): boolean {
    return params !== undefined
      ? this._wrap.open(source, apiPreference, params)
      : this._wrap.open(source, apiPreference);
  }

  isOpened(): boolean {
    return this._wrap.isOpened();
  }

  grab(): boolean {
    return this._wrap.grab();
  }

  retrieve(flag = 0): [boolean, Mat | null] {
    const [ok, frame] = this._wrap.retrieve(flag);
    return [ok, frame ? new Mat(frame) : null];
  }

  read(): [boolean, Mat | null] {
    const [ok, frame] = this._wrap.read();
    return [ok, frame ? new Mat(frame) : null];
  }

  async readAsync(): Promise<[boolean, Mat | null]> {
    const [ok, frame] = await this._wrap.readAsync();
    return [ok, frame ? new Mat(frame) : null];
  }

  get(propId: number): number {
    return this._wrap.get(propId);
  }

  set(propId: number, value: number): boolean {
    return this._wrap.set(propId, value);
  }

  getBackendName(): string {
    return this._wrap.getBackendName();
  }

  release(): void {
    this._wrap.release();
  }

  [Symbol.dispose](): void {
    this.release();
  }
}

export class VideoWriter implements Disposable {
  /** @internal */
  readonly _wrap: any;

  constructor(
    filename?: string,
    fourcc?: number,
    fps?: number,
    frameSize?: SizeInput,
    isColor = true
  ) {
    this._wrap =
      filename !== undefined &&
      fourcc !== undefined &&
      fps !== undefined &&
      frameSize !== undefined
        ? new native.VideoWriter(filename, fourcc, fps, frameSize, isColor)
        : new native.VideoWriter();
  }

  static fourcc(c1: string, c2?: string, c3?: string, c4?: string): number {
    if (c2 !== undefined && c3 !== undefined && c4 !== undefined) {
      return native.VideoWriter.fourcc(c1, c2, c3, c4);
    }
    return native.VideoWriter.fourcc(c1);
  }

  open(
    filename: string,
    fourcc: number,
    fps: number,
    frameSize: SizeInput,
    isColor = true
  ): boolean {
    return this._wrap.open(filename, fourcc, fps, frameSize, isColor);
  }

  isOpened(): boolean {
    return this._wrap.isOpened();
  }

  write(image: Mat): void {
    this._wrap.write(image._wrap);
  }

  writeAsync(image: Mat): Promise<void> {
    return this._wrap.writeAsync(image._wrap);
  }

  get(propId: number): number {
    return this._wrap.get(propId);
  }

  set(propId: number, value: number): boolean {
    return this._wrap.set(propId, value);
  }

  release(): void {
    this._wrap.release();
  }

  [Symbol.dispose](): void {
    this.release();
  }
}

export function VideoWriter_fourcc(
  c1: string,
  c2?: string,
  c3?: string,
  c4?: string
): number {
  return VideoWriter.fourcc(c1, c2, c3, c4);
}
