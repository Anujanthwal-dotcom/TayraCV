import * as constants from './constants.js';
import type { Mat } from './mat.js';
import { native } from './native.js';
import type { Rect } from './types.js';

export const hasHighgui: boolean = Boolean(native.hasHighgui);

export function namedWindow(
  winname: string,
  flags = constants.WINDOW_AUTOSIZE
): void {
  native.namedWindow(winname, flags);
}

export function imshow(winname: string, mat: Mat): void {
  native.imshow(winname, mat._wrap);
}

export function waitKey(delay = 0): number {
  return native.waitKey(delay);
}

export function waitKeyEx(delay = 0): number {
  return native.waitKeyEx(delay);
}

export function pollKey(): number {
  return native.pollKey();
}

export function destroyWindow(winname: string): void {
  native.destroyWindow(winname);
}

export function destroyAllWindows(): void {
  native.destroyAllWindows();
}

export function moveWindow(winname: string, x: number, y: number): void {
  native.moveWindow(winname, x, y);
}

export function resizeWindow(winname: string, width: number, height: number): void {
  native.resizeWindow(winname, width, height);
}

export function setWindowTitle(winname: string, title: string): void {
  native.setWindowTitle(winname, title);
}

export function getWindowProperty(winname: string, propId: number): number {
  return native.getWindowProperty(winname, propId);
}

export function setWindowProperty(
  winname: string,
  propId: number,
  propValue: number
): void {
  native.setWindowProperty(winname, propId, propValue);
}

export function createTrackbar(
  trackbarName: string,
  windowName: string,
  value: number,
  count: number,
  onChange?: (pos: number) => void
): void {
  native.createTrackbar(trackbarName, windowName, value, count, onChange);
}

export function getTrackbarPos(trackbarName: string, windowName: string): number {
  return native.getTrackbarPos(trackbarName, windowName);
}

export function setTrackbarPos(
  trackbarName: string,
  windowName: string,
  pos: number
): void {
  native.setTrackbarPos(trackbarName, windowName, pos);
}

export function setMouseCallback(
  windowName: string,
  onMouse: ((event: number, x: number, y: number, flags: number) => void) | null
): void {
  native.setMouseCallback(windowName, onMouse);
}

export function selectROI(
  imgOrWin: string | Mat,
  imgOrShowCrosshair?: Mat | boolean,
  showCrosshairOrFromCenter?: boolean,
  fromCenter = false
): Rect {
  if (typeof imgOrWin === 'string') {
    return native.selectROI(
      imgOrWin,
      (imgOrShowCrosshair as Mat)._wrap,
      showCrosshairOrFromCenter ?? true,
      fromCenter
    );
  }
  return native.selectROI(
    imgOrWin._wrap,
    (imgOrShowCrosshair as boolean | undefined) ?? true,
    showCrosshairOrFromCenter ?? false
  );
}
