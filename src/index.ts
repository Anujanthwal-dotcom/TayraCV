import * as calib3dOps from './calib3d.js';
import * as constants from './constants.js';
import * as cvOps from './cv.js';
import { dnn } from './dnn.js';
import * as features2dOps from './features2d.js';
import * as highguiOps from './highgui.js';
import { Mat } from './mat.js';
import { ml } from './ml.js';
import * as objdetectOps from './objdetect.js';
import * as photoOps from './photo.js';
import * as stitchingOps from './stitching.js';
import * as videoOps from './video.js';
import * as videoioOps from './videoio.js';

export * from './calib3d.js';
export * from './constants.js';
export * from './cv.js';
export { dnn, Net } from './dnn.js';
export * from './features2d.js';
export * from './highgui.js';
export { Mat } from './mat.js';
export { ml, StatModel } from './ml.js';
export * from './objdetect.js';
export * from './photo.js';
export * from './stitching.js';
export * from './types.js';
export * from './video.js';
export * from './videoio.js';

const cv = {
  Mat,
  ...constants,
  ...cvOps,
  ...features2dOps,
  ...calib3dOps,
  ...objdetectOps,
  ...photoOps,
  ...videoOps,
  ...videoioOps,
  ...highguiOps,
  ...stitchingOps,
  ml,
  dnn,
};

export default cv;
