import { native } from './native.js';

// Depth & Matrix Types
export const CV_8U: number = native.CV_8U;
export const CV_8S: number = native.CV_8S;
export const CV_16U: number = native.CV_16U;
export const CV_16S: number = native.CV_16S;
export const CV_32S: number = native.CV_32S;
export const CV_32F: number = native.CV_32F;
export const CV_64F: number = native.CV_64F;

export const CV_8UC1: number = native.CV_8UC1;
export const CV_8UC2: number = native.CV_8UC2;
export const CV_8UC3: number = native.CV_8UC3;
export const CV_8UC4: number = native.CV_8UC4;
export const CV_8SC1: number = native.CV_8SC1;
export const CV_8SC2: number = native.CV_8SC2;
export const CV_8SC3: number = native.CV_8SC3;
export const CV_8SC4: number = native.CV_8SC4;
export const CV_16UC1: number = native.CV_16UC1;
export const CV_16UC2: number = native.CV_16UC2;
export const CV_16UC3: number = native.CV_16UC3;
export const CV_16UC4: number = native.CV_16UC4;
export const CV_16SC1: number = native.CV_16SC1;
export const CV_16SC2: number = native.CV_16SC2;
export const CV_16SC3: number = native.CV_16SC3;
export const CV_16SC4: number = native.CV_16SC4;
export const CV_32SC1: number = native.CV_32SC1;
export const CV_32SC2: number = native.CV_32SC2;
export const CV_32SC3: number = native.CV_32SC3;
export const CV_32SC4: number = native.CV_32SC4;
export const CV_32FC1: number = native.CV_32FC1;
export const CV_32FC2: number = native.CV_32FC2;
export const CV_32FC3: number = native.CV_32FC3;
export const CV_32FC4: number = native.CV_32FC4;
export const CV_64FC1: number = native.CV_64FC1;
export const CV_64FC2: number = native.CV_64FC2;
export const CV_64FC3: number = native.CV_64FC3;
export const CV_64FC4: number = native.CV_64FC4;

// Core enums
export const CMP_EQ: number = native.CMP_EQ;
export const CMP_GT: number = native.CMP_GT;
export const CMP_GE: number = native.CMP_GE;
export const CMP_LT: number = native.CMP_LT;
export const CMP_LE: number = native.CMP_LE;
export const CMP_NE: number = native.CMP_NE;
export const DECOMP_LU: number = native.DECOMP_LU;
export const DECOMP_SVD: number = native.DECOMP_SVD;
export const DECOMP_EIG: number = native.DECOMP_EIG;
export const DECOMP_CHOLESKY: number = native.DECOMP_CHOLESKY;
export const DECOMP_QR: number = native.DECOMP_QR;
export const REDUCE_SUM: number = native.REDUCE_SUM;
export const REDUCE_AVG: number = native.REDUCE_AVG;
export const REDUCE_MAX: number = native.REDUCE_MAX;
export const REDUCE_MIN: number = native.REDUCE_MIN;
export const KMEANS_RANDOM_CENTERS: number = native.KMEANS_RANDOM_CENTERS;
export const KMEANS_PP_CENTERS: number = native.KMEANS_PP_CENTERS;
export const KMEANS_USE_INITIAL_LABELS: number = native.KMEANS_USE_INITIAL_LABELS;
export const TERM_CRITERIA_COUNT: number = native.TERM_CRITERIA_COUNT;
export const TERM_CRITERIA_MAX_ITER: number = native.TERM_CRITERIA_MAX_ITER;
export const TERM_CRITERIA_EPS: number = native.TERM_CRITERIA_EPS;
export const GEMM_1_T: number = native.GEMM_1_T;
export const GEMM_2_T: number = native.GEMM_2_T;
export const GEMM_3_T: number = native.GEMM_3_T;

// Imread flags
export const IMREAD_UNCHANGED: number = native.IMREAD_UNCHANGED;
export const IMREAD_GRAYSCALE: number = native.IMREAD_GRAYSCALE;
export const IMREAD_COLOR: number = native.IMREAD_COLOR;
export const IMREAD_ANYDEPTH: number = native.IMREAD_ANYDEPTH;
export const IMREAD_ANYCOLOR: number = native.IMREAD_ANYCOLOR;
export const IMREAD_REDUCED_GRAYSCALE_2: number = native.IMREAD_REDUCED_GRAYSCALE_2;
export const IMREAD_REDUCED_COLOR_2: number = native.IMREAD_REDUCED_COLOR_2;
export const IMREAD_REDUCED_GRAYSCALE_4: number = native.IMREAD_REDUCED_GRAYSCALE_4;
export const IMREAD_REDUCED_COLOR_4: number = native.IMREAD_REDUCED_COLOR_4;
export const IMREAD_REDUCED_GRAYSCALE_8: number = native.IMREAD_REDUCED_GRAYSCALE_8;
export const IMREAD_REDUCED_COLOR_8: number = native.IMREAD_REDUCED_COLOR_8;
export const IMREAD_IGNORE_ORIENTATION: number = native.IMREAD_IGNORE_ORIENTATION;

// Imwrite flags
export const IMWRITE_JPEG_QUALITY: number = native.IMWRITE_JPEG_QUALITY;
export const IMWRITE_JPEG_PROGRESSIVE: number = native.IMWRITE_JPEG_PROGRESSIVE;
export const IMWRITE_JPEG_OPTIMIZE: number = native.IMWRITE_JPEG_OPTIMIZE;
export const IMWRITE_PNG_COMPRESSION: number = native.IMWRITE_PNG_COMPRESSION;
export const IMWRITE_PNG_STRATEGY: number = native.IMWRITE_PNG_STRATEGY;
export const IMWRITE_WEBP_QUALITY: number = native.IMWRITE_WEBP_QUALITY;

// Color conversion & Colormaps
export const COLOR_BGR2BGRA: number = native.COLOR_BGR2BGRA;
export const COLOR_RGB2RGBA: number = native.COLOR_RGB2RGBA;
export const COLOR_BGRA2BGR: number = native.COLOR_BGRA2BGR;
export const COLOR_RGBA2RGB: number = native.COLOR_RGBA2RGB;
export const COLOR_BGR2RGBA: number = native.COLOR_BGR2RGBA;
export const COLOR_RGB2BGRA: number = native.COLOR_RGB2BGRA;
export const COLOR_RGBA2BGR: number = native.COLOR_RGBA2BGR;
export const COLOR_BGRA2RGB: number = native.COLOR_BGRA2RGB;
export const COLOR_BGR2RGB: number = native.COLOR_BGR2RGB;
export const COLOR_RGB2BGR: number = native.COLOR_RGB2BGR;
export const COLOR_BGRA2RGBA: number = native.COLOR_BGRA2RGBA;
export const COLOR_RGBA2BGRA: number = native.COLOR_RGBA2BGRA;
export const COLOR_BGR2GRAY: number = native.COLOR_BGR2GRAY;
export const COLOR_RGB2GRAY: number = native.COLOR_RGB2GRAY;
export const COLOR_GRAY2BGR: number = native.COLOR_GRAY2BGR;
export const COLOR_GRAY2RGB: number = native.COLOR_GRAY2RGB;
export const COLOR_GRAY2BGRA: number = native.COLOR_GRAY2BGRA;
export const COLOR_GRAY2RGBA: number = native.COLOR_GRAY2RGBA;
export const COLOR_BGRA2GRAY: number = native.COLOR_BGRA2GRAY;
export const COLOR_RGBA2GRAY: number = native.COLOR_RGBA2GRAY;
export const COLOR_BGR2XYZ: number = native.COLOR_BGR2XYZ;
export const COLOR_RGB2XYZ: number = native.COLOR_RGB2XYZ;
export const COLOR_XYZ2BGR: number = native.COLOR_XYZ2BGR;
export const COLOR_XYZ2RGB: number = native.COLOR_XYZ2RGB;
export const COLOR_BGR2YCrCb: number = native.COLOR_BGR2YCrCb;
export const COLOR_RGB2YCrCb: number = native.COLOR_RGB2YCrCb;
export const COLOR_YCrCb2BGR: number = native.COLOR_YCrCb2BGR;
export const COLOR_YCrCb2RGB: number = native.COLOR_YCrCb2RGB;
export const COLOR_BGR2HSV: number = native.COLOR_BGR2HSV;
export const COLOR_RGB2HSV: number = native.COLOR_RGB2HSV;
export const COLOR_HSV2BGR: number = native.COLOR_HSV2BGR;
export const COLOR_HSV2RGB: number = native.COLOR_HSV2RGB;
export const COLOR_BGR2Lab: number = native.COLOR_BGR2Lab;
export const COLOR_RGB2Lab: number = native.COLOR_RGB2Lab;
export const COLOR_Lab2BGR: number = native.COLOR_Lab2BGR;
export const COLOR_Lab2RGB: number = native.COLOR_Lab2RGB;
export const COLOR_BGR2HLS: number = native.COLOR_BGR2HLS;
export const COLOR_RGB2HLS: number = native.COLOR_RGB2HLS;
export const COLOR_HLS2BGR: number = native.COLOR_HLS2BGR;
export const COLOR_HLS2RGB: number = native.COLOR_HLS2RGB;

export const COLORMAP_AUTUMN: number = native.COLORMAP_AUTUMN;
export const COLORMAP_BONE: number = native.COLORMAP_BONE;
export const COLORMAP_JET: number = native.COLORMAP_JET;
export const COLORMAP_HOT: number = native.COLORMAP_HOT;
export const COLORMAP_TURBO: number = native.COLORMAP_TURBO;
export const COLORMAP_VIRIDIS: number = native.COLORMAP_VIRIDIS;
export const COLORMAP_INFERNO: number = native.COLORMAP_INFERNO;
export const COLORMAP_PLASMA: number = native.COLORMAP_PLASMA;

// Interpolation, Border, Rotate
export const INTER_NEAREST: number = native.INTER_NEAREST;
export const INTER_LINEAR: number = native.INTER_LINEAR;
export const INTER_CUBIC: number = native.INTER_CUBIC;
export const INTER_AREA: number = native.INTER_AREA;
export const INTER_LANCZOS4: number = native.INTER_LANCZOS4;
export const INTER_LINEAR_EXACT: number = native.INTER_LINEAR_EXACT;
export const WARP_FILL_OUTLIERS: number = native.WARP_FILL_OUTLIERS;
export const WARP_INVERSE_MAP: number = native.WARP_INVERSE_MAP;

export const BORDER_CONSTANT: number = native.BORDER_CONSTANT;
export const BORDER_REPLICATE: number = native.BORDER_REPLICATE;
export const BORDER_REFLECT: number = native.BORDER_REFLECT;
export const BORDER_WRAP: number = native.BORDER_WRAP;
export const BORDER_REFLECT_101: number = native.BORDER_REFLECT_101;
export const BORDER_TRANSPARENT: number = native.BORDER_TRANSPARENT;
export const BORDER_DEFAULT: number = native.BORDER_DEFAULT;
export const BORDER_ISOLATED: number = native.BORDER_ISOLATED;

export const ROTATE_90_CLOCKWISE: number = native.ROTATE_90_CLOCKWISE;
export const ROTATE_180: number = native.ROTATE_180;
export const ROTATE_90_COUNTERCLOCKWISE: number = native.ROTATE_90_COUNTERCLOCKWISE;

// Threshold, Morphology, Hough, Distance, GrabCut
export const THRESH_BINARY: number = native.THRESH_BINARY;
export const THRESH_BINARY_INV: number = native.THRESH_BINARY_INV;
export const THRESH_TRUNC: number = native.THRESH_TRUNC;
export const THRESH_TOZERO: number = native.THRESH_TOZERO;
export const THRESH_TOZERO_INV: number = native.THRESH_TOZERO_INV;
export const THRESH_MASK: number = native.THRESH_MASK;
export const THRESH_OTSU: number = native.THRESH_OTSU;
export const THRESH_TRIANGLE: number = native.THRESH_TRIANGLE;
export const ADAPTIVE_THRESH_MEAN_C: number = native.ADAPTIVE_THRESH_MEAN_C;
export const ADAPTIVE_THRESH_GAUSSIAN_C: number = native.ADAPTIVE_THRESH_GAUSSIAN_C;

export const MORPH_RECT: number = native.MORPH_RECT;
export const MORPH_CROSS: number = native.MORPH_CROSS;
export const MORPH_ELLIPSE: number = native.MORPH_ELLIPSE;
export const MORPH_ERODE: number = native.MORPH_ERODE;
export const MORPH_DILATE: number = native.MORPH_DILATE;
export const MORPH_OPEN: number = native.MORPH_OPEN;
export const MORPH_CLOSE: number = native.MORPH_CLOSE;
export const MORPH_GRADIENT: number = native.MORPH_GRADIENT;
export const MORPH_TOPHAT: number = native.MORPH_TOPHAT;
export const MORPH_BLACKHAT: number = native.MORPH_BLACKHAT;
export const MORPH_HITMISS: number = native.MORPH_HITMISS;

export const HOUGH_STANDARD: number = native.HOUGH_STANDARD;
export const HOUGH_PROBABILISTIC: number = native.HOUGH_PROBABILISTIC;
export const HOUGH_MULTI_SCALE: number = native.HOUGH_MULTI_SCALE;
export const HOUGH_GRADIENT: number = native.HOUGH_GRADIENT;
export const DIST_L1: number = native.DIST_L1;
export const DIST_L2: number = native.DIST_L2;
export const DIST_C: number = native.DIST_C;
export const GC_INIT_WITH_RECT: number = native.GC_INIT_WITH_RECT;
export const GC_INIT_WITH_MASK: number = native.GC_INIT_WITH_MASK;
export const GC_EVAL: number = native.GC_EVAL;

// Contours & Drawing
export const RETR_EXTERNAL: number = native.RETR_EXTERNAL;
export const RETR_LIST: number = native.RETR_LIST;
export const RETR_CCOMP: number = native.RETR_CCOMP;
export const RETR_TREE: number = native.RETR_TREE;
export const CHAIN_APPROX_NONE: number = native.CHAIN_APPROX_NONE;
export const CHAIN_APPROX_SIMPLE: number = native.CHAIN_APPROX_SIMPLE;
export const CHAIN_APPROX_TC89_L1: number = native.CHAIN_APPROX_TC89_L1;
export const CHAIN_APPROX_TC89_KCOS: number = native.CHAIN_APPROX_TC89_KCOS;

export const FONT_HERSHEY_SIMPLEX: number = native.FONT_HERSHEY_SIMPLEX;
export const FONT_HERSHEY_PLAIN: number = native.FONT_HERSHEY_PLAIN;
export const FONT_HERSHEY_DUPLEX: number = native.FONT_HERSHEY_DUPLEX;
export const FONT_HERSHEY_COMPLEX: number = native.FONT_HERSHEY_COMPLEX;
export const FONT_HERSHEY_TRIPLEX: number = native.FONT_HERSHEY_TRIPLEX;
export const FONT_HERSHEY_COMPLEX_SMALL: number = native.FONT_HERSHEY_COMPLEX_SMALL;
export const FONT_HERSHEY_SCRIPT_SIMPLEX: number = native.FONT_HERSHEY_SCRIPT_SIMPLEX;
export const FONT_HERSHEY_SCRIPT_COMPLEX: number = native.FONT_HERSHEY_SCRIPT_COMPLEX;
export const FONT_ITALIC: number = native.FONT_ITALIC;
export const FILLED: number = native.FILLED;
export const LINE_4: number = native.LINE_4;
export const LINE_8: number = native.LINE_8;
export const LINE_AA: number = native.LINE_AA;

// Norms & Template Matching
export const NORM_INF: number = native.NORM_INF;
export const NORM_L1: number = native.NORM_L1;
export const NORM_L2: number = native.NORM_L2;
export const NORM_L2SQR: number = native.NORM_L2SQR;
export const NORM_HAMMING: number = native.NORM_HAMMING;
export const NORM_HAMMING2: number = native.NORM_HAMMING2;
export const NORM_MINMAX: number = native.NORM_MINMAX;
export const TM_SQDIFF: number = native.TM_SQDIFF;
export const TM_SQDIFF_NORMED: number = native.TM_SQDIFF_NORMED;
export const TM_CCORR: number = native.TM_CCORR;
export const TM_CCORR_NORMED: number = native.TM_CCORR_NORMED;
export const TM_CCOEFF: number = native.TM_CCOEFF;
export const TM_CCOEFF_NORMED: number = native.TM_CCOEFF_NORMED;

// Features2d & Calib3d
export const RANSAC: number = native.RANSAC;
export const LMEDS: number = native.LMEDS;
export const RHO: number = native.RHO;
export const FM_7POINT: number = native.FM_7POINT;
export const FM_8POINT: number = native.FM_8POINT;
export const FM_LMEDS: number = native.FM_LMEDS;
export const FM_RANSAC: number = native.FM_RANSAC;
export const SOLVEPNP_ITERATIVE: number = native.SOLVEPNP_ITERATIVE;
export const SOLVEPNP_EPNP: number = native.SOLVEPNP_EPNP;
export const SOLVEPNP_P3P: number = native.SOLVEPNP_P3P;
export const SOLVEPNP_SQPNP: number = native.SOLVEPNP_SQPNP;
export const CALIB_CB_ADAPTIVE_THRESH: number = native.CALIB_CB_ADAPTIVE_THRESH;
export const CALIB_CB_NORMALIZE_IMAGE: number = native.CALIB_CB_NORMALIZE_IMAGE;
export const CALIB_CB_FAST_CHECK: number = native.CALIB_CB_FAST_CHECK;
export const DRAW_MATCHES_FLAGS_DEFAULT: number = native.DRAW_MATCHES_FLAGS_DEFAULT;
export const DRAW_MATCHES_FLAGS_DRAW_OVER_OUTIMG: number =
  native.DRAW_MATCHES_FLAGS_DRAW_OVER_OUTIMG;
export const DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS: number =
  native.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS;
export const DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS: number =
  native.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS;

// Photo & Video
export const INPAINT_NS: number = native.INPAINT_NS;
export const INPAINT_TELEA: number = native.INPAINT_TELEA;
export const RECURS_FILTER: number = native.RECURS_FILTER;
export const NORMCONV_FILTER: number = native.NORMCONV_FILTER;
export const NORMAL_CLONE: number = native.NORMAL_CLONE;
export const MIXED_CLONE: number = native.MIXED_CLONE;
export const MONOCHROME_TRANSFER: number = native.MONOCHROME_TRANSFER;
export const MOTION_TRANSLATION: number = native.MOTION_TRANSLATION;
export const MOTION_EUCLIDEAN: number = native.MOTION_EUCLIDEAN;
export const MOTION_AFFINE: number = native.MOTION_AFFINE;
export const MOTION_HOMOGRAPHY: number = native.MOTION_HOMOGRAPHY;

// Videoio
export const CAP_ANY: number = native.CAP_ANY;
export const CAP_V4L2: number = native.CAP_V4L2;
export const CAP_IMAGES: number = native.CAP_IMAGES;
export const CAP_PROP_POS_MSEC: number = native.CAP_PROP_POS_MSEC;
export const CAP_PROP_POS_FRAMES: number = native.CAP_PROP_POS_FRAMES;
export const CAP_PROP_FRAME_WIDTH: number = native.CAP_PROP_FRAME_WIDTH;
export const CAP_PROP_FRAME_HEIGHT: number = native.CAP_PROP_FRAME_HEIGHT;
export const CAP_PROP_FPS: number = native.CAP_PROP_FPS;
export const CAP_PROP_FOURCC: number = native.CAP_PROP_FOURCC;
export const CAP_PROP_FRAME_COUNT: number = native.CAP_PROP_FRAME_COUNT;

// Stitching
export const STITCHER_PANORAMA: number = native.STITCHER_PANORAMA;
export const STITCHER_SCANS: number = native.STITCHER_SCANS;
export const STITCHER_OK: number = native.STITCHER_OK;
export const STITCHER_ERR_NEED_MORE_IMGS: number = native.STITCHER_ERR_NEED_MORE_IMGS;

// Highgui
export const WINDOW_NORMAL: number = native.WINDOW_NORMAL;
export const WINDOW_AUTOSIZE: number = native.WINDOW_AUTOSIZE;
export const WINDOW_OPENGL: number = native.WINDOW_OPENGL;
export const WINDOW_FULLSCREEN: number = native.WINDOW_FULLSCREEN;
export const WINDOW_FREERATIO: number = native.WINDOW_FREERATIO;
export const WINDOW_KEEPRATIO: number = native.WINDOW_KEEPRATIO;
export const EVENT_MOUSEMOVE: number = native.EVENT_MOUSEMOVE;
export const EVENT_LBUTTONDOWN: number = native.EVENT_LBUTTONDOWN;
export const EVENT_RBUTTONDOWN: number = native.EVENT_RBUTTONDOWN;
export const EVENT_MBUTTONDOWN: number = native.EVENT_MBUTTONDOWN;
export const EVENT_LBUTTONUP: number = native.EVENT_LBUTTONUP;
export const EVENT_RBUTTONUP: number = native.EVENT_RBUTTONUP;
