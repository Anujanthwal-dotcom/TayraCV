#include "imgproc/imgproc_ops.hpp"
#include "common/async_worker.hpp"
#include "common/cv_error.hpp"
#include "common/type_convert.hpp"
#include <opencv2/imgproc.hpp>
#include <climits>
#include <string>
#include <vector>

namespace tayracv {

namespace {

int OptInt(const Napi::CallbackInfo& info, size_t idx, int fallback) {
  return (info.Length() > idx && info[idx].IsNumber())
             ? info[idx].As<Napi::Number>().Int32Value()
             : fallback;
}

double OptDouble(const Napi::CallbackInfo& info, size_t idx, double fallback) {
  return (info.Length() > idx && info[idx].IsNumber())
             ? info[idx].As<Napi::Number>().DoubleValue()
             : fallback;
}

bool OptBool(const Napi::CallbackInfo& info, size_t idx, bool fallback) {
  return (info.Length() > idx && info[idx].IsBoolean())
             ? info[idx].As<Napi::Boolean>().Value()
             : fallback;
}

cv::Point OptPoint(const Napi::CallbackInfo& info, size_t idx, cv::Point fallback) {
  return (info.Length() > idx && !info[idx].IsUndefined() && !info[idx].IsNull())
             ? ToPoint(info.Env(), info[idx])
             : fallback;
}

cv::Scalar OptScalar(const Napi::CallbackInfo& info, size_t idx, cv::Scalar fallback) {
  return (info.Length() > idx && !info[idx].IsUndefined() && !info[idx].IsNull())
             ? ToScalar(info.Env(), info[idx])
             : fallback;
}

// --- Color & Geometric Transforms ---

Napi::Value CvtColorSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int code = info[1].As<Napi::Number>().Int32Value();
  int dstCn = OptInt(info, 2, 0);
  cv::Mat dst;
  cv::cvtColor(src, dst, code, dstCn);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value CvtColorAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int code = info[1].As<Napi::Number>().Int32Value();
  int dstCn = OptInt(info, 2, 0);
  return QueueAsync<cv::Mat>(
      env,
      [src, code, dstCn]() {
        cv::Mat dst;
        cv::cvtColor(src, dst, code, dstCn);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value ResizeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Size dsize = (info.Length() >= 2 && !info[1].IsUndefined() && !info[1].IsNull())
                       ? ToSize(env, info[1])
                       : cv::Size();
  double fx = OptDouble(info, 2, 0.0);
  double fy = OptDouble(info, 3, 0.0);
  int interp = OptInt(info, 4, cv::INTER_LINEAR);
  cv::Mat dst;
  cv::resize(src, dst, dsize, fx, fy, interp);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value ResizeAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Size dsize = (info.Length() >= 2 && !info[1].IsUndefined() && !info[1].IsNull())
                       ? ToSize(env, info[1])
                       : cv::Size();
  double fx = OptDouble(info, 2, 0.0);
  double fy = OptDouble(info, 3, 0.0);
  int interp = OptInt(info, 4, cv::INTER_LINEAR);
  return QueueAsync<cv::Mat>(
      env,
      [src, dsize, fx, fy, interp]() {
        cv::Mat dst;
        cv::resize(src, dst, dsize, fx, fy, interp);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value WarpAffineSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat M = UnwrapMat(env, info[1]);
  cv::Size dsize = ToSize(env, info[2]);
  int flags = OptInt(info, 3, cv::INTER_LINEAR);
  int borderMode = OptInt(info, 4, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 5, cv::Scalar());
  cv::Mat dst;
  cv::warpAffine(src, dst, M, dsize, flags, borderMode, borderVal);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value WarpAffineAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat M = UnwrapMat(env, info[1]);
  cv::Size dsize = ToSize(env, info[2]);
  int flags = OptInt(info, 3, cv::INTER_LINEAR);
  int borderMode = OptInt(info, 4, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 5, cv::Scalar());
  return QueueAsync<cv::Mat>(
      env,
      [src, M, dsize, flags, borderMode, borderVal]() {
        cv::Mat dst;
        cv::warpAffine(src, dst, M, dsize, flags, borderMode, borderVal);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value WarpPerspectiveSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat M = UnwrapMat(env, info[1]);
  cv::Size dsize = ToSize(env, info[2]);
  int flags = OptInt(info, 3, cv::INTER_LINEAR);
  int borderMode = OptInt(info, 4, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 5, cv::Scalar());
  cv::Mat dst;
  cv::warpPerspective(src, dst, M, dsize, flags, borderMode, borderVal);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value WarpPerspectiveAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat M = UnwrapMat(env, info[1]);
  cv::Size dsize = ToSize(env, info[2]);
  int flags = OptInt(info, 3, cv::INTER_LINEAR);
  int borderMode = OptInt(info, 4, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 5, cv::Scalar());
  return QueueAsync<cv::Mat>(
      env,
      [src, M, dsize, flags, borderMode, borderVal]() {
        cv::Mat dst;
        cv::warpPerspective(src, dst, M, dsize, flags, borderMode, borderVal);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value GetRotationMatrix2DSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Point2f center = ToPoint2f(env, info[0]);
  double angle = info[1].As<Napi::Number>().DoubleValue();
  double scale = OptDouble(info, 2, 1.0);
  return WrapMat(env, cv::getRotationMatrix2D(center, angle, scale));
  TAYRACV_CATCH(env)
}

// --- Filtering & Edge Detection ---

Napi::Value GaussianBlurSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Size ksize = ToSize(env, info[1]);
  double sigmaX = info[2].As<Napi::Number>().DoubleValue();
  double sigmaY = OptDouble(info, 3, 0.0);
  int borderType = OptInt(info, 4, cv::BORDER_DEFAULT);
  cv::Mat dst;
  cv::GaussianBlur(src, dst, ksize, sigmaX, sigmaY, borderType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value GaussianBlurAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Size ksize = ToSize(env, info[1]);
  double sigmaX = info[2].As<Napi::Number>().DoubleValue();
  double sigmaY = OptDouble(info, 3, 0.0);
  int borderType = OptInt(info, 4, cv::BORDER_DEFAULT);
  return QueueAsync<cv::Mat>(
      env,
      [src, ksize, sigmaX, sigmaY, borderType]() {
        cv::Mat dst;
        cv::GaussianBlur(src, dst, ksize, sigmaX, sigmaY, borderType);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value BlurSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Size ksize = ToSize(env, info[1]);
  cv::Point anchor = OptPoint(info, 2, cv::Point(-1, -1));
  int borderType = OptInt(info, 3, cv::BORDER_DEFAULT);
  cv::Mat dst;
  cv::blur(src, dst, ksize, anchor, borderType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value BlurAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Size ksize = ToSize(env, info[1]);
  cv::Point anchor = OptPoint(info, 2, cv::Point(-1, -1));
  int borderType = OptInt(info, 3, cv::BORDER_DEFAULT);
  return QueueAsync<cv::Mat>(
      env,
      [src, ksize, anchor, borderType]() {
        cv::Mat dst;
        cv::blur(src, dst, ksize, anchor, borderType);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value MedianBlurSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int ksize = info[1].As<Napi::Number>().Int32Value();
  cv::Mat dst;
  cv::medianBlur(src, dst, ksize);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value MedianBlurAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int ksize = info[1].As<Napi::Number>().Int32Value();
  return QueueAsync<cv::Mat>(
      env,
      [src, ksize]() {
        cv::Mat dst;
        cv::medianBlur(src, dst, ksize);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value BilateralFilterSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int d = info[1].As<Napi::Number>().Int32Value();
  double sigmaColor = info[2].As<Napi::Number>().DoubleValue();
  double sigmaSpace = info[3].As<Napi::Number>().DoubleValue();
  int borderType = OptInt(info, 4, cv::BORDER_DEFAULT);
  cv::Mat dst;
  cv::bilateralFilter(src, dst, d, sigmaColor, sigmaSpace, borderType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value BilateralFilterAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int d = info[1].As<Napi::Number>().Int32Value();
  double sigmaColor = info[2].As<Napi::Number>().DoubleValue();
  double sigmaSpace = info[3].As<Napi::Number>().DoubleValue();
  int borderType = OptInt(info, 4, cv::BORDER_DEFAULT);
  return QueueAsync<cv::Mat>(
      env,
      [src, d, sigmaColor, sigmaSpace, borderType]() {
        cv::Mat dst;
        cv::bilateralFilter(src, dst, d, sigmaColor, sigmaSpace, borderType);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value SobelSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int ddepth = info[1].As<Napi::Number>().Int32Value();
  int dx = info[2].As<Napi::Number>().Int32Value();
  int dy = info[3].As<Napi::Number>().Int32Value();
  int ksize = OptInt(info, 4, 3);
  double scale = OptDouble(info, 5, 1.0);
  double delta = OptDouble(info, 6, 0.0);
  int borderType = OptInt(info, 7, cv::BORDER_DEFAULT);
  cv::Mat dst;
  cv::Sobel(src, dst, ddepth, dx, dy, ksize, scale, delta, borderType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value SobelAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int ddepth = info[1].As<Napi::Number>().Int32Value();
  int dx = info[2].As<Napi::Number>().Int32Value();
  int dy = info[3].As<Napi::Number>().Int32Value();
  int ksize = OptInt(info, 4, 3);
  double scale = OptDouble(info, 5, 1.0);
  double delta = OptDouble(info, 6, 0.0);
  int borderType = OptInt(info, 7, cv::BORDER_DEFAULT);
  return QueueAsync<cv::Mat>(
      env,
      [src, ddepth, dx, dy, ksize, scale, delta, borderType]() {
        cv::Mat dst;
        cv::Sobel(src, dst, ddepth, dx, dy, ksize, scale, delta, borderType);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value LaplacianSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int ddepth = info[1].As<Napi::Number>().Int32Value();
  int ksize = OptInt(info, 2, 1);
  double scale = OptDouble(info, 3, 1.0);
  double delta = OptDouble(info, 4, 0.0);
  int borderType = OptInt(info, 5, cv::BORDER_DEFAULT);
  cv::Mat dst;
  cv::Laplacian(src, dst, ddepth, ksize, scale, delta, borderType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value LaplacianAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int ddepth = info[1].As<Napi::Number>().Int32Value();
  int ksize = OptInt(info, 2, 1);
  double scale = OptDouble(info, 3, 1.0);
  double delta = OptDouble(info, 4, 0.0);
  int borderType = OptInt(info, 5, cv::BORDER_DEFAULT);
  return QueueAsync<cv::Mat>(
      env,
      [src, ddepth, ksize, scale, delta, borderType]() {
        cv::Mat dst;
        cv::Laplacian(src, dst, ddepth, ksize, scale, delta, borderType);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value CannySync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  double threshold1 = info[1].As<Napi::Number>().DoubleValue();
  double threshold2 = info[2].As<Napi::Number>().DoubleValue();
  int apertureSize = OptInt(info, 3, 3);
  bool l2Gradient = OptBool(info, 4, false);
  cv::Mat dst;
  cv::Canny(src, dst, threshold1, threshold2, apertureSize, l2Gradient);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value CannyAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  double threshold1 = info[1].As<Napi::Number>().DoubleValue();
  double threshold2 = info[2].As<Napi::Number>().DoubleValue();
  int apertureSize = OptInt(info, 3, 3);
  bool l2Gradient = OptBool(info, 4, false);
  return QueueAsync<cv::Mat>(
      env,
      [src, threshold1, threshold2, apertureSize, l2Gradient]() {
        cv::Mat dst;
        cv::Canny(src, dst, threshold1, threshold2, apertureSize, l2Gradient);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

// --- Thresholding & Morphology ---

struct ThresholdResult {
  double thresh{0};
  cv::Mat dst;
};

Napi::Value ToJsThreshold(Napi::Env env, const ThresholdResult& r) {
  return MakeTuple(env, {Napi::Number::New(env, r.thresh), WrapMat(env, r.dst)});
}

Napi::Value ThresholdSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  double thresh = info[1].As<Napi::Number>().DoubleValue();
  double maxval = info[2].As<Napi::Number>().DoubleValue();
  int type = info[3].As<Napi::Number>().Int32Value();
  ThresholdResult r;
  r.thresh = cv::threshold(src, r.dst, thresh, maxval, type);
  return ToJsThreshold(env, r);
  TAYRACV_CATCH(env)
}

Napi::Value ThresholdAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  double thresh = info[1].As<Napi::Number>().DoubleValue();
  double maxval = info[2].As<Napi::Number>().DoubleValue();
  int type = info[3].As<Napi::Number>().Int32Value();
  return QueueAsync<ThresholdResult>(
      env,
      [src, thresh, maxval, type]() {
        ThresholdResult r;
        r.thresh = cv::threshold(src, r.dst, thresh, maxval, type);
        return r;
      },
      [](Napi::Env e, ThresholdResult&& r) { return ToJsThreshold(e, r); });
  TAYRACV_CATCH(env)
}

Napi::Value AdaptiveThresholdSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  double maxValue = info[1].As<Napi::Number>().DoubleValue();
  int adaptiveMethod = info[2].As<Napi::Number>().Int32Value();
  int thresholdType = info[3].As<Napi::Number>().Int32Value();
  int blockSize = info[4].As<Napi::Number>().Int32Value();
  double C = info[5].As<Napi::Number>().DoubleValue();
  cv::Mat dst;
  cv::adaptiveThreshold(src, dst, maxValue, adaptiveMethod, thresholdType, blockSize, C);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value AdaptiveThresholdAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  double maxValue = info[1].As<Napi::Number>().DoubleValue();
  int adaptiveMethod = info[2].As<Napi::Number>().Int32Value();
  int thresholdType = info[3].As<Napi::Number>().Int32Value();
  int blockSize = info[4].As<Napi::Number>().Int32Value();
  double C = info[5].As<Napi::Number>().DoubleValue();
  return QueueAsync<cv::Mat>(
      env,
      [src, maxValue, adaptiveMethod, thresholdType, blockSize, C]() {
        cv::Mat dst;
        cv::adaptiveThreshold(src, dst, maxValue, adaptiveMethod, thresholdType, blockSize, C);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value GetStructuringElementSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int shape = info[0].As<Napi::Number>().Int32Value();
  cv::Size ksize = ToSize(env, info[1]);
  cv::Point anchor = OptPoint(info, 2, cv::Point(-1, -1));
  return WrapMat(env, cv::getStructuringElement(shape, ksize, anchor));
  TAYRACV_CATCH(env)
}

Napi::Value ErodeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat kernel = UnwrapOptionalMat(env, info.Length() > 1 ? info[1] : env.Undefined());
  cv::Point anchor = OptPoint(info, 2, cv::Point(-1, -1));
  int iterations = OptInt(info, 3, 1);
  int borderType = OptInt(info, 4, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 5, cv::morphologyDefaultBorderValue());
  cv::Mat dst;
  cv::erode(src, dst, kernel, anchor, iterations, borderType, borderVal);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value ErodeAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat kernel = UnwrapOptionalMat(env, info.Length() > 1 ? info[1] : env.Undefined());
  cv::Point anchor = OptPoint(info, 2, cv::Point(-1, -1));
  int iterations = OptInt(info, 3, 1);
  int borderType = OptInt(info, 4, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 5, cv::morphologyDefaultBorderValue());
  return QueueAsync<cv::Mat>(
      env,
      [src, kernel, anchor, iterations, borderType, borderVal]() {
        cv::Mat dst;
        cv::erode(src, dst, kernel, anchor, iterations, borderType, borderVal);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value DilateSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat kernel = UnwrapOptionalMat(env, info.Length() > 1 ? info[1] : env.Undefined());
  cv::Point anchor = OptPoint(info, 2, cv::Point(-1, -1));
  int iterations = OptInt(info, 3, 1);
  int borderType = OptInt(info, 4, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 5, cv::morphologyDefaultBorderValue());
  cv::Mat dst;
  cv::dilate(src, dst, kernel, anchor, iterations, borderType, borderVal);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value DilateAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat kernel = UnwrapOptionalMat(env, info.Length() > 1 ? info[1] : env.Undefined());
  cv::Point anchor = OptPoint(info, 2, cv::Point(-1, -1));
  int iterations = OptInt(info, 3, 1);
  int borderType = OptInt(info, 4, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 5, cv::morphologyDefaultBorderValue());
  return QueueAsync<cv::Mat>(
      env,
      [src, kernel, anchor, iterations, borderType, borderVal]() {
        cv::Mat dst;
        cv::dilate(src, dst, kernel, anchor, iterations, borderType, borderVal);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value MorphologyExSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int op = info[1].As<Napi::Number>().Int32Value();
  cv::Mat kernel = UnwrapOptionalMat(env, info.Length() > 2 ? info[2] : env.Undefined());
  cv::Point anchor = OptPoint(info, 3, cv::Point(-1, -1));
  int iterations = OptInt(info, 4, 1);
  int borderType = OptInt(info, 5, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 6, cv::morphologyDefaultBorderValue());
  cv::Mat dst;
  cv::morphologyEx(src, dst, op, kernel, anchor, iterations, borderType, borderVal);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value MorphologyExAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int op = info[1].As<Napi::Number>().Int32Value();
  cv::Mat kernel = UnwrapOptionalMat(env, info.Length() > 2 ? info[2] : env.Undefined());
  cv::Point anchor = OptPoint(info, 3, cv::Point(-1, -1));
  int iterations = OptInt(info, 4, 1);
  int borderType = OptInt(info, 5, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 6, cv::morphologyDefaultBorderValue());
  return QueueAsync<cv::Mat>(
      env,
      [src, op, kernel, anchor, iterations, borderType, borderVal]() {
        cv::Mat dst;
        cv::morphologyEx(src, dst, op, kernel, anchor, iterations, borderType, borderVal);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

// --- Contours & Shapes ---

struct FindContoursResult {
  std::vector<std::vector<cv::Point>> contours;
  std::vector<cv::Vec4i> hierarchy;
};

Napi::Value ToJsFindContours(Napi::Env env, const FindContoursResult& r) {
  return MakeTuple(
      env,
      {FromContourVector(env, r.contours), FromVec4iVector(env, r.hierarchy)});
}

Napi::Value FindContoursSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]).clone();
  int mode = info[1].As<Napi::Number>().Int32Value();
  int method = info[2].As<Napi::Number>().Int32Value();
  cv::Point offset = OptPoint(info, 3, cv::Point(0, 0));
  FindContoursResult r;
  cv::findContours(src, r.contours, r.hierarchy, mode, method, offset);
  return ToJsFindContours(env, r);
  TAYRACV_CATCH(env)
}

Napi::Value FindContoursAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]).clone();
  int mode = info[1].As<Napi::Number>().Int32Value();
  int method = info[2].As<Napi::Number>().Int32Value();
  cv::Point offset = OptPoint(info, 3, cv::Point(0, 0));
  return QueueAsync<FindContoursResult>(
      env,
      [src, mode, method, offset]() mutable {
        FindContoursResult r;
        cv::findContours(src, r.contours, r.hierarchy, mode, method, offset);
        return r;
      },
      [](Napi::Env e, FindContoursResult&& r) { return ToJsFindContours(e, r); });
  TAYRACV_CATCH(env)
}

Napi::Value DrawContoursSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat& img = UnwrapMatRef(env, info[0]);
  auto contours = ToContourVector(env, info[1]);
  int contourIdx = info[2].As<Napi::Number>().Int32Value();
  cv::Scalar color = ToScalar(env, info[3]);
  int thickness = OptInt(info, 4, 1);
  int lineType = OptInt(info, 5, cv::LINE_8);
  cv::Point offset = OptPoint(info, 6, cv::Point(0, 0));
  cv::drawContours(img, contours, contourIdx, color, thickness, lineType,
                   cv::noArray(), INT_MAX, offset);
  return info[0];
  TAYRACV_CATCH(env)
}

Napi::Value ContourAreaSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto contour = ToPointVector(env, info[0]);
  bool oriented = OptBool(info, 1, false);
  return Napi::Number::New(env, cv::contourArea(contour, oriented));
  TAYRACV_CATCH(env)
}

Napi::Value ArcLengthSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto curve = ToPointVector(env, info[0]);
  bool closed = info[1].As<Napi::Boolean>().Value();
  return Napi::Number::New(env, cv::arcLength(curve, closed));
  TAYRACV_CATCH(env)
}

Napi::Value BoundingRectSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto pts = ToPointVector(env, info[0]);
  return FromRect(env, cv::boundingRect(pts));
  TAYRACV_CATCH(env)
}

Napi::Value ApproxPolyDPSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto curve = ToPointVector(env, info[0]);
  double epsilon = info[1].As<Napi::Number>().DoubleValue();
  bool closed = info[2].As<Napi::Boolean>().Value();
  std::vector<cv::Point> approx;
  cv::approxPolyDP(curve, approx, epsilon, closed);
  return FromPointVector(env, approx);
  TAYRACV_CATCH(env)
}

// --- Drawing ---

Napi::Value LineSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat& img = UnwrapMatRef(env, info[0]);
  cv::Point pt1 = ToPoint(env, info[1]);
  cv::Point pt2 = ToPoint(env, info[2]);
  cv::Scalar color = ToScalar(env, info[3]);
  int thickness = OptInt(info, 4, 1);
  int lineType = OptInt(info, 5, cv::LINE_8);
  int shift = OptInt(info, 6, 0);
  cv::line(img, pt1, pt2, color, thickness, lineType, shift);
  return info[0];
  TAYRACV_CATCH(env)
}

Napi::Value RectangleSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat& img = UnwrapMatRef(env, info[0]);
  // Supports both rectangle(img, rect, color, thickness?, lineType?, shift?)
  // and rectangle(img, pt1, pt2, color, thickness?, lineType?, shift?)
  bool isRectForm = info[1].IsObject() && !info[1].IsArray() &&
                    info[1].As<Napi::Object>().Has("width");
  bool isRectArray = info[1].IsArray() && info[1].As<Napi::Array>().Length() == 4;
  if (isRectForm || isRectArray) {
    cv::Rect rect = ToRect(env, info[1]);
    cv::Scalar color = ToScalar(env, info[2]);
    int thickness = OptInt(info, 3, 1);
    int lineType = OptInt(info, 4, cv::LINE_8);
    int shift = OptInt(info, 5, 0);
    cv::rectangle(img, rect, color, thickness, lineType, shift);
  } else {
    cv::Point pt1 = ToPoint(env, info[1]);
    cv::Point pt2 = ToPoint(env, info[2]);
    cv::Scalar color = ToScalar(env, info[3]);
    int thickness = OptInt(info, 4, 1);
    int lineType = OptInt(info, 5, cv::LINE_8);
    int shift = OptInt(info, 6, 0);
    cv::rectangle(img, pt1, pt2, color, thickness, lineType, shift);
  }
  return info[0];
  TAYRACV_CATCH(env)
}

Napi::Value CircleSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat& img = UnwrapMatRef(env, info[0]);
  cv::Point center = ToPoint(env, info[1]);
  int radius = info[2].As<Napi::Number>().Int32Value();
  cv::Scalar color = ToScalar(env, info[3]);
  int thickness = OptInt(info, 4, 1);
  int lineType = OptInt(info, 5, cv::LINE_8);
  int shift = OptInt(info, 6, 0);
  cv::circle(img, center, radius, color, thickness, lineType, shift);
  return info[0];
  TAYRACV_CATCH(env)
}

Napi::Value EllipseSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat& img = UnwrapMatRef(env, info[0]);
  cv::Point center = ToPoint(env, info[1]);
  cv::Size axes = ToSize(env, info[2]);
  double angle = info[3].As<Napi::Number>().DoubleValue();
  double startAngle = info[4].As<Napi::Number>().DoubleValue();
  double endAngle = info[5].As<Napi::Number>().DoubleValue();
  cv::Scalar color = ToScalar(env, info[6]);
  int thickness = OptInt(info, 7, 1);
  int lineType = OptInt(info, 8, cv::LINE_8);
  int shift = OptInt(info, 9, 0);
  cv::ellipse(img, center, axes, angle, startAngle, endAngle, color, thickness, lineType, shift);
  return info[0];
  TAYRACV_CATCH(env)
}

Napi::Value PolylinesSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat& img = UnwrapMatRef(env, info[0]);
  auto pts = ToContourVector(env, info[1]);
  bool isClosed = info[2].As<Napi::Boolean>().Value();
  cv::Scalar color = ToScalar(env, info[3]);
  int thickness = OptInt(info, 4, 1);
  int lineType = OptInt(info, 5, cv::LINE_8);
  int shift = OptInt(info, 6, 0);
  cv::polylines(img, pts, isClosed, color, thickness, lineType, shift);
  return info[0];
  TAYRACV_CATCH(env)
}

Napi::Value PutTextSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat& img = UnwrapMatRef(env, info[0]);
  std::string text = info[1].As<Napi::String>().Utf8Value();
  cv::Point org = ToPoint(env, info[2]);
  int fontFace = info[3].As<Napi::Number>().Int32Value();
  double fontScale = info[4].As<Napi::Number>().DoubleValue();
  cv::Scalar color = ToScalar(env, info[5]);
  int thickness = OptInt(info, 6, 1);
  int lineType = OptInt(info, 7, cv::LINE_8);
  bool bottomLeftOrigin = OptBool(info, 8, false);
  cv::putText(img, text, org, fontFace, fontScale, color, thickness, lineType, bottomLeftOrigin);
  return info[0];
  TAYRACV_CATCH(env)
}

// --- Histograms & Template Matching ---

Napi::Value EqualizeHistSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat dst;
  cv::equalizeHist(src, dst);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value EqualizeHistAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  return QueueAsync<cv::Mat>(
      env,
      [src]() {
        cv::Mat dst;
        cv::equalizeHist(src, dst);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

struct CalcHistArgs {
  std::vector<cv::Mat> images;
  std::vector<int> channels;
  cv::Mat mask;
  std::vector<int> histSize;
  std::vector<std::vector<float>> rangeStorage;
  bool uniform{true};
  bool accumulate{false};
};

CalcHistArgs ParseCalcHistArgs(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  CalcHistArgs args;
  args.images = ToMatVector(env, info[0]);
  args.channels = ToIntVector(env, info[1]);
  args.mask = (info.Length() > 2) ? UnwrapOptionalMat(env, info[2]) : cv::Mat();
  args.histSize = ToIntVector(env, info[3]);

  if (!info[4].IsArray()) {
    throw Napi::TypeError::New(env, "Expected ranges as number[] or number[][]");
  }
  Napi::Array rangeArr = info[4].As<Napi::Array>();
  if (rangeArr.Length() > 0 && rangeArr.Get(uint32_t{0}).IsArray()) {
    for (uint32_t i = 0; i < rangeArr.Length(); ++i) {
      args.rangeStorage.push_back(ToFloatVector(env, rangeArr.Get(i)));
    }
  } else {
    auto flat = ToFloatVector(env, rangeArr);
    if (flat.size() % 2 != 0) {
      throw Napi::RangeError::New(env, "Flat ranges array must have even length");
    }
    for (size_t i = 0; i < flat.size(); i += 2) {
      args.rangeStorage.push_back({flat[i], flat[i + 1]});
    }
  }
  args.uniform = OptBool(info, 5, true);
  args.accumulate = OptBool(info, 6, false);
  return args;
}

cv::Mat RunCalcHist(const CalcHistArgs& args) {
  if (args.images.empty()) {
    throw std::invalid_argument("calcHist requires at least one image");
  }
  if (args.channels.size() != args.histSize.size() ||
      args.channels.size() != args.rangeStorage.size()) {
    throw std::invalid_argument(
        "calcHist channels, histSize, and ranges must have matching dimensions");
  }
  std::vector<const float*> rangePtrs;
  rangePtrs.reserve(args.rangeStorage.size());
  for (const auto& r : args.rangeStorage) {
    if (r.size() < 2) {
      throw std::invalid_argument("Each calcHist range must have [min, max]");
    }
    rangePtrs.push_back(r.data());
  }
  cv::Mat hist;
  cv::calcHist(args.images.data(),
               static_cast<int>(args.images.size()),
               args.channels.data(),
               args.mask,
               hist,
               static_cast<int>(args.channels.size()),
               args.histSize.data(),
               rangePtrs.data(),
               args.uniform,
               args.accumulate);
  return hist;
}

Napi::Value CalcHistSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  CalcHistArgs args = ParseCalcHistArgs(info);
  return WrapMat(env, RunCalcHist(args));
  TAYRACV_CATCH(env)
}

Napi::Value CalcHistAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  CalcHistArgs args = ParseCalcHistArgs(info);
  return QueueAsync<cv::Mat>(
      env,
      [args = std::move(args)]() { return RunCalcHist(args); },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value MatchTemplateSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  cv::Mat templ = UnwrapMat(env, info[1]);
  int method = info[2].As<Napi::Number>().Int32Value();
  cv::Mat mask = (info.Length() > 3) ? UnwrapOptionalMat(env, info[3]) : cv::Mat();
  cv::Mat result;
  cv::matchTemplate(image, templ, result, method, mask);
  return WrapMat(env, result);
  TAYRACV_CATCH(env)
}

Napi::Value MatchTemplateAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  cv::Mat templ = UnwrapMat(env, info[1]);
  int method = info[2].As<Napi::Number>().Int32Value();
  cv::Mat mask = (info.Length() > 3) ? UnwrapOptionalMat(env, info[3]) : cv::Mat();
  return QueueAsync<cv::Mat>(
      env,
      [image, templ, method, mask]() {
        cv::Mat result;
        cv::matchTemplate(image, templ, result, method, mask);
        return result;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

// --- Additional Imgproc Python-Parity Functions ---

Napi::Value RemapSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat map1 = UnwrapMat(env, info[1]);
  cv::Mat map2 = UnwrapMat(env, info[2]);
  int interp = info[3].As<Napi::Number>().Int32Value();
  int borderMode = OptInt(info, 4, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 5, cv::Scalar());
  cv::Mat dst;
  cv::remap(src, dst, map1, map2, interp, borderMode, borderVal);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value RemapAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat map1 = UnwrapMat(env, info[1]);
  cv::Mat map2 = UnwrapMat(env, info[2]);
  int interp = info[3].As<Napi::Number>().Int32Value();
  int borderMode = OptInt(info, 4, cv::BORDER_CONSTANT);
  cv::Scalar borderVal = OptScalar(info, 5, cv::Scalar());
  return QueueAsync<cv::Mat>(
      env,
      [src, map1, map2, interp, borderMode, borderVal]() {
        cv::Mat dst;
        cv::remap(src, dst, map1, map2, interp, borderMode, borderVal);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value GetAffineTransformSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto src = ToPoint2fVector(env, info[0]);
  auto dst = ToPoint2fVector(env, info[1]);
  return WrapMat(env, cv::getAffineTransform(src, dst));
  TAYRACV_CATCH(env)
}

Napi::Value GetPerspectiveTransformSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto src = ToPoint2fVector(env, info[0]);
  auto dst = ToPoint2fVector(env, info[1]);
  int solveMethod = OptInt(info, 2, cv::DECOMP_LU);
  return WrapMat(env, cv::getPerspectiveTransform(src, dst, solveMethod));
  TAYRACV_CATCH(env)
}

Napi::Value InvertAffineTransformSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat M = UnwrapMat(env, info[0]);
  cv::Mat iM;
  cv::invertAffineTransform(M, iM);
  return WrapMat(env, iM);
  TAYRACV_CATCH(env)
}

Napi::Value HoughLinesSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  double rho = info[1].As<Napi::Number>().DoubleValue();
  double theta = info[2].As<Napi::Number>().DoubleValue();
  int threshold = info[3].As<Napi::Number>().Int32Value();
  double srn = OptDouble(info, 4, 0.0);
  double stn = OptDouble(info, 5, 0.0);
  double minTheta = OptDouble(info, 6, 0.0);
  double maxTheta = OptDouble(info, 7, CV_PI);
  std::vector<cv::Vec2f> lines;
  cv::HoughLines(image, lines, rho, theta, threshold, srn, stn, minTheta, maxTheta);
  Napi::Array out = Napi::Array::New(env, lines.size());
  for (size_t i = 0; i < lines.size(); ++i) {
    out.Set(static_cast<uint32_t>(i),
            MakeTuple(env, {Napi::Number::New(env, lines[i][0]),
                            Napi::Number::New(env, lines[i][1])}));
  }
  return out;
  TAYRACV_CATCH(env)
}

Napi::Value HoughLinesPSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  double rho = info[1].As<Napi::Number>().DoubleValue();
  double theta = info[2].As<Napi::Number>().DoubleValue();
  int threshold = info[3].As<Napi::Number>().Int32Value();
  double minLineLength = OptDouble(info, 4, 0.0);
  double maxLineGap = OptDouble(info, 5, 0.0);
  std::vector<cv::Vec4i> lines;
  cv::HoughLinesP(image, lines, rho, theta, threshold, minLineLength, maxLineGap);
  return FromVec4iVector(env, lines);
  TAYRACV_CATCH(env)
}

Napi::Value HoughCirclesSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  int method = info[1].As<Napi::Number>().Int32Value();
  double dp = info[2].As<Napi::Number>().DoubleValue();
  double minDist = info[3].As<Napi::Number>().DoubleValue();
  double param1 = OptDouble(info, 4, 100.0);
  double param2 = OptDouble(info, 5, 100.0);
  int minRadius = OptInt(info, 6, 0);
  int maxRadius = OptInt(info, 7, 0);
  std::vector<cv::Vec3f> circles;
  cv::HoughCircles(image, circles, method, dp, minDist, param1, param2, minRadius, maxRadius);
  Napi::Array out = Napi::Array::New(env, circles.size());
  for (size_t i = 0; i < circles.size(); ++i) {
    out.Set(static_cast<uint32_t>(i),
            MakeTuple(env, {Napi::Number::New(env, circles[i][0]),
                            Napi::Number::New(env, circles[i][1]),
                            Napi::Number::New(env, circles[i][2])}));
  }
  return out;
  TAYRACV_CATCH(env)
}

Napi::Value GoodFeaturesToTrackSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  int maxCorners = info[1].As<Napi::Number>().Int32Value();
  double qualityLevel = info[2].As<Napi::Number>().DoubleValue();
  double minDistance = info[3].As<Napi::Number>().DoubleValue();
  cv::Mat mask = (info.Length() > 4) ? UnwrapOptionalMat(env, info[4]) : cv::Mat();
  int blockSize = OptInt(info, 5, 3);
  bool useHarrisDetector = OptBool(info, 6, false);
  double k = OptDouble(info, 7, 0.04);
  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(image, corners, maxCorners, qualityLevel, minDistance, mask,
                          blockSize, useHarrisDetector, k);
  return FromPoint2fVector(env, corners);
  TAYRACV_CATCH(env)
}

Napi::Value CornerHarrisSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int blockSize = info[1].As<Napi::Number>().Int32Value();
  int ksize = info[2].As<Napi::Number>().Int32Value();
  double k = info[3].As<Napi::Number>().DoubleValue();
  int borderType = OptInt(info, 4, cv::BORDER_DEFAULT);
  cv::Mat dst;
  cv::cornerHarris(src, dst, blockSize, ksize, k, borderType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value CornerSubPixSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  auto corners = ToPoint2fVector(env, info[1]);
  cv::Size winSize = ToSize(env, info[2]);
  cv::Size zeroZone = ToSize(env, info[3]);
  cv::TermCriteria criteria = ToTermCriteria(env, info[4]);
  cv::cornerSubPix(image, corners, winSize, zeroZone, criteria);
  return FromPoint2fVector(env, corners);
  TAYRACV_CATCH(env)
}

Napi::Value DistanceTransformSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int distanceType = info[1].As<Napi::Number>().Int32Value();
  int maskSize = info[2].As<Napi::Number>().Int32Value();
  int dstType = OptInt(info, 3, CV_32F);
  cv::Mat dst;
  cv::distanceTransform(src, dst, distanceType, maskSize, dstType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value ConnectedComponentsSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  int connectivity = OptInt(info, 1, 8);
  int ltype = OptInt(info, 2, CV_32S);
  cv::Mat labels;
  int count = cv::connectedComponents(image, labels, connectivity, ltype);
  return MakeTuple(env, {Napi::Number::New(env, count), WrapMat(env, labels)});
  TAYRACV_CATCH(env)
}

Napi::Value ConnectedComponentsWithStatsSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  int connectivity = OptInt(info, 1, 8);
  int ltype = OptInt(info, 2, CV_32S);
  cv::Mat labels, stats, centroids;
  int count = cv::connectedComponentsWithStats(image, labels, stats, centroids,
                                               connectivity, ltype);
  return MakeTuple(env, {Napi::Number::New(env, count), WrapMat(env, labels),
                         WrapMat(env, stats), WrapMat(env, centroids)});
  TAYRACV_CATCH(env)
}

Napi::Value WatershedSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  cv::Mat& markers = UnwrapMatRef(env, info[1]);
  cv::watershed(image, markers);
  return info[1];
  TAYRACV_CATCH(env)
}

Napi::Value GrabCutSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat img = UnwrapMat(env, info[0]);
  cv::Mat& mask = UnwrapMatRef(env, info[1]);
  cv::Rect rect = ToRect(env, info[2]);
  cv::Mat& bgdModel = UnwrapMatRef(env, info[3]);
  cv::Mat& fgdModel = UnwrapMatRef(env, info[4]);
  int iterCount = info[5].As<Napi::Number>().Int32Value();
  int mode = OptInt(info, 6, cv::GC_EVAL);
  cv::grabCut(img, mask, rect, bgdModel, fgdModel, iterCount, mode);
  return MakeTuple(env, {info[1], info[3], info[4]});
  TAYRACV_CATCH(env)
}

Napi::Value MomentsSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  bool binaryImage = OptBool(info, 1, false);
  if (IsMat(env, info[0])) {
    return FromMoments(env, cv::moments(UnwrapMat(env, info[0]), binaryImage));
  }
  return FromMoments(env, cv::moments(ToPointVector(env, info[0]), binaryImage));
  TAYRACV_CATCH(env)
}

Napi::Value MinAreaRectSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return FromRotatedRect(env, cv::minAreaRect(ToPoint2fVector(env, info[0])));
  TAYRACV_CATCH(env)
}

Napi::Value MinEnclosingCircleSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Point2f center;
  float radius = 0;
  cv::minEnclosingCircle(ToPoint2fVector(env, info[0]), center, radius);
  return MakeTuple(env, {FromPoint2f(env, center), Napi::Number::New(env, radius)});
  TAYRACV_CATCH(env)
}

Napi::Value ConvexHullSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto pts = ToPointVector(env, info[0]);
  bool clockwise = OptBool(info, 1, false);
  bool returnPoints = OptBool(info, 2, true);
  if (returnPoints) {
    std::vector<cv::Point> hull;
    cv::convexHull(pts, hull, clockwise, true);
    return FromPointVector(env, hull);
  }
  std::vector<int> indices;
  cv::convexHull(pts, indices, clockwise, false);
  return FromIntVector(env, indices);
  TAYRACV_CATCH(env)
}

Napi::Value ConvexityDefectsSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto contour = ToPointVector(env, info[0]);
  auto hull = ToIntVector(env, info[1]);
  std::vector<cv::Vec4i> defects;
  cv::convexityDefects(contour, hull, defects);
  return FromVec4iVector(env, defects);
  TAYRACV_CATCH(env)
}

Napi::Value PointPolygonTestSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto contour = ToPoint2fVector(env, info[0]);
  cv::Point2f pt = ToPoint2f(env, info[1]);
  bool measureDist = info[2].As<Napi::Boolean>().Value();
  return Napi::Number::New(env, cv::pointPolygonTest(contour, pt, measureDist));
  TAYRACV_CATCH(env)
}

Napi::Value PyrUpSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Size dstsize = (info.Length() > 1 && !info[1].IsUndefined() && !info[1].IsNull())
                         ? ToSize(env, info[1])
                         : cv::Size();
  int borderType = OptInt(info, 2, cv::BORDER_DEFAULT);
  cv::Mat dst;
  cv::pyrUp(src, dst, dstsize, borderType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value PyrDownSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Size dstsize = (info.Length() > 1 && !info[1].IsUndefined() && !info[1].IsNull())
                         ? ToSize(env, info[1])
                         : cv::Size();
  int borderType = OptInt(info, 2, cv::BORDER_DEFAULT);
  cv::Mat dst;
  cv::pyrDown(src, dst, dstsize, borderType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value ScharrSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int ddepth = info[1].As<Napi::Number>().Int32Value();
  int dx = info[2].As<Napi::Number>().Int32Value();
  int dy = info[3].As<Napi::Number>().Int32Value();
  double scale = OptDouble(info, 4, 1.0);
  double delta = OptDouble(info, 5, 0.0);
  int borderType = OptInt(info, 6, cv::BORDER_DEFAULT);
  cv::Mat dst;
  cv::Scharr(src, dst, ddepth, dx, dy, scale, delta, borderType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value BoxFilterSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int ddepth = info[1].As<Napi::Number>().Int32Value();
  cv::Size ksize = ToSize(env, info[2]);
  cv::Point anchor = OptPoint(info, 3, cv::Point(-1, -1));
  bool normalize = OptBool(info, 4, true);
  int borderType = OptInt(info, 5, cv::BORDER_DEFAULT);
  cv::Mat dst;
  cv::boxFilter(src, dst, ddepth, ksize, anchor, normalize, borderType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value Filter2DSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int ddepth = info[1].As<Napi::Number>().Int32Value();
  cv::Mat kernel = UnwrapMat(env, info[2]);
  cv::Point anchor = OptPoint(info, 3, cv::Point(-1, -1));
  double delta = OptDouble(info, 4, 0.0);
  int borderType = OptInt(info, 5, cv::BORDER_DEFAULT);
  cv::Mat dst;
  cv::filter2D(src, dst, ddepth, kernel, anchor, delta, borderType);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value CopyMakeBorderSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int top = info[1].As<Napi::Number>().Int32Value();
  int bottom = info[2].As<Napi::Number>().Int32Value();
  int left = info[3].As<Napi::Number>().Int32Value();
  int right = info[4].As<Napi::Number>().Int32Value();
  int borderType = info[5].As<Napi::Number>().Int32Value();
  cv::Scalar value = OptScalar(info, 6, cv::Scalar());
  cv::Mat dst;
  cv::copyMakeBorder(src, dst, top, bottom, left, right, borderType, value);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value ApplyColorMapSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int colormap = info[1].As<Napi::Number>().Int32Value();
  cv::Mat dst;
  cv::applyColorMap(src, dst, colormap);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

}  // namespace

void RegisterImgprocOps(Napi::Env env, Napi::Object exports) {
  exports.Set("cvtColor", Napi::Function::New(env, CvtColorSync));
  exports.Set("cvtColorAsync", Napi::Function::New(env, CvtColorAsync));
  exports.Set("resize", Napi::Function::New(env, ResizeSync));
  exports.Set("resizeAsync", Napi::Function::New(env, ResizeAsync));
  exports.Set("warpAffine", Napi::Function::New(env, WarpAffineSync));
  exports.Set("warpAffineAsync", Napi::Function::New(env, WarpAffineAsync));
  exports.Set("warpPerspective", Napi::Function::New(env, WarpPerspectiveSync));
  exports.Set("warpPerspectiveAsync", Napi::Function::New(env, WarpPerspectiveAsync));
  exports.Set("getRotationMatrix2D", Napi::Function::New(env, GetRotationMatrix2DSync));

  exports.Set("GaussianBlur", Napi::Function::New(env, GaussianBlurSync));
  exports.Set("GaussianBlurAsync", Napi::Function::New(env, GaussianBlurAsync));
  exports.Set("blur", Napi::Function::New(env, BlurSync));
  exports.Set("blurAsync", Napi::Function::New(env, BlurAsync));
  exports.Set("medianBlur", Napi::Function::New(env, MedianBlurSync));
  exports.Set("medianBlurAsync", Napi::Function::New(env, MedianBlurAsync));
  exports.Set("bilateralFilter", Napi::Function::New(env, BilateralFilterSync));
  exports.Set("bilateralFilterAsync", Napi::Function::New(env, BilateralFilterAsync));
  exports.Set("Sobel", Napi::Function::New(env, SobelSync));
  exports.Set("SobelAsync", Napi::Function::New(env, SobelAsync));
  exports.Set("Laplacian", Napi::Function::New(env, LaplacianSync));
  exports.Set("LaplacianAsync", Napi::Function::New(env, LaplacianAsync));
  exports.Set("Canny", Napi::Function::New(env, CannySync));
  exports.Set("CannyAsync", Napi::Function::New(env, CannyAsync));

  exports.Set("threshold", Napi::Function::New(env, ThresholdSync));
  exports.Set("thresholdAsync", Napi::Function::New(env, ThresholdAsync));
  exports.Set("adaptiveThreshold", Napi::Function::New(env, AdaptiveThresholdSync));
  exports.Set("adaptiveThresholdAsync", Napi::Function::New(env, AdaptiveThresholdAsync));
  exports.Set("getStructuringElement", Napi::Function::New(env, GetStructuringElementSync));
  exports.Set("erode", Napi::Function::New(env, ErodeSync));
  exports.Set("erodeAsync", Napi::Function::New(env, ErodeAsync));
  exports.Set("dilate", Napi::Function::New(env, DilateSync));
  exports.Set("dilateAsync", Napi::Function::New(env, DilateAsync));
  exports.Set("morphologyEx", Napi::Function::New(env, MorphologyExSync));
  exports.Set("morphologyExAsync", Napi::Function::New(env, MorphologyExAsync));

  exports.Set("findContours", Napi::Function::New(env, FindContoursSync));
  exports.Set("findContoursAsync", Napi::Function::New(env, FindContoursAsync));
  exports.Set("drawContours", Napi::Function::New(env, DrawContoursSync));
  exports.Set("contourArea", Napi::Function::New(env, ContourAreaSync));
  exports.Set("arcLength", Napi::Function::New(env, ArcLengthSync));
  exports.Set("boundingRect", Napi::Function::New(env, BoundingRectSync));
  exports.Set("approxPolyDP", Napi::Function::New(env, ApproxPolyDPSync));

  exports.Set("line", Napi::Function::New(env, LineSync));
  exports.Set("rectangle", Napi::Function::New(env, RectangleSync));
  exports.Set("circle", Napi::Function::New(env, CircleSync));
  exports.Set("ellipse", Napi::Function::New(env, EllipseSync));
  exports.Set("polylines", Napi::Function::New(env, PolylinesSync));
  exports.Set("putText", Napi::Function::New(env, PutTextSync));

  exports.Set("equalizeHist", Napi::Function::New(env, EqualizeHistSync));
  exports.Set("equalizeHistAsync", Napi::Function::New(env, EqualizeHistAsync));
  exports.Set("calcHist", Napi::Function::New(env, CalcHistSync));
  exports.Set("calcHistAsync", Napi::Function::New(env, CalcHistAsync));
  exports.Set("matchTemplate", Napi::Function::New(env, MatchTemplateSync));
  exports.Set("matchTemplateAsync", Napi::Function::New(env, MatchTemplateAsync));

  exports.Set("remap", Napi::Function::New(env, RemapSync));
  exports.Set("remapAsync", Napi::Function::New(env, RemapAsync));
  exports.Set("getAffineTransform", Napi::Function::New(env, GetAffineTransformSync));
  exports.Set("getPerspectiveTransform", Napi::Function::New(env, GetPerspectiveTransformSync));
  exports.Set("invertAffineTransform", Napi::Function::New(env, InvertAffineTransformSync));
  exports.Set("HoughLines", Napi::Function::New(env, HoughLinesSync));
  exports.Set("HoughLinesP", Napi::Function::New(env, HoughLinesPSync));
  exports.Set("HoughCircles", Napi::Function::New(env, HoughCirclesSync));
  exports.Set("goodFeaturesToTrack", Napi::Function::New(env, GoodFeaturesToTrackSync));
  exports.Set("cornerHarris", Napi::Function::New(env, CornerHarrisSync));
  exports.Set("cornerSubPix", Napi::Function::New(env, CornerSubPixSync));
  exports.Set("distanceTransform", Napi::Function::New(env, DistanceTransformSync));
  exports.Set("connectedComponents", Napi::Function::New(env, ConnectedComponentsSync));
  exports.Set("connectedComponentsWithStats",
              Napi::Function::New(env, ConnectedComponentsWithStatsSync));
  exports.Set("watershed", Napi::Function::New(env, WatershedSync));
  exports.Set("grabCut", Napi::Function::New(env, GrabCutSync));
  exports.Set("moments", Napi::Function::New(env, MomentsSync));
  exports.Set("minAreaRect", Napi::Function::New(env, MinAreaRectSync));
  exports.Set("minEnclosingCircle", Napi::Function::New(env, MinEnclosingCircleSync));
  exports.Set("convexHull", Napi::Function::New(env, ConvexHullSync));
  exports.Set("convexityDefects", Napi::Function::New(env, ConvexityDefectsSync));
  exports.Set("pointPolygonTest", Napi::Function::New(env, PointPolygonTestSync));
  exports.Set("pyrUp", Napi::Function::New(env, PyrUpSync));
  exports.Set("pyrDown", Napi::Function::New(env, PyrDownSync));
  exports.Set("Scharr", Napi::Function::New(env, ScharrSync));
  exports.Set("boxFilter", Napi::Function::New(env, BoxFilterSync));
  exports.Set("filter2D", Napi::Function::New(env, Filter2DSync));
  exports.Set("copyMakeBorder", Napi::Function::New(env, CopyMakeBorderSync));
  exports.Set("applyColorMap", Napi::Function::New(env, ApplyColorMapSync));
}

}  // namespace tayracv
