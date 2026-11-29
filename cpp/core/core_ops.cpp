#include "core/core_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/async_worker.hpp"
#include "common/cv_error.hpp"
#include "common/type_convert.hpp"
#include <variant>
#include <vector>

namespace tayracv {

namespace {

using MatOrScalar = std::variant<cv::Mat, cv::Scalar>;

MatOrScalar UnwrapMatOrScalar(Napi::Env env, Napi::Value val) {
  if (IsMat(env, val)) {
    return UnwrapMat(env, val);
  }
  return ToScalar(env, val);
}

enum class BinaryOpKind {
  Add,
  Subtract,
  Multiply,
  Divide,
  BitwiseAnd,
  BitwiseOr,
  BitwiseXor,
};

cv::Mat RunBinaryOp(BinaryOpKind kind,
                    const cv::Mat& src1,
                    const MatOrScalar& src2,
                    const cv::Mat& mask,
                    int dtype,
                    double scale = 1.0) {
  cv::Mat dst;
  auto apply = [&](const auto& rhs) {
    switch (kind) {
      case BinaryOpKind::Add:
        cv::add(src1, rhs, dst, mask, dtype);
        break;
      case BinaryOpKind::Subtract:
        cv::subtract(src1, rhs, dst, mask, dtype);
        break;
      case BinaryOpKind::Multiply:
        cv::multiply(src1, rhs, dst, scale, dtype);
        break;
      case BinaryOpKind::Divide:
        cv::divide(src1, rhs, dst, scale, dtype);
        break;
      case BinaryOpKind::BitwiseAnd:
        cv::bitwise_and(src1, rhs, dst, mask);
        break;
      case BinaryOpKind::BitwiseOr:
        cv::bitwise_or(src1, rhs, dst, mask);
        break;
      case BinaryOpKind::BitwiseXor:
        cv::bitwise_xor(src1, rhs, dst, mask);
        break;
    }
  };
  std::visit(apply, src2);
  return dst;
}

template <BinaryOpKind Kind, bool HasScale = false>
Napi::Value BinaryOpSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  MatOrScalar src2 = UnwrapMatOrScalar(env, info[1]);
  if constexpr (HasScale) {
    double scale = OptDouble(info, 2, 1.0);
    int dtype = OptInt(info, 3, -1);
    return WrapMat(env, RunBinaryOp(Kind, src1, src2, cv::Mat(), dtype, scale));
  } else {
    cv::Mat mask = OptMat(info, 2);
    int dtype = OptInt(info, 3, -1);
    return WrapMat(env, RunBinaryOp(Kind, src1, src2, mask, dtype));
  }
  TAYRACV_CATCH(env)
}

template <BinaryOpKind Kind, bool HasScale = false>
Napi::Value BinaryOpAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  MatOrScalar src2 = UnwrapMatOrScalar(env, info[1]);
  if constexpr (HasScale) {
    double scale = OptDouble(info, 2, 1.0);
    int dtype = OptInt(info, 3, -1);
    return QueueAsync<cv::Mat>(
        env,
        [src1, src2, scale, dtype]() {
          return RunBinaryOp(Kind, src1, src2, cv::Mat(), dtype, scale);
        },
        [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  } else {
    cv::Mat mask = OptMat(info, 2);
    int dtype = OptInt(info, 3, -1);
    return QueueAsync<cv::Mat>(
        env,
        [src1, src2, mask, dtype]() {
          return RunBinaryOp(Kind, src1, src2, mask, dtype);
        },
        [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  }
  TAYRACV_CATCH(env)
}

Napi::Value SplitSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  std::vector<cv::Mat> channels;
  cv::split(src, channels);
  return FromMatVector(env, channels);
  TAYRACV_CATCH(env)
}

Napi::Value SplitAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  return QueueAsync<std::vector<cv::Mat>>(
      env,
      [src]() {
        std::vector<cv::Mat> channels;
        cv::split(src, channels);
        return channels;
      },
      [](Napi::Env e, std::vector<cv::Mat>&& ch) { return FromMatVector(e, ch); });
  TAYRACV_CATCH(env)
}

Napi::Value MergeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::vector<cv::Mat> mats = ToMatVector(env, info[0]);
  cv::Mat dst;
  cv::merge(mats, dst);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value MergeAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::vector<cv::Mat> mats = ToMatVector(env, info[0]);
  return QueueAsync<cv::Mat>(
      env,
      [mats]() {
        cv::Mat dst;
        cv::merge(mats, dst);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  TAYRACV_CATCH(env)
}

Napi::Value HconcatSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::vector<cv::Mat> mats = ToMatVector(env, info[0]);
  cv::Mat dst;
  cv::hconcat(mats, dst);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value HconcatAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::vector<cv::Mat> mats = ToMatVector(env, info[0]);
  return QueueAsync<cv::Mat>(
      env,
      [mats]() {
        cv::Mat dst;
        cv::hconcat(mats, dst);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  TAYRACV_CATCH(env)
}

Napi::Value VconcatSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::vector<cv::Mat> mats = ToMatVector(env, info[0]);
  cv::Mat dst;
  cv::vconcat(mats, dst);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value VconcatAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::vector<cv::Mat> mats = ToMatVector(env, info[0]);
  return QueueAsync<cv::Mat>(
      env,
      [mats]() {
        cv::Mat dst;
        cv::vconcat(mats, dst);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  TAYRACV_CATCH(env)
}

Napi::Value FlipSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int flipCode = info[1].As<Napi::Number>().Int32Value();
  cv::Mat dst;
  cv::flip(src, dst, flipCode);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value FlipAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int flipCode = info[1].As<Napi::Number>().Int32Value();
  return QueueAsync<cv::Mat>(
      env,
      [src, flipCode]() {
        cv::Mat dst;
        cv::flip(src, dst, flipCode);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  TAYRACV_CATCH(env)
}

Napi::Value RotateSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int rotateCode = info[1].As<Napi::Number>().Int32Value();
  cv::Mat dst;
  cv::rotate(src, dst, rotateCode);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value RotateAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int rotateCode = info[1].As<Napi::Number>().Int32Value();
  return QueueAsync<cv::Mat>(
      env,
      [src, rotateCode]() {
        cv::Mat dst;
        cv::rotate(src, dst, rotateCode);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  TAYRACV_CATCH(env)
}

Napi::Value TransposeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat dst;
  cv::transpose(src, dst);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value TransposeAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  return QueueAsync<cv::Mat>(
      env,
      [src]() {
        cv::Mat dst;
        cv::transpose(src, dst);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  TAYRACV_CATCH(env)
}

Napi::Value AddWeightedSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  double alpha = info[1].As<Napi::Number>().DoubleValue();
  cv::Mat src2 = UnwrapMat(env, info[2]);
  double beta = info[3].As<Napi::Number>().DoubleValue();
  double gamma = info[4].As<Napi::Number>().DoubleValue();
  int dtype = OptInt(info, 5, -1);
  cv::Mat dst;
  cv::addWeighted(src1, alpha, src2, beta, gamma, dst, dtype);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value AddWeightedAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  double alpha = info[1].As<Napi::Number>().DoubleValue();
  cv::Mat src2 = UnwrapMat(env, info[2]);
  double beta = info[3].As<Napi::Number>().DoubleValue();
  double gamma = info[4].As<Napi::Number>().DoubleValue();
  int dtype = OptInt(info, 5, -1);
  return QueueAsync<cv::Mat>(
      env,
      [src1, alpha, src2, beta, gamma, dtype]() {
        cv::Mat dst;
        cv::addWeighted(src1, alpha, src2, beta, gamma, dst, dtype);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  TAYRACV_CATCH(env)
}

Napi::Value AbsdiffSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  MatOrScalar src2 = UnwrapMatOrScalar(env, info[1]);
  cv::Mat dst;
  std::visit([&](const auto& rhs) { cv::absdiff(src1, rhs, dst); }, src2);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value AbsdiffAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  MatOrScalar src2 = UnwrapMatOrScalar(env, info[1]);
  return QueueAsync<cv::Mat>(
      env,
      [src1, src2]() {
        cv::Mat dst;
        std::visit([&](const auto& rhs) { cv::absdiff(src1, rhs, dst); }, src2);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  TAYRACV_CATCH(env)
}

Napi::Value BitwiseNotSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = OptMat(info, 1);
  cv::Mat dst;
  cv::bitwise_not(src, dst, mask);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value BitwiseNotAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = OptMat(info, 1);
  return QueueAsync<cv::Mat>(
      env,
      [src, mask]() {
        cv::Mat dst;
        cv::bitwise_not(src, dst, mask);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  TAYRACV_CATCH(env)
}

struct MinMaxLocResult {
  double minVal{0};
  double maxVal{0};
  cv::Point minLoc;
  cv::Point maxLoc;
};

Napi::Value ToJsMinMaxLocTuple(Napi::Env env, const MinMaxLocResult& r) {
  return MakeTuple(env, {
                            Napi::Number::New(env, r.minVal),
                            Napi::Number::New(env, r.maxVal),
                            FromPoint(env, r.minLoc),
                            FromPoint(env, r.maxLoc),
                        });
}

Napi::Value MinMaxLocSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = OptMat(info, 1);
  MinMaxLocResult r;
  cv::minMaxLoc(src, &r.minVal, &r.maxVal, &r.minLoc, &r.maxLoc, mask);
  return ToJsMinMaxLocTuple(env, r);
  TAYRACV_CATCH(env)
}

Napi::Value MinMaxLocAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = OptMat(info, 1);
  return QueueAsync<MinMaxLocResult>(
      env,
      [src, mask]() {
        MinMaxLocResult r;
        cv::minMaxLoc(src, &r.minVal, &r.maxVal, &r.minLoc, &r.maxLoc, mask);
        return r;
      },
      [](Napi::Env e, MinMaxLocResult&& r) { return ToJsMinMaxLocTuple(e, r); });
  TAYRACV_CATCH(env)
}

Napi::Value MeanSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = OptMat(info, 1);
  return FromScalar(env, cv::mean(src, mask), 4);
  TAYRACV_CATCH(env)
}

Napi::Value MeanAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = OptMat(info, 1);
  return QueueAsync<cv::Scalar>(
      env,
      [src, mask]() { return cv::mean(src, mask); },
      [](Napi::Env e, cv::Scalar&& s) { return FromScalar(e, s, 4); });
  TAYRACV_CATCH(env)
}

struct MeanStdDevResult {
  cv::Scalar mean;
  cv::Scalar stddev;
};

Napi::Value ToJsMeanStdDevTuple(Napi::Env env, const MeanStdDevResult& r) {
  return MakeTuple(env, {FromScalar(env, r.mean, 4), FromScalar(env, r.stddev, 4)});
}

Napi::Value MeanStdDevSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = OptMat(info, 1);
  MeanStdDevResult r;
  cv::meanStdDev(src, r.mean, r.stddev, mask);
  return ToJsMeanStdDevTuple(env, r);
  TAYRACV_CATCH(env)
}

Napi::Value MeanStdDevAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = OptMat(info, 1);
  return QueueAsync<MeanStdDevResult>(
      env,
      [src, mask]() {
        MeanStdDevResult r;
        cv::meanStdDev(src, r.mean, r.stddev, mask);
        return r;
      },
      [](Napi::Env e, MeanStdDevResult&& r) { return ToJsMeanStdDevTuple(e, r); });
  TAYRACV_CATCH(env)
}

Napi::Value NormSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  bool hasSrc2 = info.Length() >= 2 && IsMat(env, info[1]);
  if (hasSrc2) {
    cv::Mat src2 = UnwrapMat(env, info[1]);
    int normType = OptInt(info, 2, cv::NORM_L2);
    cv::Mat mask = OptMat(info, 3);
    return Napi::Number::New(env, cv::norm(src1, src2, normType, mask));
  }
  int normType = OptInt(info, 1, cv::NORM_L2);
  cv::Mat mask = OptMat(info, 2);
  return Napi::Number::New(env, cv::norm(src1, normType, mask));
  TAYRACV_CATCH(env)
}

Napi::Value NormAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  bool hasSrc2 = info.Length() >= 2 && IsMat(env, info[1]);
  if (hasSrc2) {
    cv::Mat src2 = UnwrapMat(env, info[1]);
    int normType = OptInt(info, 2, cv::NORM_L2);
    cv::Mat mask = OptMat(info, 3);
    return QueueAsync<double>(
        env,
        [src1, src2, normType, mask]() { return cv::norm(src1, src2, normType, mask); },
        [](Napi::Env e, double&& val) { return Napi::Number::New(e, val); });
  }
  int normType = OptInt(info, 1, cv::NORM_L2);
  cv::Mat mask = OptMat(info, 2);
  return QueueAsync<double>(
      env,
      [src1, normType, mask]() { return cv::norm(src1, normType, mask); },
      [](Napi::Env e, double&& val) { return Napi::Number::New(e, val); });
  TAYRACV_CATCH(env)
}

Napi::Value CountNonZeroSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  return Napi::Number::New(env, cv::countNonZero(src));
  TAYRACV_CATCH(env)
}

Napi::Value CountNonZeroAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  return QueueAsync<int>(
      env,
      [src]() { return cv::countNonZero(src); },
      [](Napi::Env e, int&& count) { return Napi::Number::New(e, count); });
  TAYRACV_CATCH(env)
}

// --- Additional Core Python-Parity Functions ---

Napi::Value NormalizeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  double alpha = OptDouble(info, 1, 1.0);
  double beta = OptDouble(info, 2, 0.0);
  int normType = OptInt(info, 3, cv::NORM_L2);
  int dtype = OptInt(info, 4, -1);
  cv::Mat mask = OptMat(info, 5);
  cv::Mat dst;
  cv::normalize(src, dst, alpha, beta, normType, dtype, mask);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value NormalizeAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  double alpha = OptDouble(info, 1, 1.0);
  double beta = OptDouble(info, 2, 0.0);
  int normType = OptInt(info, 3, cv::NORM_L2);
  int dtype = OptInt(info, 4, -1);
  cv::Mat mask = OptMat(info, 5);
  return QueueAsync<cv::Mat>(
      env,
      [src, alpha, beta, normType, dtype, mask]() {
        cv::Mat dst;
        cv::normalize(src, dst, alpha, beta, normType, dtype, mask);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
  TAYRACV_CATCH(env)
}

Napi::Value ConvertScaleAbsSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  double alpha = OptDouble(info, 1, 1.0);
  double beta = OptDouble(info, 2, 0.0);
  cv::Mat dst;
  cv::convertScaleAbs(src, dst, alpha, beta);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value InRangeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  MatOrScalar lower = UnwrapMatOrScalar(env, info[1]);
  MatOrScalar upper = UnwrapMatOrScalar(env, info[2]);
  cv::Mat dst;
  std::visit(
      [&](const auto& lo, const auto& hi) { cv::inRange(src, lo, hi, dst); },
      lower,
      upper);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value LutSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat lut = UnwrapMat(env, info[1]);
  cv::Mat dst;
  cv::LUT(src, lut, dst);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value MinSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  MatOrScalar src2 = UnwrapMatOrScalar(env, info[1]);
  cv::Mat dst;
  std::visit([&](const auto& rhs) { cv::min(src1, rhs, dst); }, src2);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value MaxSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  MatOrScalar src2 = UnwrapMatOrScalar(env, info[1]);
  cv::Mat dst;
  std::visit([&](const auto& rhs) { cv::max(src1, rhs, dst); }, src2);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value CompareSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  MatOrScalar src2 = UnwrapMatOrScalar(env, info[1]);
  int cmpop = info[2].As<Napi::Number>().Int32Value();
  cv::Mat dst;
  std::visit([&](const auto& rhs) { cv::compare(src1, rhs, dst, cmpop); }, src2);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value ReduceSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int dim = info[1].As<Napi::Number>().Int32Value();
  int rtype = info[2].As<Napi::Number>().Int32Value();
  int dtype = OptInt(info, 3, -1);
  cv::Mat dst;
  cv::reduce(src, dst, dim, rtype, dtype);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value GemmSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  cv::Mat src2 = UnwrapMat(env, info[1]);
  double alpha = info[2].As<Napi::Number>().DoubleValue();
  cv::Mat src3 = OptMat(info, 3);
  double beta = OptDouble(info, 4, 0.0);
  int flags = OptInt(info, 5, 0);
  cv::Mat dst;
  cv::gemm(src1, src2, alpha, src3, beta, dst, flags);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value SolveSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src1 = UnwrapMat(env, info[0]);
  cv::Mat src2 = UnwrapMat(env, info[1]);
  int flags = OptInt(info, 2, cv::DECOMP_LU);
  cv::Mat dst;
  bool ok = cv::solve(src1, src2, dst, flags);
  return MakeTuple(env, {Napi::Boolean::New(env, ok), WrapMat(env, dst)});
  TAYRACV_CATCH(env)
}

Napi::Value InvertSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int flags = OptInt(info, 1, cv::DECOMP_LU);
  cv::Mat dst;
  double det = cv::invert(src, dst, flags);
  return MakeTuple(env, {Napi::Number::New(env, det), WrapMat(env, dst)});
  TAYRACV_CATCH(env)
}

Napi::Value EigenSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat eigenvalues, eigenvectors;
  bool ok = cv::eigen(src, eigenvalues, eigenvectors);
  return MakeTuple(
      env,
      {Napi::Boolean::New(env, ok), WrapMat(env, eigenvalues), WrapMat(env, eigenvectors)});
  TAYRACV_CATCH(env)
}

Napi::Value SvdecompSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int flags = OptInt(info, 1, 0);
  cv::Mat w, u, vt;
  cv::SVDecomp(src, w, u, vt, flags);
  return MakeTuple(env, {WrapMat(env, w), WrapMat(env, u), WrapMat(env, vt)});
  TAYRACV_CATCH(env)
}

Napi::Value DeterminantSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return Napi::Number::New(env, cv::determinant(UnwrapMat(env, info[0])));
  TAYRACV_CATCH(env)
}

Napi::Value TraceSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return FromScalar(env, cv::trace(UnwrapMat(env, info[0])), 4);
  TAYRACV_CATCH(env)
}

struct KmeansOut {
  double compactness{0};
  cv::Mat labels;
  cv::Mat centers;
};

Napi::Value KmeansSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat data = UnwrapMat(env, info[0]);
  int K = info[1].As<Napi::Number>().Int32Value();
  cv::Mat bestLabels = OptMat(info, 2);
  cv::TermCriteria criteria = ToTermCriteria(env, info[3]);
  int attempts = info[4].As<Napi::Number>().Int32Value();
  int flags = info[5].As<Napi::Number>().Int32Value();
  cv::Mat centers;
  double compactness = cv::kmeans(data, K, bestLabels, criteria, attempts, flags, centers);
  return MakeTuple(env,
                   {Napi::Number::New(env, compactness),
                    WrapMat(env, bestLabels),
                    WrapMat(env, centers)});
  TAYRACV_CATCH(env)
}

Napi::Value KmeansAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat data = UnwrapMat(env, info[0]);
  int K = info[1].As<Napi::Number>().Int32Value();
  cv::Mat bestLabels = OptMat(info, 2).clone();
  cv::TermCriteria criteria = ToTermCriteria(env, info[3]);
  int attempts = info[4].As<Napi::Number>().Int32Value();
  int flags = info[5].As<Napi::Number>().Int32Value();
  return QueueAsync<KmeansOut>(
      env,
      [data, K, bestLabels, criteria, attempts, flags]() mutable {
        KmeansOut out;
        out.labels = bestLabels;
        out.compactness =
            cv::kmeans(data, K, out.labels, criteria, attempts, flags, out.centers);
        return out;
      },
      [](Napi::Env e, KmeansOut&& out) {
        return MakeTuple(e,
                         {Napi::Number::New(e, out.compactness),
                          WrapMat(e, out.labels),
                          WrapMat(e, out.centers)});
      });
  TAYRACV_CATCH(env)
}

Napi::Value PcaComputeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat data = UnwrapMat(env, info[0]);
  cv::Mat mean = OptMat(info, 1);
  int maxComponents = OptInt(info, 2, 0);
  cv::Mat eigenvectors;
  cv::PCACompute(data, mean, eigenvectors, maxComponents);
  return MakeTuple(env, {WrapMat(env, mean), WrapMat(env, eigenvectors)});
  TAYRACV_CATCH(env)
}

Napi::Value RanduSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat& dst = UnwrapMatRef(env, info[0]);
  MatOrScalar low = UnwrapMatOrScalar(env, info[1]);
  MatOrScalar high = UnwrapMatOrScalar(env, info[2]);
  std::visit([&](const auto& lo, const auto& hi) { cv::randu(dst, lo, hi); }, low, high);
  return info[0];
  TAYRACV_CATCH(env)
}

Napi::Value RandnSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat& dst = UnwrapMatRef(env, info[0]);
  MatOrScalar mean = UnwrapMatOrScalar(env, info[1]);
  MatOrScalar stddev = UnwrapMatOrScalar(env, info[2]);
  std::visit([&](const auto& m, const auto& s) { cv::randn(dst, m, s); }, mean, stddev);
  return info[0];
  TAYRACV_CATCH(env)
}

Napi::Value SetRngSeedSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::setRNGSeed(info[0].As<Napi::Number>().Int32Value());
  return env.Undefined();
  TAYRACV_CATCH(env)
}

}  // namespace

void RegisterCoreOps(Napi::Env env, Napi::Object exports) {
  exports.Set("split", Napi::Function::New(env, SplitSync));
  exports.Set("splitAsync", Napi::Function::New(env, SplitAsync));
  exports.Set("merge", Napi::Function::New(env, MergeSync));
  exports.Set("mergeAsync", Napi::Function::New(env, MergeAsync));
  exports.Set("hconcat", Napi::Function::New(env, HconcatSync));
  exports.Set("hconcatAsync", Napi::Function::New(env, HconcatAsync));
  exports.Set("vconcat", Napi::Function::New(env, VconcatSync));
  exports.Set("vconcatAsync", Napi::Function::New(env, VconcatAsync));
  exports.Set("flip", Napi::Function::New(env, FlipSync));
  exports.Set("flipAsync", Napi::Function::New(env, FlipAsync));
  exports.Set("rotate", Napi::Function::New(env, RotateSync));
  exports.Set("rotateAsync", Napi::Function::New(env, RotateAsync));
  exports.Set("transpose", Napi::Function::New(env, TransposeSync));
  exports.Set("transposeAsync", Napi::Function::New(env, TransposeAsync));

  exports.Set("add", Napi::Function::New(env, BinaryOpSync<BinaryOpKind::Add>));
  exports.Set("addAsync", Napi::Function::New(env, BinaryOpAsync<BinaryOpKind::Add>));
  exports.Set("subtract", Napi::Function::New(env, BinaryOpSync<BinaryOpKind::Subtract>));
  exports.Set("subtractAsync", Napi::Function::New(env, BinaryOpAsync<BinaryOpKind::Subtract>));
  exports.Set("multiply", Napi::Function::New(env, BinaryOpSync<BinaryOpKind::Multiply, true>));
  exports.Set("multiplyAsync", Napi::Function::New(env, BinaryOpAsync<BinaryOpKind::Multiply, true>));
  exports.Set("divide", Napi::Function::New(env, BinaryOpSync<BinaryOpKind::Divide, true>));
  exports.Set("divideAsync", Napi::Function::New(env, BinaryOpAsync<BinaryOpKind::Divide, true>));

  exports.Set("addWeighted", Napi::Function::New(env, AddWeightedSync));
  exports.Set("addWeightedAsync", Napi::Function::New(env, AddWeightedAsync));
  exports.Set("absdiff", Napi::Function::New(env, AbsdiffSync));
  exports.Set("absdiffAsync", Napi::Function::New(env, AbsdiffAsync));

  exports.Set("bitwiseAnd", Napi::Function::New(env, BinaryOpSync<BinaryOpKind::BitwiseAnd>));
  exports.Set("bitwiseAndAsync", Napi::Function::New(env, BinaryOpAsync<BinaryOpKind::BitwiseAnd>));
  exports.Set("bitwiseOr", Napi::Function::New(env, BinaryOpSync<BinaryOpKind::BitwiseOr>));
  exports.Set("bitwiseOrAsync", Napi::Function::New(env, BinaryOpAsync<BinaryOpKind::BitwiseOr>));
  exports.Set("bitwiseXor", Napi::Function::New(env, BinaryOpSync<BinaryOpKind::BitwiseXor>));
  exports.Set("bitwiseXorAsync", Napi::Function::New(env, BinaryOpAsync<BinaryOpKind::BitwiseXor>));
  exports.Set("bitwiseNot", Napi::Function::New(env, BitwiseNotSync));
  exports.Set("bitwiseNotAsync", Napi::Function::New(env, BitwiseNotAsync));

  exports.Set("minMaxLoc", Napi::Function::New(env, MinMaxLocSync));
  exports.Set("minMaxLocAsync", Napi::Function::New(env, MinMaxLocAsync));
  exports.Set("mean", Napi::Function::New(env, MeanSync));
  exports.Set("meanAsync", Napi::Function::New(env, MeanAsync));
  exports.Set("meanStdDev", Napi::Function::New(env, MeanStdDevSync));
  exports.Set("meanStdDevAsync", Napi::Function::New(env, MeanStdDevAsync));
  exports.Set("norm", Napi::Function::New(env, NormSync));
  exports.Set("normAsync", Napi::Function::New(env, NormAsync));
  exports.Set("countNonZero", Napi::Function::New(env, CountNonZeroSync));
  exports.Set("countNonZeroAsync", Napi::Function::New(env, CountNonZeroAsync));

  exports.Set("normalize", Napi::Function::New(env, NormalizeSync));
  exports.Set("normalizeAsync", Napi::Function::New(env, NormalizeAsync));
  exports.Set("convertScaleAbs", Napi::Function::New(env, ConvertScaleAbsSync));
  exports.Set("inRange", Napi::Function::New(env, InRangeSync));
  exports.Set("LUT", Napi::Function::New(env, LutSync));
  exports.Set("min", Napi::Function::New(env, MinSync));
  exports.Set("max", Napi::Function::New(env, MaxSync));
  exports.Set("compare", Napi::Function::New(env, CompareSync));
  exports.Set("reduce", Napi::Function::New(env, ReduceSync));
  exports.Set("gemm", Napi::Function::New(env, GemmSync));
  exports.Set("solve", Napi::Function::New(env, SolveSync));
  exports.Set("invert", Napi::Function::New(env, InvertSync));
  exports.Set("eigen", Napi::Function::New(env, EigenSync));
  exports.Set("SVDecomp", Napi::Function::New(env, SvdecompSync));
  exports.Set("determinant", Napi::Function::New(env, DeterminantSync));
  exports.Set("trace", Napi::Function::New(env, TraceSync));
  exports.Set("kmeans", Napi::Function::New(env, KmeansSync));
  exports.Set("kmeansAsync", Napi::Function::New(env, KmeansAsync));
  exports.Set("PCACompute", Napi::Function::New(env, PcaComputeSync));
  exports.Set("randu", Napi::Function::New(env, RanduSync));
  exports.Set("randn", Napi::Function::New(env, RandnSync));
  exports.Set("setRNGSeed", Napi::Function::New(env, SetRngSeedSync));
}

}  // namespace tayracv
