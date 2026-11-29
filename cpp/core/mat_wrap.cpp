#include "core/mat_wrap.hpp"
#include "common/cv_error.hpp"
#include "common/type_convert.hpp"
#include <cstring>

namespace tayracv {

namespace {

template <typename ElemT>
Napi::Value CopyToTypedArray(Napi::Env env, const cv::Mat& mat) {
  size_t count = mat.empty() ? 0 : mat.total() * static_cast<size_t>(mat.channels());
  auto out = Napi::TypedArrayOf<ElemT>::New(env, count);
  if (count > 0) {
    cv::Mat src = mat.isContinuous() ? mat : mat.clone();
    std::memcpy(out.Data(), src.data, count * sizeof(ElemT));
  }
  return out;
}

template <typename T>
Napi::Value ReadPixel(Napi::Env env, const cv::Mat& mat, int row, int col) {
  const T* ptr = mat.ptr<T>(row) + static_cast<size_t>(col) * mat.channels();
  int ch = mat.channels();
  if (ch == 1) {
    return Napi::Number::New(env, static_cast<double>(ptr[0]));
  }
  Napi::Array arr = Napi::Array::New(env, static_cast<size_t>(ch));
  for (int c = 0; c < ch; ++c) {
    arr.Set(static_cast<uint32_t>(c), Napi::Number::New(env, static_cast<double>(ptr[c])));
  }
  return arr;
}

template <typename T>
void WritePixel(Napi::Env env, cv::Mat& mat, int row, int col, Napi::Value val) {
  T* ptr = mat.ptr<T>(row) + static_cast<size_t>(col) * mat.channels();
  int ch = mat.channels();
  if (val.IsNumber()) {
    T v = static_cast<T>(val.As<Napi::Number>().DoubleValue());
    for (int c = 0; c < ch; ++c) {
      ptr[c] = v;
    }
    return;
  }
  if (val.IsArray()) {
    Napi::Array arr = val.As<Napi::Array>();
    if (static_cast<int>(arr.Length()) != ch) {
      throw Napi::RangeError::New(
          env, "Pixel array length does not match Mat channels");
    }
    for (int c = 0; c < ch; ++c) {
      ptr[c] = static_cast<T>(arr.Get(static_cast<uint32_t>(c)).As<Napi::Number>().DoubleValue());
    }
    return;
  }
  throw Napi::TypeError::New(env, "Expected number or number[] for pixel value");
}

void ValidatePixelCoords(Napi::Env env, const cv::Mat& mat, int row, int col) {
  if (mat.empty()) {
    throw Napi::Error::New(env, "Cannot access pixel of an empty Mat");
  }
  if (row < 0 || row >= mat.rows || col < 0 || col >= mat.cols) {
    throw Napi::RangeError::New(
        env, "Pixel coordinates out of bounds");
  }
}

}  // namespace

Napi::Function MatWrap::Init(Napi::Env env) {
  return DefineClass(
      env,
      "MatWrap",
      {
          StaticMethod("zeros", &MatWrap::Zeros),
          StaticMethod("ones", &MatWrap::Ones),
          StaticMethod("eye", &MatWrap::Eye),
          StaticMethod("fromBuffer", &MatWrap::FromBuffer),

          InstanceAccessor("rows", &MatWrap::GetRows, nullptr),
          InstanceAccessor("cols", &MatWrap::GetCols, nullptr),
          InstanceAccessor("channels", &MatWrap::GetChannels, nullptr),
          InstanceAccessor("type", &MatWrap::GetType, nullptr),
          InstanceAccessor("depth", &MatWrap::GetDepth, nullptr),
          InstanceAccessor("dims", &MatWrap::GetDims, nullptr),
          InstanceAccessor("sizes", &MatWrap::GetSizes, nullptr),
          InstanceAccessor("elemSize", &MatWrap::GetElemSize, nullptr),
          InstanceAccessor("step", &MatWrap::GetStep, nullptr),
          InstanceAccessor("total", &MatWrap::GetTotal, nullptr),
          InstanceAccessor("empty", &MatWrap::GetEmpty, nullptr),
          InstanceAccessor("isContinuous", &MatWrap::GetIsContinuous, nullptr),

          InstanceMethod("toBuffer", &MatWrap::ToBuffer),
          InstanceMethod("toTypedArray", &MatWrap::ToTypedArray),
          InstanceMethod("at", &MatWrap::At),
          InstanceMethod("set", &MatWrap::Set),
          InstanceMethod("roi", &MatWrap::Roi),
          InstanceMethod("clone", &MatWrap::Clone),
          InstanceMethod("copyTo", &MatWrap::CopyTo),
          InstanceMethod("convertTo", &MatWrap::ConvertTo),
          InstanceMethod("reshape", &MatWrap::Reshape),
          InstanceMethod("release", &MatWrap::Release),
      });
}

MatWrap::MatWrap(const Napi::CallbackInfo& info) : Napi::ObjectWrap<MatWrap>(info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  if (info.Length() == 0) {
    return;
  }
  if (info.Length() >= 3 && info[0].IsNumber() && info[1].IsNumber() && info[2].IsNumber()) {
    int rows = info[0].As<Napi::Number>().Int32Value();
    int cols = info[1].As<Napi::Number>().Int32Value();
    int type = info[2].As<Napi::Number>().Int32Value();
    if (info.Length() >= 4 && !info[3].IsUndefined()) {
      cv::Scalar scalar = ToScalar(env, info[3]);
      mat_ = cv::Mat(rows, cols, type, scalar);
    } else {
      mat_ = cv::Mat(rows, cols, type);
    }
    UpdateExternalMemory(env);
    return;
  }
  throw Napi::TypeError::New(
      env, "Expected new MatWrap() or new MatWrap(rows, cols, type, fill?)");
  TAYRACV_CATCH_VOID(env)
}

MatWrap::~MatWrap() {
  if (trackedBytes_ != 0) {
    Napi::MemoryManagement::AdjustExternalMemory(Env(), -trackedBytes_);
    trackedBytes_ = 0;
  }
}

void MatWrap::SetMat(Napi::Env env, const cv::Mat& mat) {
  mat_ = mat;
  UpdateExternalMemory(env);
}

void MatWrap::UpdateExternalMemory(Napi::Env env) {
  int64_t newBytes =
      mat_.empty() ? 0 : static_cast<int64_t>(mat_.total() * mat_.elemSize());
  int64_t delta = newBytes - trackedBytes_;
  if (delta != 0) {
    Napi::MemoryManagement::AdjustExternalMemory(env, delta);
    trackedBytes_ = newBytes;
  }
}

Napi::Value MatWrap::Zeros(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int rows = info[0].As<Napi::Number>().Int32Value();
  int cols = info[1].As<Napi::Number>().Int32Value();
  int type = info[2].As<Napi::Number>().Int32Value();
  return WrapMat(env, cv::Mat::zeros(rows, cols, type));
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::Ones(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int rows = info[0].As<Napi::Number>().Int32Value();
  int cols = info[1].As<Napi::Number>().Int32Value();
  int type = info[2].As<Napi::Number>().Int32Value();
  return WrapMat(env, cv::Mat::ones(rows, cols, type));
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::Eye(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int rows = info[0].As<Napi::Number>().Int32Value();
  int cols = info[1].As<Napi::Number>().Int32Value();
  int type = info[2].As<Napi::Number>().Int32Value();
  return WrapMat(env, cv::Mat::eye(rows, cols, type));
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::FromBuffer(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  if (info.Length() < 4) {
    throw Napi::TypeError::New(
        env, "fromBuffer requires (rows, cols, type, bufferOrTypedArray)");
  }
  int rows = info[0].As<Napi::Number>().Int32Value();
  int cols = info[1].As<Napi::Number>().Int32Value();
  int type = info[2].As<Napi::Number>().Int32Value();
  if (rows < 0 || cols < 0) {
    throw Napi::RangeError::New(env, "rows and cols must be non-negative");
  }

  const uint8_t* srcPtr = nullptr;
  size_t byteLen = 0;

  if (info[3].IsBuffer()) {
    auto buf = info[3].As<Napi::Buffer<uint8_t>>();
    srcPtr = buf.Data();
    byteLen = buf.ByteLength();
  } else if (info[3].IsTypedArray()) {
    auto ta = info[3].As<Napi::TypedArray>();
    srcPtr = static_cast<const uint8_t*>(ta.ArrayBuffer().Data()) + ta.ByteOffset();
    byteLen = ta.ByteLength();
  } else {
    throw Napi::TypeError::New(
        env, "Expected Buffer or TypedArray for Mat.fromBuffer");
  }

  cv::Mat dst(rows, cols, type);
  size_t expected = dst.total() * dst.elemSize();
  if (byteLen != expected) {
    throw Napi::RangeError::New(
        env,
        "Buffer byteLength (" + std::to_string(byteLen) +
            ") does not match expected Mat size (" + std::to_string(expected) + ")");
  }
  if (expected > 0) {
    std::memcpy(dst.data, srcPtr, expected);
  }
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::GetRows(const Napi::CallbackInfo& info) {
  return Napi::Number::New(info.Env(), mat_.rows);
}

Napi::Value MatWrap::GetCols(const Napi::CallbackInfo& info) {
  return Napi::Number::New(info.Env(), mat_.cols);
}

Napi::Value MatWrap::GetChannels(const Napi::CallbackInfo& info) {
  return Napi::Number::New(info.Env(), mat_.channels());
}

Napi::Value MatWrap::GetType(const Napi::CallbackInfo& info) {
  return Napi::Number::New(info.Env(), mat_.type());
}

Napi::Value MatWrap::GetDepth(const Napi::CallbackInfo& info) {
  return Napi::Number::New(info.Env(), mat_.depth());
}

Napi::Value MatWrap::GetDims(const Napi::CallbackInfo& info) {
  return Napi::Number::New(info.Env(), mat_.dims);
}

Napi::Value MatWrap::GetSizes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (mat_.empty()) {
    return Napi::Array::New(env, 0);
  }
  Napi::Array arr = Napi::Array::New(env, static_cast<size_t>(mat_.dims));
  for (int i = 0; i < mat_.dims; ++i) {
    arr.Set(static_cast<uint32_t>(i), Napi::Number::New(env, mat_.size[i]));
  }
  return arr;
}

Napi::Value MatWrap::GetElemSize(const Napi::CallbackInfo& info) {
  return Napi::Number::New(info.Env(), static_cast<double>(mat_.elemSize()));
}

Napi::Value MatWrap::GetStep(const Napi::CallbackInfo& info) {
  double stepVal = mat_.empty() ? 0.0 : static_cast<double>(mat_.step[0]);
  return Napi::Number::New(info.Env(), stepVal);
}

Napi::Value MatWrap::GetTotal(const Napi::CallbackInfo& info) {
  return Napi::Number::New(info.Env(), static_cast<double>(mat_.total()));
}

Napi::Value MatWrap::GetEmpty(const Napi::CallbackInfo& info) {
  return Napi::Boolean::New(info.Env(), mat_.empty());
}

Napi::Value MatWrap::GetIsContinuous(const Napi::CallbackInfo& info) {
  return Napi::Boolean::New(info.Env(), mat_.isContinuous());
}

Napi::Value MatWrap::ToBuffer(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  if (mat_.empty()) {
    return Napi::Buffer<uint8_t>::New(env, 0);
  }
  cv::Mat src = mat_.isContinuous() ? mat_ : mat_.clone();
  size_t bytes = src.total() * src.elemSize();
  return Napi::Buffer<uint8_t>::Copy(env, src.data, bytes);
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::ToTypedArray(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  switch (mat_.depth()) {
    case CV_8U:
      return CopyToTypedArray<uint8_t>(env, mat_);
    case CV_8S:
      return CopyToTypedArray<int8_t>(env, mat_);
    case CV_16U:
      return CopyToTypedArray<uint16_t>(env, mat_);
    case CV_16S:
      return CopyToTypedArray<int16_t>(env, mat_);
    case CV_32S:
      return CopyToTypedArray<int32_t>(env, mat_);
    case CV_32F:
      return CopyToTypedArray<float>(env, mat_);
    case CV_64F:
      return CopyToTypedArray<double>(env, mat_);
    default:
      throw Napi::Error::New(env, "Unsupported Mat depth for toTypedArray()");
  }
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::At(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int row = info[0].As<Napi::Number>().Int32Value();
  int col = info[1].As<Napi::Number>().Int32Value();
  ValidatePixelCoords(env, mat_, row, col);

  switch (mat_.depth()) {
    case CV_8U:
      return ReadPixel<uint8_t>(env, mat_, row, col);
    case CV_8S:
      return ReadPixel<int8_t>(env, mat_, row, col);
    case CV_16U:
      return ReadPixel<uint16_t>(env, mat_, row, col);
    case CV_16S:
      return ReadPixel<int16_t>(env, mat_, row, col);
    case CV_32S:
      return ReadPixel<int32_t>(env, mat_, row, col);
    case CV_32F:
      return ReadPixel<float>(env, mat_, row, col);
    case CV_64F:
      return ReadPixel<double>(env, mat_, row, col);
    default:
      throw Napi::Error::New(env, "Unsupported Mat depth for at()");
  }
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::Set(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int row = info[0].As<Napi::Number>().Int32Value();
  int col = info[1].As<Napi::Number>().Int32Value();
  ValidatePixelCoords(env, mat_, row, col);

  switch (mat_.depth()) {
    case CV_8U:
      WritePixel<uint8_t>(env, mat_, row, col, info[2]);
      break;
    case CV_8S:
      WritePixel<int8_t>(env, mat_, row, col, info[2]);
      break;
    case CV_16U:
      WritePixel<uint16_t>(env, mat_, row, col, info[2]);
      break;
    case CV_16S:
      WritePixel<int16_t>(env, mat_, row, col, info[2]);
      break;
    case CV_32S:
      WritePixel<int32_t>(env, mat_, row, col, info[2]);
      break;
    case CV_32F:
      WritePixel<float>(env, mat_, row, col, info[2]);
      break;
    case CV_64F:
      WritePixel<double>(env, mat_, row, col, info[2]);
      break;
    default:
      throw Napi::Error::New(env, "Unsupported Mat depth for set()");
  }
  return info.This();
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::Roi(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Rect rect = ToRect(env, info[0]);
  return WrapMat(env, mat_(rect));
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::Clone(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return WrapMat(env, mat_.clone());
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::CopyTo(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  if (info.Length() == 0 || info[0].IsUndefined()) {
    return WrapMat(env, mat_.clone());
  }
  cv::Mat& dst = UnwrapMatRef(env, info[0]);
  if (info.Length() >= 2 && !info[1].IsUndefined() && !info[1].IsNull()) {
    cv::Mat mask = UnwrapMat(env, info[1]);
    mat_.copyTo(dst, mask);
  } else {
    mat_.copyTo(dst);
  }
  auto* dstWrap = Napi::ObjectWrap<MatWrap>::Unwrap(info[0].As<Napi::Object>());
  dstWrap->UpdateExternalMemory(env);
  return info[0];
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::ConvertTo(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int rtype = info[0].As<Napi::Number>().Int32Value();
  double alpha = (info.Length() >= 2 && info[1].IsNumber())
                     ? info[1].As<Napi::Number>().DoubleValue()
                     : 1.0;
  double beta = (info.Length() >= 3 && info[2].IsNumber())
                    ? info[2].As<Napi::Number>().DoubleValue()
                    : 0.0;
  cv::Mat dst;
  mat_.convertTo(dst, rtype, alpha, beta);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::Reshape(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int cn = info[0].As<Napi::Number>().Int32Value();
  int rows = (info.Length() >= 2 && info[1].IsNumber())
                 ? info[1].As<Napi::Number>().Int32Value()
                 : 0;
  return WrapMat(env, mat_.reshape(cn, rows));
  TAYRACV_CATCH(env)
}

Napi::Value MatWrap::Release(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  mat_.release();
  UpdateExternalMemory(env);
  return env.Undefined();
  TAYRACV_CATCH(env)
}

}  // namespace tayracv
