#include "imgcodecs/imgcodecs_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/async_worker.hpp"
#include "common/cv_error.hpp"
#include "common/type_convert.hpp"
#include <opencv2/imgcodecs.hpp>
#include <cstring>
#include <string>
#include <vector>

namespace tayracv {

namespace {

std::vector<uint8_t> ExtractBytes(Napi::Env env, Napi::Value val) {
  const uint8_t* ptr = nullptr;
  size_t len = 0;
  if (val.IsBuffer()) {
    auto buf = val.As<Napi::Buffer<uint8_t>>();
    ptr = buf.Data();
    len = buf.ByteLength();
  } else if (val.IsTypedArray()) {
    auto ta = val.As<Napi::TypedArray>();
    ptr = static_cast<const uint8_t*>(ta.ArrayBuffer().Data()) + ta.ByteOffset();
    len = ta.ByteLength();
  } else {
    throw Napi::TypeError::New(env, "Expected Buffer or Uint8Array");
  }
  std::vector<uint8_t> out(len);
  if (len > 0) {
    std::memcpy(out.data(), ptr, len);
  }
  return out;
}

Napi::Value WrapOptionalImage(Napi::Env env, const cv::Mat& mat) {
  if (mat.empty()) {
    return env.Null();
  }
  return WrapMat(env, mat);
}

struct ImencodeOut {
  bool ok{false};
  std::vector<uint8_t> bytes;
};

Napi::Value WrapImencode(Napi::Env env, const ImencodeOut& res) {
  Napi::Buffer<uint8_t> buf = res.ok
                                  ? Napi::Buffer<uint8_t>::Copy(env, res.bytes.data(), res.bytes.size())
                                  : Napi::Buffer<uint8_t>::New(env, 0);
  return MakeTuple(env, {Napi::Boolean::New(env, res.ok), buf});
}

Napi::Value ImreadSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::string filename = info[0].As<Napi::String>().Utf8Value();
  int flags = OptInt(info, 1, cv::IMREAD_COLOR);
  return WrapOptionalImage(env, cv::imread(filename, flags));
  TAYRACV_CATCH(env)
}

Napi::Value ImreadAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::string filename = info[0].As<Napi::String>().Utf8Value();
  int flags = OptInt(info, 1, cv::IMREAD_COLOR);
  return QueueAsync<cv::Mat>(
      env,
      [filename, flags]() { return cv::imread(filename, flags); },
      [](Napi::Env e, cv::Mat&& m) { return WrapOptionalImage(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value ImwriteSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::string filename = info[0].As<Napi::String>().Utf8Value();
  cv::Mat img = UnwrapMat(env, info[1]);
  std::vector<int> params = HasArg(info, 2) ? ToIntVector(env, info[2]) : std::vector<int>{};
  return Napi::Boolean::New(env, cv::imwrite(filename, img, params));
  TAYRACV_CATCH(env)
}

Napi::Value ImwriteAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::string filename = info[0].As<Napi::String>().Utf8Value();
  cv::Mat img = UnwrapMat(env, info[1]);
  std::vector<int> params = HasArg(info, 2) ? ToIntVector(env, info[2]) : std::vector<int>{};
  return QueueAsync<bool>(
      env,
      [filename, img, params]() { return cv::imwrite(filename, img, params); },
      [](Napi::Env e, bool&& ok) { return Napi::Boolean::New(e, ok); });
  TAYRACV_CATCH(env)
}

Napi::Value ImdecodeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::vector<uint8_t> buf = ExtractBytes(env, info[0]);
  int flags = OptInt(info, 1, cv::IMREAD_COLOR);
  return WrapOptionalImage(env, cv::imdecode(buf, flags));
  TAYRACV_CATCH(env)
}

Napi::Value ImdecodeAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::vector<uint8_t> buf = ExtractBytes(env, info[0]);
  int flags = OptInt(info, 1, cv::IMREAD_COLOR);
  return QueueAsync<cv::Mat>(
      env,
      [buf = std::move(buf), flags]() { return cv::imdecode(buf, flags); },
      [](Napi::Env e, cv::Mat&& m) { return WrapOptionalImage(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value ImencodeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::string ext = info[0].As<Napi::String>().Utf8Value();
  cv::Mat img = UnwrapMat(env, info[1]);
  std::vector<int> params = HasArg(info, 2) ? ToIntVector(env, info[2]) : std::vector<int>{};
  ImencodeOut res;
  res.ok = cv::imencode(ext, img, res.bytes, params);
  return WrapImencode(env, res);
  TAYRACV_CATCH(env)
}

Napi::Value ImencodeAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::string ext = info[0].As<Napi::String>().Utf8Value();
  cv::Mat img = UnwrapMat(env, info[1]);
  std::vector<int> params = HasArg(info, 2) ? ToIntVector(env, info[2]) : std::vector<int>{};
  return QueueAsync<ImencodeOut>(
      env,
      [ext, img, params]() {
        ImencodeOut res;
        res.ok = cv::imencode(ext, img, res.bytes, params);
        return res;
      },
      [](Napi::Env e, ImencodeOut&& res) { return WrapImencode(e, res); });
  TAYRACV_CATCH(env)
}

Napi::Value HaveImageReaderSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return Napi::Boolean::New(env, cv::haveImageReader(info[0].As<Napi::String>().Utf8Value()));
  TAYRACV_CATCH(env)
}

Napi::Value HaveImageWriterSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return Napi::Boolean::New(env, cv::haveImageWriter(info[0].As<Napi::String>().Utf8Value()));
  TAYRACV_CATCH(env)
}

Napi::Value ImcountSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::string filename = info[0].As<Napi::String>().Utf8Value();
  int flags = OptInt(info, 1, cv::IMREAD_ANYCOLOR);
  return Napi::Number::New(env, static_cast<double>(cv::imcount(filename, flags)));
  TAYRACV_CATCH(env)
}

}  // namespace

void RegisterImgcodecsOps(Napi::Env env, Napi::Object exports) {
  exports.Set("imread", Napi::Function::New(env, ImreadSync));
  exports.Set("imreadAsync", Napi::Function::New(env, ImreadAsync));
  exports.Set("imwrite", Napi::Function::New(env, ImwriteSync));
  exports.Set("imwriteAsync", Napi::Function::New(env, ImwriteAsync));
  exports.Set("imdecode", Napi::Function::New(env, ImdecodeSync));
  exports.Set("imdecodeAsync", Napi::Function::New(env, ImdecodeAsync));
  exports.Set("imencode", Napi::Function::New(env, ImencodeSync));
  exports.Set("imencodeAsync", Napi::Function::New(env, ImencodeAsync));
  exports.Set("haveImageReader", Napi::Function::New(env, HaveImageReaderSync));
  exports.Set("haveImageWriter", Napi::Function::New(env, HaveImageWriterSync));
  exports.Set("imcount", Napi::Function::New(env, ImcountSync));
}

}  // namespace tayracv
