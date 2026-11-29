#include "dnn/dnn_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/async_worker.hpp"
#include "common/cv_error.hpp"
#include "common/instance_data.hpp"
#include "common/type_convert.hpp"
#include <opencv2/dnn.hpp>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace tayracv {

namespace {

class NetWrap : public Napi::ObjectWrap<NetWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "Net",
        {
            InstanceMethod("setInput", &NetWrap::SetInput),
            InstanceMethod("forward", &NetWrap::Forward),
            InstanceMethod("forwardAsync", &NetWrap::ForwardAsync),
            InstanceMethod("getLayerNames", &NetWrap::GetLayerNames),
            InstanceMethod("getUnconnectedOutLayers", &NetWrap::GetUnconnectedOutLayers),
            InstanceMethod("getUnconnectedOutLayersNames",
                           &NetWrap::GetUnconnectedOutLayersNames),
            InstanceMethod("setPreferableBackend", &NetWrap::SetPreferableBackend),
            InstanceMethod("setPreferableTarget", &NetWrap::SetPreferableTarget),
            InstanceMethod("empty", &NetWrap::Empty),
            InstanceMethod("dump", &NetWrap::Dump),
        });
  }

  explicit NetWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<NetWrap>(info),
        state_(std::make_shared<State>()) {}

  void SetNet(cv::dnn::Net net) { state_->net = std::move(net); }

 private:
  struct State {
    cv::dnn::Net net;
    std::mutex mtx;
  };
  std::shared_ptr<State> state_;

  Napi::Value SetInput(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat blob = UnwrapMat(env, info[0]);
    std::string name = OptString(info, 1, "");
    double scalefactor = OptDouble(info, 2, 1.0);
    cv::Scalar mean = OptScalar(info, 3, cv::Scalar());
    std::lock_guard<std::mutex> lock(state_->mtx);
    state_->net.setInput(blob, name, scalefactor, mean);
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value Forward(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    if (HasArg(info, 0) && info[0].IsArray()) {
      auto names = ToStringVector(env, info[0]);
      std::vector<cv::Mat> outs;
      state_->net.forward(outs, names);
      return FromMatVector(env, outs);
    }
    std::string outName = OptString(info, 0, "");
    return WrapMat(env, state_->net.forward(outName));
    TAYRACV_CATCH(env)
  }

  Napi::Value ForwardAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto state = state_;
    if (HasArg(info, 0) && info[0].IsArray()) {
      auto names = ToStringVector(env, info[0]);
      return QueueAsync<std::vector<cv::Mat>>(
          env,
          [state, names]() {
            std::vector<cv::Mat> outs;
            std::lock_guard<std::mutex> lock(state->mtx);
            state->net.forward(outs, names);
            return outs;
          },
          [](Napi::Env e, std::vector<cv::Mat>&& outs) {
            return FromMatVector(e, outs);
          });
    }
    std::string outName = OptString(info, 0, "");
    return QueueAsync<cv::Mat>(
        env,
        [state, outName]() {
          std::lock_guard<std::mutex> lock(state->mtx);
          return state->net.forward(outName);
        },
        [](Napi::Env e, cv::Mat&& out) { return WrapMat(e, out); });
    TAYRACV_CATCH(env)
  }

  Napi::Value GetLayerNames(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return FromStringVector(env, state_->net.getLayerNames());
    TAYRACV_CATCH(env)
  }

  Napi::Value GetUnconnectedOutLayers(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return FromIntVector(env, state_->net.getUnconnectedOutLayers());
    TAYRACV_CATCH(env)
  }

  Napi::Value GetUnconnectedOutLayersNames(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return FromStringVector(env, state_->net.getUnconnectedOutLayersNames());
    TAYRACV_CATCH(env)
  }

  Napi::Value SetPreferableBackend(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    state_->net.setPreferableBackend(info[0].As<Napi::Number>().Int32Value());
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetPreferableTarget(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    state_->net.setPreferableTarget(info[0].As<Napi::Number>().Int32Value());
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value Empty(const Napi::CallbackInfo& info) {
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Boolean::New(info.Env(), state_->net.empty());
  }

  Napi::Value Dump(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::String::New(env, state_->net.dump());
    TAYRACV_CATCH(env)
  }
};

Napi::Value WrapNet(Napi::Env env, cv::dnn::Net net) {
  return WrapWith<NetWrap>(env, "Net", [&](NetWrap* w) { w->SetNet(std::move(net)); });
}

std::vector<uchar> ExtractBufferBytes(Napi::Env env, Napi::Value val) {
  if (val.IsBuffer()) {
    auto b = val.As<Napi::Buffer<uchar>>();
    return std::vector<uchar>(b.Data(), b.Data() + b.ByteLength());
  }
  if (val.IsTypedArray()) {
    auto ta = val.As<Napi::TypedArray>();
    auto* p = static_cast<const uchar*>(ta.ArrayBuffer().Data()) + ta.ByteOffset();
    return std::vector<uchar>(p, p + ta.ByteLength());
  }
  throw Napi::TypeError::New(env, "Expected Buffer or TypedArray");
}

Napi::Value BlobFromImageSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  double scalefactor = OptDouble(info, 1, 1.0);
  cv::Size size = OptSize(info, 2, cv::Size());
  cv::Scalar mean = OptScalar(info, 3, cv::Scalar());
  bool swapRB = OptBool(info, 4, false);
  bool crop = OptBool(info, 5, false);
  int ddepth = OptInt(info, 6, CV_32F);
  return WrapMat(env, cv::dnn::blobFromImage(image, scalefactor, size, mean, swapRB,
                                             crop, ddepth));
  TAYRACV_CATCH(env)
}

Napi::Value BlobFromImagesSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto images = ToMatVector(env, info[0]);
  double scalefactor = OptDouble(info, 1, 1.0);
  cv::Size size = OptSize(info, 2, cv::Size());
  cv::Scalar mean = OptScalar(info, 3, cv::Scalar());
  bool swapRB = OptBool(info, 4, false);
  bool crop = OptBool(info, 5, false);
  int ddepth = OptInt(info, 6, CV_32F);
  return WrapMat(env, cv::dnn::blobFromImages(images, scalefactor, size, mean, swapRB,
                                              crop, ddepth));
  TAYRACV_CATCH(env)
}

Napi::Value NmsBoxesSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::vector<cv::Rect2d> bboxes;
  Napi::Array arr = info[0].As<Napi::Array>();
  bboxes.reserve(arr.Length());
  for (uint32_t i = 0; i < arr.Length(); ++i) {
    bboxes.push_back(ToRect2d(env, arr.Get(i)));
  }
  auto scores = ToFloatVector(env, info[1]);
  float scoreThreshold = info[2].As<Napi::Number>().FloatValue();
  float nmsThreshold = info[3].As<Napi::Number>().FloatValue();
  float eta = OptFloat(info, 4, 1.0f);
  int topK = OptInt(info, 5, 0);
  std::vector<int> indices;
  cv::dnn::NMSBoxes(bboxes, scores, scoreThreshold, nmsThreshold, indices, eta, topK);
  return FromIntVector(env, indices);
  TAYRACV_CATCH(env)
}

Napi::Value ReadNetSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return WrapNet(env, cv::dnn::readNet(info[0].As<Napi::String>().Utf8Value(),
                                       OptString(info, 1, ""),
                                       OptString(info, 2, "")));
  TAYRACV_CATCH(env)
}

Napi::Value ReadNetFromOnnxSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  if (info[0].IsString()) {
    return WrapNet(
        env, cv::dnn::readNetFromONNX(info[0].As<Napi::String>().Utf8Value()));
  }
  auto buf = ExtractBufferBytes(env, info[0]);
  return WrapNet(env, cv::dnn::readNetFromONNX(
                          reinterpret_cast<const char*>(buf.data()), buf.size()));
  TAYRACV_CATCH(env)
}

Napi::Value ReadNetFromTensorflowSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return WrapNet(env, cv::dnn::readNetFromTensorflow(
                          info[0].As<Napi::String>().Utf8Value(),
                          OptString(info, 1, "")));
  TAYRACV_CATCH(env)
}

Napi::Value ReadNetFromCaffeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return WrapNet(env, cv::dnn::readNetFromCaffe(
                          info[0].As<Napi::String>().Utf8Value(),
                          OptString(info, 1, "")));
  TAYRACV_CATCH(env)
}

Napi::Value ReadNetFromDarknetSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return WrapNet(env, cv::dnn::readNetFromDarknet(
                          info[0].As<Napi::String>().Utf8Value(),
                          OptString(info, 1, "")));
  TAYRACV_CATCH(env)
}

Napi::Value ReadNetFromTorchSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return WrapNet(env, cv::dnn::readNetFromTorch(
                          info[0].As<Napi::String>().Utf8Value(),
                          OptBool(info, 1, true),
                          OptBool(info, 2, true)));
  TAYRACV_CATCH(env)
}

}  // namespace

void RegisterDnnOps(Napi::Env env, Napi::Object exports) {
  auto* data = GetInstanceData(env);
  Napi::Function netCtor = NetWrap::Init(env);
  data->RegisterCtor("Net", netCtor);

  Napi::Object dnn = Napi::Object::New(env);
  dnn.Set("Net", netCtor);
  dnn.Set("blobFromImage", Napi::Function::New(env, BlobFromImageSync));
  dnn.Set("blobFromImages", Napi::Function::New(env, BlobFromImagesSync));
  dnn.Set("NMSBoxes", Napi::Function::New(env, NmsBoxesSync));
  dnn.Set("readNet", Napi::Function::New(env, ReadNetSync));
  dnn.Set("readNetFromONNX", Napi::Function::New(env, ReadNetFromOnnxSync));
  dnn.Set("readNetFromTensorflow", Napi::Function::New(env, ReadNetFromTensorflowSync));
  dnn.Set("readNetFromCaffe", Napi::Function::New(env, ReadNetFromCaffeSync));
  dnn.Set("readNetFromDarknet", Napi::Function::New(env, ReadNetFromDarknetSync));
  dnn.Set("readNetFromTorch", Napi::Function::New(env, ReadNetFromTorchSync));
  exports.Set("dnn", dnn);
}

}  // namespace tayracv
