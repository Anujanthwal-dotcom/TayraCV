#include "videoio/videoio_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/async_worker.hpp"
#include "common/cv_error.hpp"
#include "common/instance_data.hpp"
#include "common/type_convert.hpp"
#include <opencv2/videoio.hpp>
#include <memory>
#include <mutex>
#include <string>

namespace tayracv {

namespace {

class VideoCaptureWrap : public Napi::ObjectWrap<VideoCaptureWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "VideoCapture",
        {
            InstanceMethod("open", &VideoCaptureWrap::Open),
            InstanceMethod("isOpened", &VideoCaptureWrap::IsOpened),
            InstanceMethod("grab", &VideoCaptureWrap::Grab),
            InstanceMethod("retrieve", &VideoCaptureWrap::Retrieve),
            InstanceMethod("read", &VideoCaptureWrap::Read),
            InstanceMethod("readAsync", &VideoCaptureWrap::ReadAsync),
            InstanceMethod("get", &VideoCaptureWrap::Get),
            InstanceMethod("set", &VideoCaptureWrap::Set),
            InstanceMethod("getBackendName", &VideoCaptureWrap::GetBackendName),
            InstanceMethod("release", &VideoCaptureWrap::Release),
        });
  }

  explicit VideoCaptureWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<VideoCaptureWrap>(info),
        state_(std::make_shared<State>()) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    if (info.Length() > 0 && !info[0].IsUndefined() && !info[0].IsNull()) {
      OpenInternal(info);
    }
    TAYRACV_CATCH_VOID(env)
  }

 private:
  struct State {
    cv::VideoCapture cap;
    std::mutex mtx;
  };
  std::shared_ptr<State> state_;

  bool OpenInternal(const Napi::CallbackInfo& info) {
    int apiPref = OptInt(info, 1, cv::CAP_ANY);
    if (HasArg(info, 2)) {
      auto params = ToIntVector(info.Env(), info[2]);
      if (info[0].IsNumber()) {
        return state_->cap.open(info[0].As<Napi::Number>().Int32Value(), apiPref, params);
      }
      if (info[0].IsString()) {
        return state_->cap.open(info[0].As<Napi::String>().Utf8Value(), apiPref, params);
      }
    }
    if (info[0].IsNumber()) {
      return state_->cap.open(info[0].As<Napi::Number>().Int32Value(), apiPref);
    }
    if (info[0].IsString()) {
      return state_->cap.open(info[0].As<Napi::String>().Utf8Value(), apiPref);
    }
    throw Napi::TypeError::New(info.Env(), "Expected camera index or video filename");
  }

  Napi::Value Open(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Boolean::New(env, OpenInternal(info));
    TAYRACV_CATCH(env)
  }

  Napi::Value IsOpened(const Napi::CallbackInfo& info) {
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Boolean::New(info.Env(), state_->cap.isOpened());
  }

  Napi::Value Grab(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Boolean::New(env, state_->cap.grab());
    TAYRACV_CATCH(env)
  }

  Napi::Value Retrieve(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    int flag = OptInt(info, 0, 0);
    cv::Mat frame;
    bool ok = false;
    {
      std::lock_guard<std::mutex> lock(state_->mtx);
      ok = state_->cap.retrieve(frame, flag);
    }
    return MakeTuple(
        env, {Napi::Boolean::New(env, ok), ok ? WrapMat(env, frame) : env.Null()});
    TAYRACV_CATCH(env)
  }

  Napi::Value Read(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat frame;
    bool ok = false;
    {
      std::lock_guard<std::mutex> lock(state_->mtx);
      ok = state_->cap.read(frame);
    }
    return MakeTuple(
        env, {Napi::Boolean::New(env, ok), ok ? WrapMat(env, frame) : env.Null()});
    TAYRACV_CATCH(env)
  }

  Napi::Value ReadAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto state = state_;
    struct Out {
      bool ok{false};
      cv::Mat frame;
    };
    return QueueAsync<Out>(
        env,
        [state]() {
          Out out;
          std::lock_guard<std::mutex> lock(state->mtx);
          out.ok = state->cap.read(out.frame);
          return out;
        },
        [](Napi::Env e, Out&& out) {
          return MakeTuple(e, {Napi::Boolean::New(e, out.ok),
                               out.ok ? WrapMat(e, out.frame) : e.Null()});
        });
    TAYRACV_CATCH(env)
  }

  Napi::Value Get(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    int propId = info[0].As<Napi::Number>().Int32Value();
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Number::New(env, state_->cap.get(propId));
    TAYRACV_CATCH(env)
  }

  Napi::Value Set(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    int propId = info[0].As<Napi::Number>().Int32Value();
    double val = info[1].As<Napi::Number>().DoubleValue();
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Boolean::New(env, state_->cap.set(propId, val));
    TAYRACV_CATCH(env)
  }

  Napi::Value GetBackendName(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::String::New(env, state_->cap.getBackendName());
    TAYRACV_CATCH(env)
  }

  Napi::Value Release(const Napi::CallbackInfo& info) {
    std::lock_guard<std::mutex> lock(state_->mtx);
    state_->cap.release();
    return info.Env().Undefined();
  }
};

class VideoWriterWrap : public Napi::ObjectWrap<VideoWriterWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "VideoWriter",
        {
            StaticMethod("fourcc", &VideoWriterWrap::Fourcc),
            InstanceMethod("open", &VideoWriterWrap::Open),
            InstanceMethod("isOpened", &VideoWriterWrap::IsOpened),
            InstanceMethod("write", &VideoWriterWrap::Write),
            InstanceMethod("writeAsync", &VideoWriterWrap::WriteAsync),
            InstanceMethod("get", &VideoWriterWrap::Get),
            InstanceMethod("set", &VideoWriterWrap::Set),
            InstanceMethod("getBackendName", &VideoWriterWrap::GetBackendName),
            InstanceMethod("release", &VideoWriterWrap::Release),
        });
  }

  explicit VideoWriterWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<VideoWriterWrap>(info),
        state_(std::make_shared<State>()) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    if (info.Length() >= 4) {
      OpenInternal(info);
    }
    TAYRACV_CATCH_VOID(env)
  }

 private:
  struct State {
    cv::VideoWriter writer;
    std::mutex mtx;
  };
  std::shared_ptr<State> state_;

  static Napi::Value Fourcc(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::string s = info[0].As<Napi::String>().Utf8Value();
    if (s.size() == 4) {
      return Napi::Number::New(
          env, cv::VideoWriter::fourcc(s[0], s[1], s[2], s[3]));
    }
    if (info.Length() >= 4) {
      std::string s1 = info[0].As<Napi::String>().Utf8Value();
      std::string s2 = info[1].As<Napi::String>().Utf8Value();
      std::string s3 = info[2].As<Napi::String>().Utf8Value();
      std::string s4 = info[3].As<Napi::String>().Utf8Value();
      if (s1.empty() || s2.empty() || s3.empty() || s4.empty()) {
        throw Napi::RangeError::New(env, "fourcc characters cannot be empty");
      }
      return Napi::Number::New(
          env, cv::VideoWriter::fourcc(s1[0], s2[0], s3[0], s4[0]));
    }
    throw Napi::TypeError::New(
        env, "Expected fourcc('MJPG') or fourcc('M','J','P','G')");
    TAYRACV_CATCH(env)
  }

  bool OpenInternal(const Napi::CallbackInfo& info) {
    std::string filename = info[0].As<Napi::String>().Utf8Value();
    int fourcc = info[1].As<Napi::Number>().Int32Value();
    double fps = info[2].As<Napi::Number>().DoubleValue();
    cv::Size frameSize = ToSize(info.Env(), info[3]);
    bool isColor = OptBool(info, 4, true);
    return state_->writer.open(filename, fourcc, fps, frameSize, isColor);
  }

  Napi::Value Open(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Boolean::New(env, OpenInternal(info));
    TAYRACV_CATCH(env)
  }

  Napi::Value IsOpened(const Napi::CallbackInfo& info) {
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Boolean::New(info.Env(), state_->writer.isOpened());
  }

  Napi::Value Write(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat image = UnwrapMat(env, info[0]);
    std::lock_guard<std::mutex> lock(state_->mtx);
    state_->writer.write(image);
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value WriteAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat image = UnwrapMat(env, info[0]);
    auto state = state_;
    return QueueAsyncVoid(env, [state, image]() {
      std::lock_guard<std::mutex> lock(state->mtx);
      state->writer.write(image);
    });
    TAYRACV_CATCH(env)
  }

  Napi::Value Get(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Number::New(
        env, state_->writer.get(info[0].As<Napi::Number>().Int32Value()));
    TAYRACV_CATCH(env)
  }

  Napi::Value Set(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Boolean::New(
        env, state_->writer.set(info[0].As<Napi::Number>().Int32Value(),
                                info[1].As<Napi::Number>().DoubleValue()));
    TAYRACV_CATCH(env)
  }

  Napi::Value GetBackendName(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::String::New(env, state_->writer.getBackendName());
    TAYRACV_CATCH(env)
  }

  Napi::Value Release(const Napi::CallbackInfo& info) {
    std::lock_guard<std::mutex> lock(state_->mtx);
    state_->writer.release();
    return info.Env().Undefined();
  }
};

}  // namespace

void RegisterVideoioOps(Napi::Env env, Napi::Object exports) {
  auto* data = GetInstanceData(env);

  Napi::Function capCtor = VideoCaptureWrap::Init(env);
  data->RegisterCtor("VideoCapture", capCtor);
  exports.Set("VideoCapture", capCtor);

  Napi::Function writerCtor = VideoWriterWrap::Init(env);
  data->RegisterCtor("VideoWriter", writerCtor);
  exports.Set("VideoWriter", writerCtor);
}

}  // namespace tayracv
