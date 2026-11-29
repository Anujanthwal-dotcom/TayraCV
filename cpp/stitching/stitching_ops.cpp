#include "stitching/stitching_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/async_worker.hpp"
#include "common/cv_error.hpp"
#include "common/instance_data.hpp"
#include "common/type_convert.hpp"
#include <opencv2/stitching.hpp>
#include <memory>
#include <mutex>

namespace tayracv {

namespace {

class StitcherWrap : public Napi::ObjectWrap<StitcherWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "Stitcher",
        {
            InstanceMethod("stitch", &StitcherWrap::Stitch),
            InstanceMethod("stitchAsync", &StitcherWrap::StitchAsync),
            InstanceMethod("release", &StitcherWrap::Release),
        });
  }

  explicit StitcherWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<StitcherWrap>(info),
        state_(std::make_shared<State>()) {}

  void SetPtr(cv::Ptr<cv::Stitcher> ptr) { state_->ptr = std::move(ptr); }

 private:
  struct State {
    cv::Ptr<cv::Stitcher> ptr;
    std::mutex mtx;
  };
  std::shared_ptr<State> state_;

  Napi::Value Stitch(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    if (!state_->ptr) throw Napi::Error::New(env, "Stitcher is released");
    auto images = ToMatVector(env, info[0]);
    cv::Mat pano;
    cv::Stitcher::Status status = state_->ptr->stitch(images, pano);
    return MakeTuple(env, {Napi::Number::New(env, static_cast<int>(status)),
                           pano.empty() ? env.Null() : WrapMat(env, pano)});
    TAYRACV_CATCH(env)
  }

  Napi::Value StitchAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto state = state_;
    {
      std::lock_guard<std::mutex> lock(state->mtx);
      if (!state->ptr) throw Napi::Error::New(env, "Stitcher is released");
    }
    auto images = ToMatVector(env, info[0]);
    struct Out {
      int status{0};
      cv::Mat pano;
    };
    return QueueAsync<Out>(
        env,
        [state, images]() {
          Out out;
          std::lock_guard<std::mutex> lock(state->mtx);
          if (!state->ptr) throw std::runtime_error("Stitcher is released");
          out.status = static_cast<int>(state->ptr->stitch(images, out.pano));
          return out;
        },
        [](Napi::Env e, Out&& out) {
          return MakeTuple(e, {Napi::Number::New(e, out.status),
                               out.pano.empty() ? e.Null() : WrapMat(e, out.pano)});
        });
    TAYRACV_CATCH(env)
  }

  Napi::Value Release(const Napi::CallbackInfo& info) {
    std::lock_guard<std::mutex> lock(state_->mtx);
    state_->ptr.reset();
    return info.Env().Undefined();
  }
};

Napi::Value CreateStitcher(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto mode = static_cast<cv::Stitcher::Mode>(OptInt(info, 0, cv::Stitcher::PANORAMA));
  return WrapWith<StitcherWrap>(env, "Stitcher", [&](StitcherWrap* w) {
    w->SetPtr(cv::Stitcher::create(mode));
  });
  TAYRACV_CATCH(env)
}

}  // namespace

void RegisterStitchingOps(Napi::Env env, Napi::Object exports) {
  auto* data = GetInstanceData(env);
  data->RegisterCtor("Stitcher", StitcherWrap::Init(env));
  exports.Set("Stitcher_create", Napi::Function::New(env, CreateStitcher));
}

}  // namespace tayracv
