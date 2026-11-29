#include "video/video_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/async_worker.hpp"
#include "common/cv_error.hpp"
#include "common/instance_data.hpp"
#include "common/type_convert.hpp"
#include <opencv2/video.hpp>
#include <memory>
#include <mutex>
#include <vector>

namespace tayracv {

namespace {

class BackgroundSubtractorWrap : public Napi::ObjectWrap<BackgroundSubtractorWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "BackgroundSubtractor",
        {
            InstanceMethod("apply", &BackgroundSubtractorWrap::Apply),
            InstanceMethod("applyAsync", &BackgroundSubtractorWrap::ApplyAsync),
            InstanceMethod("getBackgroundImage",
                           &BackgroundSubtractorWrap::GetBackgroundImage),
            InstanceMethod("release", &BackgroundSubtractorWrap::Release),
        });
  }

  explicit BackgroundSubtractorWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<BackgroundSubtractorWrap>(info),
        state_(std::make_shared<State>()) {}

  void SetPtr(cv::Ptr<cv::BackgroundSubtractor> ptr) { state_->ptr = std::move(ptr); }

 private:
  struct State {
    cv::Ptr<cv::BackgroundSubtractor> ptr;
    std::mutex mtx;
  };
  std::shared_ptr<State> state_;

  Napi::Value Apply(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    if (!state_->ptr) throw Napi::Error::New(env, "BackgroundSubtractor is released");
    cv::Mat image = UnwrapMat(env, info[0]);
    double learningRate = OptDouble(info, 1, -1.0);
    cv::Mat fgmask;
    state_->ptr->apply(image, fgmask, learningRate);
    return WrapMat(env, fgmask);
    TAYRACV_CATCH(env)
  }

  Napi::Value ApplyAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto state = state_;
    {
      std::lock_guard<std::mutex> lock(state->mtx);
      if (!state->ptr) throw Napi::Error::New(env, "BackgroundSubtractor is released");
    }
    cv::Mat image = UnwrapMat(env, info[0]);
    double learningRate = OptDouble(info, 1, -1.0);
    return QueueAsync<cv::Mat>(
        env,
        [state, image, learningRate]() {
          cv::Mat fgmask;
          std::lock_guard<std::mutex> lock(state->mtx);
          if (!state->ptr) throw std::runtime_error("BackgroundSubtractor is released");
          state->ptr->apply(image, fgmask, learningRate);
          return fgmask;
        },
        [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
    TAYRACV_CATCH(env)
  }

  Napi::Value GetBackgroundImage(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    if (!state_->ptr) throw Napi::Error::New(env, "BackgroundSubtractor is released");
    cv::Mat bg;
    state_->ptr->getBackgroundImage(bg);
    return WrapMat(env, bg);
    TAYRACV_CATCH(env)
  }

  Napi::Value Release(const Napi::CallbackInfo& info) {
    std::lock_guard<std::mutex> lock(state_->mtx);
    state_->ptr.reset();
    return info.Env().Undefined();
  }
};

class KalmanFilterWrap : public Napi::ObjectWrap<KalmanFilterWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "KalmanFilter",
        {
            InstanceMethod("predict", &KalmanFilterWrap::Predict),
            InstanceMethod("correct", &KalmanFilterWrap::Correct),
            InstanceAccessor("statePre", &KalmanFilterWrap::GetStatePre,
                             &KalmanFilterWrap::SetStatePre),
            InstanceAccessor("statePost", &KalmanFilterWrap::GetStatePost,
                             &KalmanFilterWrap::SetStatePost),
            InstanceAccessor("transitionMatrix", &KalmanFilterWrap::GetTransitionMatrix,
                             &KalmanFilterWrap::SetTransitionMatrix),
            InstanceAccessor("measurementMatrix", &KalmanFilterWrap::GetMeasurementMatrix,
                             &KalmanFilterWrap::SetMeasurementMatrix),
            InstanceAccessor("processNoiseCov", &KalmanFilterWrap::GetProcessNoiseCov,
                             &KalmanFilterWrap::SetProcessNoiseCov),
            InstanceAccessor("measurementNoiseCov",
                             &KalmanFilterWrap::GetMeasurementNoiseCov,
                             &KalmanFilterWrap::SetMeasurementNoiseCov),
            InstanceAccessor("errorCovPost", &KalmanFilterWrap::GetErrorCovPost,
                             &KalmanFilterWrap::SetErrorCovPost),
        });
  }

  explicit KalmanFilterWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<KalmanFilterWrap>(info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    if (info.Length() >= 2) {
      int dynamParams = info[0].As<Napi::Number>().Int32Value();
      int measureParams = info[1].As<Napi::Number>().Int32Value();
      int controlParams = OptInt(info, 2, 0);
      int type = OptInt(info, 3, CV_32F);
      kf_.init(dynamParams, measureParams, controlParams, type);
    }
    TAYRACV_CATCH_VOID(env)
  }

 private:
  cv::KalmanFilter kf_;

  Napi::Value Predict(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat control = OptMat(info, 0);
    return WrapMat(env, kf_.predict(control));
    TAYRACV_CATCH(env)
  }

  Napi::Value Correct(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat measurement = UnwrapMat(env, info[0]);
    return WrapMat(env, kf_.correct(measurement));
    TAYRACV_CATCH(env)
  }

  Napi::Value GetStatePre(const Napi::CallbackInfo& info) {
    return WrapMat(info.Env(), kf_.statePre);
  }
  void SetStatePre(const Napi::CallbackInfo& info, const Napi::Value& val) {
    kf_.statePre = UnwrapMat(info.Env(), val).clone();
  }
  Napi::Value GetStatePost(const Napi::CallbackInfo& info) {
    return WrapMat(info.Env(), kf_.statePost);
  }
  void SetStatePost(const Napi::CallbackInfo& info, const Napi::Value& val) {
    kf_.statePost = UnwrapMat(info.Env(), val).clone();
  }
  Napi::Value GetTransitionMatrix(const Napi::CallbackInfo& info) {
    return WrapMat(info.Env(), kf_.transitionMatrix);
  }
  void SetTransitionMatrix(const Napi::CallbackInfo& info, const Napi::Value& val) {
    kf_.transitionMatrix = UnwrapMat(info.Env(), val).clone();
  }
  Napi::Value GetMeasurementMatrix(const Napi::CallbackInfo& info) {
    return WrapMat(info.Env(), kf_.measurementMatrix);
  }
  void SetMeasurementMatrix(const Napi::CallbackInfo& info, const Napi::Value& val) {
    kf_.measurementMatrix = UnwrapMat(info.Env(), val).clone();
  }
  Napi::Value GetProcessNoiseCov(const Napi::CallbackInfo& info) {
    return WrapMat(info.Env(), kf_.processNoiseCov);
  }
  void SetProcessNoiseCov(const Napi::CallbackInfo& info, const Napi::Value& val) {
    kf_.processNoiseCov = UnwrapMat(info.Env(), val).clone();
  }
  Napi::Value GetMeasurementNoiseCov(const Napi::CallbackInfo& info) {
    return WrapMat(info.Env(), kf_.measurementNoiseCov);
  }
  void SetMeasurementNoiseCov(const Napi::CallbackInfo& info, const Napi::Value& val) {
    kf_.measurementNoiseCov = UnwrapMat(info.Env(), val).clone();
  }
  Napi::Value GetErrorCovPost(const Napi::CallbackInfo& info) {
    return WrapMat(info.Env(), kf_.errorCovPost);
  }
  void SetErrorCovPost(const Napi::CallbackInfo& info, const Napi::Value& val) {
    kf_.errorCovPost = UnwrapMat(info.Env(), val).clone();
  }
};

class TrackerWrap : public Napi::ObjectWrap<TrackerWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "Tracker",
        {
            InstanceMethod("init", &TrackerWrap::InitTracker),
            InstanceMethod("update", &TrackerWrap::Update),
            InstanceMethod("release", &TrackerWrap::Release),
        });
  }

  explicit TrackerWrap(const Napi::CallbackInfo& info) : Napi::ObjectWrap<TrackerWrap>(info) {}

  void SetPtr(cv::Ptr<cv::Tracker> ptr) { ptr_ = std::move(ptr); }

 private:
  cv::Ptr<cv::Tracker> ptr_;

  Napi::Value InitTracker(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    if (!ptr_) throw Napi::Error::New(env, "Tracker is released");
    ptr_->init(UnwrapMat(env, info[0]), ToRect(env, info[1]));
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value Update(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    if (!ptr_) throw Napi::Error::New(env, "Tracker is released");
    cv::Rect bbox;
    bool ok = ptr_->update(UnwrapMat(env, info[0]), bbox);
    return MakeTuple(env, {Napi::Boolean::New(env, ok), FromRect(env, bbox)});
    TAYRACV_CATCH(env)
  }

  Napi::Value Release(const Napi::CallbackInfo& info) {
    ptr_.reset();
    return info.Env().Undefined();
  }
};

Napi::Value CalcOpticalFlowPyrLKSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat prevImg = UnwrapMat(env, info[0]);
  cv::Mat nextImg = UnwrapMat(env, info[1]);
  auto prevPts = ToPoint2fVector(env, info[2]);
  std::vector<cv::Point2f> nextPts;
  if (HasArg(info, 3)) {
    nextPts = ToPoint2fVector(env, info[3]);
  }
  cv::Size winSize = OptSize(info, 4, cv::Size(21, 21));
  int maxLevel = OptInt(info, 5, 3);
  cv::TermCriteria criteria = OptTermCriteria(
      info, 6, cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01));
  int flags = OptInt(info, 7, 0);
  double minEigThreshold = OptDouble(info, 8, 1e-4);
  std::vector<uchar> status;
  std::vector<float> err;
  cv::calcOpticalFlowPyrLK(prevImg, nextImg, prevPts, nextPts, status, err, winSize,
                           maxLevel, criteria, flags, minEigThreshold);
  Napi::Array stArr = Napi::Array::New(env, status.size());
  for (size_t i = 0; i < status.size(); ++i) {
    stArr.Set(static_cast<uint32_t>(i), Napi::Number::New(env, status[i]));
  }
  return MakeTuple(env, {FromPoint2fVector(env, nextPts), stArr, FromFloatVector(env, err)});
  TAYRACV_CATCH(env)
}

Napi::Value CalcOpticalFlowFarnebackSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat prev = UnwrapMat(env, info[0]);
  cv::Mat next = UnwrapMat(env, info[1]);
  cv::Mat flow = OptMat(info, 2);
  double pyrScale = OptDouble(info, 3, 0.5);
  int levels = OptInt(info, 4, 3);
  int winsize = OptInt(info, 5, 15);
  int iterations = OptInt(info, 6, 3);
  int polyN = OptInt(info, 7, 5);
  double polySigma = OptDouble(info, 8, 1.2);
  int flags = OptInt(info, 9, 0);
  cv::calcOpticalFlowFarneback(prev, next, flow, pyrScale, levels, winsize, iterations,
                               polyN, polySigma, flags);
  return WrapMat(env, flow);
  TAYRACV_CATCH(env)
}

Napi::Value CalcOpticalFlowFarnebackAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat prev = UnwrapMat(env, info[0]);
  cv::Mat next = UnwrapMat(env, info[1]);
  cv::Mat flow = OptMat(info, 2).clone();
  double pyrScale = OptDouble(info, 3, 0.5);
  int levels = OptInt(info, 4, 3);
  int winsize = OptInt(info, 5, 15);
  int iterations = OptInt(info, 6, 3);
  int polyN = OptInt(info, 7, 5);
  double polySigma = OptDouble(info, 8, 1.2);
  int flags = OptInt(info, 9, 0);
  return QueueAsync<cv::Mat>(
      env,
      [prev, next, flow, pyrScale, levels, winsize, iterations, polyN, polySigma, flags]() mutable {
        cv::calcOpticalFlowFarneback(prev, next, flow, pyrScale, levels, winsize,
                                     iterations, polyN, polySigma, flags);
        return flow;
      },
      [](Napi::Env e, cv::Mat&& f) { return WrapMat(e, f); });
  TAYRACV_CATCH(env)
}

Napi::Value FindTransformEccSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat templateImg = UnwrapMat(env, info[0]);
  cv::Mat inputImg = UnwrapMat(env, info[1]);
  cv::Mat warpMatrix = UnwrapMat(env, info[2]).clone();
  int motionType = OptInt(info, 3, cv::MOTION_AFFINE);
  cv::TermCriteria criteria = OptTermCriteria(
      info, 4, cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 50, 0.001));
  cv::Mat inputMask = OptMat(info, 5);
  int gaussFiltSize = OptInt(info, 6, 5);
  double cc = cv::findTransformECC(templateImg, inputImg, warpMatrix, motionType,
                                   criteria, inputMask, gaussFiltSize);
  return MakeTuple(env, {Napi::Number::New(env, cc), WrapMat(env, warpMatrix)});
  TAYRACV_CATCH(env)
}

Napi::Value CamShiftSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat probImage = UnwrapMat(env, info[0]);
  cv::Rect window = ToRect(env, info[1]);
  cv::TermCriteria criteria = ToTermCriteria(env, info[2]);
  cv::RotatedRect rr = cv::CamShift(probImage, window, criteria);
  return MakeTuple(env, {FromRotatedRect(env, rr), FromRect(env, window)});
  TAYRACV_CATCH(env)
}

Napi::Value MeanShiftSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat probImage = UnwrapMat(env, info[0]);
  cv::Rect window = ToRect(env, info[1]);
  cv::TermCriteria criteria = ToTermCriteria(env, info[2]);
  int iters = cv::meanShift(probImage, window, criteria);
  return MakeTuple(env, {Napi::Number::New(env, iters), FromRect(env, window)});
  TAYRACV_CATCH(env)
}

Napi::Value CreateBgSubMOG2(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int history = OptInt(info, 0, 500);
  double varThreshold = OptDouble(info, 1, 16.0);
  bool detectShadows = OptBool(info, 2, true);
  return WrapWith<BackgroundSubtractorWrap>(
      env, "BackgroundSubtractor", [&](BackgroundSubtractorWrap* w) {
        w->SetPtr(cv::createBackgroundSubtractorMOG2(history, varThreshold, detectShadows));
      });
  TAYRACV_CATCH(env)
}

Napi::Value CreateBgSubKNN(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int history = OptInt(info, 0, 500);
  double dist2Threshold = OptDouble(info, 1, 400.0);
  bool detectShadows = OptBool(info, 2, true);
  return WrapWith<BackgroundSubtractorWrap>(
      env, "BackgroundSubtractor", [&](BackgroundSubtractorWrap* w) {
        w->SetPtr(cv::createBackgroundSubtractorKNN(history, dist2Threshold, detectShadows));
      });
  TAYRACV_CATCH(env)
}

Napi::Value CreateTrackerMIL(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return WrapWith<TrackerWrap>(env, "Tracker", [&](TrackerWrap* w) {
    w->SetPtr(cv::TrackerMIL::create());
  });
  TAYRACV_CATCH(env)
}

}  // namespace

void RegisterVideoOps(Napi::Env env, Napi::Object exports) {
  auto* data = GetInstanceData(env);
  data->RegisterCtor("BackgroundSubtractor", BackgroundSubtractorWrap::Init(env));
  Napi::Function kfCtor = KalmanFilterWrap::Init(env);
  data->RegisterCtor("KalmanFilter", kfCtor);
  exports.Set("KalmanFilter", kfCtor);
  data->RegisterCtor("Tracker", TrackerWrap::Init(env));

  exports.Set("calcOpticalFlowPyrLK", Napi::Function::New(env, CalcOpticalFlowPyrLKSync));
  exports.Set("calcOpticalFlowFarneback",
              Napi::Function::New(env, CalcOpticalFlowFarnebackSync));
  exports.Set("calcOpticalFlowFarnebackAsync",
              Napi::Function::New(env, CalcOpticalFlowFarnebackAsync));
  exports.Set("findTransformECC", Napi::Function::New(env, FindTransformEccSync));
  exports.Set("CamShift", Napi::Function::New(env, CamShiftSync));
  exports.Set("meanShift", Napi::Function::New(env, MeanShiftSync));
  exports.Set("createBackgroundSubtractorMOG2",
              Napi::Function::New(env, CreateBgSubMOG2));
  exports.Set("createBackgroundSubtractorKNN",
              Napi::Function::New(env, CreateBgSubKNN));
  exports.Set("TrackerMIL_create", Napi::Function::New(env, CreateTrackerMIL));
}

}  // namespace tayracv
