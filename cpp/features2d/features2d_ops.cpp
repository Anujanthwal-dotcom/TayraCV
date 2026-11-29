#include "features2d/features2d_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/async_worker.hpp"
#include "common/cv_error.hpp"
#include "common/instance_data.hpp"
#include "common/type_convert.hpp"
#include <opencv2/features2d.hpp>
#include <mutex>
#include <vector>

namespace tayracv {

namespace {

class Feature2DWrap : public Napi::ObjectWrap<Feature2DWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "Feature2D",
        {
            InstanceMethod("detect", &Feature2DWrap::Detect),
            InstanceMethod("detectAsync", &Feature2DWrap::DetectAsync),
            InstanceMethod("compute", &Feature2DWrap::Compute),
            InstanceMethod("computeAsync", &Feature2DWrap::ComputeAsync),
            InstanceMethod("detectAndCompute", &Feature2DWrap::DetectAndCompute),
            InstanceMethod("detectAndComputeAsync", &Feature2DWrap::DetectAndComputeAsync),
            InstanceMethod("descriptorSize", &Feature2DWrap::DescriptorSize),
            InstanceMethod("descriptorType", &Feature2DWrap::DescriptorType),
            InstanceMethod("defaultNorm", &Feature2DWrap::DefaultNorm),
            InstanceMethod("empty", &Feature2DWrap::Empty),
            InstanceMethod("release", &Feature2DWrap::Release),
        });
  }

  explicit Feature2DWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<Feature2DWrap>(info) {}

  void SetPtr(cv::Ptr<cv::Feature2D> ptr) { ptr_ = std::move(ptr); }

 private:
  cv::Ptr<cv::Feature2D> ptr_;
  std::mutex mtx_;

  void EnsureAlive(Napi::Env env) const {
    if (!ptr_) throw Napi::Error::New(env, "Feature2D instance is released");
  }

  Napi::Value Detect(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat image = UnwrapMat(env, info[0]);
    cv::Mat mask = OptMat(info, 1);
    std::vector<cv::KeyPoint> kps;
    ptr_->detect(image, kps, mask);
    return FromKeyPointVector(env, kps);
    TAYRACV_CATCH(env)
  }

  Napi::Value DetectAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat image = UnwrapMat(env, info[0]);
    cv::Mat mask = OptMat(info, 1);
    auto ptr = ptr_;
    return QueueAsync<std::vector<cv::KeyPoint>>(
        env,
        [ptr, image, mask]() {
          std::vector<cv::KeyPoint> kps;
          ptr->detect(image, kps, mask);
          return kps;
        },
        [](Napi::Env e, std::vector<cv::KeyPoint>&& kps) {
          return FromKeyPointVector(e, kps);
        });
    TAYRACV_CATCH(env)
  }

  Napi::Value Compute(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat image = UnwrapMat(env, info[0]);
    auto kps = ToKeyPointVector(env, info[1]);
    cv::Mat descriptors;
    ptr_->compute(image, kps, descriptors);
    return MakeTuple(env, {FromKeyPointVector(env, kps), WrapMat(env, descriptors)});
    TAYRACV_CATCH(env)
  }

  Napi::Value ComputeAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat image = UnwrapMat(env, info[0]);
    auto kps = ToKeyPointVector(env, info[1]);
    auto ptr = ptr_;
    struct Out {
      std::vector<cv::KeyPoint> kps;
      cv::Mat descriptors;
    };
    return QueueAsync<Out>(
        env,
        [ptr, image, kps]() mutable {
          Out out;
          out.kps = std::move(kps);
          ptr->compute(image, out.kps, out.descriptors);
          return out;
        },
        [](Napi::Env e, Out&& out) {
          return MakeTuple(
              e, {FromKeyPointVector(e, out.kps), WrapMat(e, out.descriptors)});
        });
    TAYRACV_CATCH(env)
  }

  Napi::Value DetectAndCompute(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat image = UnwrapMat(env, info[0]);
    cv::Mat mask = OptMat(info, 1);
    std::vector<cv::KeyPoint> kps;
    cv::Mat descriptors;
    ptr_->detectAndCompute(image, mask, kps, descriptors);
    return MakeTuple(env, {FromKeyPointVector(env, kps), WrapMat(env, descriptors)});
    TAYRACV_CATCH(env)
  }

  Napi::Value DetectAndComputeAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat image = UnwrapMat(env, info[0]);
    cv::Mat mask = OptMat(info, 1);
    auto ptr = ptr_;
    struct Out {
      std::vector<cv::KeyPoint> kps;
      cv::Mat descriptors;
    };
    return QueueAsync<Out>(
        env,
        [ptr, image, mask]() {
          Out out;
          ptr->detectAndCompute(image, mask, out.kps, out.descriptors);
          return out;
        },
        [](Napi::Env e, Out&& out) {
          return MakeTuple(
              e, {FromKeyPointVector(e, out.kps), WrapMat(e, out.descriptors)});
        });
    TAYRACV_CATCH(env)
  }

  Napi::Value DescriptorSize(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    return Napi::Number::New(env, ptr_->descriptorSize());
    TAYRACV_CATCH(env)
  }

  Napi::Value DescriptorType(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    return Napi::Number::New(env, ptr_->descriptorType());
    TAYRACV_CATCH(env)
  }

  Napi::Value DefaultNorm(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    return Napi::Number::New(env, ptr_->defaultNorm());
    TAYRACV_CATCH(env)
  }

  Napi::Value Empty(const Napi::CallbackInfo& info) {
    return Napi::Boolean::New(info.Env(), !ptr_ || ptr_->empty());
  }

  Napi::Value Release(const Napi::CallbackInfo& info) {
    ptr_.reset();
    return info.Env().Undefined();
  }
};

Napi::Value WrapFeature2D(Napi::Env env, cv::Ptr<cv::Feature2D> ptr) {
  return WrapWith<Feature2DWrap>(env, "Feature2D", [&](Feature2DWrap* w) {
    w->SetPtr(std::move(ptr));
  });
}

class DescriptorMatcherWrap : public Napi::ObjectWrap<DescriptorMatcherWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "DescriptorMatcher",
        {
            InstanceMethod("match", &DescriptorMatcherWrap::Match),
            InstanceMethod("matchAsync", &DescriptorMatcherWrap::MatchAsync),
            InstanceMethod("knnMatch", &DescriptorMatcherWrap::KnnMatch),
            InstanceMethod("knnMatchAsync", &DescriptorMatcherWrap::KnnMatchAsync),
            InstanceMethod("radiusMatch", &DescriptorMatcherWrap::RadiusMatch),
            InstanceMethod("add", &DescriptorMatcherWrap::Add),
            InstanceMethod("clear", &DescriptorMatcherWrap::Clear),
            InstanceMethod("empty", &DescriptorMatcherWrap::Empty),
            InstanceMethod("release", &DescriptorMatcherWrap::Release),
        });
  }

  explicit DescriptorMatcherWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<DescriptorMatcherWrap>(info) {}

  void SetPtr(cv::Ptr<cv::DescriptorMatcher> ptr) { ptr_ = std::move(ptr); }

 private:
  cv::Ptr<cv::DescriptorMatcher> ptr_;

  void EnsureAlive(Napi::Env env) const {
    if (!ptr_) throw Napi::Error::New(env, "DescriptorMatcher instance is released");
  }

  Napi::Value Match(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat query = UnwrapMat(env, info[0]);
    cv::Mat train = UnwrapMat(env, info[1]);
    cv::Mat mask = OptMat(info, 2);
    std::vector<cv::DMatch> matches;
    ptr_->match(query, train, matches, mask);
    return FromDMatchVector(env, matches);
    TAYRACV_CATCH(env)
  }

  Napi::Value MatchAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat query = UnwrapMat(env, info[0]);
    cv::Mat train = UnwrapMat(env, info[1]);
    cv::Mat mask = OptMat(info, 2);
    auto ptr = ptr_;
    return QueueAsync<std::vector<cv::DMatch>>(
        env,
        [ptr, query, train, mask]() {
          std::vector<cv::DMatch> matches;
          ptr->match(query, train, matches, mask);
          return matches;
        },
        [](Napi::Env e, std::vector<cv::DMatch>&& m) {
          return FromDMatchVector(e, m);
        });
    TAYRACV_CATCH(env)
  }

  Napi::Value KnnMatch(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat query = UnwrapMat(env, info[0]);
    cv::Mat train = UnwrapMat(env, info[1]);
    int k = info[2].As<Napi::Number>().Int32Value();
    cv::Mat mask = OptMat(info, 3);
    bool compactResult = OptBool(info, 4, false);
    std::vector<std::vector<cv::DMatch>> matches;
    ptr_->knnMatch(query, train, matches, k, mask, compactResult);
    return FromDMatchVector2D(env, matches);
    TAYRACV_CATCH(env)
  }

  Napi::Value KnnMatchAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat query = UnwrapMat(env, info[0]);
    cv::Mat train = UnwrapMat(env, info[1]);
    int k = info[2].As<Napi::Number>().Int32Value();
    cv::Mat mask = OptMat(info, 3);
    bool compactResult = OptBool(info, 4, false);
    auto ptr = ptr_;
    return QueueAsync<std::vector<std::vector<cv::DMatch>>>(
        env,
        [ptr, query, train, k, mask, compactResult]() {
          std::vector<std::vector<cv::DMatch>> matches;
          ptr->knnMatch(query, train, matches, k, mask, compactResult);
          return matches;
        },
        [](Napi::Env e, std::vector<std::vector<cv::DMatch>>&& m) {
          return FromDMatchVector2D(e, m);
        });
    TAYRACV_CATCH(env)
  }

  Napi::Value RadiusMatch(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat query = UnwrapMat(env, info[0]);
    cv::Mat train = UnwrapMat(env, info[1]);
    float maxDistance = info[2].As<Napi::Number>().FloatValue();
    cv::Mat mask = OptMat(info, 3);
    bool compactResult = OptBool(info, 4, false);
    std::vector<std::vector<cv::DMatch>> matches;
    ptr_->radiusMatch(query, train, matches, maxDistance, mask, compactResult);
    return FromDMatchVector2D(env, matches);
    TAYRACV_CATCH(env)
  }

  Napi::Value Add(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    ptr_->add(ToMatVector(env, info[0]));
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value Clear(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    ptr_->clear();
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value Empty(const Napi::CallbackInfo& info) {
    return Napi::Boolean::New(info.Env(), !ptr_ || ptr_->empty());
  }

  Napi::Value Release(const Napi::CallbackInfo& info) {
    ptr_.reset();
    return info.Env().Undefined();
  }
};

Napi::Value WrapMatcher(Napi::Env env, cv::Ptr<cv::DescriptorMatcher> ptr) {
  return WrapWith<DescriptorMatcherWrap>(
      env, "DescriptorMatcher", [&](DescriptorMatcherWrap* w) { w->SetPtr(std::move(ptr)); });
}

Napi::Value CreateOrb(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int nfeatures = OptInt(info, 0, 500);
  float scaleFactor = OptFloat(info, 1, 1.2f);
  int nlevels = OptInt(info, 2, 8);
  int edgeThreshold = OptInt(info, 3, 31);
  int firstLevel = OptInt(info, 4, 0);
  int WTA_K = OptInt(info, 5, 2);
  auto scoreType = static_cast<cv::ORB::ScoreType>(OptInt(info, 6, cv::ORB::HARRIS_SCORE));
  int patchSize = OptInt(info, 7, 31);
  int fastThreshold = OptInt(info, 8, 20);
  return WrapFeature2D(
      env, cv::ORB::create(nfeatures, scaleFactor, nlevels, edgeThreshold, firstLevel,
                           WTA_K, scoreType, patchSize, fastThreshold));
  TAYRACV_CATCH(env)
}

Napi::Value CreateSift(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int nfeatures = OptInt(info, 0, 0);
  int nOctaveLayers = OptInt(info, 1, 3);
  double contrastThreshold = OptDouble(info, 2, 0.04);
  double edgeThreshold = OptDouble(info, 3, 10.0);
  double sigma = OptDouble(info, 4, 1.6);
  return WrapFeature2D(
      env, cv::SIFT::create(nfeatures, nOctaveLayers, contrastThreshold, edgeThreshold, sigma));
  TAYRACV_CATCH(env)
}

Napi::Value CreateAkaze(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto descriptorType = static_cast<cv::AKAZE::DescriptorType>(
      OptInt(info, 0, cv::AKAZE::DESCRIPTOR_MLDB));
  int descriptorSize = OptInt(info, 1, 0);
  int descriptorChannels = OptInt(info, 2, 3);
  float threshold = OptFloat(info, 3, 0.001f);
  int nOctaves = OptInt(info, 4, 4);
  int nOctaveLayers = OptInt(info, 5, 4);
  auto diffusivity = static_cast<cv::KAZE::DiffusivityType>(
      OptInt(info, 6, cv::KAZE::DIFF_PM_G2));
  return WrapFeature2D(
      env, cv::AKAZE::create(descriptorType, descriptorSize, descriptorChannels,
                             threshold, nOctaves, nOctaveLayers, diffusivity));
  TAYRACV_CATCH(env)
}

Napi::Value CreateBrisk(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int thresh = OptInt(info, 0, 30);
  int octaves = OptInt(info, 1, 3);
  float patternScale = OptFloat(info, 2, 1.0f);
  return WrapFeature2D(env, cv::BRISK::create(thresh, octaves, patternScale));
  TAYRACV_CATCH(env)
}

Napi::Value CreateFast(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int threshold = OptInt(info, 0, 10);
  bool nonmaxSuppression = OptBool(info, 1, true);
  auto type = static_cast<cv::FastFeatureDetector::DetectorType>(
      OptInt(info, 2, cv::FastFeatureDetector::TYPE_9_16));
  return WrapFeature2D(
      env, cv::FastFeatureDetector::create(threshold, nonmaxSuppression, type));
  TAYRACV_CATCH(env)
}

Napi::Value CreateAgast(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int threshold = OptInt(info, 0, 10);
  bool nonmaxSuppression = OptBool(info, 1, true);
  auto type = static_cast<cv::AgastFeatureDetector::DetectorType>(
      OptInt(info, 2, cv::AgastFeatureDetector::OAST_9_16));
  return WrapFeature2D(
      env, cv::AgastFeatureDetector::create(threshold, nonmaxSuppression, type));
  TAYRACV_CATCH(env)
}

Napi::Value CreateMser(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int delta = OptInt(info, 0, 5);
  int minArea = OptInt(info, 1, 60);
  int maxArea = OptInt(info, 2, 14400);
  return WrapFeature2D(env, cv::MSER::create(delta, minArea, maxArea));
  TAYRACV_CATCH(env)
}

Napi::Value CreateSimpleBlob(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::SimpleBlobDetector::Params params;
  if (HasArg(info, 0) && info[0].IsObject()) {
    Napi::Object o = info[0].As<Napi::Object>();
    if (o.Has("minThreshold")) params.minThreshold = o.Get("minThreshold").As<Napi::Number>().FloatValue();
    if (o.Has("maxThreshold")) params.maxThreshold = o.Get("maxThreshold").As<Napi::Number>().FloatValue();
    if (o.Has("filterByArea")) params.filterByArea = o.Get("filterByArea").As<Napi::Boolean>().Value();
    if (o.Has("minArea")) params.minArea = o.Get("minArea").As<Napi::Number>().FloatValue();
    if (o.Has("maxArea")) params.maxArea = o.Get("maxArea").As<Napi::Number>().FloatValue();
  }
  return WrapFeature2D(env, cv::SimpleBlobDetector::create(params));
  TAYRACV_CATCH(env)
}

Napi::Value CreateBFMatcher(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int normType = OptInt(info, 0, cv::NORM_L2);
  bool crossCheck = OptBool(info, 1, false);
  return WrapMatcher(env, cv::BFMatcher::create(normType, crossCheck));
  TAYRACV_CATCH(env)
}

Napi::Value CreateFlannBasedMatcher(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return WrapMatcher(env, cv::FlannBasedMatcher::create());
  TAYRACV_CATCH(env)
}

Napi::Value DrawKeypointsSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  auto keypoints = ToKeyPointVector(env, info[1]);
  cv::Mat outImage = OptMat(info, 2);
  cv::Scalar color = OptScalar(info, 3, cv::Scalar::all(-1));
  auto flags = static_cast<cv::DrawMatchesFlags>(
      OptInt(info, 4, static_cast<int>(cv::DrawMatchesFlags::DEFAULT)));
  cv::drawKeypoints(image, keypoints, outImage, color, flags);
  return WrapMat(env, outImage);
  TAYRACV_CATCH(env)
}

Napi::Value DrawMatchesSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat img1 = UnwrapMat(env, info[0]);
  auto kp1 = ToKeyPointVector(env, info[1]);
  cv::Mat img2 = UnwrapMat(env, info[2]);
  auto kp2 = ToKeyPointVector(env, info[3]);
  auto matches1to2 = ToDMatchVector(env, info[4]);
  cv::Mat outImg = OptMat(info, 5);
  cv::Scalar matchColor = OptScalar(info, 6, cv::Scalar::all(-1));
  cv::Scalar singlePointColor = OptScalar(info, 7, cv::Scalar::all(-1));
  auto flags = static_cast<cv::DrawMatchesFlags>(
      OptInt(info, 8, static_cast<int>(cv::DrawMatchesFlags::DEFAULT)));
  cv::drawMatches(img1, kp1, img2, kp2, matches1to2, outImg, matchColor,
                  singlePointColor, std::vector<char>(), flags);
  return WrapMat(env, outImg);
  TAYRACV_CATCH(env)
}

Napi::Value DrawMatchesKnnSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat img1 = UnwrapMat(env, info[0]);
  auto kp1 = ToKeyPointVector(env, info[1]);
  cv::Mat img2 = UnwrapMat(env, info[2]);
  auto kp2 = ToKeyPointVector(env, info[3]);
  auto matches1to2 = ToDMatchVector2D(env, info[4]);
  cv::Mat outImg = OptMat(info, 5);
  cv::Scalar matchColor = OptScalar(info, 6, cv::Scalar::all(-1));
  cv::Scalar singlePointColor = OptScalar(info, 7, cv::Scalar::all(-1));
  auto flags = static_cast<cv::DrawMatchesFlags>(
      OptInt(info, 8, static_cast<int>(cv::DrawMatchesFlags::DEFAULT)));
  cv::drawMatches(img1, kp1, img2, kp2, matches1to2, outImg, matchColor,
                  singlePointColor, std::vector<std::vector<char>>(), flags);
  return WrapMat(env, outImg);
  TAYRACV_CATCH(env)
}

}  // namespace

void RegisterFeatures2dOps(Napi::Env env, Napi::Object exports) {
  auto* data = GetInstanceData(env);
  data->RegisterCtor("Feature2D", Feature2DWrap::Init(env));
  data->RegisterCtor("DescriptorMatcher", DescriptorMatcherWrap::Init(env));

  exports.Set("ORB_create", Napi::Function::New(env, CreateOrb));
  exports.Set("SIFT_create", Napi::Function::New(env, CreateSift));
  exports.Set("AKAZE_create", Napi::Function::New(env, CreateAkaze));
  exports.Set("BRISK_create", Napi::Function::New(env, CreateBrisk));
  exports.Set("FastFeatureDetector_create", Napi::Function::New(env, CreateFast));
  exports.Set("AgastFeatureDetector_create", Napi::Function::New(env, CreateAgast));
  exports.Set("MSER_create", Napi::Function::New(env, CreateMser));
  exports.Set("SimpleBlobDetector_create", Napi::Function::New(env, CreateSimpleBlob));
  exports.Set("BFMatcher_create", Napi::Function::New(env, CreateBFMatcher));
  exports.Set("FlannBasedMatcher_create", Napi::Function::New(env, CreateFlannBasedMatcher));

  exports.Set("drawKeypoints", Napi::Function::New(env, DrawKeypointsSync));
  exports.Set("drawMatches", Napi::Function::New(env, DrawMatchesSync));
  exports.Set("drawMatchesKnn", Napi::Function::New(env, DrawMatchesKnnSync));
}

}  // namespace tayracv
