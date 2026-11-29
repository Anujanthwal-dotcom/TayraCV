#include "objdetect/objdetect_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/async_worker.hpp"
#include "common/cv_error.hpp"
#include "common/instance_data.hpp"
#include "common/type_convert.hpp"
#include <opencv2/objdetect.hpp>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace tayracv {

namespace {

class CascadeClassifierWrap : public Napi::ObjectWrap<CascadeClassifierWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "CascadeClassifier",
        {
            InstanceMethod("load", &CascadeClassifierWrap::Load),
            InstanceMethod("empty", &CascadeClassifierWrap::Empty),
            InstanceMethod("detectMultiScale", &CascadeClassifierWrap::DetectMultiScale),
            InstanceMethod("detectMultiScaleAsync",
                           &CascadeClassifierWrap::DetectMultiScaleAsync),
        });
  }

  explicit CascadeClassifierWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<CascadeClassifierWrap>(info),
        state_(std::make_shared<State>()) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    if (info.Length() > 0 && info[0].IsString()) {
      state_->cc.load(info[0].As<Napi::String>().Utf8Value());
    }
    TAYRACV_CATCH_VOID(env)
  }

 private:
  struct State {
    cv::CascadeClassifier cc;
    std::mutex mtx;
  };
  std::shared_ptr<State> state_;

  Napi::Value Load(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Boolean::New(env, state_->cc.load(info[0].As<Napi::String>().Utf8Value()));
    TAYRACV_CATCH(env)
  }

  Napi::Value Empty(const Napi::CallbackInfo& info) {
    std::lock_guard<std::mutex> lock(state_->mtx);
    return Napi::Boolean::New(info.Env(), state_->cc.empty());
  }

  Napi::Value DetectMultiScale(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat image = UnwrapMat(env, info[0]);
    double scaleFactor = OptDouble(info, 1, 1.1);
    int minNeighbors = OptInt(info, 2, 3);
    int flags = OptInt(info, 3, 0);
    cv::Size minSize = OptSize(info, 4, cv::Size());
    cv::Size maxSize = OptSize(info, 5, cv::Size());
    std::vector<cv::Rect> objects;
    std::lock_guard<std::mutex> lock(state_->mtx);
    state_->cc.detectMultiScale(
        image, objects, scaleFactor, minNeighbors, flags, minSize, maxSize);
    return FromRectVector(env, objects);
    TAYRACV_CATCH(env)
  }

  Napi::Value DetectMultiScaleAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat image = UnwrapMat(env, info[0]);
    double scaleFactor = OptDouble(info, 1, 1.1);
    int minNeighbors = OptInt(info, 2, 3);
    int flags = OptInt(info, 3, 0);
    cv::Size minSize = OptSize(info, 4, cv::Size());
    cv::Size maxSize = OptSize(info, 5, cv::Size());
    auto state = state_;
    return QueueAsync<std::vector<cv::Rect>>(
        env,
        [state, image, scaleFactor, minNeighbors, flags, minSize, maxSize]() {
          std::vector<cv::Rect> objects;
          std::lock_guard<std::mutex> lock(state->mtx);
          state->cc.detectMultiScale(
              image, objects, scaleFactor, minNeighbors, flags, minSize, maxSize);
          return objects;
        },
        [](Napi::Env e, std::vector<cv::Rect>&& r) { return FromRectVector(e, r); });
    TAYRACV_CATCH(env)
  }
};

class HogDescriptorWrap : public Napi::ObjectWrap<HogDescriptorWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "HOGDescriptor",
        {
            StaticMethod("getDefaultPeopleDetector",
                         &HogDescriptorWrap::GetDefaultPeopleDetector),
            StaticMethod("getDaimlerPeopleDetector",
                         &HogDescriptorWrap::GetDaimlerPeopleDetector),
            InstanceMethod("setSVMDetector", &HogDescriptorWrap::SetSVMDetector),
            InstanceMethod("detectMultiScale", &HogDescriptorWrap::DetectMultiScale),
            InstanceMethod("compute", &HogDescriptorWrap::Compute),
        });
  }

  explicit HogDescriptorWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<HogDescriptorWrap>(info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    if (info.Length() >= 4) {
      hog_ = cv::HOGDescriptor(
          ToSize(env, info[0]),
          ToSize(env, info[1]),
          ToSize(env, info[2]),
          ToSize(env, info[3]),
          OptInt(info, 4, 9));
    }
    TAYRACV_CATCH_VOID(env)
  }

 private:
  cv::HOGDescriptor hog_;

  static Napi::Value GetDefaultPeopleDetector(const Napi::CallbackInfo& info) {
    return FromFloatVector(info.Env(), cv::HOGDescriptor::getDefaultPeopleDetector());
  }

  static Napi::Value GetDaimlerPeopleDetector(const Napi::CallbackInfo& info) {
    return FromFloatVector(info.Env(), cv::HOGDescriptor::getDaimlerPeopleDetector());
  }

  Napi::Value SetSVMDetector(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    if (IsMat(env, info[0])) {
      hog_.setSVMDetector(UnwrapMat(env, info[0]));
    } else {
      hog_.setSVMDetector(ToFloatVector(env, info[0]));
    }
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value DetectMultiScale(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat img = UnwrapMat(env, info[0]);
    double hitThreshold = OptDouble(info, 1, 0.0);
    cv::Size winStride = OptSize(info, 2, cv::Size());
    cv::Size padding = OptSize(info, 3, cv::Size());
    double scale = OptDouble(info, 4, 1.05);
    double groupThreshold = OptDouble(info, 5, 2.0);
    bool useMeanshiftGrouping = OptBool(info, 6, false);
    std::vector<cv::Rect> foundLocations;
    std::vector<double> foundWeights;
    hog_.detectMultiScale(img, foundLocations, foundWeights, hitThreshold, winStride,
                          padding, scale, groupThreshold, useMeanshiftGrouping);
    return MakeTuple(
        env, {FromRectVector(env, foundLocations), FromDoubleVector(env, foundWeights)});
    TAYRACV_CATCH(env)
  }

  Napi::Value Compute(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat img = UnwrapMat(env, info[0]);
    cv::Size winStride = OptSize(info, 1, cv::Size());
    cv::Size padding = OptSize(info, 2, cv::Size());
    std::vector<cv::Point> locations =
        HasArg(info, 3) ? ToPointVector(env, info[3]) : std::vector<cv::Point>{};
    std::vector<float> descriptors;
    hog_.compute(img, descriptors, winStride, padding, locations);
    return FromFloatVector(env, descriptors);
    TAYRACV_CATCH(env)
  }
};

class QRCodeDetectorWrap : public Napi::ObjectWrap<QRCodeDetectorWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "QRCodeDetector",
        {
            InstanceMethod("detect", &QRCodeDetectorWrap::Detect),
            InstanceMethod("decode", &QRCodeDetectorWrap::Decode),
            InstanceMethod("detectAndDecode", &QRCodeDetectorWrap::DetectAndDecode),
            InstanceMethod("detectAndDecodeAsync",
                           &QRCodeDetectorWrap::DetectAndDecodeAsync),
            InstanceMethod("detectMulti", &QRCodeDetectorWrap::DetectMulti),
            InstanceMethod("detectAndDecodeMulti",
                           &QRCodeDetectorWrap::DetectAndDecodeMulti),
        });
  }

  explicit QRCodeDetectorWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<QRCodeDetectorWrap>(info) {}

 private:
  cv::QRCodeDetector qr_;

  Napi::Value Detect(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat img = UnwrapMat(env, info[0]);
    cv::Mat points;
    bool ok = qr_.detect(img, points);
    return MakeTuple(env, {Napi::Boolean::New(env, ok),
                           points.empty() ? env.Null() : WrapMat(env, points)});
    TAYRACV_CATCH(env)
  }

  Napi::Value Decode(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat img = UnwrapMat(env, info[0]);
    cv::Mat points = UnwrapMat(env, info[1]);
    cv::Mat straight;
    std::string text = qr_.decode(img, points, straight);
    return MakeTuple(env, {Napi::String::New(env, text),
                           straight.empty() ? env.Null() : WrapMat(env, straight)});
    TAYRACV_CATCH(env)
  }

  Napi::Value DetectAndDecode(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat img = UnwrapMat(env, info[0]);
    cv::Mat points, straight;
    std::string text = qr_.detectAndDecode(img, points, straight);
    return MakeTuple(env, {Napi::String::New(env, text),
                           points.empty() ? env.Null() : WrapMat(env, points),
                           straight.empty() ? env.Null() : WrapMat(env, straight)});
    TAYRACV_CATCH(env)
  }

  Napi::Value DetectAndDecodeAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat img = UnwrapMat(env, info[0]);
    struct Out {
      std::string text;
      cv::Mat points;
      cv::Mat straight;
    };
    return QueueAsync<Out>(
        env,
        [img]() {
          cv::QRCodeDetector qr;
          Out out;
          out.text = qr.detectAndDecode(img, out.points, out.straight);
          return out;
        },
        [](Napi::Env e, Out&& out) {
          return MakeTuple(e, {Napi::String::New(e, out.text),
                               out.points.empty() ? e.Null() : WrapMat(e, out.points),
                               out.straight.empty() ? e.Null() : WrapMat(e, out.straight)});
        });
    TAYRACV_CATCH(env)
  }

  Napi::Value DetectMulti(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat img = UnwrapMat(env, info[0]);
    cv::Mat points;
    bool ok = qr_.detectMulti(img, points);
    return MakeTuple(env, {Napi::Boolean::New(env, ok),
                           points.empty() ? env.Null() : WrapMat(env, points)});
    TAYRACV_CATCH(env)
  }

  Napi::Value DetectAndDecodeMulti(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat img = UnwrapMat(env, info[0]);
    std::vector<std::string> decoded;
    cv::Mat points;
    std::vector<cv::Mat> straight;
    bool ok = qr_.detectAndDecodeMulti(img, decoded, points, straight);
    return MakeTuple(env, {Napi::Boolean::New(env, ok), FromStringVector(env, decoded),
                           points.empty() ? env.Null() : WrapMat(env, points),
                           FromMatVector(env, straight)});
    TAYRACV_CATCH(env)
  }
};

class ArucoDictionaryWrap : public Napi::ObjectWrap<ArucoDictionaryWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "Dictionary",
        {
            InstanceMethod("generateImageMarker", &ArucoDictionaryWrap::GenerateImageMarker),
        });
  }

  explicit ArucoDictionaryWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<ArucoDictionaryWrap>(info) {}

  cv::aruco::Dictionary dict;

 private:
  Napi::Value GenerateImageMarker(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    int id = info[0].As<Napi::Number>().Int32Value();
    int sidePixels = info[1].As<Napi::Number>().Int32Value();
    int borderBits = OptInt(info, 2, 1);
    cv::Mat img;
    dict.generateImageMarker(id, sidePixels, img, borderBits);
    return WrapMat(env, img);
    TAYRACV_CATCH(env)
  }
};

class ArucoDetectorParamsWrap : public Napi::ObjectWrap<ArucoDetectorParamsWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(env, "DetectorParameters", {});
  }

  explicit ArucoDetectorParamsWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<ArucoDetectorParamsWrap>(info) {}

  cv::aruco::DetectorParameters params;
};

class ArucoDetectorWrap : public Napi::ObjectWrap<ArucoDetectorWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "ArucoDetector",
        {
            InstanceMethod("detectMarkers", &ArucoDetectorWrap::DetectMarkers),
            InstanceMethod("detectMarkersAsync", &ArucoDetectorWrap::DetectMarkersAsync),
        });
  }

  explicit ArucoDetectorWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<ArucoDetectorWrap>(info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::aruco::Dictionary dict =
        HasArg(info, 0)
            ? UnwrapClass<ArucoDictionaryWrap>(env, info[0], "ArucoDictionary")->dict
            : cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
    cv::aruco::DetectorParameters params =
        HasArg(info, 1)
            ? UnwrapClass<ArucoDetectorParamsWrap>(env, info[1], "ArucoDetectorParams")
                  ->params
            : cv::aruco::DetectorParameters();
    detector_ = cv::aruco::ArucoDetector(dict, params);
    TAYRACV_CATCH_VOID(env)
  }

 private:
  cv::aruco::ArucoDetector detector_;

  Napi::Value DetectMarkers(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat image = UnwrapMat(env, info[0]);
    std::vector<std::vector<cv::Point2f>> corners, rejected;
    cv::Mat ids;
    detector_.detectMarkers(image, corners, ids, rejected);
    return MakeTuple(env, {FromPoint2fVector2D(env, corners),
                           ids.empty() ? env.Null() : WrapMat(env, ids),
                           FromPoint2fVector2D(env, rejected)});
    TAYRACV_CATCH(env)
  }

  Napi::Value DetectMarkersAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat image = UnwrapMat(env, info[0]);
    auto detector = detector_;
    struct Out {
      std::vector<std::vector<cv::Point2f>> corners;
      cv::Mat ids;
      std::vector<std::vector<cv::Point2f>> rejected;
    };
    return QueueAsync<Out>(
        env,
        [detector, image]() {
          Out out;
          detector.detectMarkers(image, out.corners, out.ids, out.rejected);
          return out;
        },
        [](Napi::Env e, Out&& out) {
          return MakeTuple(e, {FromPoint2fVector2D(e, out.corners),
                               out.ids.empty() ? e.Null() : WrapMat(e, out.ids),
                               FromPoint2fVector2D(e, out.rejected)});
        });
    TAYRACV_CATCH(env)
  }
};

Napi::Value GroupRectanglesSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto rects = ToRectVector(env, info[0]);
  int groupThreshold = info[1].As<Napi::Number>().Int32Value();
  double eps = OptDouble(info, 2, 0.2);
  std::vector<int> weights;
  cv::groupRectangles(rects, weights, groupThreshold, eps);
  return MakeTuple(env, {FromRectVector(env, rects), FromIntVector(env, weights)});
  TAYRACV_CATCH(env)
}

Napi::Value GetPredefinedDictionarySync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int dictId = info[0].As<Napi::Number>().Int32Value();
  return WrapWith<ArucoDictionaryWrap>(env, "ArucoDictionary", [&](ArucoDictionaryWrap* w) {
    w->dict = cv::aruco::getPredefinedDictionary(dictId);
  });
  TAYRACV_CATCH(env)
}

Napi::Value GenerateImageMarkerSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto* dictWrap = UnwrapClass<ArucoDictionaryWrap>(env, info[0], "ArucoDictionary");
  int id = info[1].As<Napi::Number>().Int32Value();
  int sidePixels = info[2].As<Napi::Number>().Int32Value();
  int borderBits = OptInt(info, 3, 1);
  cv::Mat img;
  cv::aruco::generateImageMarker(dictWrap->dict, id, sidePixels, img, borderBits);
  return WrapMat(env, img);
  TAYRACV_CATCH(env)
}

Napi::Value DrawDetectedMarkersSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat& image = UnwrapMatRef(env, info[0]);
  auto corners = ToPoint2fVector2D(env, info[1]);
  cv::Mat ids = OptMat(info, 2);
  cv::Scalar borderColor = OptScalar(info, 3, cv::Scalar(0, 255, 0));
  cv::aruco::drawDetectedMarkers(image, corners, ids, borderColor);
  return info[0];
  TAYRACV_CATCH(env)
}

}  // namespace

void RegisterObjdetectOps(Napi::Env env, Napi::Object exports) {
  auto* data = GetInstanceData(env);

  Napi::Function ccCtor = CascadeClassifierWrap::Init(env);
  data->RegisterCtor("CascadeClassifier", ccCtor);
  exports.Set("CascadeClassifier", ccCtor);

  Napi::Function hogCtor = HogDescriptorWrap::Init(env);
  data->RegisterCtor("HOGDescriptor", hogCtor);
  exports.Set("HOGDescriptor", hogCtor);

  Napi::Function qrCtor = QRCodeDetectorWrap::Init(env);
  data->RegisterCtor("QRCodeDetector", qrCtor);
  exports.Set("QRCodeDetector", qrCtor);

  exports.Set("groupRectangles", Napi::Function::New(env, GroupRectanglesSync));

  Napi::Function dictCtor = ArucoDictionaryWrap::Init(env);
  data->RegisterCtor("ArucoDictionary", dictCtor);
  Napi::Function paramsCtor = ArucoDetectorParamsWrap::Init(env);
  data->RegisterCtor("ArucoDetectorParams", paramsCtor);
  Napi::Function arucoDetCtor = ArucoDetectorWrap::Init(env);
  data->RegisterCtor("ArucoDetector", arucoDetCtor);

  Napi::Object aruco = Napi::Object::New(env);
  aruco.Set("Dictionary", dictCtor);
  aruco.Set("DetectorParameters", paramsCtor);
  aruco.Set("ArucoDetector", arucoDetCtor);
  aruco.Set("getPredefinedDictionary",
            Napi::Function::New(env, GetPredefinedDictionarySync));
  aruco.Set("generateImageMarker", Napi::Function::New(env, GenerateImageMarkerSync));
  aruco.Set("drawDetectedMarkers", Napi::Function::New(env, DrawDetectedMarkersSync));
  exports.Set("aruco", aruco);
}

}  // namespace tayracv
