#include "photo/photo_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/async_worker.hpp"
#include "common/cv_error.hpp"
#include "common/instance_data.hpp"
#include "common/type_convert.hpp"
#include <opencv2/photo.hpp>

namespace tayracv {

namespace {

class MergeMertensWrap : public Napi::ObjectWrap<MergeMertensWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(env, "MergeMertens",
                       {InstanceMethod("process", &MergeMertensWrap::Process)});
  }

  explicit MergeMertensWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<MergeMertensWrap>(info) {}

  void SetPtr(cv::Ptr<cv::MergeMertens> ptr) { ptr_ = std::move(ptr); }

 private:
  cv::Ptr<cv::MergeMertens> ptr_;

  Napi::Value Process(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto images = ToMatVector(env, info[0]);
    cv::Mat dst;
    ptr_->process(images, dst);
    return WrapMat(env, dst);
    TAYRACV_CATCH(env)
  }
};

class TonemapWrap : public Napi::ObjectWrap<TonemapWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(env, "Tonemap",
                       {InstanceMethod("process", &TonemapWrap::Process)});
  }

  explicit TonemapWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<TonemapWrap>(info) {}

  void SetPtr(cv::Ptr<cv::Tonemap> ptr) { ptr_ = std::move(ptr); }

 private:
  cv::Ptr<cv::Tonemap> ptr_;

  Napi::Value Process(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::Mat src = UnwrapMat(env, info[0]);
    cv::Mat dst;
    ptr_->process(src, dst);
    return WrapMat(env, dst);
    TAYRACV_CATCH(env)
  }
};

Napi::Value InpaintSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = UnwrapMat(env, info[1]);
  double radius = info[2].As<Napi::Number>().DoubleValue();
  int flags = info[3].As<Napi::Number>().Int32Value();
  cv::Mat dst;
  cv::inpaint(src, mask, dst, radius, flags);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value InpaintAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = UnwrapMat(env, info[1]);
  double radius = info[2].As<Napi::Number>().DoubleValue();
  int flags = info[3].As<Napi::Number>().Int32Value();
  return QueueAsync<cv::Mat>(
      env,
      [src, mask, radius, flags]() {
        cv::Mat dst;
        cv::inpaint(src, mask, dst, radius, flags);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value FastNlMeansDenoisingSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  float h = OptFloat(info, 1, 3.0f);
  int templateWindowSize = OptInt(info, 2, 7);
  int searchWindowSize = OptInt(info, 3, 21);
  cv::Mat dst;
  cv::fastNlMeansDenoising(src, dst, h, templateWindowSize, searchWindowSize);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value FastNlMeansDenoisingAsync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  float h = OptFloat(info, 1, 3.0f);
  int templateWindowSize = OptInt(info, 2, 7);
  int searchWindowSize = OptInt(info, 3, 21);
  return QueueAsync<cv::Mat>(
      env,
      [src, h, templateWindowSize, searchWindowSize]() {
        cv::Mat dst;
        cv::fastNlMeansDenoising(src, dst, h, templateWindowSize, searchWindowSize);
        return dst;
      },
      [](Napi::Env e, cv::Mat&& m) { return WrapMat(e, m); });
  TAYRACV_CATCH(env)
}

Napi::Value FastNlMeansDenoisingColoredSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  float h = OptFloat(info, 1, 3.0f);
  float hColor = OptFloat(info, 2, 3.0f);
  int templateWindowSize = OptInt(info, 3, 7);
  int searchWindowSize = OptInt(info, 4, 21);
  cv::Mat dst;
  cv::fastNlMeansDenoisingColored(src, dst, h, hColor, templateWindowSize, searchWindowSize);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value DetailEnhanceSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  float sigmaS = OptFloat(info, 1, 10.0f);
  float sigmaR = OptFloat(info, 2, 0.15f);
  cv::Mat dst;
  cv::detailEnhance(src, dst, sigmaS, sigmaR);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value EdgePreservingFilterSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  int flags = OptInt(info, 1, cv::RECURS_FILTER);
  float sigmaS = OptFloat(info, 2, 60.0f);
  float sigmaR = OptFloat(info, 3, 0.4f);
  cv::Mat dst;
  cv::edgePreservingFilter(src, dst, flags, sigmaS, sigmaR);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value PencilSketchSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  float sigmaS = OptFloat(info, 1, 60.0f);
  float sigmaR = OptFloat(info, 2, 0.07f);
  float shadeFactor = OptFloat(info, 3, 0.02f);
  cv::Mat dst1, dst2;
  cv::pencilSketch(src, dst1, dst2, sigmaS, sigmaR, shadeFactor);
  return MakeTuple(env, {WrapMat(env, dst1), WrapMat(env, dst2)});
  TAYRACV_CATCH(env)
}

Napi::Value StylizationSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  float sigmaS = OptFloat(info, 1, 60.0f);
  float sigmaR = OptFloat(info, 2, 0.45f);
  cv::Mat dst;
  cv::stylization(src, dst, sigmaS, sigmaR);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value SeamlessCloneSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat dst = UnwrapMat(env, info[1]);
  cv::Mat mask = UnwrapMat(env, info[2]);
  cv::Point p = ToPoint(env, info[3]);
  int flags = info[4].As<Napi::Number>().Int32Value();
  cv::Mat blend;
  cv::seamlessClone(src, dst, mask, p, blend, flags);
  return WrapMat(env, blend);
  TAYRACV_CATCH(env)
}

Napi::Value ColorChangeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = UnwrapMat(env, info[1]);
  float redMul = OptFloat(info, 2, 1.0f);
  float greenMul = OptFloat(info, 3, 1.0f);
  float blueMul = OptFloat(info, 4, 1.0f);
  cv::Mat dst;
  cv::colorChange(src, mask, dst, redMul, greenMul, blueMul);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value IlluminationChangeSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = UnwrapMat(env, info[1]);
  float alpha = OptFloat(info, 2, 0.2f);
  float beta = OptFloat(info, 3, 0.4f);
  cv::Mat dst;
  cv::illuminationChange(src, mask, dst, alpha, beta);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value TextureFlatteningSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat mask = UnwrapMat(env, info[1]);
  float lowThreshold = OptFloat(info, 2, 30.0f);
  float highThreshold = OptFloat(info, 3, 45.0f);
  int kernelSize = OptInt(info, 4, 3);
  cv::Mat dst;
  cv::textureFlattening(src, mask, dst, lowThreshold, highThreshold, kernelSize);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value DecolorSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat grayscale, colorBoost;
  cv::decolor(src, grayscale, colorBoost);
  return MakeTuple(env, {WrapMat(env, grayscale), WrapMat(env, colorBoost)});
  TAYRACV_CATCH(env)
}

Napi::Value CreateMergeMertens(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  float contrastWeight = OptFloat(info, 0, 1.0f);
  float saturationWeight = OptFloat(info, 1, 1.0f);
  float exposureWeight = OptFloat(info, 2, 0.0f);
  return WrapWith<MergeMertensWrap>(env, "MergeMertens", [&](MergeMertensWrap* w) {
    w->SetPtr(cv::createMergeMertens(contrastWeight, saturationWeight, exposureWeight));
  });
  TAYRACV_CATCH(env)
}

Napi::Value CreateTonemapDrago(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  float gamma = OptFloat(info, 0, 1.0f);
  float saturation = OptFloat(info, 1, 1.0f);
  float bias = OptFloat(info, 2, 0.85f);
  return WrapWith<TonemapWrap>(env, "Tonemap", [&](TonemapWrap* w) {
    w->SetPtr(cv::createTonemapDrago(gamma, saturation, bias));
  });
  TAYRACV_CATCH(env)
}

Napi::Value CreateTonemapReinhard(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  float gamma = OptFloat(info, 0, 1.0f);
  float intensity = OptFloat(info, 1, 0.0f);
  float lightAdapt = OptFloat(info, 2, 1.0f);
  float colorAdapt = OptFloat(info, 3, 0.0f);
  return WrapWith<TonemapWrap>(env, "Tonemap", [&](TonemapWrap* w) {
    w->SetPtr(cv::createTonemapReinhard(gamma, intensity, lightAdapt, colorAdapt));
  });
  TAYRACV_CATCH(env)
}

}  // namespace

void RegisterPhotoOps(Napi::Env env, Napi::Object exports) {
  auto* data = GetInstanceData(env);
  data->RegisterCtor("MergeMertens", MergeMertensWrap::Init(env));
  data->RegisterCtor("Tonemap", TonemapWrap::Init(env));

  exports.Set("inpaint", Napi::Function::New(env, InpaintSync));
  exports.Set("inpaintAsync", Napi::Function::New(env, InpaintAsync));
  exports.Set("fastNlMeansDenoising", Napi::Function::New(env, FastNlMeansDenoisingSync));
  exports.Set("fastNlMeansDenoisingAsync",
              Napi::Function::New(env, FastNlMeansDenoisingAsync));
  exports.Set("fastNlMeansDenoisingColored",
              Napi::Function::New(env, FastNlMeansDenoisingColoredSync));
  exports.Set("detailEnhance", Napi::Function::New(env, DetailEnhanceSync));
  exports.Set("edgePreservingFilter", Napi::Function::New(env, EdgePreservingFilterSync));
  exports.Set("pencilSketch", Napi::Function::New(env, PencilSketchSync));
  exports.Set("stylization", Napi::Function::New(env, StylizationSync));
  exports.Set("seamlessClone", Napi::Function::New(env, SeamlessCloneSync));
  exports.Set("colorChange", Napi::Function::New(env, ColorChangeSync));
  exports.Set("illuminationChange", Napi::Function::New(env, IlluminationChangeSync));
  exports.Set("textureFlattening", Napi::Function::New(env, TextureFlatteningSync));
  exports.Set("decolor", Napi::Function::New(env, DecolorSync));
  exports.Set("createMergeMertens", Napi::Function::New(env, CreateMergeMertens));
  exports.Set("createTonemapDrago", Napi::Function::New(env, CreateTonemapDrago));
  exports.Set("createTonemapReinhard", Napi::Function::New(env, CreateTonemapReinhard));
}

}  // namespace tayracv
