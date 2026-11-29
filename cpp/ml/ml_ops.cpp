#include "ml/ml_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/cv_error.hpp"
#include "common/instance_data.hpp"
#include "common/type_convert.hpp"
#include <opencv2/ml.hpp>
#include <string>

namespace tayracv {

namespace {

class StatModelWrap : public Napi::ObjectWrap<StatModelWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "StatModel",
        {
            InstanceMethod("train", &StatModelWrap::Train),
            InstanceMethod("predict", &StatModelWrap::Predict),
            InstanceMethod("findNearest", &StatModelWrap::FindNearest),
            InstanceMethod("isTrained", &StatModelWrap::IsTrained),
            InstanceMethod("isClassifier", &StatModelWrap::IsClassifier),
            InstanceMethod("getVarCount", &StatModelWrap::GetVarCount),
            InstanceMethod("save", &StatModelWrap::Save),
            InstanceMethod("empty", &StatModelWrap::Empty),
            // SVM config helpers
            InstanceMethod("setType", &StatModelWrap::SetType),
            InstanceMethod("setKernel", &StatModelWrap::SetKernel),
            InstanceMethod("setC", &StatModelWrap::SetC),
            InstanceMethod("setGamma", &StatModelWrap::SetGamma),
            InstanceMethod("setTermCriteria", &StatModelWrap::SetTermCriteria),
            // KNearest config helpers
            InstanceMethod("setDefaultK", &StatModelWrap::SetDefaultK),
            InstanceMethod("setIsClassifier", &StatModelWrap::SetIsClassifier),
            // RTrees / DTrees config helpers
            InstanceMethod("setMaxDepth", &StatModelWrap::SetMaxDepth),
            InstanceMethod("setMinSampleCount", &StatModelWrap::SetMinSampleCount),
            // ANN_MLP config helpers
            InstanceMethod("setLayerSizes", &StatModelWrap::SetLayerSizes),
            InstanceMethod("setActivationFunction", &StatModelWrap::SetActivationFunction),
            InstanceMethod("setTrainMethod", &StatModelWrap::SetTrainMethod),
        });
  }

  explicit StatModelWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<StatModelWrap>(info) {}

  void SetPtr(cv::Ptr<cv::ml::StatModel> ptr) { ptr_ = std::move(ptr); }

 private:
  cv::Ptr<cv::ml::StatModel> ptr_;

  void EnsureAlive(Napi::Env env) const {
    if (!ptr_) throw Napi::Error::New(env, "StatModel instance is empty/released");
  }

  Napi::Value Train(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat samples = UnwrapMat(env, info[0]);
    int layout = info[1].As<Napi::Number>().Int32Value();
    cv::Mat responses = UnwrapMat(env, info[2]);
    return Napi::Boolean::New(env, ptr_->train(samples, layout, responses));
    TAYRACV_CATCH(env)
  }

  Napi::Value Predict(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    cv::Mat samples = UnwrapMat(env, info[0]);
    int flags = OptInt(info, 1, 0);
    cv::Mat results;
    float retval = ptr_->predict(samples, results, flags);
    return MakeTuple(env, {Napi::Number::New(env, retval), WrapMat(env, results)});
    TAYRACV_CATCH(env)
  }

  Napi::Value FindNearest(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto knn = ptr_.dynamicCast<cv::ml::KNearest>();
    if (!knn) throw Napi::TypeError::New(env, "findNearest is only valid on KNearest");
    cv::Mat samples = UnwrapMat(env, info[0]);
    int k = info[1].As<Napi::Number>().Int32Value();
    cv::Mat results, neighborResponses, dist;
    float retval = knn->findNearest(samples, k, results, neighborResponses, dist);
    return MakeTuple(env, {Napi::Number::New(env, retval), WrapMat(env, results),
                           WrapMat(env, neighborResponses), WrapMat(env, dist)});
    TAYRACV_CATCH(env)
  }

  Napi::Value IsTrained(const Napi::CallbackInfo& info) {
    EnsureAlive(info.Env());
    return Napi::Boolean::New(info.Env(), ptr_->isTrained());
  }

  Napi::Value IsClassifier(const Napi::CallbackInfo& info) {
    EnsureAlive(info.Env());
    return Napi::Boolean::New(info.Env(), ptr_->isClassifier());
  }

  Napi::Value GetVarCount(const Napi::CallbackInfo& info) {
    EnsureAlive(info.Env());
    return Napi::Number::New(info.Env(), ptr_->getVarCount());
  }

  Napi::Value Save(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    EnsureAlive(env);
    ptr_->save(info[0].As<Napi::String>().Utf8Value());
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value Empty(const Napi::CallbackInfo& info) {
    return Napi::Boolean::New(info.Env(), !ptr_ || ptr_->empty());
  }

  Napi::Value SetType(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto svm = ptr_.dynamicCast<cv::ml::SVM>();
    if (!svm) throw Napi::TypeError::New(env, "setType requires SVM");
    svm->setType(info[0].As<Napi::Number>().Int32Value());
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetKernel(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto svm = ptr_.dynamicCast<cv::ml::SVM>();
    if (!svm) throw Napi::TypeError::New(env, "setKernel requires SVM");
    svm->setKernel(info[0].As<Napi::Number>().Int32Value());
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetC(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto svm = ptr_.dynamicCast<cv::ml::SVM>();
    if (!svm) throw Napi::TypeError::New(env, "setC requires SVM");
    svm->setC(info[0].As<Napi::Number>().DoubleValue());
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetGamma(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto svm = ptr_.dynamicCast<cv::ml::SVM>();
    if (!svm) throw Napi::TypeError::New(env, "setGamma requires SVM");
    svm->setGamma(info[0].As<Napi::Number>().DoubleValue());
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetTermCriteria(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    cv::TermCriteria tc = ToTermCriteria(env, info[0]);
    if (auto svm = ptr_.dynamicCast<cv::ml::SVM>()) {
      svm->setTermCriteria(tc);
    } else if (auto rt = ptr_.dynamicCast<cv::ml::RTrees>()) {
      rt->setTermCriteria(tc);
    } else if (auto ann = ptr_.dynamicCast<cv::ml::ANN_MLP>()) {
      ann->setTermCriteria(tc);
    } else if (auto em = ptr_.dynamicCast<cv::ml::EM>()) {
      em->setTermCriteria(tc);
    } else {
      throw Napi::TypeError::New(env, "setTermCriteria not supported on this StatModel");
    }
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetDefaultK(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto knn = ptr_.dynamicCast<cv::ml::KNearest>();
    if (!knn) throw Napi::TypeError::New(env, "setDefaultK requires KNearest");
    knn->setDefaultK(info[0].As<Napi::Number>().Int32Value());
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetIsClassifier(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto knn = ptr_.dynamicCast<cv::ml::KNearest>();
    if (!knn) throw Napi::TypeError::New(env, "setIsClassifier requires KNearest");
    knn->setIsClassifier(info[0].As<Napi::Boolean>().Value());
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetMaxDepth(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto dt = ptr_.dynamicCast<cv::ml::DTrees>();
    if (!dt) throw Napi::TypeError::New(env, "setMaxDepth requires DTrees/RTrees/Boost");
    dt->setMaxDepth(info[0].As<Napi::Number>().Int32Value());
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetMinSampleCount(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto dt = ptr_.dynamicCast<cv::ml::DTrees>();
    if (!dt) throw Napi::TypeError::New(env, "setMinSampleCount requires DTrees/RTrees/Boost");
    dt->setMinSampleCount(info[0].As<Napi::Number>().Int32Value());
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetLayerSizes(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto ann = ptr_.dynamicCast<cv::ml::ANN_MLP>();
    if (!ann) throw Napi::TypeError::New(env, "setLayerSizes requires ANN_MLP");
    if (IsMat(env, info[0])) {
      ann->setLayerSizes(UnwrapMat(env, info[0]));
    } else {
      ann->setLayerSizes(ToIntVector(env, info[0]));
    }
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetActivationFunction(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto ann = ptr_.dynamicCast<cv::ml::ANN_MLP>();
    if (!ann) throw Napi::TypeError::New(env, "setActivationFunction requires ANN_MLP");
    ann->setActivationFunction(info[0].As<Napi::Number>().Int32Value(),
                               OptDouble(info, 1, 0.0),
                               OptDouble(info, 2, 0.0));
    return env.Undefined();
    TAYRACV_CATCH(env)
  }

  Napi::Value SetTrainMethod(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto ann = ptr_.dynamicCast<cv::ml::ANN_MLP>();
    if (!ann) throw Napi::TypeError::New(env, "setTrainMethod requires ANN_MLP");
    ann->setTrainMethod(info[0].As<Napi::Number>().Int32Value(),
                        OptDouble(info, 1, 0.0),
                        OptDouble(info, 2, 0.0));
    return env.Undefined();
    TAYRACV_CATCH(env)
  }
};

Napi::Value WrapStatModel(Napi::Env env, cv::Ptr<cv::ml::StatModel> ptr) {
  return WrapWith<StatModelWrap>(
      env, "StatModel", [&](StatModelWrap* w) { w->SetPtr(std::move(ptr)); });
}

template <typename ModelT>
Napi::Value CreateModel(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return WrapStatModel(env, ModelT::create());
  TAYRACV_CATCH(env)
}

template <typename ModelT>
Napi::Value LoadModel(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return WrapStatModel(env, ModelT::load(info[0].As<Napi::String>().Utf8Value()));
  TAYRACV_CATCH(env)
}

}  // namespace

void RegisterMlOps(Napi::Env env, Napi::Object exports) {
  auto* data = GetInstanceData(env);
  data->RegisterCtor("StatModel", StatModelWrap::Init(env));

  Napi::Object ml = Napi::Object::New(env);
  ml.Set("SVM_create", Napi::Function::New(env, CreateModel<cv::ml::SVM>));
  ml.Set("SVM_load", Napi::Function::New(env, LoadModel<cv::ml::SVM>));
  ml.Set("KNearest_create", Napi::Function::New(env, CreateModel<cv::ml::KNearest>));
  ml.Set("RTrees_create", Napi::Function::New(env, CreateModel<cv::ml::RTrees>));
  ml.Set("RTrees_load", Napi::Function::New(env, LoadModel<cv::ml::RTrees>));
  ml.Set("DTrees_create", Napi::Function::New(env, CreateModel<cv::ml::DTrees>));
  ml.Set("Boost_create", Napi::Function::New(env, CreateModel<cv::ml::Boost>));
  ml.Set("ANN_MLP_create", Napi::Function::New(env, CreateModel<cv::ml::ANN_MLP>));
  ml.Set("ANN_MLP_load", Napi::Function::New(env, LoadModel<cv::ml::ANN_MLP>));
  ml.Set("LogisticRegression_create",
         Napi::Function::New(env, CreateModel<cv::ml::LogisticRegression>));
  ml.Set("NormalBayesClassifier_create",
         Napi::Function::New(env, CreateModel<cv::ml::NormalBayesClassifier>));
  ml.Set("EM_create", Napi::Function::New(env, CreateModel<cv::ml::EM>));
  exports.Set("ml", ml);
}

}  // namespace tayracv
