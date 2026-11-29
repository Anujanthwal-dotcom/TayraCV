#pragma once

#include <napi.h>
#include <opencv2/core.hpp>
#include <cstdint>

namespace tayracv {

class MatWrap : public Napi::ObjectWrap<MatWrap> {
 public:
  static Napi::Function Init(Napi::Env env);
  explicit MatWrap(const Napi::CallbackInfo& info);
  ~MatWrap() override;

  cv::Mat& GetMat() { return mat_; }
  const cv::Mat& GetMat() const { return mat_; }
  void SetMat(Napi::Env env, const cv::Mat& mat);

 private:
  cv::Mat mat_;
  int64_t trackedBytes_{0};

  void UpdateExternalMemory(Napi::Env env);

  // Static factories
  static Napi::Value Zeros(const Napi::CallbackInfo& info);
  static Napi::Value Ones(const Napi::CallbackInfo& info);
  static Napi::Value Eye(const Napi::CallbackInfo& info);
  static Napi::Value FromBuffer(const Napi::CallbackInfo& info);

  // Property getters
  Napi::Value GetRows(const Napi::CallbackInfo& info);
  Napi::Value GetCols(const Napi::CallbackInfo& info);
  Napi::Value GetChannels(const Napi::CallbackInfo& info);
  Napi::Value GetType(const Napi::CallbackInfo& info);
  Napi::Value GetDepth(const Napi::CallbackInfo& info);
  Napi::Value GetDims(const Napi::CallbackInfo& info);
  Napi::Value GetSizes(const Napi::CallbackInfo& info);
  Napi::Value GetElemSize(const Napi::CallbackInfo& info);
  Napi::Value GetStep(const Napi::CallbackInfo& info);
  Napi::Value GetTotal(const Napi::CallbackInfo& info);
  Napi::Value GetEmpty(const Napi::CallbackInfo& info);
  Napi::Value GetIsContinuous(const Napi::CallbackInfo& info);

  // Instance methods
  Napi::Value ToBuffer(const Napi::CallbackInfo& info);
  Napi::Value ToTypedArray(const Napi::CallbackInfo& info);
  Napi::Value At(const Napi::CallbackInfo& info);
  Napi::Value Set(const Napi::CallbackInfo& info);
  Napi::Value Roi(const Napi::CallbackInfo& info);
  Napi::Value Clone(const Napi::CallbackInfo& info);
  Napi::Value CopyTo(const Napi::CallbackInfo& info);
  Napi::Value ConvertTo(const Napi::CallbackInfo& info);
  Napi::Value Reshape(const Napi::CallbackInfo& info);
  Napi::Value Release(const Napi::CallbackInfo& info);
};

}  // namespace tayracv
