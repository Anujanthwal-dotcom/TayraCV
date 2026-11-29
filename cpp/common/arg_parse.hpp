#pragma once

#include <napi.h>
#include <opencv2/core.hpp>
#include "common/type_convert.hpp"
#include <string>

namespace tayracv {

inline bool HasArg(const Napi::CallbackInfo& info, size_t idx) {
  return info.Length() > idx && !info[idx].IsUndefined() && !info[idx].IsNull();
}

inline int OptInt(const Napi::CallbackInfo& info, size_t idx, int fallback) {
  return (info.Length() > idx && info[idx].IsNumber())
             ? info[idx].As<Napi::Number>().Int32Value()
             : fallback;
}

inline float OptFloat(const Napi::CallbackInfo& info, size_t idx, float fallback) {
  return (info.Length() > idx && info[idx].IsNumber())
             ? info[idx].As<Napi::Number>().FloatValue()
             : fallback;
}

inline double OptDouble(const Napi::CallbackInfo& info, size_t idx, double fallback) {
  return (info.Length() > idx && info[idx].IsNumber())
             ? info[idx].As<Napi::Number>().DoubleValue()
             : fallback;
}

inline bool OptBool(const Napi::CallbackInfo& info, size_t idx, bool fallback) {
  return (info.Length() > idx && info[idx].IsBoolean())
             ? info[idx].As<Napi::Boolean>().Value()
             : fallback;
}

inline std::string OptString(const Napi::CallbackInfo& info,
                             size_t idx,
                             const std::string& fallback) {
  return (info.Length() > idx && info[idx].IsString())
             ? info[idx].As<Napi::String>().Utf8Value()
             : fallback;
}

inline cv::Point OptPoint(const Napi::CallbackInfo& info,
                          size_t idx,
                          cv::Point fallback) {
  return HasArg(info, idx) ? ToPoint(info.Env(), info[idx]) : fallback;
}

inline cv::Size OptSize(const Napi::CallbackInfo& info, size_t idx, cv::Size fallback) {
  return HasArg(info, idx) ? ToSize(info.Env(), info[idx]) : fallback;
}

inline cv::Scalar OptScalar(const Napi::CallbackInfo& info,
                            size_t idx,
                            cv::Scalar fallback) {
  return HasArg(info, idx) ? ToScalar(info.Env(), info[idx]) : fallback;
}

inline cv::Mat OptMat(const Napi::CallbackInfo& info, size_t idx) {
  return HasArg(info, idx) ? UnwrapMat(info.Env(), info[idx]) : cv::Mat();
}

inline cv::TermCriteria OptTermCriteria(const Napi::CallbackInfo& info,
                                        size_t idx,
                                        cv::TermCriteria fallback) {
  return HasArg(info, idx) ? ToTermCriteria(info.Env(), info[idx]) : fallback;
}

}  // namespace tayracv
