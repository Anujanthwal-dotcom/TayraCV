#pragma once

#include <napi.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <initializer_list>
#include <string>
#include <vector>

namespace tayracv {

cv::Point ToPoint(Napi::Env env, Napi::Value val);
Napi::Object FromPoint(Napi::Env env, const cv::Point& pt);

cv::Point2f ToPoint2f(Napi::Env env, Napi::Value val);
Napi::Object FromPoint2f(Napi::Env env, const cv::Point2f& pt);

cv::Point3f ToPoint3f(Napi::Env env, Napi::Value val);
Napi::Object FromPoint3f(Napi::Env env, const cv::Point3f& pt);

cv::Size ToSize(Napi::Env env, Napi::Value val);
Napi::Object FromSize(Napi::Env env, const cv::Size& sz);

cv::Size2f ToSize2f(Napi::Env env, Napi::Value val);
Napi::Object FromSize2f(Napi::Env env, const cv::Size2f& sz);

cv::Rect ToRect(Napi::Env env, Napi::Value val);
Napi::Object FromRect(Napi::Env env, const cv::Rect& rect);

cv::Rect2d ToRect2d(Napi::Env env, Napi::Value val);
Napi::Object FromRect2d(Napi::Env env, const cv::Rect2d& rect);

cv::RotatedRect ToRotatedRect(Napi::Env env, Napi::Value val);
Napi::Object FromRotatedRect(Napi::Env env, const cv::RotatedRect& rr);

cv::TermCriteria ToTermCriteria(Napi::Env env, Napi::Value val);
Napi::Object FromTermCriteria(Napi::Env env, const cv::TermCriteria& tc);

cv::Scalar ToScalar(Napi::Env env, Napi::Value val);
Napi::Array FromScalar(Napi::Env env, const cv::Scalar& scalar, int channels = 4);

cv::KeyPoint ToKeyPoint(Napi::Env env, Napi::Value val);
Napi::Object FromKeyPoint(Napi::Env env, const cv::KeyPoint& kp);

cv::DMatch ToDMatch(Napi::Env env, Napi::Value val);
Napi::Object FromDMatch(Napi::Env env, const cv::DMatch& dm);

Napi::Object FromMoments(Napi::Env env, const cv::Moments& m);

std::vector<int> ToIntVector(Napi::Env env, Napi::Value val);
Napi::Array FromIntVector(Napi::Env env, const std::vector<int>& v);

std::vector<float> ToFloatVector(Napi::Env env, Napi::Value val);
Napi::Array FromFloatVector(Napi::Env env, const std::vector<float>& v);

std::vector<double> ToDoubleVector(Napi::Env env, Napi::Value val);
Napi::Array FromDoubleVector(Napi::Env env, const std::vector<double>& v);

std::vector<std::string> ToStringVector(Napi::Env env, Napi::Value val);
Napi::Array FromStringVector(Napi::Env env, const std::vector<std::string>& v);

std::vector<cv::Point> ToPointVector(Napi::Env env, Napi::Value val);
Napi::Array FromPointVector(Napi::Env env, const std::vector<cv::Point>& pts);

std::vector<cv::Point2f> ToPoint2fVector(Napi::Env env, Napi::Value val);
Napi::Array FromPoint2fVector(Napi::Env env, const std::vector<cv::Point2f>& pts);

std::vector<std::vector<cv::Point2f>> ToPoint2fVector2D(Napi::Env env, Napi::Value val);
Napi::Array FromPoint2fVector2D(Napi::Env env,
                                const std::vector<std::vector<cv::Point2f>>& pts);

std::vector<cv::Point3f> ToPoint3fVector(Napi::Env env, Napi::Value val);
Napi::Array FromPoint3fVector(Napi::Env env, const std::vector<cv::Point3f>& pts);

std::vector<std::vector<cv::Point3f>> ToPoint3fVector2D(Napi::Env env, Napi::Value val);

std::vector<cv::Rect> ToRectVector(Napi::Env env, Napi::Value val);
Napi::Array FromRectVector(Napi::Env env, const std::vector<cv::Rect>& rects);

std::vector<cv::KeyPoint> ToKeyPointVector(Napi::Env env, Napi::Value val);
Napi::Array FromKeyPointVector(Napi::Env env, const std::vector<cv::KeyPoint>& kps);

std::vector<cv::DMatch> ToDMatchVector(Napi::Env env, Napi::Value val);
Napi::Array FromDMatchVector(Napi::Env env, const std::vector<cv::DMatch>& matches);

std::vector<std::vector<cv::DMatch>> ToDMatchVector2D(Napi::Env env, Napi::Value val);
Napi::Array FromDMatchVector2D(Napi::Env env,
                              const std::vector<std::vector<cv::DMatch>>& matches);

Napi::Array FromVec4iVector(Napi::Env env, const std::vector<cv::Vec4i>& vecs);

std::vector<std::vector<cv::Point>> ToContourVector(Napi::Env env, Napi::Value val);
Napi::Array FromContourVector(Napi::Env env,
                              const std::vector<std::vector<cv::Point>>& contours);

std::vector<cv::Mat> ToMatVector(Napi::Env env, Napi::Value val);
Napi::Array FromMatVector(Napi::Env env, const std::vector<cv::Mat>& mats);

bool IsMat(Napi::Env env, Napi::Value val);
cv::Mat UnwrapMat(Napi::Env env, Napi::Value val);
cv::Mat& UnwrapMatRef(Napi::Env env, Napi::Value val);
cv::Mat UnwrapOptionalMat(Napi::Env env, Napi::Value val);
Napi::Value WrapMat(Napi::Env env, const cv::Mat& mat);

inline Napi::Array MakeTuple(Napi::Env env, std::initializer_list<Napi::Value> items) {
  Napi::Array arr = Napi::Array::New(env, items.size());
  uint32_t i = 0;
  for (Napi::Value item : items) {
    arr.Set(i++, item);
  }
  return arr;
}

}  // namespace tayracv
