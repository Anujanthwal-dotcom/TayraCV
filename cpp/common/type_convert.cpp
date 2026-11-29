#include "common/type_convert.hpp"
#include "common/instance_data.hpp"
#include "core/mat_wrap.hpp"

namespace tayracv {

namespace {

double GetNumberProp(Napi::Env env, Napi::Object obj, const char* key) {
  Napi::Value v = obj.Get(key);
  if (!v.IsNumber()) {
    throw Napi::TypeError::New(
        env, std::string("Expected numeric property '") + key + "'");
  }
  return v.As<Napi::Number>().DoubleValue();
}

double OptNumberProp(Napi::Object obj, const char* key, double fallback) {
  if (!obj.Has(key)) return fallback;
  Napi::Value v = obj.Get(key);
  return v.IsNumber() ? v.As<Napi::Number>().DoubleValue() : fallback;
}

template <typename T, typename Fn>
std::vector<T> MapJsArray(Napi::Env env, Napi::Value val, const char* msg, Fn&& fn) {
  if (!val.IsArray()) {
    throw Napi::TypeError::New(env, msg);
  }
  Napi::Array arr = val.As<Napi::Array>();
  std::vector<T> out;
  out.reserve(arr.Length());
  for (uint32_t i = 0; i < arr.Length(); ++i) {
    out.push_back(fn(arr.Get(i)));
  }
  return out;
}

template <typename T, typename Fn>
Napi::Array ToJsArray(Napi::Env env, const std::vector<T>& vec, Fn&& fn) {
  Napi::Array arr = Napi::Array::New(env, vec.size());
  for (size_t i = 0; i < vec.size(); ++i) {
    arr.Set(static_cast<uint32_t>(i), fn(vec[i]));
  }
  return arr;
}

}  // namespace

cv::Point ToPoint(Napi::Env env, Napi::Value val) {
  if (val.IsArray()) {
    Napi::Array arr = val.As<Napi::Array>();
    if (arr.Length() < 2) {
      throw Napi::RangeError::New(env, "Point array must have at least 2 elements");
    }
    return cv::Point(arr.Get(uint32_t{0}).As<Napi::Number>().Int32Value(),
                     arr.Get(uint32_t{1}).As<Napi::Number>().Int32Value());
  }
  if (val.IsObject()) {
    Napi::Object obj = val.As<Napi::Object>();
    return cv::Point(static_cast<int>(GetNumberProp(env, obj, "x")),
                     static_cast<int>(GetNumberProp(env, obj, "y")));
  }
  throw Napi::TypeError::New(env, "Expected Point as {x, y} or [x, y]");
}

Napi::Object FromPoint(Napi::Env env, const cv::Point& pt) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("x", Napi::Number::New(env, pt.x));
  obj.Set("y", Napi::Number::New(env, pt.y));
  return obj;
}

cv::Point2f ToPoint2f(Napi::Env env, Napi::Value val) {
  if (val.IsArray()) {
    Napi::Array arr = val.As<Napi::Array>();
    if (arr.Length() < 2) {
      throw Napi::RangeError::New(env, "Point2f array must have at least 2 elements");
    }
    return cv::Point2f(arr.Get(uint32_t{0}).As<Napi::Number>().FloatValue(),
                       arr.Get(uint32_t{1}).As<Napi::Number>().FloatValue());
  }
  if (val.IsObject()) {
    Napi::Object obj = val.As<Napi::Object>();
    return cv::Point2f(static_cast<float>(GetNumberProp(env, obj, "x")),
                       static_cast<float>(GetNumberProp(env, obj, "y")));
  }
  throw Napi::TypeError::New(env, "Expected Point2f as {x, y} or [x, y]");
}

Napi::Object FromPoint2f(Napi::Env env, const cv::Point2f& pt) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("x", Napi::Number::New(env, pt.x));
  obj.Set("y", Napi::Number::New(env, pt.y));
  return obj;
}

cv::Point3f ToPoint3f(Napi::Env env, Napi::Value val) {
  if (val.IsArray()) {
    Napi::Array arr = val.As<Napi::Array>();
    if (arr.Length() < 3) {
      throw Napi::RangeError::New(env, "Point3f array must have 3 elements");
    }
    return cv::Point3f(arr.Get(uint32_t{0}).As<Napi::Number>().FloatValue(),
                       arr.Get(uint32_t{1}).As<Napi::Number>().FloatValue(),
                       arr.Get(uint32_t{2}).As<Napi::Number>().FloatValue());
  }
  if (val.IsObject()) {
    Napi::Object obj = val.As<Napi::Object>();
    return cv::Point3f(static_cast<float>(GetNumberProp(env, obj, "x")),
                       static_cast<float>(GetNumberProp(env, obj, "y")),
                       static_cast<float>(GetNumberProp(env, obj, "z")));
  }
  throw Napi::TypeError::New(env, "Expected Point3f as {x, y, z} or [x, y, z]");
}

Napi::Object FromPoint3f(Napi::Env env, const cv::Point3f& pt) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("x", Napi::Number::New(env, pt.x));
  obj.Set("y", Napi::Number::New(env, pt.y));
  obj.Set("z", Napi::Number::New(env, pt.z));
  return obj;
}

cv::Size ToSize(Napi::Env env, Napi::Value val) {
  if (val.IsArray()) {
    Napi::Array arr = val.As<Napi::Array>();
    if (arr.Length() < 2) {
      throw Napi::RangeError::New(env, "Size array must have at least 2 elements");
    }
    return cv::Size(arr.Get(uint32_t{0}).As<Napi::Number>().Int32Value(),
                    arr.Get(uint32_t{1}).As<Napi::Number>().Int32Value());
  }
  if (val.IsObject()) {
    Napi::Object obj = val.As<Napi::Object>();
    return cv::Size(static_cast<int>(GetNumberProp(env, obj, "width")),
                    static_cast<int>(GetNumberProp(env, obj, "height")));
  }
  throw Napi::TypeError::New(env, "Expected Size as {width, height} or [width, height]");
}

Napi::Object FromSize(Napi::Env env, const cv::Size& sz) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("width", Napi::Number::New(env, sz.width));
  obj.Set("height", Napi::Number::New(env, sz.height));
  return obj;
}

cv::Size2f ToSize2f(Napi::Env env, Napi::Value val) {
  if (val.IsArray()) {
    Napi::Array arr = val.As<Napi::Array>();
    if (arr.Length() < 2) {
      throw Napi::RangeError::New(env, "Size2f array must have at least 2 elements");
    }
    return cv::Size2f(arr.Get(uint32_t{0}).As<Napi::Number>().FloatValue(),
                      arr.Get(uint32_t{1}).As<Napi::Number>().FloatValue());
  }
  if (val.IsObject()) {
    Napi::Object obj = val.As<Napi::Object>();
    return cv::Size2f(static_cast<float>(GetNumberProp(env, obj, "width")),
                      static_cast<float>(GetNumberProp(env, obj, "height")));
  }
  throw Napi::TypeError::New(env, "Expected Size2f as {width, height} or [width, height]");
}

Napi::Object FromSize2f(Napi::Env env, const cv::Size2f& sz) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("width", Napi::Number::New(env, sz.width));
  obj.Set("height", Napi::Number::New(env, sz.height));
  return obj;
}

cv::Rect ToRect(Napi::Env env, Napi::Value val) {
  if (val.IsArray()) {
    Napi::Array arr = val.As<Napi::Array>();
    if (arr.Length() < 4) {
      throw Napi::RangeError::New(env, "Rect array must have 4 elements");
    }
    return cv::Rect(arr.Get(uint32_t{0}).As<Napi::Number>().Int32Value(),
                    arr.Get(uint32_t{1}).As<Napi::Number>().Int32Value(),
                    arr.Get(uint32_t{2}).As<Napi::Number>().Int32Value(),
                    arr.Get(uint32_t{3}).As<Napi::Number>().Int32Value());
  }
  if (val.IsObject()) {
    Napi::Object obj = val.As<Napi::Object>();
    return cv::Rect(static_cast<int>(GetNumberProp(env, obj, "x")),
                    static_cast<int>(GetNumberProp(env, obj, "y")),
                    static_cast<int>(GetNumberProp(env, obj, "width")),
                    static_cast<int>(GetNumberProp(env, obj, "height")));
  }
  throw Napi::TypeError::New(
      env, "Expected Rect as {x, y, width, height} or [x, y, width, height]");
}

Napi::Object FromRect(Napi::Env env, const cv::Rect& rect) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("x", Napi::Number::New(env, rect.x));
  obj.Set("y", Napi::Number::New(env, rect.y));
  obj.Set("width", Napi::Number::New(env, rect.width));
  obj.Set("height", Napi::Number::New(env, rect.height));
  return obj;
}

cv::Rect2d ToRect2d(Napi::Env env, Napi::Value val) {
  if (val.IsArray()) {
    Napi::Array arr = val.As<Napi::Array>();
    if (arr.Length() < 4) {
      throw Napi::RangeError::New(env, "Rect2d array must have 4 elements");
    }
    return cv::Rect2d(arr.Get(uint32_t{0}).As<Napi::Number>().DoubleValue(),
                      arr.Get(uint32_t{1}).As<Napi::Number>().DoubleValue(),
                      arr.Get(uint32_t{2}).As<Napi::Number>().DoubleValue(),
                      arr.Get(uint32_t{3}).As<Napi::Number>().DoubleValue());
  }
  if (val.IsObject()) {
    Napi::Object obj = val.As<Napi::Object>();
    return cv::Rect2d(GetNumberProp(env, obj, "x"),
                      GetNumberProp(env, obj, "y"),
                      GetNumberProp(env, obj, "width"),
                      GetNumberProp(env, obj, "height"));
  }
  throw Napi::TypeError::New(
      env, "Expected Rect2d as {x, y, width, height} or [x, y, width, height]");
}

Napi::Object FromRect2d(Napi::Env env, const cv::Rect2d& rect) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("x", Napi::Number::New(env, rect.x));
  obj.Set("y", Napi::Number::New(env, rect.y));
  obj.Set("width", Napi::Number::New(env, rect.width));
  obj.Set("height", Napi::Number::New(env, rect.height));
  return obj;
}

cv::RotatedRect ToRotatedRect(Napi::Env env, Napi::Value val) {
  if (!val.IsObject()) {
    throw Napi::TypeError::New(env, "Expected RotatedRect {center, size, angle}");
  }
  Napi::Object obj = val.As<Napi::Object>();
  return cv::RotatedRect(
      ToPoint2f(env, obj.Get("center")),
      ToSize2f(env, obj.Get("size")),
      static_cast<float>(GetNumberProp(env, obj, "angle")));
}

Napi::Object FromRotatedRect(Napi::Env env, const cv::RotatedRect& rr) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("center", FromPoint2f(env, rr.center));
  obj.Set("size", FromSize2f(env, rr.size));
  obj.Set("angle", Napi::Number::New(env, rr.angle));
  return obj;
}

cv::TermCriteria ToTermCriteria(Napi::Env env, Napi::Value val) {
  if (val.IsArray()) {
    Napi::Array arr = val.As<Napi::Array>();
    if (arr.Length() < 3) {
      throw Napi::RangeError::New(env, "TermCriteria array must be [type, maxCount, epsilon]");
    }
    return cv::TermCriteria(arr.Get(uint32_t{0}).As<Napi::Number>().Int32Value(),
                            arr.Get(uint32_t{1}).As<Napi::Number>().Int32Value(),
                            arr.Get(uint32_t{2}).As<Napi::Number>().DoubleValue());
  }
  if (val.IsObject()) {
    Napi::Object obj = val.As<Napi::Object>();
    return cv::TermCriteria(static_cast<int>(GetNumberProp(env, obj, "type")),
                            static_cast<int>(GetNumberProp(env, obj, "maxCount")),
                            GetNumberProp(env, obj, "epsilon"));
  }
  throw Napi::TypeError::New(
      env, "Expected TermCriteria as {type, maxCount, epsilon} or [type, maxCount, epsilon]");
}

Napi::Object FromTermCriteria(Napi::Env env, const cv::TermCriteria& tc) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("type", Napi::Number::New(env, tc.type));
  obj.Set("maxCount", Napi::Number::New(env, tc.maxCount));
  obj.Set("epsilon", Napi::Number::New(env, tc.epsilon));
  return obj;
}

cv::Scalar ToScalar(Napi::Env env, Napi::Value val) {
  if (val.IsNumber()) {
    return cv::Scalar::all(val.As<Napi::Number>().DoubleValue());
  }
  if (val.IsArray()) {
    Napi::Array arr = val.As<Napi::Array>();
    double v[4] = {0.0, 0.0, 0.0, 0.0};
    uint32_t len = arr.Length() > 4 ? 4 : arr.Length();
    for (uint32_t i = 0; i < len; ++i) {
      v[i] = arr.Get(i).As<Napi::Number>().DoubleValue();
    }
    return cv::Scalar(v[0], v[1], v[2], v[3]);
  }
  if (val.IsObject()) {
    Napi::Object obj = val.As<Napi::Object>();
    if (obj.Has("val")) {
      return ToScalar(env, obj.Get("val"));
    }
  }
  throw Napi::TypeError::New(
      env, "Expected Scalar as number, [v0, v1?, v2?, v3?], or {val}");
}

Napi::Array FromScalar(Napi::Env env, const cv::Scalar& scalar, int channels) {
  int count = channels < 1 ? 1 : (channels > 4 ? 4 : channels);
  Napi::Array arr = Napi::Array::New(env, static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    arr.Set(static_cast<uint32_t>(i), Napi::Number::New(env, scalar[i]));
  }
  return arr;
}

cv::KeyPoint ToKeyPoint(Napi::Env env, Napi::Value val) {
  if (!val.IsObject()) {
    throw Napi::TypeError::New(env, "Expected KeyPoint object");
  }
  Napi::Object obj = val.As<Napi::Object>();
  cv::Point2f pt = ToPoint2f(env, obj.Get("pt"));
  float size = static_cast<float>(GetNumberProp(env, obj, "size"));
  float angle = static_cast<float>(OptNumberProp(obj, "angle", -1.0));
  float response = static_cast<float>(OptNumberProp(obj, "response", 0.0));
  int octave = static_cast<int>(OptNumberProp(obj, "octave", 0.0));
  int classId = static_cast<int>(OptNumberProp(obj, "classId", -1.0));
  return cv::KeyPoint(pt, size, angle, response, octave, classId);
}

Napi::Object FromKeyPoint(Napi::Env env, const cv::KeyPoint& kp) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("pt", FromPoint2f(env, kp.pt));
  obj.Set("size", Napi::Number::New(env, kp.size));
  obj.Set("angle", Napi::Number::New(env, kp.angle));
  obj.Set("response", Napi::Number::New(env, kp.response));
  obj.Set("octave", Napi::Number::New(env, kp.octave));
  obj.Set("classId", Napi::Number::New(env, kp.class_id));
  return obj;
}

cv::DMatch ToDMatch(Napi::Env env, Napi::Value val) {
  if (!val.IsObject()) {
    throw Napi::TypeError::New(env, "Expected DMatch object");
  }
  Napi::Object obj = val.As<Napi::Object>();
  int queryIdx = static_cast<int>(GetNumberProp(env, obj, "queryIdx"));
  int trainIdx = static_cast<int>(GetNumberProp(env, obj, "trainIdx"));
  int imgIdx = static_cast<int>(OptNumberProp(obj, "imgIdx", 0.0));
  float distance = static_cast<float>(GetNumberProp(env, obj, "distance"));
  return cv::DMatch(queryIdx, trainIdx, imgIdx, distance);
}

Napi::Object FromDMatch(Napi::Env env, const cv::DMatch& dm) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("queryIdx", Napi::Number::New(env, dm.queryIdx));
  obj.Set("trainIdx", Napi::Number::New(env, dm.trainIdx));
  obj.Set("imgIdx", Napi::Number::New(env, dm.imgIdx));
  obj.Set("distance", Napi::Number::New(env, dm.distance));
  return obj;
}

Napi::Object FromMoments(Napi::Env env, const cv::Moments& m) {
  Napi::Object obj = Napi::Object::New(env);
  obj.Set("m00", Napi::Number::New(env, m.m00));
  obj.Set("m10", Napi::Number::New(env, m.m10));
  obj.Set("m01", Napi::Number::New(env, m.m01));
  obj.Set("m20", Napi::Number::New(env, m.m20));
  obj.Set("m11", Napi::Number::New(env, m.m11));
  obj.Set("m02", Napi::Number::New(env, m.m02));
  obj.Set("m30", Napi::Number::New(env, m.m30));
  obj.Set("m21", Napi::Number::New(env, m.m21));
  obj.Set("m12", Napi::Number::New(env, m.m12));
  obj.Set("m03", Napi::Number::New(env, m.m03));
  obj.Set("mu20", Napi::Number::New(env, m.mu20));
  obj.Set("mu11", Napi::Number::New(env, m.mu11));
  obj.Set("mu02", Napi::Number::New(env, m.mu02));
  obj.Set("mu30", Napi::Number::New(env, m.mu30));
  obj.Set("mu21", Napi::Number::New(env, m.mu21));
  obj.Set("mu12", Napi::Number::New(env, m.mu12));
  obj.Set("mu03", Napi::Number::New(env, m.mu03));
  obj.Set("nu20", Napi::Number::New(env, m.nu20));
  obj.Set("nu11", Napi::Number::New(env, m.nu11));
  obj.Set("nu02", Napi::Number::New(env, m.nu02));
  obj.Set("nu30", Napi::Number::New(env, m.nu30));
  obj.Set("nu21", Napi::Number::New(env, m.nu21));
  obj.Set("nu12", Napi::Number::New(env, m.nu12));
  obj.Set("nu03", Napi::Number::New(env, m.nu03));
  return obj;
}

std::vector<int> ToIntVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<int>(env, val, "Expected number[]", [](Napi::Value v) {
    return v.As<Napi::Number>().Int32Value();
  });
}

Napi::Array FromIntVector(Napi::Env env, const std::vector<int>& vec) {
  return ToJsArray(env, vec, [env](int v) { return Napi::Number::New(env, v); });
}

std::vector<float> ToFloatVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<float>(env, val, "Expected number[]", [](Napi::Value v) {
    return v.As<Napi::Number>().FloatValue();
  });
}

Napi::Array FromFloatVector(Napi::Env env, const std::vector<float>& vec) {
  return ToJsArray(env, vec, [env](float v) { return Napi::Number::New(env, v); });
}

std::vector<double> ToDoubleVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<double>(env, val, "Expected number[]", [](Napi::Value v) {
    return v.As<Napi::Number>().DoubleValue();
  });
}

Napi::Array FromDoubleVector(Napi::Env env, const std::vector<double>& vec) {
  return ToJsArray(env, vec, [env](double v) { return Napi::Number::New(env, v); });
}

std::vector<std::string> ToStringVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<std::string>(env, val, "Expected string[]", [](Napi::Value v) {
    return v.As<Napi::String>().Utf8Value();
  });
}

Napi::Array FromStringVector(Napi::Env env, const std::vector<std::string>& vec) {
  return ToJsArray(env, vec, [env](const std::string& s) {
    return Napi::String::New(env, s);
  });
}

std::vector<cv::Point> ToPointVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<cv::Point>(env, val, "Expected Point[]", [env](Napi::Value v) {
    return ToPoint(env, v);
  });
}

Napi::Array FromPointVector(Napi::Env env, const std::vector<cv::Point>& pts) {
  return ToJsArray(env, pts, [env](const cv::Point& p) { return FromPoint(env, p); });
}

std::vector<cv::Point2f> ToPoint2fVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<cv::Point2f>(env, val, "Expected Point2f[]", [env](Napi::Value v) {
    return ToPoint2f(env, v);
  });
}

Napi::Array FromPoint2fVector(Napi::Env env, const std::vector<cv::Point2f>& pts) {
  return ToJsArray(env, pts, [env](const cv::Point2f& p) {
    return FromPoint2f(env, p);
  });
}

std::vector<std::vector<cv::Point2f>> ToPoint2fVector2D(Napi::Env env, Napi::Value val) {
  return MapJsArray<std::vector<cv::Point2f>>(
      env, val, "Expected Point2f[][]", [env](Napi::Value v) {
        return ToPoint2fVector(env, v);
      });
}

Napi::Array FromPoint2fVector2D(Napi::Env env,
                                const std::vector<std::vector<cv::Point2f>>& pts) {
  return ToJsArray(env, pts, [env](const std::vector<cv::Point2f>& inner) {
    return FromPoint2fVector(env, inner);
  });
}

std::vector<cv::Point3f> ToPoint3fVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<cv::Point3f>(env, val, "Expected Point3f[]", [env](Napi::Value v) {
    return ToPoint3f(env, v);
  });
}

Napi::Array FromPoint3fVector(Napi::Env env, const std::vector<cv::Point3f>& pts) {
  return ToJsArray(env, pts, [env](const cv::Point3f& p) {
    return FromPoint3f(env, p);
  });
}

std::vector<std::vector<cv::Point3f>> ToPoint3fVector2D(Napi::Env env, Napi::Value val) {
  return MapJsArray<std::vector<cv::Point3f>>(
      env, val, "Expected Point3f[][]", [env](Napi::Value v) {
        return ToPoint3fVector(env, v);
      });
}

std::vector<cv::Rect> ToRectVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<cv::Rect>(env, val, "Expected Rect[]", [env](Napi::Value v) {
    return ToRect(env, v);
  });
}

Napi::Array FromRectVector(Napi::Env env, const std::vector<cv::Rect>& rects) {
  return ToJsArray(env, rects, [env](const cv::Rect& r) { return FromRect(env, r); });
}

std::vector<cv::KeyPoint> ToKeyPointVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<cv::KeyPoint>(env, val, "Expected KeyPoint[]", [env](Napi::Value v) {
    return ToKeyPoint(env, v);
  });
}

Napi::Array FromKeyPointVector(Napi::Env env, const std::vector<cv::KeyPoint>& kps) {
  return ToJsArray(env, kps, [env](const cv::KeyPoint& kp) {
    return FromKeyPoint(env, kp);
  });
}

std::vector<cv::DMatch> ToDMatchVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<cv::DMatch>(env, val, "Expected DMatch[]", [env](Napi::Value v) {
    return ToDMatch(env, v);
  });
}

Napi::Array FromDMatchVector(Napi::Env env, const std::vector<cv::DMatch>& matches) {
  return ToJsArray(env, matches, [env](const cv::DMatch& dm) {
    return FromDMatch(env, dm);
  });
}

std::vector<std::vector<cv::DMatch>> ToDMatchVector2D(Napi::Env env, Napi::Value val) {
  return MapJsArray<std::vector<cv::DMatch>>(
      env, val, "Expected DMatch[][]", [env](Napi::Value v) {
        return ToDMatchVector(env, v);
      });
}

Napi::Array FromDMatchVector2D(Napi::Env env,
                              const std::vector<std::vector<cv::DMatch>>& matches) {
  return ToJsArray(env, matches, [env](const std::vector<cv::DMatch>& inner) {
    return FromDMatchVector(env, inner);
  });
}

Napi::Array FromVec4iVector(Napi::Env env, const std::vector<cv::Vec4i>& vecs) {
  return ToJsArray(env, vecs, [env](const cv::Vec4i& v) {
    Napi::Array entry = Napi::Array::New(env, 4);
    for (int k = 0; k < 4; ++k) {
      entry.Set(static_cast<uint32_t>(k), Napi::Number::New(env, v[k]));
    }
    return entry;
  });
}

std::vector<std::vector<cv::Point>> ToContourVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<std::vector<cv::Point>>(
      env, val, "Expected Point[][]", [env](Napi::Value v) {
        return ToPointVector(env, v);
      });
}

Napi::Array FromContourVector(
    Napi::Env env,
    const std::vector<std::vector<cv::Point>>& contours) {
  return ToJsArray(env, contours, [env](const std::vector<cv::Point>& c) {
    return FromPointVector(env, c);
  });
}

std::vector<cv::Mat> ToMatVector(Napi::Env env, Napi::Value val) {
  return MapJsArray<cv::Mat>(env, val, "Expected Mat[]", [env](Napi::Value v) {
    return UnwrapMat(env, v);
  });
}

Napi::Array FromMatVector(Napi::Env env, const std::vector<cv::Mat>& mats) {
  return ToJsArray(env, mats, [env](const cv::Mat& m) { return WrapMat(env, m); });
}

bool IsMat(Napi::Env env, Napi::Value val) {
  if (!val.IsObject()) {
    return false;
  }
  auto* data = env.GetInstanceData<TayraCVInstanceData>();
  if (!data || data->matCtor.IsEmpty()) {
    return false;
  }
  return val.As<Napi::Object>().InstanceOf(data->matCtor.Value());
}

cv::Mat UnwrapMat(Napi::Env env, Napi::Value val) {
  return UnwrapMatRef(env, val);
}

cv::Mat& UnwrapMatRef(Napi::Env env, Napi::Value val) {
  if (!IsMat(env, val)) {
    throw Napi::TypeError::New(env, "Expected a Mat instance");
  }
  return Napi::ObjectWrap<MatWrap>::Unwrap(val.As<Napi::Object>())->GetMat();
}

cv::Mat UnwrapOptionalMat(Napi::Env env, Napi::Value val) {
  if (val.IsUndefined() || val.IsNull()) {
    return cv::Mat();
  }
  return UnwrapMat(env, val);
}

Napi::Value WrapMat(Napi::Env env, const cv::Mat& mat) {
  auto* data = env.GetInstanceData<TayraCVInstanceData>();
  if (!data || data->matCtor.IsEmpty()) {
    throw Napi::Error::New(env, "MatWrap constructor is not initialized");
  }
  Napi::Object obj = data->matCtor.New({});
  Napi::ObjectWrap<MatWrap>::Unwrap(obj)->SetMat(env, mat);
  return obj;
}

}  // namespace tayracv
