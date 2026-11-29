#include "calib3d/calib3d_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/async_worker.hpp"
#include "common/cv_error.hpp"
#include "common/instance_data.hpp"
#include "common/type_convert.hpp"
#include <opencv2/calib3d.hpp>
#include <vector>

namespace tayracv {

namespace {

class StereoMatcherWrap : public Napi::ObjectWrap<StereoMatcherWrap> {
 public:
  static Napi::Function Init(Napi::Env env) {
    return DefineClass(
        env,
        "StereoMatcher",
        {
            InstanceMethod("compute", &StereoMatcherWrap::Compute),
            InstanceMethod("computeAsync", &StereoMatcherWrap::ComputeAsync),
            InstanceMethod("release", &StereoMatcherWrap::Release),
        });
  }

  explicit StereoMatcherWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<StereoMatcherWrap>(info) {}

  void SetPtr(cv::Ptr<cv::StereoMatcher> ptr) { ptr_ = std::move(ptr); }

 private:
  cv::Ptr<cv::StereoMatcher> ptr_;

  Napi::Value Compute(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    if (!ptr_) throw Napi::Error::New(env, "StereoMatcher is released");
    cv::Mat left = UnwrapMat(env, info[0]);
    cv::Mat right = UnwrapMat(env, info[1]);
    cv::Mat disparity;
    ptr_->compute(left, right, disparity);
    return WrapMat(env, disparity);
    TAYRACV_CATCH(env)
  }

  Napi::Value ComputeAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    if (!ptr_) throw Napi::Error::New(env, "StereoMatcher is released");
    cv::Mat left = UnwrapMat(env, info[0]);
    cv::Mat right = UnwrapMat(env, info[1]);
    auto ptr = ptr_;
    return QueueAsync<cv::Mat>(
        env,
        [ptr, left, right]() {
          cv::Mat disparity;
          ptr->compute(left, right, disparity);
          return disparity;
        },
        [](Napi::Env e, cv::Mat&& d) { return WrapMat(e, d); });
    TAYRACV_CATCH(env)
  }

  Napi::Value Release(const Napi::CallbackInfo& info) {
    ptr_.reset();
    return info.Env().Undefined();
  }
};

Napi::Value WrapStereo(Napi::Env env, cv::Ptr<cv::StereoMatcher> ptr) {
  return WrapWith<StereoMatcherWrap>(
      env, "StereoMatcher", [&](StereoMatcherWrap* w) { w->SetPtr(std::move(ptr)); });
}

cv::Mat ExtractPoints2D(Napi::Env env, Napi::Value val) {
  if (IsMat(env, val)) return UnwrapMat(env, val);
  auto pts = ToPoint2fVector(env, val);
  return cv::Mat(pts, true);
}

Napi::Value RodriguesSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat dst, jacobian;
  cv::Rodrigues(src, dst, jacobian);
  return MakeTuple(env, {WrapMat(env, dst), WrapMat(env, jacobian)});
  TAYRACV_CATCH(env)
}

Napi::Value FindHomographySync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat srcPoints = ExtractPoints2D(env, info[0]);
  cv::Mat dstPoints = ExtractPoints2D(env, info[1]);
  int method = OptInt(info, 2, 0);
  double ransacReprojThreshold = OptDouble(info, 3, 3.0);
  int maxIters = OptInt(info, 4, 2000);
  double confidence = OptDouble(info, 5, 0.995);
  cv::Mat mask;
  cv::Mat H = cv::findHomography(srcPoints, dstPoints, method, ransacReprojThreshold,
                                 mask, maxIters, confidence);
  return MakeTuple(env, {WrapMat(env, H), WrapMat(env, mask)});
  TAYRACV_CATCH(env)
}

Napi::Value FindFundamentalMatSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat pts1 = ExtractPoints2D(env, info[0]);
  cv::Mat pts2 = ExtractPoints2D(env, info[1]);
  int method = OptInt(info, 2, cv::FM_RANSAC);
  double ransacReprojThreshold = OptDouble(info, 3, 3.0);
  double confidence = OptDouble(info, 4, 0.99);
  int maxIters = OptInt(info, 5, 1000);
  cv::Mat mask;
  cv::Mat F = cv::findFundamentalMat(pts1, pts2, method, ransacReprojThreshold,
                                     confidence, maxIters, mask);
  return MakeTuple(env, {WrapMat(env, F), WrapMat(env, mask)});
  TAYRACV_CATCH(env)
}

Napi::Value FindEssentialMatSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat pts1 = ExtractPoints2D(env, info[0]);
  cv::Mat pts2 = ExtractPoints2D(env, info[1]);
  cv::Mat cameraMatrix = UnwrapMat(env, info[2]);
  int method = OptInt(info, 3, cv::RANSAC);
  double prob = OptDouble(info, 4, 0.999);
  double threshold = OptDouble(info, 5, 1.0);
  cv::Mat mask;
  cv::Mat E = cv::findEssentialMat(pts1, pts2, cameraMatrix, method, prob, threshold, mask);
  return MakeTuple(env, {WrapMat(env, E), WrapMat(env, mask)});
  TAYRACV_CATCH(env)
}

Napi::Value RecoverPoseSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat E = UnwrapMat(env, info[0]);
  cv::Mat pts1 = ExtractPoints2D(env, info[1]);
  cv::Mat pts2 = ExtractPoints2D(env, info[2]);
  cv::Mat cameraMatrix = UnwrapMat(env, info[3]);
  cv::Mat mask = OptMat(info, 4);
  cv::Mat R, t;
  int inliers = cv::recoverPose(E, pts1, pts2, cameraMatrix, R, t, mask);
  return MakeTuple(env, {Napi::Number::New(env, inliers), WrapMat(env, R),
                         WrapMat(env, t), WrapMat(env, mask)});
  TAYRACV_CATCH(env)
}

Napi::Value SolvePnPSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat objPts = IsMat(env, info[0]) ? UnwrapMat(env, info[0])
                                       : cv::Mat(ToPoint3fVector(env, info[0]), true);
  cv::Mat imgPts = ExtractPoints2D(env, info[1]);
  cv::Mat cameraMatrix = UnwrapMat(env, info[2]);
  cv::Mat distCoeffs = OptMat(info, 3);
  bool useExtrinsicGuess = OptBool(info, 4, false);
  int flags = OptInt(info, 5, cv::SOLVEPNP_ITERATIVE);
  cv::Mat rvec, tvec;
  bool ok = cv::solvePnP(objPts, imgPts, cameraMatrix, distCoeffs, rvec, tvec,
                         useExtrinsicGuess, flags);
  return MakeTuple(
      env, {Napi::Boolean::New(env, ok), WrapMat(env, rvec), WrapMat(env, tvec)});
  TAYRACV_CATCH(env)
}

Napi::Value SolvePnPRansacSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat objPts = IsMat(env, info[0]) ? UnwrapMat(env, info[0])
                                       : cv::Mat(ToPoint3fVector(env, info[0]), true);
  cv::Mat imgPts = ExtractPoints2D(env, info[1]);
  cv::Mat cameraMatrix = UnwrapMat(env, info[2]);
  cv::Mat distCoeffs = OptMat(info, 3);
  bool useExtrinsicGuess = OptBool(info, 4, false);
  int iterationsCount = OptInt(info, 5, 100);
  float reprojectionError = OptFloat(info, 6, 8.0f);
  double confidence = OptDouble(info, 7, 0.99);
  int flags = OptInt(info, 8, cv::SOLVEPNP_ITERATIVE);
  cv::Mat rvec, tvec, inliers;
  bool ok = cv::solvePnPRansac(objPts, imgPts, cameraMatrix, distCoeffs, rvec, tvec,
                               useExtrinsicGuess, iterationsCount, reprojectionError,
                               confidence, inliers, flags);
  return MakeTuple(env, {Napi::Boolean::New(env, ok), WrapMat(env, rvec),
                         WrapMat(env, tvec), WrapMat(env, inliers)});
  TAYRACV_CATCH(env)
}

Napi::Value ProjectPointsSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat objPts = IsMat(env, info[0]) ? UnwrapMat(env, info[0])
                                       : cv::Mat(ToPoint3fVector(env, info[0]), true);
  cv::Mat rvec = UnwrapMat(env, info[1]);
  cv::Mat tvec = UnwrapMat(env, info[2]);
  cv::Mat cameraMatrix = UnwrapMat(env, info[3]);
  cv::Mat distCoeffs = OptMat(info, 4);
  cv::Mat imagePoints, jacobian;
  cv::projectPoints(objPts, rvec, tvec, cameraMatrix, distCoeffs, imagePoints, jacobian);
  return MakeTuple(env, {WrapMat(env, imagePoints), WrapMat(env, jacobian)});
  TAYRACV_CATCH(env)
}

Napi::Value CalibrateCameraSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  auto objPts = ToPoint3fVector2D(env, info[0]);
  auto imgPts = ToPoint2fVector2D(env, info[1]);
  cv::Size imageSize = ToSize(env, info[2]);
  cv::Mat cameraMatrix = OptMat(info, 3);
  cv::Mat distCoeffs = OptMat(info, 4);
  int flags = OptInt(info, 5, 0);
  cv::TermCriteria criteria = OptTermCriteria(
      info, 6, cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, DBL_EPSILON));
  std::vector<cv::Mat> rvecs, tvecs;
  double rms = cv::calibrateCamera(objPts, imgPts, imageSize, cameraMatrix, distCoeffs,
                                   rvecs, tvecs, flags, criteria);
  return MakeTuple(env, {Napi::Number::New(env, rms), WrapMat(env, cameraMatrix),
                         WrapMat(env, distCoeffs), FromMatVector(env, rvecs),
                         FromMatVector(env, tvecs)});
  TAYRACV_CATCH(env)
}

Napi::Value GetOptimalNewCameraMatrixSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat cameraMatrix = UnwrapMat(env, info[0]);
  cv::Mat distCoeffs = OptMat(info, 1);
  cv::Size imageSize = ToSize(env, info[2]);
  double alpha = info[3].As<Napi::Number>().DoubleValue();
  cv::Size newImgSize = OptSize(info, 4, cv::Size());
  bool centerPrincipalPoint = OptBool(info, 5, false);
  cv::Rect validPixROI;
  cv::Mat res = cv::getOptimalNewCameraMatrix(
      cameraMatrix, distCoeffs, imageSize, alpha, newImgSize, &validPixROI,
      centerPrincipalPoint);
  return MakeTuple(env, {WrapMat(env, res), FromRect(env, validPixROI)});
  TAYRACV_CATCH(env)
}

Napi::Value UndistortSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = UnwrapMat(env, info[0]);
  cv::Mat cameraMatrix = UnwrapMat(env, info[1]);
  cv::Mat distCoeffs = OptMat(info, 2);
  cv::Mat newCameraMatrix = OptMat(info, 3);
  cv::Mat dst;
  cv::undistort(src, dst, cameraMatrix, distCoeffs, newCameraMatrix);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value UndistortPointsSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = ExtractPoints2D(env, info[0]);
  cv::Mat cameraMatrix = UnwrapMat(env, info[1]);
  cv::Mat distCoeffs = OptMat(info, 2);
  cv::Mat R = OptMat(info, 3);
  cv::Mat P = OptMat(info, 4);
  cv::Mat dst;
  cv::undistortPoints(src, dst, cameraMatrix, distCoeffs, R, P);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value InitUndistortRectifyMapSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat cameraMatrix = UnwrapMat(env, info[0]);
  cv::Mat distCoeffs = OptMat(info, 1);
  cv::Mat R = OptMat(info, 2);
  cv::Mat newCameraMatrix = UnwrapMat(env, info[3]);
  cv::Size size = ToSize(env, info[4]);
  int m1type = info[5].As<Napi::Number>().Int32Value();
  cv::Mat map1, map2;
  cv::initUndistortRectifyMap(cameraMatrix, distCoeffs, R, newCameraMatrix, size,
                              m1type, map1, map2);
  return MakeTuple(env, {WrapMat(env, map1), WrapMat(env, map2)});
  TAYRACV_CATCH(env)
}

Napi::Value FindChessboardCornersSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat image = UnwrapMat(env, info[0]);
  cv::Size patternSize = ToSize(env, info[1]);
  int flags = OptInt(info, 2, cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);
  std::vector<cv::Point2f> corners;
  bool ok = cv::findChessboardCorners(image, patternSize, corners, flags);
  return MakeTuple(env, {Napi::Boolean::New(env, ok), FromPoint2fVector(env, corners)});
  TAYRACV_CATCH(env)
}

Napi::Value DrawChessboardCornersSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat& image = UnwrapMatRef(env, info[0]);
  cv::Size patternSize = ToSize(env, info[1]);
  auto corners = ToPoint2fVector(env, info[2]);
  bool patternWasFound = info[3].As<Napi::Boolean>().Value();
  cv::drawChessboardCorners(image, patternSize, corners, patternWasFound);
  return info[0];
  TAYRACV_CATCH(env)
}

Napi::Value PerspectiveTransformSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat src = ExtractPoints2D(env, info[0]);
  cv::Mat m = UnwrapMat(env, info[1]);
  cv::Mat dst;
  cv::perspectiveTransform(src, dst, m);
  return WrapMat(env, dst);
  TAYRACV_CATCH(env)
}

Napi::Value TriangulatePointsSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat projMatr1 = UnwrapMat(env, info[0]);
  cv::Mat projMatr2 = UnwrapMat(env, info[1]);
  cv::Mat projPoints1 = ExtractPoints2D(env, info[2]);
  cv::Mat projPoints2 = ExtractPoints2D(env, info[3]);
  cv::Mat points4D;
  cv::triangulatePoints(projMatr1, projMatr2, projPoints1, projPoints2, points4D);
  return WrapMat(env, points4D);
  TAYRACV_CATCH(env)
}

Napi::Value CreateStereoBM(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int numDisparities = OptInt(info, 0, 0);
  int blockSize = OptInt(info, 1, 21);
  return WrapStereo(env, cv::StereoBM::create(numDisparities, blockSize));
  TAYRACV_CATCH(env)
}

Napi::Value CreateStereoSGBM(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  int minDisparity = OptInt(info, 0, 0);
  int numDisparities = OptInt(info, 1, 16);
  int blockSize = OptInt(info, 2, 3);
  int P1 = OptInt(info, 3, 0);
  int P2 = OptInt(info, 4, 0);
  int disp12MaxDiff = OptInt(info, 5, 0);
  int preFilterCap = OptInt(info, 6, 0);
  int uniquenessRatio = OptInt(info, 7, 0);
  int speckleWindowSize = OptInt(info, 8, 0);
  int speckleRange = OptInt(info, 9, 0);
  int mode = OptInt(info, 10, cv::StereoSGBM::MODE_SGBM);
  return WrapStereo(
      env, cv::StereoSGBM::create(minDisparity, numDisparities, blockSize, P1, P2,
                                  disp12MaxDiff, preFilterCap, uniquenessRatio,
                                  speckleWindowSize, speckleRange, mode));
  TAYRACV_CATCH(env)
}

Napi::Value FisheyeUndistortImageSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat distorted = UnwrapMat(env, info[0]);
  cv::Mat K = UnwrapMat(env, info[1]);
  cv::Mat D = UnwrapMat(env, info[2]);
  cv::Mat Knew = OptMat(info, 3);
  cv::Size newSize = OptSize(info, 4, cv::Size());
  cv::Mat undistorted;
  cv::fisheye::undistortImage(distorted, undistorted, K, D, Knew, newSize);
  return WrapMat(env, undistorted);
  TAYRACV_CATCH(env)
}

Napi::Value FisheyeInitUndistortRectifyMapSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::Mat K = UnwrapMat(env, info[0]);
  cv::Mat D = UnwrapMat(env, info[1]);
  cv::Mat R = OptMat(info, 2);
  cv::Mat P = UnwrapMat(env, info[3]);
  cv::Size size = ToSize(env, info[4]);
  int m1type = info[5].As<Napi::Number>().Int32Value();
  cv::Mat map1, map2;
  cv::fisheye::initUndistortRectifyMap(K, D, R, P, size, m1type, map1, map2);
  return MakeTuple(env, {WrapMat(env, map1), WrapMat(env, map2)});
  TAYRACV_CATCH(env)
}

}  // namespace

void RegisterCalib3dOps(Napi::Env env, Napi::Object exports) {
  auto* data = GetInstanceData(env);
  data->RegisterCtor("StereoMatcher", StereoMatcherWrap::Init(env));

  exports.Set("Rodrigues", Napi::Function::New(env, RodriguesSync));
  exports.Set("findHomography", Napi::Function::New(env, FindHomographySync));
  exports.Set("findFundamentalMat", Napi::Function::New(env, FindFundamentalMatSync));
  exports.Set("findEssentialMat", Napi::Function::New(env, FindEssentialMatSync));
  exports.Set("recoverPose", Napi::Function::New(env, RecoverPoseSync));
  exports.Set("solvePnP", Napi::Function::New(env, SolvePnPSync));
  exports.Set("solvePnPRansac", Napi::Function::New(env, SolvePnPRansacSync));
  exports.Set("projectPoints", Napi::Function::New(env, ProjectPointsSync));
  exports.Set("calibrateCamera", Napi::Function::New(env, CalibrateCameraSync));
  exports.Set("getOptimalNewCameraMatrix",
              Napi::Function::New(env, GetOptimalNewCameraMatrixSync));
  exports.Set("undistort", Napi::Function::New(env, UndistortSync));
  exports.Set("undistortPoints", Napi::Function::New(env, UndistortPointsSync));
  exports.Set("initUndistortRectifyMap",
              Napi::Function::New(env, InitUndistortRectifyMapSync));
  exports.Set("findChessboardCorners",
              Napi::Function::New(env, FindChessboardCornersSync));
  exports.Set("drawChessboardCorners",
              Napi::Function::New(env, DrawChessboardCornersSync));
  exports.Set("perspectiveTransform",
              Napi::Function::New(env, PerspectiveTransformSync));
  exports.Set("triangulatePoints", Napi::Function::New(env, TriangulatePointsSync));
  exports.Set("StereoBM_create", Napi::Function::New(env, CreateStereoBM));
  exports.Set("StereoSGBM_create", Napi::Function::New(env, CreateStereoSGBM));

  Napi::Object fisheye = Napi::Object::New(env);
  fisheye.Set("undistortImage", Napi::Function::New(env, FisheyeUndistortImageSync));
  fisheye.Set("initUndistortRectifyMap",
              Napi::Function::New(env, FisheyeInitUndistortRectifyMapSync));
  exports.Set("fisheye", fisheye);
}

}  // namespace tayracv
