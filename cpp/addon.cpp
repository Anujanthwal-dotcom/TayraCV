#include <napi.h>
#include <opencv2/core/version.hpp>

#include "calib3d/calib3d_ops.hpp"
#include "common/instance_data.hpp"
#include "constants.hpp"
#include "core/core_ops.hpp"
#include "core/mat_wrap.hpp"
#include "dnn/dnn_ops.hpp"
#include "features2d/features2d_ops.hpp"
#include "highgui/highgui_ops.hpp"
#include "imgcodecs/imgcodecs_ops.hpp"
#include "imgproc/imgproc_ops.hpp"
#include "ml/ml_ops.hpp"
#include "objdetect/objdetect_ops.hpp"
#include "photo/photo_ops.hpp"
#include "stitching/stitching_ops.hpp"
#include "video/video_ops.hpp"
#include "videoio/videoio_ops.hpp"

namespace tayracv {

Napi::Object InitAddon(Napi::Env env, Napi::Object exports) {
  auto* instanceData = new TayraCVInstanceData();
  Napi::Function matCtor = MatWrap::Init(env);
  instanceData->matCtor = Napi::Persistent(matCtor);
  env.SetInstanceData(instanceData);

  exports.Set("MatWrap", matCtor);
  exports.Set("CV_VERSION", Napi::String::New(env, CV_VERSION));
  exports.Set("opencvVersion", Napi::String::New(env, CV_VERSION));

  RegisterCoreOps(env, exports);
  RegisterImgcodecsOps(env, exports);
  RegisterImgprocOps(env, exports);
  RegisterFeatures2dOps(env, exports);
  RegisterCalib3dOps(env, exports);
  RegisterObjdetectOps(env, exports);
  RegisterPhotoOps(env, exports);
  RegisterVideoOps(env, exports);
  RegisterVideoioOps(env, exports);
  RegisterHighguiOps(env, exports);
  RegisterMlOps(env, exports);
  RegisterStitchingOps(env, exports);
  RegisterDnnOps(env, exports);

  // Register constants after namespace objects (aruco, ml, dnn) are created.
  RegisterConstants(env, exports);

  return exports;
}

}  // namespace tayracv

static Napi::Object Init(Napi::Env env, Napi::Object exports) {
  return tayracv::InitAddon(env, exports);
}

NODE_API_MODULE(tayra_cv, Init)
