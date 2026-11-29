#pragma once

#include <napi.h>

namespace tayra {

void RegisterImgprocOps(Napi::Env env, Napi::Object exports);

}  // namespace tayra
