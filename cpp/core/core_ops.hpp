#pragma once

#include <napi.h>

namespace tayra {

void RegisterCoreOps(Napi::Env env, Napi::Object exports);

}  // namespace tayra
