#pragma once

#include <napi.h>

namespace tayra {

void RegisterDnnOps(Napi::Env env, Napi::Object exports);

}  // namespace tayra
