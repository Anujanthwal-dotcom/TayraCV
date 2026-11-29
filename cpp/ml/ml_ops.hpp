#pragma once

#include <napi.h>

namespace tayra {

void RegisterMlOps(Napi::Env env, Napi::Object exports);

}  // namespace tayra
