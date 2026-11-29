#pragma once

#include <napi.h>

namespace tayracv {

void RegisterDnnOps(Napi::Env env, Napi::Object exports);

}  // namespace tayracv
