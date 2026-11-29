#pragma once

#include <napi.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace tayracv {

struct EnvResource {
  virtual ~EnvResource() = default;
};

struct TayraCVInstanceData {
  Napi::FunctionReference matCtor;
  std::unordered_map<std::string, Napi::FunctionReference> ctors;
  std::unordered_map<std::string, std::unique_ptr<EnvResource>> resources;

  void RegisterCtor(const std::string& name, Napi::Function ctor) {
    ctors[name] = Napi::Persistent(ctor);
  }

  Napi::Object NewInstance(Napi::Env env, const std::string& name) const {
    auto it = ctors.find(name);
    if (it == ctors.end() || it->second.IsEmpty()) {
      throw Napi::Error::New(env, "Native class '" + name + "' is not initialized");
    }
    return it->second.New({});
  }

  bool IsInstanceOf(const std::string& name, Napi::Value val) const {
    if (!val.IsObject()) {
      return false;
    }
    auto it = ctors.find(name);
    if (it == ctors.end() || it->second.IsEmpty()) {
      return false;
    }
    return val.As<Napi::Object>().InstanceOf(it->second.Value());
  }
};

inline TayraCVInstanceData* GetInstanceData(Napi::Env env) {
  return env.GetInstanceData<TayraCVInstanceData>();
}

template <typename WrapT>
inline WrapT* UnwrapClass(Napi::Env env, Napi::Value val, const std::string& name) {
  auto* data = GetInstanceData(env);
  if (!data || !data->IsInstanceOf(name, val)) {
    throw Napi::TypeError::New(env, "Expected an instance of " + name);
  }
  return Napi::ObjectWrap<WrapT>::Unwrap(val.As<Napi::Object>());
}

template <typename WrapT, typename InitFn>
inline Napi::Value WrapWith(Napi::Env env, const std::string& name, InitFn&& fn) {
  auto* data = GetInstanceData(env);
  if (!data) {
    throw Napi::Error::New(env, "TayraCVInstanceData not initialized");
  }
  Napi::Object obj = data->NewInstance(env, name);
  fn(Napi::ObjectWrap<WrapT>::Unwrap(obj));
  return obj;
}

}  // namespace tayracv
