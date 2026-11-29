#include "highgui/highgui_ops.hpp"
#include "common/arg_parse.hpp"
#include "common/cv_error.hpp"
#include "common/instance_data.hpp"
#include "common/type_convert.hpp"
#ifdef TAYRACV_HAS_HIGHGUI
#include <opencv2/highgui.hpp>
#endif
#include <memory>
#include <string>

namespace tayracv {

namespace {

#ifdef TAYRACV_HAS_HIGHGUI

struct CallbackState final : public EnvResource {
  Napi::Env env{nullptr};
  Napi::FunctionReference fn;
  CallbackState(Napi::Env e, Napi::Function f)
      : env(e), fn(Napi::Persistent(f)) {}
};

CallbackState* StoreCallback(Napi::Env env,
                             const std::string& key,
                             Napi::Function fn) {
  auto* data = GetInstanceData(env);
  auto state = std::make_unique<CallbackState>(env, fn);
  CallbackState* raw = state.get();
  data->resources[key] = std::move(state);
  return raw;
}

void EraseCallback(Napi::Env env, const std::string& key) {
  if (auto* data = GetInstanceData(env)) {
    data->resources.erase(key);
  }
}

void EraseCallbacksWithPrefix(Napi::Env env, const std::string& prefix) {
  auto* data = GetInstanceData(env);
  if (!data) return;
  for (auto it = data->resources.begin(); it != data->resources.end();) {
    if (it->first.rfind(prefix, 0) == 0) {
      it = data->resources.erase(it);
    } else {
      ++it;
    }
  }
}

void OnMouseBridge(int event, int x, int y, int flags, void* userdata) {
  auto* state = static_cast<CallbackState*>(userdata);
  if (!state || state->fn.IsEmpty()) return;
  Napi::HandleScope scope(state->env);
  try {
    state->fn.Call({Napi::Number::New(state->env, event),
                    Napi::Number::New(state->env, x),
                    Napi::Number::New(state->env, y),
                    Napi::Number::New(state->env, flags)});
  } catch (...) {
  }
}

void OnTrackbarBridge(int pos, void* userdata) {
  auto* state = static_cast<CallbackState*>(userdata);
  if (!state || state->fn.IsEmpty()) return;
  Napi::HandleScope scope(state->env);
  try {
    state->fn.Call({Napi::Number::New(state->env, pos)});
  } catch (...) {
  }
}

Napi::Value NamedWindowSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::namedWindow(info[0].As<Napi::String>().Utf8Value(),
                  OptInt(info, 1, cv::WINDOW_AUTOSIZE));
  return env.Undefined();
  TAYRACV_CATCH(env)
}

Napi::Value ImshowSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::imshow(info[0].As<Napi::String>().Utf8Value(), UnwrapMat(env, info[1]));
  return env.Undefined();
  TAYRACV_CATCH(env)
}

Napi::Value WaitKeySync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return Napi::Number::New(env, cv::waitKey(OptInt(info, 0, 0)));
  TAYRACV_CATCH(env)
}

Napi::Value WaitKeyExSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return Napi::Number::New(env, cv::waitKeyEx(OptInt(info, 0, 0)));
  TAYRACV_CATCH(env)
}

Napi::Value PollKeySync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return Napi::Number::New(env, cv::pollKey());
  TAYRACV_CATCH(env)
}

Napi::Value DestroyWindowSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::string win = info[0].As<Napi::String>().Utf8Value();
  EraseCallback(env, "hg:mouse:" + win);
  EraseCallbacksWithPrefix(env, "hg:tb:" + win + "::");
  cv::destroyWindow(win);
  return env.Undefined();
  TAYRACV_CATCH(env)
}

Napi::Value DestroyAllWindowsSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  EraseCallbacksWithPrefix(env, "hg:");
  cv::destroyAllWindows();
  return env.Undefined();
  TAYRACV_CATCH(env)
}

Napi::Value MoveWindowSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::moveWindow(info[0].As<Napi::String>().Utf8Value(),
                 info[1].As<Napi::Number>().Int32Value(),
                 info[2].As<Napi::Number>().Int32Value());
  return env.Undefined();
  TAYRACV_CATCH(env)
}

Napi::Value ResizeWindowSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::resizeWindow(info[0].As<Napi::String>().Utf8Value(),
                   info[1].As<Napi::Number>().Int32Value(),
                   info[2].As<Napi::Number>().Int32Value());
  return env.Undefined();
  TAYRACV_CATCH(env)
}

Napi::Value SetWindowTitleSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::setWindowTitle(info[0].As<Napi::String>().Utf8Value(),
                     info[1].As<Napi::String>().Utf8Value());
  return env.Undefined();
  TAYRACV_CATCH(env)
}

Napi::Value GetWindowPropertySync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return Napi::Number::New(
      env, cv::getWindowProperty(info[0].As<Napi::String>().Utf8Value(),
                                 info[1].As<Napi::Number>().Int32Value()));
  TAYRACV_CATCH(env)
}

Napi::Value SetWindowPropertySync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::setWindowProperty(info[0].As<Napi::String>().Utf8Value(),
                        info[1].As<Napi::Number>().Int32Value(),
                        info[2].As<Napi::Number>().DoubleValue());
  return env.Undefined();
  TAYRACV_CATCH(env)
}

Napi::Value CreateTrackbarSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::string trackbar = info[0].As<Napi::String>().Utf8Value();
  std::string win = info[1].As<Napi::String>().Utf8Value();
  int value = info[2].As<Napi::Number>().Int32Value();
  int count = info[3].As<Napi::Number>().Int32Value();
  CallbackState* raw = nullptr;
  std::string key = "hg:tb:" + win + "::" + trackbar;
  if (HasArg(info, 4) && info[4].IsFunction()) {
    raw = StoreCallback(env, key, info[4].As<Napi::Function>());
  } else {
    EraseCallback(env, key);
  }
  cv::createTrackbar(trackbar, win, nullptr, count, raw ? OnTrackbarBridge : nullptr, raw);
  cv::setTrackbarPos(trackbar, win, value);
  return env.Undefined();
  TAYRACV_CATCH(env)
}

Napi::Value GetTrackbarPosSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  return Napi::Number::New(
      env, cv::getTrackbarPos(info[0].As<Napi::String>().Utf8Value(),
                              info[1].As<Napi::String>().Utf8Value()));
  TAYRACV_CATCH(env)
}

Napi::Value SetTrackbarPosSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  cv::setTrackbarPos(info[0].As<Napi::String>().Utf8Value(),
                     info[1].As<Napi::String>().Utf8Value(),
                     info[2].As<Napi::Number>().Int32Value());
  return env.Undefined();
  TAYRACV_CATCH(env)
}

Napi::Value SetMouseCallbackSync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  std::string win = info[0].As<Napi::String>().Utf8Value();
  std::string key = "hg:mouse:" + win;
  if (HasArg(info, 1) && info[1].IsFunction()) {
    CallbackState* raw = StoreCallback(env, key, info[1].As<Napi::Function>());
    cv::setMouseCallback(win, OnMouseBridge, raw);
  } else {
    EraseCallback(env, key);
    cv::setMouseCallback(win, nullptr, nullptr);
  }
  return env.Undefined();
  TAYRACV_CATCH(env)
}

Napi::Value SelectROISync(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  TAYRACV_TRY
  if (info.Length() >= 2 && info[0].IsString()) {
    cv::Rect r = cv::selectROI(info[0].As<Napi::String>().Utf8Value(),
                               UnwrapMat(env, info[1]),
                               OptBool(info, 2, true),
                               OptBool(info, 3, false));
    return FromRect(env, r);
  }
  cv::Rect r = cv::selectROI(UnwrapMat(env, info[0]),
                             OptBool(info, 1, true),
                             OptBool(info, 2, false));
  return FromRect(env, r);
  TAYRACV_CATCH(env)
}

#else

Napi::Value HeadlessDisabled(const Napi::CallbackInfo& info) {
  Napi::Error::New(
      info.Env(),
      "highgui is disabled in headless tayra-cv builds (rebuild without TAYRACV_HEADLESS=1)")
      .ThrowAsJavaScriptException();
  return info.Env().Undefined();
}

#endif

}  // namespace

void RegisterHighguiOps(Napi::Env env, Napi::Object exports) {
#ifdef TAYRACV_HAS_HIGHGUI
  exports.Set("hasHighgui", Napi::Boolean::New(env, true));
  exports.Set("namedWindow", Napi::Function::New(env, NamedWindowSync));
  exports.Set("imshow", Napi::Function::New(env, ImshowSync));
  exports.Set("waitKey", Napi::Function::New(env, WaitKeySync));
  exports.Set("waitKeyEx", Napi::Function::New(env, WaitKeyExSync));
  exports.Set("pollKey", Napi::Function::New(env, PollKeySync));
  exports.Set("destroyWindow", Napi::Function::New(env, DestroyWindowSync));
  exports.Set("destroyAllWindows", Napi::Function::New(env, DestroyAllWindowsSync));
  exports.Set("moveWindow", Napi::Function::New(env, MoveWindowSync));
  exports.Set("resizeWindow", Napi::Function::New(env, ResizeWindowSync));
  exports.Set("setWindowTitle", Napi::Function::New(env, SetWindowTitleSync));
  exports.Set("getWindowProperty", Napi::Function::New(env, GetWindowPropertySync));
  exports.Set("setWindowProperty", Napi::Function::New(env, SetWindowPropertySync));
  exports.Set("createTrackbar", Napi::Function::New(env, CreateTrackbarSync));
  exports.Set("getTrackbarPos", Napi::Function::New(env, GetTrackbarPosSync));
  exports.Set("setTrackbarPos", Napi::Function::New(env, SetTrackbarPosSync));
  exports.Set("setMouseCallback", Napi::Function::New(env, SetMouseCallbackSync));
  exports.Set("selectROI", Napi::Function::New(env, SelectROISync));
#else
  exports.Set("hasHighgui", Napi::Boolean::New(env, false));
  const char* names[] = {"namedWindow",      "imshow",          "waitKey",
                         "waitKeyEx",        "pollKey",         "destroyWindow",
                         "destroyAllWindows","moveWindow",      "resizeWindow",
                         "setWindowTitle",   "getWindowProperty","setWindowProperty",
                         "createTrackbar",   "getTrackbarPos",  "setTrackbarPos",
                         "setMouseCallback", "selectROI"};
  for (const char* n : names) {
    exports.Set(n, Napi::Function::New(env, HeadlessDisabled));
  }
#endif
}

}  // namespace tayracv
