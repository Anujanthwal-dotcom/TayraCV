#pragma once

#include <napi.h>
#include <opencv2/core.hpp>
#include <exception>

#define TAYRA_TRY try {

#define TAYRA_CATCH(env)                                                        \
  } catch (const cv::Exception& e) {                                            \
    Napi::Error::New((env), e.what()).ThrowAsJavaScriptException();             \
    return (env).Undefined();                                                   \
  } catch (const Napi::Error& e) {                                              \
    e.ThrowAsJavaScriptException();                                             \
    return (env).Undefined();                                                   \
  } catch (const std::exception& e) {                                           \
    Napi::Error::New((env), e.what()).ThrowAsJavaScriptException();             \
    return (env).Undefined();                                                   \
  } catch (...) {                                                               \
    Napi::Error::New((env), "Unknown native C++ error")                         \
        .ThrowAsJavaScriptException();                                          \
    return (env).Undefined();                                                   \
  }

#define TAYRA_CATCH_VOID(env)                                                   \
  } catch (const cv::Exception& e) {                                            \
    Napi::Error::New((env), e.what()).ThrowAsJavaScriptException();             \
    return;                                                                     \
  } catch (const Napi::Error& e) {                                              \
    e.ThrowAsJavaScriptException();                                             \
    return;                                                                     \
  } catch (const std::exception& e) {                                           \
    Napi::Error::New((env), e.what()).ThrowAsJavaScriptException();             \
    return;                                                                     \
  } catch (...) {                                                               \
    Napi::Error::New((env), "Unknown native C++ error")                         \
        .ThrowAsJavaScriptException();                                          \
    return;                                                                     \
  }
