#pragma once

#include <napi.h>
#include <opencv2/core.hpp>
#include <exception>
#include <functional>
#include <utility>

namespace tayracv {

template <typename T>
class LambdaAsyncWorker : public Napi::AsyncWorker {
 public:
  using WorkFn = std::function<T()>;
  using ConvertFn = std::function<Napi::Value(Napi::Env, T&&)>;

  LambdaAsyncWorker(Napi::Env env, WorkFn work, ConvertFn convert)
      : Napi::AsyncWorker(env),
        deferred_(Napi::Promise::Deferred::New(env)),
        work_(std::move(work)),
        convert_(std::move(convert)) {}

  Napi::Promise Promise() const { return deferred_.Promise(); }

 protected:
  void Execute() override {
    try {
      result_ = work_();
    } catch (const cv::Exception& e) {
      SetError(e.what());
    } catch (const std::exception& e) {
      SetError(e.what());
    } catch (...) {
      SetError("Unknown native C++ error in async worker");
    }
  }

  void OnOK() override {
    Napi::Env env = Env();
    Napi::HandleScope scope(env);
    try {
      Napi::Value val = convert_(env, std::move(result_));
      deferred_.Resolve(val);
    } catch (const std::exception& e) {
      deferred_.Reject(Napi::Error::New(env, e.what()).Value());
    }
  }

  void OnError(const Napi::Error& error) override {
    deferred_.Reject(error.Value());
  }

 private:
  Napi::Promise::Deferred deferred_;
  WorkFn work_;
  ConvertFn convert_;
  T result_{};
};

template <>
class LambdaAsyncWorker<void> : public Napi::AsyncWorker {
 public:
  using WorkFn = std::function<void()>;

  LambdaAsyncWorker(Napi::Env env, WorkFn work)
      : Napi::AsyncWorker(env),
        deferred_(Napi::Promise::Deferred::New(env)),
        work_(std::move(work)) {}

  Napi::Promise Promise() const { return deferred_.Promise(); }

 protected:
  void Execute() override {
    try {
      work_();
    } catch (const cv::Exception& e) {
      SetError(e.what());
    } catch (const std::exception& e) {
      SetError(e.what());
    } catch (...) {
      SetError("Unknown native C++ error in async worker");
    }
  }

  void OnOK() override {
    Napi::Env env = Env();
    deferred_.Resolve(env.Undefined());
  }

  void OnError(const Napi::Error& error) override {
    deferred_.Reject(error.Value());
  }

 private:
  Napi::Promise::Deferred deferred_;
  WorkFn work_;
};

template <typename T>
inline Napi::Promise QueueAsync(
    Napi::Env env,
    typename LambdaAsyncWorker<T>::WorkFn work,
    typename LambdaAsyncWorker<T>::ConvertFn convert) {
  auto* worker = new LambdaAsyncWorker<T>(env, std::move(work), std::move(convert));
  Napi::Promise promise = worker->Promise();
  worker->Queue();
  return promise;
}

inline Napi::Promise QueueAsyncVoid(
    Napi::Env env,
    LambdaAsyncWorker<void>::WorkFn work) {
  auto* worker = new LambdaAsyncWorker<void>(env, std::move(work));
  Napi::Promise promise = worker->Promise();
  worker->Queue();
  return promise;
}

}  // namespace tayracv
