# Architecture & Contributor Guide

This guide documents the repository internals, build commands, and native N-API patterns required when adding or modifying bindings in `tayra-cv`.

## 1. Repository Layout

```
TayraCV/
├── cpp/
│   ├── addon.cpp                 # NODE_API_MODULE(tayra_cv, Init)
│   ├── constants.{hpp,cpp}       # OpenCV numeric constants
│   ├── common/
│   │   ├── instance_data.hpp     # TayraCVInstanceData + EnvResource per Napi::Env
│   │   ├── async_worker.hpp      # LambdaAsyncWorker<T> + QueueAsync()
│   │   ├── cv_error.hpp          # TAYRACV_TRY / TAYRACV_CATCH
│   │   ├── arg_parse.hpp         # OptInt/OptDouble/HasArg helpers
│   │   └── type_convert.{hpp,cpp}# Mat, Scalar, Point, Rect, Size conversions
│   ├── core/                     # MatWrap + core ops
│   └── <module>/                 # imgcodecs, imgproc, features2d, calib3d, objdetect,
│                                 # photo, video, videoio, highgui, ml, stitching, dnn
├── src/                          # TypeScript public wrappers + dist entry
├── scripts/
│   ├── build-opencv.mjs          # Static OpenCV 4.10.0 builder -> .opencv/install
│   ├── prebuild.mjs              # Copies build/Release/tayra-cv.node + checks ldd/otool
│   └── install.mjs               # Verified GitHub Release prebuild download or source fallback
├── test/                         # Vitest suite (29 tests across 9 files)
├── examples/                     # 11 runnable TypeScript examples
├── docs/                         # Developer documentation
└── CMakeLists.txt                # cmake-js configuration
```

## 2. Build, Test & Packaging Commands

```bash
# 1. Install JS/tooling dependencies
pnpm install

# 2. Build static OpenCV 4.10.0 (cached under .opencv/install once built)
node scripts/build-opencv.mjs

# Force a clean headless OpenCV rebuild (no GTK3 / X11 / Wayland / highgui)
TAYRACV_HEADLESS=1 node scripts/build-opencv.mjs --force

# Force a clean desktop GTK3 OpenCV rebuild on Linux
TAYRACV_GUI=1 node scripts/build-opencv.mjs --force

# 3. Compile C++ addon + bundle dist/ ESM, CJS, and .d.ts
HOME=/tmp pnpm exec cmake-js compile && pnpm exec tsup

# 4. Stage prebuilds/<platform>-<arch>/tayra-cv.node and verify shared libs
node scripts/prebuild.mjs
TAYRACV_HEADLESS=1 node scripts/prebuild.mjs --headless --pack
ldd prebuilds/linux-x64/tayra-cv.node

# 5. Typecheck, run tests (with explicit --expose-gc), run examples, and check tarball size
pnpm typecheck
NODE_OPTIONS="--expose-gc" pnpm test
for f in examples/*.ts; do [ "$f" = "examples/11-usb-camera.ts" ] || pnpm exec tsx "$f" || exit 1; done
npm pack --dry-run
```

## 3. Native C++ N-API Binding Patterns

### Pattern A: Safe Async Class Methods (`std::shared_ptr<State>` + `QueueAsync`)

Never capture raw `this` in a `QueueAsync` worker lambda—JS may garbage-collect the `Napi::ObjectWrap` instance while work is queued on libuv. Follow the pattern used in `cpp/videoio/videoio_ops.cpp`:

```cpp
class ExampleWrap : public Napi::ObjectWrap<ExampleWrap> {
 public:
  explicit ExampleWrap(const Napi::CallbackInfo& info)
      : Napi::ObjectWrap<ExampleWrap>(info), state_(std::make_shared<State>()) {}

 private:
  struct State {
    cv::VideoCapture cap;
    std::mutex mtx;
  };
  std::shared_ptr<State> state_;

  Napi::Value ReadAsync(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    TAYRACV_TRY
    auto state = state_;  // increment refcount before queuing worker
    struct Out {
      bool ok{false};
      cv::Mat frame;
    };
    return QueueAsync<Out>(
        env,
        [state]() {
          // Runs on libuv worker thread (never touch Napi::Env here)
          Out out;
          std::lock_guard<std::mutex> lock(state->mtx);
          out.ok = state->cap.read(out.frame);
          return out;
        },
        [](Napi::Env e, Out&& out) {
          // Runs on JS thread inside OnOK
          return MakeTuple(e, {Napi::Boolean::New(e, out.ok),
                               out.ok ? WrapMat(e, out.frame) : e.Null()});
        });
    TAYRACV_CATCH(env)
  }
};
```

### Pattern B: Per-`Napi::Env` State (`EnvResource` + `TayraCVInstanceData`)

Never store JS references or environment-scoped callbacks in file-level `static` maps—that breaks `worker_threads` isolation and leaks on worker teardown. Instead, subclass `EnvResource` (`cpp/common/instance_data.hpp`):

```cpp
struct MyEnvState final : public EnvResource {
  std::map<std::string, Napi::ThreadSafeFunction> handlers;
  ~MyEnvState() override {
    for (auto& [_, tsfn] : handlers) {
      tsfn.Release();
    }
  }
};

MyEnvState& GetMyState(Napi::Env env) {
  auto* data = GetInstanceData(env);
  auto it = data->resources.find("mymodule");
  if (it == data->resources.end()) {
    auto res = std::make_unique<MyEnvState>();
    auto* ptr = res.get();
    data->resources.emplace("mymodule", std::move(res));
    return *ptr;
  }
  return *static_cast<MyEnvState*>(it->second.get());
}
```

### Pattern C: Registering New Native Ops & Exporting in TypeScript

1. Expose your C++ registrar in `cpp/<module>/<module>_ops.hpp` and call it from `InitAddon()` in `cpp/addon.cpp`.
2. Add the `.cpp` file to `TAYRACV_SOURCES` in `CMakeLists.txt`.
3. Wrap the raw `native.*` binding in `src/<module>.ts` (calling `WrapMat` / `mat._wrap` on `Mat` wrappers) and re-export from `src/index.ts`.
4. Add unit + async tests in `test/`, then run:

```bash
HOME=/tmp pnpm exec cmake-js compile && pnpm exec tsup && pnpm typecheck && pnpm test
```

## 4. Static Linkage & Prebuild Verification

- `CMakeLists.txt` links static OpenCV (`-DBUILD_SHARED_LIBS=OFF`) with `-Wl,--exclude-libs=ALL` on Linux so bundled codecs (`zlib`, `libjpeg`, `libpng`, `libwebp`, `protobuf`, `flatbuffers`, `quirc`) remain private to `tayra-cv.node`.
- `scripts/prebuild.mjs` runs `ldd` (Linux) or `otool -L` (macOS) and fails immediately if any dynamic `libopencv_*`, `libprotobuf`, or `libdc1394` linkage is detected (and when `--headless` / `TAYRACV_HEADLESS=1` is passed, also rejects `libgtk`, `libgdk`, `libX11`, or `libwayland`).

## 5. GitHub Actions Workflows & Publishing

- **CI (`.github/workflows/ci.yml`)**: Runs on pushes/PRs, caches `.opencv/install`, compiles native addon + `tsup` bundle, verifies `pnpm prebuild`, `pnpm typecheck`, and `pnpm test`.
- **Release & Publish (`.github/workflows/publish.yml`)**: Runs on git tags `v*` (or `workflow_dispatch`):
  1. Builds `.tar.gz` prebuilds across `linux-x64` (`TAYRACV_HEADLESS=1` and `-gui`), `linux-arm64` (`TAYRACV_HEADLESS=1`), `darwin-arm64`, `darwin-x64`, and `win32-x64`.
  2. Generates `SHA256SUMS.txt` (`sha256sum tayra-cv-v*.tar.gz > SHA256SUMS.txt`) and attaches all artifacts to the GitHub Release.
  3. Runs `pnpm exec tsup` and publishes the thin npm package (`~215 kB`, excluding `prebuilds/`) via `pnpm publish --no-git-checks --provenance --access public`.
