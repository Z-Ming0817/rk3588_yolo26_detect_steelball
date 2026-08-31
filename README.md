# rk3588_yolo26_detect_steelball
## What this is
A small C++ application that runs a YOLO-based detector (yolo26) on Rockchip RK3588 hardware to detect steel balls. It packages device-specific headers and helpers (RKNN + RGA) and includes source for both camera-based and single-image inference workflows.

### Stack
- **Language(s):** C++ (native)
- **Framework / runtime:** CMake-based native build (target: RK3588 / aarch64)
- **Notable libraries / platform components:** RKNN (rknn_api headers present), Rockchip RGA (3rdparty/rga includes), standard C++ runtime. (Model weights live in weights/; the repo includes headers to integrate with Rockchip device SDKs.)

## How it's organized
Top-level entries (important ones only):
```
CMakeLists.txt            # project build manifest
build-rk3588.sh           # helper script to build for RK3588
LICENSE
README.md

3rdparty/                 # Rockchip RGA headers/libs for RK3588
  rga/RK3588/include/     # many RGA/drm/im2d headers (rga.h, im2d_*.h, RockchipRga.h, ...)
librknn_api/              # rknn API headers (rknn_api.h, rknn_matmul_api.h)
images/                   # example input images (e.g. 11.jpg)
weights/                  # model weights / rknn files (models used at runtime)

src/                      # application source
  yolo26_cam.cpp          # camera-based inference main
  yolo26_cam_async.cpp    # async camera variant
  yolo26_img.cpp          # single-image inference
  draw/                   # drawing/visualization helpers
  engine/                 # inference engine wrapper code
  pool/                   # worker/thread pool utilities
  process/                # image / preprocessing pipeline
  task/                   # task definitions / scheduling
  types/                  # shared data types
  utils/                  # helpers (I/O, logging, config)
```

How it fits together:
- The CMakeLists.txt builds native C++ executables that couple model runtime (RKNN) with Rockchip RGA acceleration via headers under 3rdparty and librknn_api. The src/ tree contains two main runtime entry points: yolo26_cam* for camera streaming inference and yolo26_img for running detection on a single image. Engine/ holds the RKNN wrapper and process/ contains preprocessing/ postprocessing so the main binaries orchestrate capture → preprocess → inference → draw/save.

## How to run it
Shortest path from a fresh clone to a device-ready build (high-level):

1) On a development machine or on the RK3588 target (depending on cross-build needs):
- If building natively on the target:
  ```
  mkdir build
  cd build
  cmake ..
  make -j$(nproc)
  ```
- If cross-compiling for RK3588, the repo includes a helper:
  ```
  ./build-rk3588.sh
  ```

2) After build you should have executables corresponding to the source files (examples):
  - yolo26_cam        (camera-based inference)
  - yolo26_cam_async  (async camera variant)
  - yolo26_img        (single-image inference)

3) Prepare runtime files on the RK3588 device:
  - Place the compiled binaries on the RK3588.
  - Copy required model files into weights/ on the device (RKNN or model formats expected by the RKNN runtime).
  - Ensure RKNN runtime library and RGA shared libraries are installed on the device and visible to the loader (set LD_LIBRARY_PATH or install to system locations).

4) Run (example):
  ```
  ./yolo26_img ./weights/<model.rknn> images/11.jpg
  ```
  or
  ```
  ./yolo26_cam ./weights/<model.rknn>    # starts camera inference
  ```
  (Exact CLI flags / positional args are implemented in the source — see src/yolo26_img.cpp and src/yolo26_cam.cpp for the supported options.)

Notes / required environment:
- RKNN runtime and Rockchip RGA libs must be present on the RK3588 target.
- Models in weights/ must match the RKNN format used by the engine wrapper.
- Camera device nodes / permissions must allow access for camera executables.

## Try asking
- Which exact model filename and format does src/engine expect in weights/ (e.g. .rknn)? I can point to the code path that loads the model.
- Where are the CLI flags parsed for camera resolution / device (look in src/yolo26_cam.cpp) — want me to extract the usage and example command-line?
- Would you like a fleshed-out README section with concrete build-and-run commands, required RKNN/RGA packages, and a short example (including expected CLI flags and example output image names)?
