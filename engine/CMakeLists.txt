cmake_minimum_required(VERSION 3.28)
project(qwen38_engine LANGUAGES CXX CUDA)

# sm_120a: arch-specific features (block-scaled FP4 MMA) are only available on the "a" target.
set(CMAKE_CUDA_ARCHITECTURES 120a)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo --expt-relaxed-constexpr")
if(MSVC)
  # CCCL needs the conforming preprocessor; the CUDA headers are UTF-8 (cl defaults to the ANSI code page).
  set(Q27_MSVC_FLAGS /utf-8 /Zc:preprocessor /Zc:__cplusplus /D_CRT_SECURE_NO_WARNINGS)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${Q27_MSVC_FLAGS}>")
  string(REPLACE ";" "," Q27_MSVC_FLAGS_CSV "${Q27_MSVC_FLAGS}")
  add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${Q27_MSVC_FLAGS_CSV}>")
  # The C ABI in capi.cc carries no export annotations; export everything from q27.dll.
  set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
  # Hybrid CRT: the C++ runtime (vcruntime, msvcp) linked statically and the Universal CRT from the system's
  # ucrtbase.dll, so q27.dll needs no VC++ redistributable and shares the heap and the environment with Python
  # (a static UCRT would keep its own copy of the environment, blind to os.environ set after the load).
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  set(Q27_UCRT "ucrt$<$<CONFIG:Debug>:d>.lib")
endif()

find_package(CUDAToolkit REQUIRED)

# Phase M: the code shared by every model (src/common) is an object library; each model (architecture) is a shared
# library with a C ABI of its own (src/models/<model>), used by the Python frontend (which picks the library by the
# checkpoint's config.json model_type, engine/python/q27lib.py) and by the kernel tests (ctypes). The shared kernels
# that take a model type as a template argument are headers (src/common/*.cuh), instantiated by each model's library.
# Include paths keep the layers apart: common sees only common; a model sees common and itself.
add_library(qjet_common OBJECT
  src/common/common.cc
  src/common/json.cc
  src/common/safetensors.cc
  src/common/prefetch.cc
  src/common/row_reader.cc
  src/common/memory.cc
  src/common/kernels.cu
  src/common/gemm_mma.cu
  src/common/skinny.cu
  src/common/skinny_a4x2.cu
  src/common/gguf.cu
  src/common/sampling.cu
  src/common/video_mp4.cc
  src/common/video_mkv.cc
  src/third_party/libwebm/mkvparser/mkvparser.cc
  src/common/video_nvdec.cu
  src/common/vision.cu
  src/common/mmproj.cc
  src/common/capi.cc
)
target_include_directories(qjet_common PRIVATE src/common src/third_party src/third_party/libwebm)
target_link_libraries(qjet_common PRIVATE CUDA::cudart)

# qjet_add_model(<target> <output name> <model directory> <sources...>): a model's library, the common objects linked
# in.
function(qjet_add_model target output dir)
  add_library(${target} SHARED ${ARGN} $<TARGET_OBJECTS:qjet_common>)
  set_target_properties(${target} PROPERTIES OUTPUT_NAME ${output})
  target_include_directories(${target} PRIVATE src/models/${dir} src/common)
  target_link_libraries(${target} PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
  if(MSVC)
    target_link_options(${target} PRIVATE "/NODEFAULTLIB:lib${Q27_UCRT}" "/DEFAULTLIB:${Q27_UCRT}")
  endif()
endfunction()

# Qwen3.8-27B (config.json model_type qwen3_5): libq27.so / q27.dll.
qjet_add_model(q27 q27 qwen38_27b
  src/models/qwen38_27b/weights.cc
  src/models/qwen38_27b/norm.cu
  src/models/qwen38_27b/gdn.cu
  src/models/qwen38_27b/attention.cu
  src/models/qwen38_27b/draft.cu
  src/models/qwen38_27b/draft.cc
  src/models/qwen38_27b/model.cc
  src/models/qwen38_27b/capi.cc
)

# Qwen4 (GGUF architecture qwen4exp; config.json model_type qwen4_moe): libqwen4.so / qwen4.dll.
qjet_add_model(qwen4 qwen4 qwen4
  src/models/qwen4/ops.cu
  src/models/qwen4/gdn.cu
  src/models/qwen4/model.cc
  src/models/qwen4/dflash.cc
  src/models/qwen4/spec.cc
  src/models/qwen4/seqs.cc
  src/models/qwen4/lanes.cc
  src/models/qwen4/vision.cc
  src/models/qwen4/ple_io.cc
  src/models/qwen4/capi.cc
)

