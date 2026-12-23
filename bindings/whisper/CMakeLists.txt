cmake_minimum_required(VERSION 3.18)
project(puppet_whisper LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

if(NOT pybind11_DIR)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _pybind11_lookup_result
    ERROR_VARIABLE _pybind11_lookup_error
  )
  if(_pybind11_lookup_result OR NOT pybind11_DIR)
    message(FATAL_ERROR
      "pybind11 not found for ${Python_EXECUTABLE}. "
      "Install it with: pip install pybind11\n"
      "${_pybind11_lookup_error}"
    )
  endif()
endif()

find_package(pybind11 CONFIG REQUIRED)

set(WHISPER_ROOT "" CACHE PATH "Path to whisper.cpp build directory")
set(WHISPER_SRC "" CACHE PATH "Path to whisper.cpp source directory")

if(NOT WHISPER_ROOT)
  message(FATAL_ERROR "Set -DWHISPER_ROOT=/path/to/whisper.cpp/build")
endif()

if(NOT WHISPER_SRC)
  message(FATAL_ERROR "Set -DWHISPER_SRC=/path/to/whisper.cpp")
endif()

if(EXISTS "${WHISPER_ROOT}/bin/libwhisper.so")
  set(WHISPER_LIB_DIR "${WHISPER_ROOT}/bin")
elseif(EXISTS "${WHISPER_ROOT}/src/libwhisper.so")
  set(WHISPER_LIB_DIR "${WHISPER_ROOT}/src")
else()
  message(FATAL_ERROR "libwhisper.so not found in ${WHISPER_ROOT}/bin or ${WHISPER_ROOT}/src")
endif()

pybind11_add_module(puppet_whisper whisper_binding.cpp)

target_include_directories(puppet_whisper PRIVATE
  "${WHISPER_SRC}/include"
  "${WHISPER_SRC}/ggml/include"
)

target_link_directories(puppet_whisper PRIVATE "${WHISPER_LIB_DIR}")
target_link_libraries(puppet_whisper PRIVATE whisper)

set_target_properties(puppet_whisper PROPERTIES
  BUILD_RPATH "$ORIGIN/puppet_whisper_libs"
  INSTALL_RPATH "$ORIGIN/puppet_whisper_libs"
  BUILD_WITH_INSTALL_RPATH TRUE
)
