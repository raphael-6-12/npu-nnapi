#!/bin/sh
# Build with NDK r27c: test binary, the NNAPI C-API frontend (LD_PRELOAD in front of libneuralnetworks).
set -e
B=${NDK:-$HOME/tc/android-ndk-r27c}/toolchains/llvm/prebuilt/linux-x86_64/bin
cd "$(dirname "$0")"
CXX="$B/aarch64-linux-android30-clang++ -std=c++17 -O2 -Wall -Wextra -static-libstdc++"
$CXX -o build-conv_test tests/conv_test.cpp core/hta.cpp -ldl
$CXX -shared -fPIC -o build-libnnapi_hta.so frontend/nnapi_api.cpp core/hta.cpp -ldl
