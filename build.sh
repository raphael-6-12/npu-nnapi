#!/bin/sh
# Build with NDK r27c: core test, NNAPI C-API frontend (LD_PRELOAD), and the AIDL service (KSU module bin/).
# The service links against the phone's /system/lib64/libbinder_ndk.so (platform API: service manager, thread pool);
# AIDL stubs are generated with SDK build-tools' aidl (--lang=ndk) from third_party/aidl (frozen V4 + imports).
set -e
B=${NDK:-$HOME/tc/android-ndk-r27c}/toolchains/llvm/prebuilt/linux-x86_64/bin
AIDL=${AIDL:-$HOME/tools/dl-buildtools/android-15/aidl}
cd "$(dirname "$0")"
CXX="$B/aarch64-linux-android33-clang++ -std=c++17 -O2 -Wall -Wextra -static-libstdc++"
$CXX -o build-conv_test tests/conv_test.cpp core/hta.cpp -ldl
$CXX -shared -fPIC -o build-libnnapi_hta.so frontend/nnapi_api.cpp core/hta.cpp -ldl

A=third_party/aidl
if [ ! -d gen/src ]; then
	$AIDL --lang=ndk --structured --stability=vintf --version=4 --hash=$(cat $A/nn4/.hash) -I $A/nn4 -I $A/common2 -I $A/gfx5 \
		-o gen/src -h gen/include $(find $A/nn4 -name '*.aidl')
	$AIDL --lang=ndk --structured --stability=vintf --version=2 -I $A/common2 -o gen/src -h gen/include $(find $A/common2 -name '*.aidl')
	$AIDL --lang=ndk --structured --stability=vintf --version=5 -I $A/common2 -I $A/gfx5 -o gen/src -h gen/include $(find $A/gfx5 -name '*.aidl')
fi
[ -f build/devlib/libbinder_ndk.so ] || { mkdir -p build/devlib; adb pull /system/lib64/libbinder_ndk.so build/devlib/; }
mkdir -p build/obj
for f in $(find gen/src -name '*.cpp'); do
	o=build/obj/$(echo $f | tr / _).o
	[ "$o" -nt "$f" ] || $CXX -Ithird_party/include -Igen/include -c $f -o $o &
done
wait
# oss-gpu: official TFLite 2.16.1 Android builds (Apache-2.0; C API + GPU delegate), the matching schema and flatbuffers.
T=third_party/tflite
if [ ! -f $T/.done ]; then
	mkdir -p $T && (
		cd $T
		for a in tensorflow-lite tensorflow-lite-gpu; do
			curl -sfL -o $a.aar https://repo1.maven.org/maven2/org/tensorflow/$a/2.16.1/$a-2.16.1.aar
			unzip -qo $a.aar 'jni/arm64-v8a/*' 'headers/*' -d $a
		done
		curl -sfL -o schema_generated.h https://raw.githubusercontent.com/tensorflow/tensorflow/v2.16.1/tensorflow/lite/schema/schema_generated.h
		curl -sfL https://github.com/google/flatbuffers/archive/refs/tags/v23.5.26.tar.gz | tar xz flatbuffers-23.5.26/include
		for h in core/async/c/types.h core/c/registration_external.h; do # included by c_api.h, not in the AAR
			mkdir -p extra/tensorflow/lite/$(dirname $h)
			curl -sfL -o extra/tensorflow/lite/$h https://raw.githubusercontent.com/tensorflow/tensorflow/v2.16.1/tensorflow/lite/$h
		done
	) && touch $T/.done
fi
TFI="-I$T -I$T/flatbuffers-23.5.26/include -I$T/tensorflow-lite/headers -I$T/tensorflow-lite-gpu/headers -I$T/extra"
$CXX -Ithird_party/include -Igen/include $TFI -o build-oss-hta-service service/service.cpp core/hta.cpp gpu/tfl.cpp build/obj/*.o \
	-Lbuild/devlib -lbinder_ndk -llog -ldl
mkdir -p ksu-module/bin && cp build-oss-hta-service ksu-module/bin/oss-hta-service
cp $T/tensorflow-lite/jni/arm64-v8a/libtensorflowlite_jni.so $T/tensorflow-lite-gpu/jni/arm64-v8a/libtensorflowlite_gpu_jni.so ksu-module/bin/
