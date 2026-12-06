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
$CXX -Ithird_party/include -Igen/include -o build-oss-hta-service service/service.cpp core/hta.cpp build/obj/*.o \
	-Lbuild/devlib -lbinder_ndk -llog -ldl
mkdir -p ksu-module/bin && cp build-oss-hta-service ksu-module/bin/oss-hta-service
