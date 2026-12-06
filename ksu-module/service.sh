#!/system/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Run the oss-hta / oss-gpu NNAPI service like Qualcomm's NN HAL: user system, SELinux domain vendor_hal_neuralnetworks_default
# (NPU device access, NNAPI client binder rules). Respawns it; if it keeps crashing, withdraws the VINTF declaration,
# because NNAPI clients wait forever for a declared instance.
MODDIR=${0%/*}
BB=/data/adb/ksu/bin/busybox
RUN=/dev/oss_npu   # /data/adb is root-only; the system user execs from tmpfs
mkdir -p $RUN
# the service and the TFLite libraries oss-gpu dlopens from the binary's directory
cp -f $MODDIR/bin/oss-hta-service $MODDIR/bin/libtensorflowlite*.so $RUN/
chmod 755 $RUN $RUN/*
chcon u:object_r:vendor_hal_neuralnetworks_default_exec:s0 $RUN/*

# servicemanager caches the VINTF manifests and service_contexts: a new apex-info-list mtime makes it re-read
# the manifests, a policy load makes it re-read the contexts (the post-fs-data mounts may come after its first read).
touch /apex/apex-info-list.xml
ksud sepolicy patch "$(cat $MODDIR/sepolicy.rule)"

n=0
while [ $n -lt 5 ]; do
	t=$(date +%s)
	# /vendor/lib64/egl: TFLite's GPU library initialises EGL on load, and Mesa's libEGL_adreno needs libgallium_dri
	# from there (run from /dev, the binary gets no sphal namespace).
	# Qualcomm's NN HAL cpu group (latency_sensitive); the service pins itself to the big cores.
	LD_LIBRARY_PATH=/system/lib64:/vendor/lib64:/vendor/lib64/egl sh -c 'echo $$ > /dev/cpuctl/nnapi-hal/cgroup.procs; exec "$@"' sh \
		$BB setuidgid system runcon u:r:vendor_hal_neuralnetworks_default:s0 $RUN/oss-hta-service
	[ $(($(date +%s) - t)) -gt 60 ] && n=0 || n=$((n + 1))
	sleep 2
done
log -t oss-hta "service.sh: oss-hta-service keeps exiting; withdrawing the oss-hta VINTF declaration"
umount /vendor/etc/vintf/manifest
touch /apex/apex-info-list.xml
