#!/system/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Declare android.hardware.neuralnetworks.IDevice/oss-hta and /oss-gpu (VINTF fragment, overlayfs on the manifest dir) and
# label it like other NN HALs (vendor_service_contexts + one line, file bind mount), without touching the
# read-only vendor partition. Safe to re-run: skips paths something already mounted over.
MODDIR=${0%/*}
MAN=/vendor/etc/vintf/manifest
CTX=/vendor/etc/selinux/vendor_service_contexts

if ! grep -q " $MAN " /proc/mounts; then
	U=$MODDIR/ovl/upper W=$MODDIR/ovl/work M=/dev/oss_npu_vintf
	mkdir -p "$U" "$W" "$M"
	cp -f "$MODDIR/oss-hta.xml" "$U/oss-hta.xml"
	chmod 0644 "$U/oss-hta.xml"
	chcon u:object_r:vendor_configs_file:s0 "$U/oss-hta.xml"
	mount -t overlay overlay -o "lowerdir=$MAN,upperdir=$U,workdir=$W" "$M" &&
		chcon u:object_r:vendor_configs_file:s0 "$M" && mount -o bind "$M" "$MAN"
fi

if ! grep -q " $CTX " /proc/mounts; then
	{
		cat "$CTX"
		echo 'android.hardware.neuralnetworks.IDevice/oss-hta u:object_r:hal_neuralnetworks_service:s0'
		echo 'android.hardware.neuralnetworks.IDevice/oss-gpu u:object_r:hal_neuralnetworks_service:s0'
	} > "$MODDIR/vendor_service_contexts"
	chmod 0644 "$MODDIR/vendor_service_contexts"
	chcon u:object_r:vendor_service_contexts_file:s0 "$MODDIR/vendor_service_contexts"
	mount -o bind "$MODDIR/vendor_service_contexts" "$CTX"
fi
