#!/bin/sh
# Dev loop: replace the running oss-hta service on the phone with ksu-module/bin/oss-hta-service (module copy +
# the tmpfs copy service.sh execs); service.sh respawns it (cpu group + big cores).
ADB=${ADB:-adb.exe}
cd "$(dirname "$0")/.." && $ADB push ksu-module/bin/oss-hta-service /data/local/tmp/oss-hta-service.new >/dev/null &&
$ADB shell 'su -c "M=/data/adb/modules/oss_npu; cp /data/local/tmp/oss-hta-service.new \$M/bin/oss-hta-service
rm -f /dev/oss_npu/oss-hta-service; mv /data/local/tmp/oss-hta-service.new /dev/oss_npu/oss-hta-service
chmod 755 /dev/oss_npu/oss-hta-service; chcon u:object_r:vendor_hal_neuralnetworks_default_exec:s0 /dev/oss_npu/oss-hta-service
kill \$(pidof oss-hta-service); sleep 3
ps -o PID,USER,LABEL,ARGS -p \$(pidof oss-hta-service) | tail -1"'
