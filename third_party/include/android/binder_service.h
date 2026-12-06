// Platform libbinder_ndk service-manager and thread-pool API (not in the NDK).
#pragma once
#include <android/binder_status.h>
#include <android/binder_ibinder.h>
__BEGIN_DECLS
binder_exception_t AServiceManager_addService(AIBinder *binder, const char *instance);
bool ABinderProcess_setThreadPoolMaxThreadCount(uint32_t numThreads);
void ABinderProcess_startThreadPool(void);
void ABinderProcess_joinThreadPool(void);
__END_DECLS
