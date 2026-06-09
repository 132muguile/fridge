#pragma once

#include <pthread.h>
#include <sched.h>

namespace fridge {

/** Avoid glibc TPP assert when RKNN/OpenCV threads mix with app worker threads. */
inline void normalizeCurrentThreadScheduling() {
    sched_param sp{};
    sp.sched_priority = 0;
    pthread_setschedparam(pthread_self(), SCHED_OTHER, &sp);
}

}  // namespace fridge
