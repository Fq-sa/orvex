#import <Metal/Metal.h>
#include <mach/mach.h>
extern "C" uint64_t metal_bytes() {
    static id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    return gpu.currentAllocatedSize;
}
extern "C" uint64_t resident_bytes() {
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t n = MACH_TASK_BASIC_INFO_COUNT;
    return task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &n)
               == KERN_SUCCESS ? info.resident_size : 0;
}
