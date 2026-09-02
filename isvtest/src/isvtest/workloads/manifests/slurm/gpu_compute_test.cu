// Self-validating GPU health test.  mcc defines __MUSA__ and provides the
// CUDA-like MUSA runtime API; nvcc continues to use the CUDA runtime path.
#if defined(__MUSA__)
#include <musa_runtime.h>
using gpu_error_t = musaError_t;
using gpu_device_prop_t = musaDeviceProp;
constexpr gpu_error_t gpu_success = musaSuccess;
#define gpu_malloc musaMalloc
#define gpu_free musaFree
#define gpu_memcpy musaMemcpy
#define gpu_memcpy_host_to_device musaMemcpyHostToDevice
#define gpu_memcpy_device_to_host musaMemcpyDeviceToHost
#define gpu_device_synchronize musaDeviceSynchronize
#define gpu_get_last_error musaGetLastError
#define gpu_get_device_count musaGetDeviceCount
#define gpu_get_device musaGetDevice
#define gpu_set_device musaSetDevice
#define gpu_get_device_properties musaGetDeviceProperties
#define gpu_pointer_get_attributes musaPointerGetAttributes
#define gpu_error_name musaGetErrorName
#define gpu_error_string musaGetErrorString
#define gpu_pointer_attributes_t musaPointerAttributes
#define gpu_memory_type_device musaMemoryTypeDevice
#define gpu_pointer_memory_type(attributes) ((attributes).type)
#define GPU_RUNTIME "MUSA"
#else
#include <cuda_runtime.h>
using gpu_error_t = cudaError_t;
using gpu_device_prop_t = cudaDeviceProp;
constexpr gpu_error_t gpu_success = cudaSuccess;
#define gpu_malloc cudaMalloc
#define gpu_free cudaFree
#define gpu_memcpy cudaMemcpy
#define gpu_memcpy_host_to_device cudaMemcpyHostToDevice
#define gpu_memcpy_device_to_host cudaMemcpyDeviceToHost
#define gpu_device_synchronize cudaDeviceSynchronize
#define gpu_get_last_error cudaGetLastError
#define gpu_get_device_count cudaGetDeviceCount
#define gpu_get_device cudaGetDevice
#define gpu_set_device cudaSetDevice
#define gpu_get_device_properties cudaGetDeviceProperties
#define gpu_pointer_get_attributes cudaPointerGetAttributes
#define gpu_error_name cudaGetErrorName
#define gpu_error_string cudaGetErrorString
#define gpu_pointer_attributes_t cudaPointerAttributes
#define gpu_memory_type_device cudaMemoryTypeDevice
#define gpu_pointer_memory_type(attributes) ((attributes).type)
#define GPU_RUNTIME "CUDA"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr int kCount = 1024;

__global__ void transform_kernel(const float* input, float* output, int count) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {
        // A device-computed result makes this more than a byte-pattern copy.
#ifdef ISVTEST_INJECT_MISMATCH
        // Test-only fault injection used by the negative oracle gate below.
        output[index] = input[index] * 3.0f + 2.0f;
#else
        output[index] = input[index] * 3.0f + 1.0f;
#endif
    }
}

bool check(gpu_error_t status, const char* operation) {
    if (status == gpu_success) {
        return true;
    }
    std::fprintf(stderr, "%s failed: %s (%s)\n", operation,
                 gpu_error_name(status), gpu_error_string(status));
    return false;
}

#if defined(__MUSA__)
bool has_single_scheduler_mapping() {
    // Slurm (and the MUSA device plugin) owns this variable.  Consume it as
    // inherited state; never manufacture a physical card assignment here.
    const char* visible = std::getenv("MTHREADS_VISIBLE_DEVICES");
    const bool unrestricted = visible != nullptr && std::strlen(visible) == 3 &&
                              (visible[0] == 'a' || visible[0] == 'A') &&
                              (visible[1] == 'l' || visible[1] == 'L') &&
                              (visible[2] == 'l' || visible[2] == 'L');
    if (visible == nullptr || visible[0] == '\0' || unrestricted) {
        std::fprintf(stderr,
                     "MTHREADS_VISIBLE_DEVICES must be one inherited device, not empty/all\n");
        return false;
    }
    for (const char* cursor = visible; *cursor != '\0'; ++cursor) {
        if (*cursor == ',' || *cursor == ' ' || *cursor == '\t' ||
            *cursor == '\n' || *cursor == '\r') {
            std::fprintf(stderr,
                         "MTHREADS_VISIBLE_DEVICES must identify exactly one inherited device\n");
            return false;
        }
    }
    return true;
}
#endif

bool check_device_pointer(const char* label, const void* pointer) {
    gpu_pointer_attributes_t attributes{};
    char operation[96];
    std::snprintf(operation, sizeof(operation), "gpuPointerGetAttributes(%s)", label);
    if (!check(gpu_pointer_get_attributes(&attributes, pointer), operation)) {
        return false;
    }
    if (gpu_pointer_memory_type(attributes) != gpu_memory_type_device ||
        attributes.device != 0) {
        std::fprintf(stderr,
                     "%s is not device memory on logical device 0 (type=%d device=%d)\n",
                     label, static_cast<int>(gpu_pointer_memory_type(attributes)),
                     attributes.device);
        return false;
    }
    std::printf("GPU_POINTER label=%s type=device device=0\n", label);
    return true;
}
}  // namespace

int main() {
    float host_input[kCount];
    float host_output[kCount] = {};
    for (int index = 0; index < kCount; ++index) {
        host_input[index] = static_cast<float>((index % 17) - 8) * 0.25f;
    }

    float* device_input = nullptr;
    float* device_output = nullptr;
    const size_t size = sizeof(host_input);
    int device_count = 0;
    bool ok = true;
#if defined(__MUSA__)
    ok = has_single_scheduler_mapping();
#endif
    if (ok) {
        ok = check(gpu_get_device_count(&device_count), "gpuGetDeviceCount");
    }
    if (ok && device_count != 1) {
        std::fprintf(stderr,
                     "%s runtime exposed %d devices; exactly one scheduler-visible device is required\n",
                     GPU_RUNTIME, device_count);
        ok = false;
    }
    if (ok) {
        // The scheduler's single allocation is always logical device 0 here.
        ok = check(gpu_set_device(0), "gpuSetDevice(0)");
    }
    int current_device = -1;
    if (ok) {
        ok = check(gpu_get_device(&current_device), "gpuGetDevice");
    }
    if (ok && current_device != 0) {
        std::fprintf(stderr, "current device is logical %d, expected logical device 0\n",
                     current_device);
        ok = false;
    }
    gpu_device_prop_t device_properties{};
    if (ok) {
        ok = check(gpu_get_device_properties(&device_properties, 0),
                   "gpuGetDeviceProperties(0)");
    }
    if (ok) {
        std::printf("GPU_DEVICE runtime=%s count=%d name=%s logical=0\n", GPU_RUNTIME,
                    device_count, device_properties.name);
#if defined(__MUSA__)
        if (std::strcmp(device_properties.name, "MTT S5000") != 0) {
            std::fprintf(stderr, "logical device 0 is '%s', expected MTT S5000\n",
                         device_properties.name);
            ok = false;
        }
#endif
    }
    if (ok) {
        ok = check(gpu_malloc(&device_input, size), "gpuMalloc(input)");
    }
    if (ok) {
        ok = check(gpu_malloc(&device_output, size), "gpuMalloc(output)");
    }
    if (ok) {
        ok = check_device_pointer("input", device_input);
    }
    if (ok) {
        ok = check_device_pointer("output", device_output);
    }
    if (ok) {
        ok = check(gpu_memcpy(device_input, host_input, size,
                              gpu_memcpy_host_to_device),
                   "gpuMemcpy(host-to-device)");
    }
    if (ok) {
        transform_kernel<<<(kCount + 255) / 256, 256>>>(device_input,
                                                         device_output,
                                                         kCount);
        ok = check(gpu_get_last_error(), "kernel launch");
    }
    if (ok) {
        ok = check(gpu_device_synchronize(), "gpuDeviceSynchronize");
    }
    if (ok) {
        ok = check(gpu_memcpy(host_output, device_output, size,
                              gpu_memcpy_device_to_host),
                   "gpuMemcpy(device-to-host)");
    }

    if (ok) {
        for (int index = 0; index < kCount; ++index) {
            const float expected = host_input[index] * 3.0f + 1.0f;
            if (std::fabs(host_output[index] - expected) > 1e-6f) {
                std::fprintf(stderr,
                             "result mismatch at %d: expected %.8f, got %.8f\n",
                             index, expected, host_output[index]);
                ok = false;
                break;
            }
        }
    }

    if (device_output != nullptr &&
        !check(gpu_free(device_output), "gpuFree(output)")) {
        ok = false;
    }
    if (device_input != nullptr && !check(gpu_free(device_input), "gpuFree(input)")) {
        ok = false;
    }

    if (!ok) {
        return 1;
    }
    std::printf("GPU_COMPUTE_OK runtime=%s elements=%d\n", GPU_RUNTIME, kCount);
    return 0;
}
