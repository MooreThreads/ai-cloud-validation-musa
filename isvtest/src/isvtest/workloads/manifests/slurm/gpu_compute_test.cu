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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr int kCount = 1024;
constexpr int kGuardElements = 16;
constexpr int kAllocationElements = kCount + 2 * kGuardElements;
constexpr size_t kAllocationBytes = sizeof(float) * kAllocationElements;

// Keep every region distinct so an overrun or an accidental input write cannot
// be mistaken for an intact allocation.  The output payload poison is also
// deliberately different from every valid answer.
constexpr float kInputFrontCanary = 101.125f;
constexpr float kInputBackCanary = 102.25f;
constexpr float kOutputFrontCanary = 201.375f;
constexpr float kOutputBackCanary = 202.5f;
constexpr float kOutputPayloadPoison = -7777.75f;

std::uint64_t fnv1a_hash(const void* data, size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    std::uint64_t hash = 14695981039346656037ull;
    for (size_t index = 0; index < size; ++index) {
        hash ^= bytes[index];
        hash *= 1099511628211ull;
    }
    return hash;
}

__global__ void transform_kernel(const float* input, float* output, int count) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {
#ifdef ISVTEST_INJECT_NOOP
        // Test-only negative control: leave the non-answer poison untouched.
        (void)input;
        (void)output;
        (void)count;
#else
        // A device-computed result makes this more than a byte-pattern copy.
#ifdef ISVTEST_INJECT_MISMATCH
        // Test-only fault injection used by the negative oracle gate below.
        output[index] = input[index] * 3.0f + 2.0f;
#else
        output[index] = input[index] * 3.0f + 1.0f;
#endif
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

bool check_guard_region(const char* label, const float* values, float expected) {
    bool intact = true;
    for (int index = 0; index < kGuardElements; ++index) {
        if (values[index] != expected) {
            std::fprintf(stderr,
                         "GPU_GUARD label=%s status=failed index=%d expected=%.8f got=%.8f\n",
                         label, index, expected, values[index]);
            intact = false;
        }
    }
    if (intact) {
        std::printf("GPU_GUARD label=%s elements=%d value=%.8f status=ok\n", label,
                    kGuardElements, expected);
    }
    return intact;
}

bool check_payload(const float* input, const float* output) {
    int mismatches = 0;
    for (int index = 0; index < kCount; ++index) {
        const float expected = input[index] * 3.0f + 1.0f;
        if (std::fabs(output[index] - expected) > 1e-6f) {
            if (mismatches == 0) {
                std::fprintf(stderr,
                             "result mismatch at %d: expected %.8f, got %.8f\n",
                             index, expected, output[index]);
            }
            ++mismatches;
        }
    }
    std::printf("GPU_ORACLE elements=%d mismatches=%d status=%s\n", kCount,
                mismatches, mismatches == 0 ? "ok" : "failed");
    return mismatches == 0;
}
}  // namespace

int main() {
    float host_input_storage[kAllocationElements];
    float host_output_storage[kAllocationElements];
    float host_input_after[kAllocationElements] = {};
    float* const host_input = host_input_storage + kGuardElements;
    float* const host_output = host_output_storage + kGuardElements;

    for (int index = 0; index < kGuardElements; ++index) {
        host_input_storage[index] = kInputFrontCanary;
        host_input_storage[kGuardElements + kCount + index] = kInputBackCanary;
        host_output_storage[index] = kOutputFrontCanary;
        host_output_storage[kGuardElements + kCount + index] = kOutputBackCanary;
    }
    for (int index = 0; index < kCount; ++index) {
        host_input[index] = static_cast<float>((index % 17) - 8) * 0.25f;
        host_output[index] = kOutputPayloadPoison;
    }
    const std::uint64_t input_hash_before =
        fnv1a_hash(host_input_storage, kAllocationBytes);

    float* device_input_storage = nullptr;
    float* device_output_storage = nullptr;
    const size_t size = kAllocationBytes;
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
        std::printf("GPU_DEVICE runtime=%s count=%d name=%s\n", GPU_RUNTIME,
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
        ok = check(gpu_malloc(&device_input_storage, size), "gpuMalloc(input)");
    }
    if (ok) {
        ok = check(gpu_malloc(&device_output_storage, size), "gpuMalloc(output)");
    }
    if (ok) {
        ok = check_device_pointer("input_base", device_input_storage);
    }
    if (ok) {
        ok = check_device_pointer("output_base", device_output_storage);
    }
    float* const device_input_interior =
        device_input_storage == nullptr ? nullptr : device_input_storage + kGuardElements;
    float* const device_output_interior =
        device_output_storage == nullptr ? nullptr : device_output_storage + kGuardElements;
    if (ok) {
        ok = check_device_pointer("input", device_input_interior);
    }
    if (ok) {
        ok = check_device_pointer("output", device_output_interior);
    }
    if (ok) {
        ok = check(gpu_memcpy(device_input_storage, host_input_storage, size,
                              gpu_memcpy_host_to_device),
                   "gpuMemcpy(host-to-device)");
    }
    if (ok) {
        ok = check(gpu_memcpy(device_output_storage, host_output_storage, size,
                              gpu_memcpy_host_to_device),
                   "gpuMemcpy(output-host-to-device)");
    }
    if (ok) {
        transform_kernel<<<(kCount + 255) / 256, 256>>>(device_input_interior,
                                                         device_output_interior,
                                                         kCount);
        ok = check(gpu_get_last_error(), "kernel launch");
    }
    if (ok) {
        ok = check(gpu_device_synchronize(), "gpuDeviceSynchronize");
    }
    bool output_copy_ok = false;
    if (ok) {
        output_copy_ok = check(gpu_memcpy(host_output_storage, device_output_storage, size,
                                          gpu_memcpy_device_to_host),
                               "gpuMemcpy(device-to-host)");
        ok = output_copy_ok;
    }

    bool input_copy_ok = false;
    if (ok) {
        // Copy the complete input allocation back after synchronization.  The
        // immutable host copy and hash prove that the kernel did not mutate it.
        input_copy_ok = check(gpu_memcpy(host_input_after, device_input_storage, size,
                                         gpu_memcpy_device_to_host),
                              "gpuMemcpy(input-device-to-host)");
        ok = input_copy_ok;
    }
    if (input_copy_ok) {
        const std::uint64_t input_hash_after = fnv1a_hash(host_input_after, size);
        const bool input_unchanged =
            input_hash_before == input_hash_after &&
            std::memcmp(host_input_storage, host_input_after, size) == 0;
        if (!input_unchanged) {
            std::fprintf(stderr,
                         "GPU_INPUT_UNCHANGED status=failed before=%llu after=%llu\n",
                         static_cast<unsigned long long>(input_hash_before),
                         static_cast<unsigned long long>(input_hash_after));
            ok = false;
        } else {
            std::printf("GPU_INPUT_UNCHANGED bytes=%zu hash=%llu status=ok\n", size,
                        static_cast<unsigned long long>(input_hash_before));
        }
    }
    if (output_copy_ok && input_copy_ok) {
        // Guard checks are intentionally independent: report every side even
        // when one side is corrupted instead of short-circuiting at the first
        // failure.
        bool guards_ok = true;
        guards_ok = check_guard_region("input_front", host_input_storage,
                                       kInputFrontCanary) && guards_ok;
        guards_ok = check_guard_region("input_back",
                                       host_input_storage + kGuardElements + kCount,
                                       kInputBackCanary) && guards_ok;
        guards_ok = check_guard_region("output_front", host_output_storage,
                                       kOutputFrontCanary) && guards_ok;
        guards_ok = check_guard_region("output_back",
                                       host_output_storage + kGuardElements + kCount,
                                       kOutputBackCanary) && guards_ok;
        ok = guards_ok && ok;
        // Keep the payload oracle separate from the guard result so a guard
        // fault cannot hide a bad (or poison) payload diagnosis.
        const bool payload_ok = check_payload(host_input, host_output);
        ok = payload_ok && ok;
    }

    if (device_output_storage != nullptr &&
        !check(gpu_free(device_output_storage), "gpuFree(output)")) {
        ok = false;
    }
    if (device_input_storage != nullptr &&
        !check(gpu_free(device_input_storage), "gpuFree(input)")) {
        ok = false;
    }

    if (!ok) {
        return 1;
    }
    std::printf("GPU_COMPUTE_OK runtime=%s elements=%d\n", GPU_RUNTIME, kCount);
    return 0;
}
