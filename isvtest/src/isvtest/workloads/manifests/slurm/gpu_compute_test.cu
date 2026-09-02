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
#define gpu_set_device musaSetDevice
#define gpu_get_device_properties musaGetDeviceProperties
#define gpu_error_name musaGetErrorName
#define gpu_error_string musaGetErrorString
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
#define gpu_set_device cudaSetDevice
#define gpu_get_device_properties cudaGetDeviceProperties
#define gpu_error_name cudaGetErrorName
#define gpu_error_string cudaGetErrorString
#define GPU_RUNTIME "CUDA"
#endif

#include <cmath>
#include <cstdio>

namespace {
constexpr int kCount = 1024;

__global__ void transform_kernel(const float* input, float* output, int count) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {
        // A device-computed result makes this more than a byte-pattern copy.
        output[index] = input[index] * 3.0f + 1.0f;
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
    bool ok = check(gpu_get_device_count(&device_count), "gpuGetDeviceCount");
    if (ok && device_count < 1) {
        std::fprintf(stderr, "no GPU devices reported by %s runtime\n", GPU_RUNTIME);
        ok = false;
    }
    if (ok) {
        // Slurm exposes the allocated GPU as visible device 0 inside the job.
        ok = check(gpu_set_device(0), "gpuSetDevice(0)");
    }
    gpu_device_prop_t device_properties{};
    if (ok) {
        ok = check(gpu_get_device_properties(&device_properties, 0),
                   "gpuGetDeviceProperties(0)");
    }
    if (ok) {
        std::printf("GPU_DEVICE runtime=%s count=%d name=%s\n", GPU_RUNTIME,
                    device_count, device_properties.name);
    }
    if (ok) {
        ok = check(gpu_malloc(&device_input, size), "gpuMalloc(input)");
    }
    if (ok) {
        ok = check(gpu_malloc(&device_output, size), "gpuMalloc(output)");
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
