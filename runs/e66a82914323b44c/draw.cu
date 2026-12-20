// Match one torch.randn(1024,10) per start per step. One Philox subsequence per element.
#include <curand_kernel.h>
extern "C" __global__ void draw(const long long *seeds, const long long *step, float *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seeds[blockIdx.y], i, 4ULL * *step, &state);
    x[blockIdx.y * 10240 + i] = curand_normal4(&state).x;
}
