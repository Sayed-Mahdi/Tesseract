// Geometry experiment on ordinary BF16. No device configuration calls.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cublas_v2.h>
#include <cublasLt.h>
using BF = __nv_bfloat16;
using X2 = __nv_bfloat162;
using word = uint32_t;

// k is the logical K in BF16 elements. Packed pair at (8h+2u,8h+2u+1).
template <int R>
__global__ void permute(const word *__restrict__ in, word *__restrict__ packed, int rows,
                        int k) {
    int j = blockIdx.x, base = blockIdx.y * R, t = threadIdx.x;
    int r = base + t / 4, c = j * 8 + (t & 3);
    if constexpr (R == 16) {
        int a = (r % rows) * (k / 2) + c, b = ((r + 8) % rows) * (k / 2) + c;
        uint4 v = make_uint4(in[a], in[b], in[a + 4], in[b + 4]);
        ((uint4 *)packed)[((base / 16) * (k / 16) + j) * 32 + t] = v;
    } else {
        int a = (r % rows) * (k / 2) + c;
        ((uint2 *)packed)[((base / 8) * (k / 16) + j) * 32 + t] = make_uint2(in[a], in[a + 4]);
    }
}
template <int R>
__global__ void recover(const word *__restrict__ packed, word *__restrict__ out, int k) {
    int j = blockIdx.x, base = blockIdx.y * R, t = threadIdx.x;
    int a = (base + t / 4) * (k / 2) + j * 8 + (t & 3);
    if constexpr (R == 16) {
        uint4 v = ((const uint4 *)packed)[((base / 16) * (k / 16) + j) * 32 + t];
        out[a] = v.x;
        out[a + 8 * (k / 2)] = v.y;
        out[a + 4] = v.z;
        out[a + 8 * (k / 2) + 4] = v.w;
    } else {
        uint2 v = ((const uint2 *)packed)[((base / 8) * (k / 16) + j) * 32 + t];
        out[a] = v.x;
        out[a + 4] = v.y;
    }
}
__device__ __forceinline__ void mul(float (&acc)[4], const uint4 a, const uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
template <int M, int K, bool PACK>
__global__ void w8(const uint2 *__restrict__ w, const word *__restrict__ x, BF *__restrict__ y,
                   int n) {
    const int tile = blockIdx.x, lane = threadIdx.x, g = lane >> 2, u = lane & 3;
    float acc[4] = {};
    // Adjacent blocks march through a common K slab of the activation.
    const int p = (g % M) * (K / 2) + u, b = ((g + 8) % M) * (K / 2) + u;
#pragma unroll 16
    for (int j = 0; j < K / 16; j++) {
        uint2 wt = w[(tile * (K / 16) + j) * 32 + lane];
        uint4 act;
        if constexpr (PACK)
            act = ((const uint4 *)x)[j * 32 + lane];
        else
            act = make_uint4(x[p + j * 8], x[b + j * 8], x[p + j * 8 + 4], x[b + j * 8 + 4]);
        mul(acc, act, wt);
    }
    if (g < M)
        *((X2 *)(y + g * n + tile * 8 + 2 * u)) = __floats2bfloat162_rn(acc[0], acc[1]);
    if constexpr (M == 16)
        *((X2 *)(y + (g + 8) * n + tile * 8 + 2 * u)) = __floats2bfloat162_rn(acc[2], acc[3]);
}
template <int M, int K, bool PACK>
__global__ void w16(const uint4 *__restrict__ w, const word *__restrict__ x, BF *__restrict__ y,
                    int n) {
    const int tile = blockIdx.x, lane = threadIdx.x, g = lane >> 2, u = lane & 3;
    float acc[(M + 7) / 8][4] = {};
#pragma unroll 16
    for (int j = 0; j < K / 16; j++) {
        uint4 wt = w[(tile * (K / 16) + j) * 32 + lane];
#pragma unroll
        for (int part = 0; part < (M + 7) / 8; part++) {
            int p = ((part * 8 + g) % M) * (K / 2) + j * 8 + u;
            uint2 act;
            if constexpr (PACK)
                act = ((const uint2 *)x)[(part * (K / 16) + j) * 32 + lane];
            else
                act = make_uint2(x[p], x[p + 4]);
            mul(acc[part], wt, act);
        }
    }
#pragma unroll
    for (int part = 0; part < (M + 7) / 8; part++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int row = part * 8 + 2 * u + (i & 1);
            if (row < M)
                y[row * n + tile * 16 + g + 8 * (i / 2)] = __float2bfloat16_rn(acc[part][i]);
        }
    }
}
// Independent traffic reference. Each warp consumes 4096 bytes and stores
// one word. Check every word of the reduced output against a CPU XOR.
__global__ void read_stream(const uint4 *__restrict__ w, word *__restrict__ y) {
    int t = threadIdx.x;
    word v = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint4 b = w[blockIdx.x * 1024 + i * 128 + t];
        v ^= b.x ^ b.y ^ b.z ^ b.w;
    }
#pragma unroll
    for (int i = 16; i; i /= 2)
        v ^= __shfl_xor_sync(0xffffffff, v, i);
    if ((t & 31) == 0)
        y[blockIdx.x * 4 + t / 32] = v;
}
extern "C" int transform(int op, int r, int n, int k, const word *from, word *to,
                         cudaStream_t stream) {
    if ((r != 8 && r != 16) || n <= 0 || k <= 0 || n % r || k % 16 || op < 0 || op > 1 ||
        from == to)
        return -1;
    dim3 grid(k / 16, n / r);
    if (op == 0) {
        if (r == 8)
            permute<8><<<grid, 32, 0, stream>>>(from, to, n, k);
        else
            permute<16><<<grid, 32, 0, stream>>>(from, to, n, k);
    } else {
        if (r == 8)
            recover<8><<<grid, 32, 0, stream>>>(from, to, k);
        else
            recover<16><<<grid, 32, 0, stream>>>(from, to, k);
    }
    return cudaGetLastError();
}
template <int M, int K>
int go(int op, int n, const void *w, const word *x, word *tmp, BF *y, cudaStream_t stream) {
    if (op == 1)
        permute<16><<<dim3(K / 16, 1), 32, 0, stream>>>(x, tmp, M, K);
    if (op == 3)
        permute<8><<<dim3(K / 16, (M + 7) / 8), 32, 0, stream>>>(x, tmp, M, K);
    switch (op) {
    case 0:
        w8<M, K, false><<<n / 8, 32, 0, stream>>>((const uint2 *)w, x, y, n);
        break;
    case 1:
        w8<M, K, true><<<n / 8, 32, 0, stream>>>((const uint2 *)w, tmp, y, n);
        break;
    case 2:
        w16<M, K, false><<<n / 16, 32, 0, stream>>>((const uint4 *)w, x, y, n);
        break;
    case 3:
        w16<M, K, true><<<n / 16, 32, 0, stream>>>((const uint4 *)w, tmp, y, n);
        break;
    case 4:
        read_stream<<<n * K / 8192, 128, 0, stream>>>((const uint4 *)w, (word *)y);
        break;
    default:
        return -1;
    }
    return cudaGetLastError();
}
extern "C" int project(int op, int m, int n, int k, const void *w, const word *x, word *tmp,
                       BF *y, cudaStream_t stream) {
    if (n <= 0 || n % 16 || n > 8192)
        return -1;
#define TEST(M, K)                                                                             \
    if (m == M && k == K)                                                                      \
    return go<M, K>(op, n, w, x, tmp, y, stream)
    TEST(4, 1024);
    TEST(8, 1024);
    TEST(16, 1024);
    TEST(4, 2048);
    TEST(8, 2048);
    TEST(16, 2048);
    TEST(4, 3584);
    TEST(8, 3584);
    TEST(16, 3584);
#undef TEST
    return -2;
}
struct Handles {
    cublasHandle_t blas{};
    cublasLtHandle_t lt{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t A{}, B{}, C{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t choices[24]{};
    int m, n, k, count = 0;
    size_t sz = 32u << 20;
    void *scratch;
    float alpha = 1, beta = 0;
    cudaStream_t stream;
    ~Handles() {
        if (pref)
            cublasLtMatmulPreferenceDestroy(pref);
        if (A)
            cublasLtMatrixLayoutDestroy(A);
        if (B)
            cublasLtMatrixLayoutDestroy(B);
        if (C)
            cublasLtMatrixLayoutDestroy(C);
        if (op)
            cublasLtMatmulDescDestroy(op);
        if (lt)
            cublasLtDestroy(lt);
        if (blas)
            cublasDestroy(blas);
    }
};
#define OK(fn)                                                                                 \
    {                                                                                          \
        auto rc = (fn);                                                                        \
        if (rc != CUBLAS_STATUS_SUCCESS)                                                       \
            return (int)rc;                                                                    \
    }
extern "C" int plan(int m, int n, int k, void *scratch, cudaStream_t stream, Handles **out,
                    int *meta) {
    Handles *t = *out = new Handles();
    t->m = m;
    t->n = n;
    t->k = k;
    t->scratch = scratch;
    t->stream = stream;
    OK(cublasCreate(&t->blas));
    OK(cublasSetStream(t->blas, stream));
    OK(cublasSetWorkspace(t->blas, scratch, t->sz));
    OK(cublasLtCreate(&t->lt));
    OK(cublasGetVersion(t->blas, &meta[0]));
    OK(cublasLtMatmulDescCreate(&t->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t tr = CUBLAS_OP_T;
    OK(cublasLtMatmulDescSetAttribute(t->op, CUBLASLT_MATMUL_DESC_TRANSA, &tr, sizeof(tr)));
    OK(cublasLtMatrixLayoutCreate(&t->A, CUDA_R_16BF, k, n, k));
    OK(cublasLtMatrixLayoutCreate(&t->B, CUDA_R_16BF, k, m, k));
    OK(cublasLtMatrixLayoutCreate(&t->C, CUDA_R_16BF, n, m, n));
    OK(cublasLtMatmulPreferenceCreate(&t->pref));
    OK(cublasLtMatmulPreferenceSetAttribute(t->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                            &t->sz, sizeof(t->sz)));
    OK(cublasLtMatmulAlgoGetHeuristic(t->lt, t->op, t->A, t->B, t->C, t->C, t->pref, 24,
                                      t->choices, &t->count));
    meta[1] = t->count;
    const cublasLtMatmulAlgoConfigAttributes_t attrs[5] = {
        CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
        CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME};
    for (int i = 0; i < t->count; i++) {
        auto a = &t->choices[i];
        if (a->state != CUBLAS_STATUS_SUCCESS || a->workspaceSize > t->sz)
            return -3;
        meta[2 + 6 * i] = a->workspaceSize;
        for (int j = 0; j < 5; j++) {
            size_t written = 0;
            OK(cublasLtMatmulAlgoConfigGetAttribute(&a->algo, attrs[j], &meta[3 + 6 * i + j],
                                                    sizeof(int), &written));
            if (written != sizeof(int))
                return -4;
        }
    }
    return 0;
}
extern "C" int multiply(Handles *t, int alg, const void *w, const void *x, void *y) {
    if (alg == -1) {
        OK(cublasGemmEx(t->blas, CUBLAS_OP_T, CUBLAS_OP_N, t->n, t->m, t->k, &t->alpha, w,
                        CUDA_R_16BF, t->k, x, CUDA_R_16BF, t->k, &t->beta, y, CUDA_R_16BF, t->n,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    } else {
        if (alg < 0 || alg >= t->count)
            return -1;
        OK(cublasLtMatmul(t->lt, t->op, &t->alpha, w, t->A, x, t->B, &t->beta, y, t->C, y, t->C,
                          &t->choices[alg].algo, t->scratch, t->sz, t->stream));
    }
    return 0;
}
extern "C" void destroy(Handles *t) {
    delete t;
}
