// TU CUDA SGEMM — OUR OWN math processor (no cuBLAS, no cupy, no torch).
// Row-major C[M,N] = A[M,K] @ B[K,N], f32. Register-blocked, shared-memory tiled.
//
// The GPU analog of our CPU reg8/nrpack kernels: a block computes a BM x BN tile of C;
// each thread owns a TM x TN register tile of accumulators; A and B are staged through
// shared memory in BK-deep panels. Compiled to PTX by nvcc and launched via the CUDA
// Driver API from our Rust native module (tu_gemm::cuda).
//
// Shape contract: M, N, K are the PADDED dimensions (multiples of BM/BN/BK). The Rust boot
// arena zero-fills device buffers once, so padded rows/cols multiply cleanly as zeros and
// we skip all in-kernel bounds branches (matches the CPU seats' padded-panel model). lda,
// ldb, ldc are row strides in floats (= padded K, padded N, padded N).
//
// Launch: grid = (Npad/BN, Mpad/BM), block = (BN/TN, BM/TM) = (16, 8) = 128 threads.
//
// 64x64 block, 8x4 register tile (BK=16), 128 threads. Machine-tuned for this class of laptop
// GPU (RTX 5060, occupancy-limited): the 8x4 tile gives 2.67 FMA/float (vs the old 4x4's 2.0), the
// lever that mattered — this kernel is arithmetic-intensity bound, not load/latency bound (float4
// and double-buffering both measured as no-ops here). 128 threads keeps enough occupancy that the
// wider tile doesn't starve the SMs (an 8x8/64t and a blanket 128x128 both regressed via low
// occupancy). Net vs the prior 4x4/256t kernel: +11-21% on every GPU-routed shape (mnk>=1e9),
// ~42% -> ~50% of FP32 peak, parity bit-exact. float4 global loads + transposed shared-A give
// 128-bit coalesced loads and 128-bit shared reads for free. PAD in the Rust arena stays 64
// (M,N multiples of BM/BN=64; K a multiple of BK=16).

#define BM 64
#define BN 64
#define BK 16
#define TM 8
#define TN 4
// threads per block = (BN/TN) x (BM/TM) = 16 x 8 = 128

extern "C" __global__ void sgemm_rb(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    int lda, int ldb, int ldc)
{
    __shared__ float As[BK][BM];   // TRANSPOSED: As[k][row] -> a thread's TM rows are contiguous
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x;            // 0..15
    const int ty = threadIdx.y;            // 0..7
    const int tid = ty * blockDim.x + tx;  // 0..127
    const int NT = 128;

    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;

    // per-thread accumulators (TM x TN register tile)
    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // A panel BM*BK floats as float4 along K; store transposed into As[k][row] (128-bit coalesced)
        #pragma unroll
        for (int f = tid; f < (BM * BK) / 4; f += NT) {
            int row = f / (BK / 4);          // 0..63
            int koff = (f % (BK / 4)) * 4;   // 0,4,8,12
            float4 av = *reinterpret_cast<const float4*>(&A[(blockRow + row) * lda + (k0 + koff)]);
            As[koff + 0][row] = av.x; As[koff + 1][row] = av.y;
            As[koff + 2][row] = av.z; As[koff + 3][row] = av.w;
        }
        // B panel BK*BN floats as float4 along N; store contiguous into Bs[row][noff..]
        #pragma unroll
        for (int f = tid; f < (BK * BN) / 4; f += NT) {
            int row = f / (BN / 4);          // 0..15
            int noff = (f % (BN / 4)) * 4;   // 0..60
            *reinterpret_cast<float4*>(&Bs[row][noff]) =
                *reinterpret_cast<const float4*>(&B[(k0 + row) * ldb + (blockCol + noff)]);
        }
        __syncthreads();

        // multiply the shared panels into the register tile (float4 shared reads)
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[TM], b[TN];
            #pragma unroll
            for (int i = 0; i < TM; i += 4) {
                float4 v = *reinterpret_cast<float4*>(&As[kk][ty * TM + i]);
                a[i+0] = v.x; a[i+1] = v.y; a[i+2] = v.z; a[i+3] = v.w;
            }
            float4 bv = *reinterpret_cast<float4*>(&Bs[kk][tx * TN]);
            b[0] = bv.x; b[1] = bv.y; b[2] = bv.z; b[3] = bv.w;
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

    // write the register tile back to C
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int row = blockRow + ty * TM + i;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int col = blockCol + tx * TN + j;
            C[row * ldc + col] = acc[i][j];
        }
    }
}
