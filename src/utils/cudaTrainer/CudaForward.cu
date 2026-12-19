#include "CudaKernels.hpp"

namespace caissa {

namespace nn {
namespace cuda {

// Threads per block of L1ForwardKernel: one warp per L1 output.
static constexpr uint32_t c_l1ForwardBlockSize = 32 * nn::L1Size;

// Activation functions
__device__ __forceinline__ float Sigmoid(float x)
{
    if (x >= 0.0f)
    {
        const float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    else
    {
        const float z = expf(x);
        return z / (1.0f + z);
    }
}

// L1 forward: one block per batch element. The pairwise activations are staged in shared memory so
// the block reads them from global memory once. Thread t owns output (t % L1Size) and every
// (t / L1Size)-th input, which makes its weight index exactly t + k * blockDim - so a warp reads 32
// consecutive weights instead of striding one output row at a time. Partial dot products are
// reduced through shared memory.
__global__ void L1ForwardKernel(
    const TrainingEntry* __restrict__ trainingVectors,
    const float* __restrict__ inputs,
    const float* __restrict__ weights,
    float* __restrict__ outputs,
    float weightScale, float biasScale, float invWeightScale, float invBiasScale
)
{
    constexpr uint32_t inputsPerThread = c_l1ForwardBlockSize / nn::L1Size;

    __shared__ float s_input[nn::L1InputSize];
    __shared__ float s_partial[c_l1ForwardBlockSize];

    const uint32_t batchIdx = blockIdx.x;

    for (uint32_t i = threadIdx.x; i < nn::L1InputSize; i += c_l1ForwardBlockSize)
        s_input[i] = inputs[batchIdx * nn::L1InputSize + i];
    __syncthreads();

    const uint32_t variant = trainingVectors[batchIdx].variant;
    const float* __restrict__ w = weights + variant * (nn::L1InputSize + 1) * nn::L1Size;

    float sum = 0.0f;
    for (uint32_t k = 0; k < nn::L1InputSize / inputsPerThread; ++k)
    {
        const uint32_t i = threadIdx.x / nn::L1Size + k * inputsPerThread;
        sum += s_input[i] * FakeQuantize(w[threadIdx.x + k * c_l1ForwardBlockSize], weightScale, invWeightScale);
    }

    s_partial[threadIdx.x] = sum;
    __syncthreads();

    if (threadIdx.x < nn::L1Size)
    {
        float total = 0.0f;
        for (uint32_t k = 0; k < inputsPerThread; ++k)
            total += s_partial[threadIdx.x + k * nn::L1Size];

        const float bias = FakeQuantize(w[nn::L1InputSize * nn::L1Size + threadIdx.x], biasScale, invBiasScale);
        outputs[batchIdx * nn::L1Size + threadIdx.x] = CReLU(total + bias);
    }
}

// Forward pass of a narrow dense layer (L2 and the scalar output layer): one thread per
// (batch element, output).
template<uint32_t InputSize, uint32_t OutputSize, bool ApplyOutputCReLU>
__global__ void SmallDenseForwardKernel(
    const TrainingEntry* __restrict__ trainingVectors,
    const float* __restrict__ inputs,
    const float* __restrict__ weights,
    float* __restrict__ outputs,
    uint32_t batchSize,
    float weightScale, float biasScale, float invWeightScale, float invBiasScale
)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batchSize * OutputSize) return;

    const uint32_t batchIdx = idx / OutputSize;
    const uint32_t outputIdx = idx % OutputSize;

    const uint32_t variant = trainingVectors[batchIdx].variant;
    const float* __restrict__ w = weights + variant * (InputSize + 1) * OutputSize;

    float sum = FakeQuantize(w[InputSize * OutputSize + outputIdx], biasScale, invBiasScale);
    for (uint32_t i = 0; i < InputSize; ++i)
        sum += inputs[batchIdx * InputSize + i] * FakeQuantize(w[i * OutputSize + outputIdx], weightScale, invWeightScale);

    outputs[idx] = ApplyOutputCReLU ? CReLU(sum) : sum;
}

// CUDA kernel for sigmoid activation
__global__ void SigmoidActivationKernel(
    const float* __restrict__ inputs,
    float* __restrict__ outputs,
    uint32_t batchSize
)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batchSize) return;

    outputs[idx] = Sigmoid(inputs[idx]);
}

// Effective piece weights read by the forward pass: each bucket weight plus the factorizer weight of its
// piece-square. This sum is what gets fake-quantized and packed.
__global__ void FoldFactorizerKernel(const float4* __restrict__ weights, float4* __restrict__ foldedWeights)
{
    constexpr uint32_t rowSize = nn::AccumulatorSize / 4;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nn::NumNetworkInputs * rowSize) return;

    const uint32_t feature = idx / rowSize;
    const float4 w = weights[idx];
    const float4 f = weights[(nn::NumNetworkInputs + feature % FactorizerInputs) * rowSize + idx % rowSize];
    foldedWeights[idx] = make_float4(w.x + f.x, w.y + f.y, w.z + f.z, w.w + f.w);
}

// Sparse binary input accumulation and the pairwise activation of its output. Thread (x, y) owns
// accumulator neurons x and x + AccumulatorSize / 2 of batch element y, which form one pair, so it
// writes both accumulator halves and their product for L1. The two perspectives are concatenated,
// side to move first, into L1InputSize values.
__global__ void SparseBinaryInputKernel(
    const TrainingEntry* __restrict__ trainingVectors,
    const uint16_t* __restrict__ threatFeatures,
    const float* __restrict__ biases,
    const float* __restrict__ pieceWeights,
    const float* __restrict__ threatWeights,
    float* __restrict__ accumulators,
    float* __restrict__ pairwiseOutputs,
    uint32_t batchSize,
    uint32_t numPieceInputs,
    uint32_t accumulatorSize,
    float weightScale, float biasScale, float invWeightScale, float invBiasScale,
    float threatWeightScale, float threatInvWeightScale
)
{
    const uint32_t halfSize = accumulatorSize / 2;
    const uint32_t pairIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t batchIdx = blockIdx.y * blockDim.y + threadIdx.y;
    if (batchIdx >= batchSize || pairIdx >= halfSize) return;

    const TrainingEntry* trainingVector = trainingVectors + batchIdx;
    const uint16_t* whiteThreatFeatures = threatFeatures + trainingVector->threatFeaturesOffset;
    const uint16_t* blackThreatFeatures = whiteThreatFeatures + trainingVector->numThreatFeatures;

    const auto accumulate = [&](uint32_t accumulatorIdx, const uint16_t* features, uint32_t numFeatures, const uint16_t* perspectiveThreatFeatures)
    {
        float sum = FakeQuantize(biases[accumulatorIdx], biasScale, invBiasScale);
        for (uint32_t i = 0; i < numFeatures; ++i)
        {
            const uint32_t feature = features[i];
            if (feature >= numPieceInputs) continue;

            sum += FakeQuantize(pieceWeights[feature * accumulatorSize + accumulatorIdx], weightScale, invWeightScale);
        }

        // threat weights are packed one by one, so each is fake-quantized on its own
        for (uint32_t i = 0; i < trainingVector->numThreatFeatures; ++i)
            sum += FakeQuantize(threatWeights[perspectiveThreatFeatures[i] * accumulatorSize + accumulatorIdx], threatWeightScale, threatInvWeightScale);

        return sum;
    };

    const uint32_t whiteBase = 2 * batchIdx * accumulatorSize;
    const float whiteLow = accumulate(pairIdx, trainingVector->whiteFeatures, trainingVector->numWhiteFeatures, whiteThreatFeatures);
    const float whiteHigh = accumulate(pairIdx + halfSize, trainingVector->whiteFeatures, trainingVector->numWhiteFeatures, whiteThreatFeatures);
    accumulators[whiteBase + pairIdx] = whiteLow;
    accumulators[whiteBase + pairIdx + halfSize] = whiteHigh;

    const uint32_t blackBase = whiteBase + accumulatorSize;
    const float blackLow = accumulate(pairIdx, trainingVector->blackFeatures, trainingVector->numBlackFeatures, blackThreatFeatures);
    const float blackHigh = accumulate(pairIdx + halfSize, trainingVector->blackFeatures, trainingVector->numBlackFeatures, blackThreatFeatures);
    accumulators[blackBase + pairIdx] = blackLow;
    accumulators[blackBase + pairIdx + halfSize] = blackHigh;

    pairwiseOutputs[batchIdx * accumulatorSize + pairIdx] = CReLU(whiteLow) * CReLU(whiteHigh);
    pairwiseOutputs[batchIdx * accumulatorSize + halfSize + pairIdx] = CReLU(blackLow) * CReLU(blackHigh);
}

void LaunchSparseBinaryInput(CudaBatchData& batch, const DeviceLayer& ft, const DeviceLayer& threats, bool useFactorizer, cudaStream_t stream)
{
    // folding the factorizer once per batch saves the forward pass a second weight read per piece
    const float* pieceWeights = ft.weights;
    if (useFactorizer)
    {
        constexpr uint32_t numFloat4 = nn::NumNetworkInputs * nn::AccumulatorSize / 4;
        constexpr uint32_t foldBlockSize = 256;
        FoldFactorizerKernel<<<(numFloat4 + foldBlockSize - 1) / foldBlockSize, foldBlockSize, 0, stream>>>(
            reinterpret_cast<const float4*>(ft.weights),
            reinterpret_cast<float4*>(batch.foldedPieceWeights.Get()));
        CUDA_CHECK(cudaGetLastError());
        pieceWeights = batch.foldedPieceWeights.Get();
    }

    const dim3 blockSize(32, 16);
    const dim3 gridSize(
        (nn::AccumulatorSize / 2 + blockSize.x - 1) / blockSize.x,
        (batch.batchSize + blockSize.y - 1) / blockSize.y);

    // biases are stored right after the piece and factorizer weights
    SparseBinaryInputKernel<<<gridSize, blockSize, 0, stream>>>(
        batch.trainingVectors.Get(),
        batch.threatFeatures.Get(),
        ft.weights + FeatureTransformerInputs * nn::AccumulatorSize,
        pieceWeights,
        threats.weights,
        batch.accumulatorBuffer.Get(),
        batch.pairwiseBuffer.Get(),
        batch.batchSize,
        nn::NumNetworkInputs,
        nn::AccumulatorSize,
        ft.quant.weightScale,
        ft.quant.biasScale,
        ft.quant.invWeightScale,
        ft.quant.invBiasScale,
        threats.quant.weightScale,
        threats.quant.invWeightScale
    );
    CUDA_CHECK(cudaGetLastError());
}

void LaunchL1Forward(CudaBatchData& batch, const DeviceLayer& l1, cudaStream_t stream)
{
    L1ForwardKernel<<<batch.batchSize, c_l1ForwardBlockSize, 0, stream>>>(
        batch.trainingVectors.Get(),
        batch.pairwiseBuffer.Get(),
        l1.weights,
        batch.l1Buffer.Get(),
        l1.quant.weightScale,
        l1.quant.biasScale,
        l1.quant.invWeightScale,
        l1.quant.invBiasScale
    );
    CUDA_CHECK(cudaGetLastError());
}

void LaunchL2Forward(CudaBatchData& batch, const DeviceLayer& l2, cudaStream_t stream)
{
    const dim3 blockSize(256);
    const dim3 gridSize((batch.batchSize * nn::L2Size + blockSize.x - 1) / blockSize.x);

    SmallDenseForwardKernel<nn::L1Size, nn::L2Size, true><<<gridSize, blockSize, 0, stream>>>(
        batch.trainingVectors.Get(),
        batch.l1Buffer.Get(),
        l2.weights,
        batch.l2Buffer.Get(),
        batch.batchSize,
        l2.quant.weightScale,
        l2.quant.biasScale,
        l2.quant.invWeightScale,
        l2.quant.invBiasScale
    );
    CUDA_CHECK(cudaGetLastError());
}

// scalar output, no activation
void LaunchL3Forward(CudaBatchData& batch, const DeviceLayer& l3, cudaStream_t stream)
{
    const dim3 blockSize(256);
    const dim3 gridSize((batch.batchSize + blockSize.x - 1) / blockSize.x);

    SmallDenseForwardKernel<nn::L2Size, 1, false><<<gridSize, blockSize, 0, stream>>>(
        batch.trainingVectors.Get(),
        batch.l2Buffer.Get(),
        l3.weights,
        batch.l3Buffer.Get(),
        batch.batchSize,
        l3.quant.weightScale,
        l3.quant.biasScale,
        l3.quant.invWeightScale,
        l3.quant.invBiasScale
    );
    CUDA_CHECK(cudaGetLastError());
}

void LaunchSigmoidActivation(CudaBatchData& batch, cudaStream_t stream)
{
    const dim3 blockSize(256);
    const dim3 gridSize((batch.batchSize + blockSize.x - 1) / blockSize.x);

    SigmoidActivationKernel<<<gridSize, blockSize, 0, stream>>>(
        batch.l3Buffer.Get(),
        batch.networkOutputs.Get(),
        batch.batchSize
    );
    CUDA_CHECK(cudaGetLastError());
}

} // namespace cuda
} // namespace nn

} // namespace caissa
