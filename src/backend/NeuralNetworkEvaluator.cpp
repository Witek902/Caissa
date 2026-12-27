#include "NeuralNetworkEvaluator.hpp"
#include "Search.hpp"
#include "Thread.hpp"
#include "ThreatInputs.hpp"

#ifdef USE_SSE
    #include <immintrin.h>
#endif

// enable validation of NN output (check if incremental updates work correctly)
//#define VALIDATE_NETWORK_OUTPUT

// enable validation of every threat accumulator update against a rebuild
//#define VALIDATE_THREAT_INPUTS

// search-time accumulator statistics collection

static std::atomic<bool> s_collectAccumulatorStats{ false };
static Mutex s_statsRegistryMutex;
// per-thread statistics buffers, owned here for the lifetime of the process.
// each buffer is tied to an OS thread (which outlives any individual Search), so collected
// data persists across transient Search instances (e.g. 'bench') without any retire logic.
static DynArray<NNAccumulatorStats*> s_statsRegistry;
static thread_local NNAccumulatorStats* t_statsBuffer = nullptr;

void NNAccumulatorStats::Reset()
{
    numPositions = 0;
    memset(bucketUsage, 0, sizeof(bucketUsage));
    memset(activationCount, 0, sizeof(activationCount));
    memset(saturationCount, 0, sizeof(saturationCount));
    memset(sumActivation, 0, sizeof(sumActivation));
    memset(workActivation, 0, sizeof(workActivation));
    memset(workSaturation, 0, sizeof(workSaturation));
    memset(workSum, 0, sizeof(workSum));
    workCount = 0;
}

void NNAccumulatorStats::Flush()
{
    for (uint32_t p = 0; p < NumPerspectives; ++p)
    {
        for (uint32_t i = 0; i < nn::AccumulatorSize; ++i)
        {
            activationCount[p][i] += workActivation[p][i];
            saturationCount[p][i] += workSaturation[p][i];
            sumActivation[p][i] += workSum[p][i];
        }
    }
    memset(workActivation, 0, sizeof(workActivation));
    memset(workSaturation, 0, sizeof(workSaturation));
    memset(workSum, 0, sizeof(workSum));
    workCount = 0;
}

void NNAccumulatorStats::Accumulate(const NNAccumulatorStats& other)
{
    numPositions += other.numPositions;
    for (uint32_t v = 0; v < nn::NumVariants; ++v)
        bucketUsage[v] += other.bucketUsage[v];
    for (uint32_t p = 0; p < NumPerspectives; ++p)
    {
        for (uint32_t i = 0; i < nn::AccumulatorSize; ++i)
        {
            activationCount[p][i] += other.activationCount[p][i];
            saturationCount[p][i] += other.saturationCount[p][i];
            sumActivation[p][i] += other.sumActivation[p][i];
        }
    }
}

void NNEvaluator::SetStatsCollectionEnabled(bool enabled)
{
    s_collectAccumulatorStats.store(enabled, std::memory_order_relaxed);
}

bool NNEvaluator::IsStatsCollectionEnabled()
{
    return s_collectAccumulatorStats.load(std::memory_order_relaxed);
}

void NNEvaluator::ResetStatsCollection()
{
    ScopedLock lock(s_statsRegistryMutex);
    for (NNAccumulatorStats* buffer : s_statsRegistry)
        buffer->Reset();
}

void NNEvaluator::GetMergedStats(NNAccumulatorStats& outMerged, DynArray<uint64_t>* outPerThreadPositions)
{
    outMerged.Reset();
    if (outPerThreadPositions)
        outPerThreadPositions->Clear();

    ScopedLock lock(s_statsRegistryMutex);
    for (NNAccumulatorStats* buffer : s_statsRegistry)
    {
        buffer->Flush(); // fold pending working counters into the masters (safe: called when no search is running)
        outMerged.Accumulate(*buffer);
        if (outPerThreadPositions)
            outPerThreadPositions->PushBack(buffer->numPositions);
    }
}

void NNEvaluator::PrepareThreadStats()
{
    if (s_collectAccumulatorStats.load(std::memory_order_relaxed) && !t_statsBuffer)
    {
        t_statsBuffer = new NNAccumulatorStats();
        ScopedLock lock(s_statsRegistryMutex);
        s_statsRegistry.PushBack(t_statsBuffer);
    }
}

// fold working counters into the masters before they could overflow uint32:
// the largest working value is workSum (<= 255 per position), so flush well below 2^32/255
static constexpr uint32_t c_statsFlushInterval = 16000000u;

// collect per-neuron statistics from a single evaluated position (accumulates into the uint32 working
// counters; these are half the width of the masters and folded in periodically by Flush())
static void CollectAccumulatorStats(NNAccumulatorStats& stats, const nn::Accumulator& stmAccum, const nn::Accumulator& nstmAccum, uint32_t variant)
{
    stats.numPositions++;
    stats.bucketUsage[variant]++;

    const nn::Accumulator* accums[2] = { &stmAccum, &nstmAccum };
    for (uint32_t p = 0; p < NNAccumulatorStats::NumPerspectives; ++p)
    {
        const int16_t* values = accums[p]->values;
        uint32_t* wAct = stats.workActivation[p];
        uint32_t* wSat = stats.workSaturation[p];
        uint32_t* wSum = stats.workSum[p];

#if defined(USE_AVX2) || defined(USE_AVX512)
        const __m256i zero = _mm256_setzero_si256();
        const __m256i c254 = _mm256_set1_epi32(nn::ActivationRangeScaling - 1);
        const __m256i c255 = _mm256_set1_epi32(nn::ActivationRangeScaling);
        for (uint32_t i = 0; i < nn::AccumulatorSize; i += 8)
        {
            const __m256i x = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(values + i)));
            const __m256i maskPos = _mm256_cmpgt_epi32(x, zero);  // 0xFFFFFFFF where value > 0
            const __m256i maskSat = _mm256_cmpgt_epi32(x, c254);  // 0xFFFFFFFF where value >= 255
            const __m256i clamped = _mm256_min_epi32(_mm256_max_epi32(x, zero), c255);
            // mask is -1 where true, so subtracting it adds 1
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(wAct + i), _mm256_sub_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wAct + i)), maskPos));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(wSat + i), _mm256_sub_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wSat + i)), maskSat));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(wSum + i), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wSum + i)), clamped));
        }
#else
        for (uint32_t i = 0; i < nn::AccumulatorSize; ++i)
        {
            const int32_t x = values[i];
            wAct[i] += (x > 0) ? 1u : 0u;
            wSat[i] += (x >= nn::ActivationRangeScaling) ? 1u : 0u;
            wSum[i] += (uint32_t)(x < 0 ? 0 : (x > nn::ActivationRangeScaling ? nn::ActivationRangeScaling : x));
        }
#endif
    }

    if (++stats.workCount >= c_statsFlushInterval) [[unlikely]]
        stats.Flush();
}

#ifdef NN_ACCUMULATOR_STATS

static std::atomic<uint64_t> s_NumAccumulatorUpdates = 0;
static std::atomic<uint64_t> s_NumAccumulatorRefreshes = 0;
static std::atomic<uint64_t> s_NumThreatUpdatedPlies = 0;
static std::atomic<uint64_t> s_NumThreatWalks = 0;
static std::atomic<uint64_t> s_NumThreatRefreshes = 0;

void NNEvaluator::GetStats(uint64_t& outNumUpdates, uint64_t& outNumRefreshes)
{
    outNumUpdates = s_NumAccumulatorUpdates;
    outNumRefreshes = s_NumAccumulatorRefreshes;
}
void NNEvaluator::GetThreatStats(uint64_t& outNumUpdatedPlies, uint64_t& outNumWalks, uint64_t& outNumRefreshes)
{
    outNumUpdatedPlies = s_NumThreatUpdatedPlies;
    outNumWalks = s_NumThreatWalks;
    outNumRefreshes = s_NumThreatRefreshes;
}
void NNEvaluator::ResetStats()
{
    s_NumAccumulatorUpdates = 0;
    s_NumAccumulatorRefreshes = 0;
    s_NumThreatUpdatedPlies = 0;
    s_NumThreatWalks = 0;
    s_NumThreatRefreshes = 0;
}

#endif // NN_ACCUMULATOR_STATS

void AccumulatorCache::Init(const nn::PackedNeuralNetwork* net)
{
    if (currentNet != net)
    {
        for (uint32_t c = 0; c < 2; ++c)
        {
            for (uint32_t b = 0; b < 2 * nn::NumKingBuckets; ++b)
            {
                memcpy(kingBuckets[c][b].accum.values, net->accumulatorBiases, sizeof(nn::AccumulatorType) * nn::AccumulatorSize);
                memset(kingBuckets[c][b].pieces, 0, sizeof(kingBuckets[c][b].pieces));
            }
        }
        currentNet = net;
    }
}

uint32_t PositionToFeaturesVector(const Position& pos, uint16_t* outFeatures, const Color perspective)
{
    uint32_t numFeatures = 0;

    const auto& whites = pos.GetSide(perspective);
    const auto& blacks = pos.GetSide(perspective ^ 1);

    Square kingSquare = whites.GetKingSquare();

    uint32_t bitFlipMask = 0;

    if (kingSquare.File() >= 4)
    {
        // flip file
        kingSquare = kingSquare.FlippedFile();
        bitFlipMask = 0b000111;
    }

    if (perspective == Black)
    {
        // flip rank
        kingSquare = kingSquare.FlippedRank();
        bitFlipMask |= 0b111000;
    }

    const uint32_t kingBucket = nn::KingBucketIndex[kingSquare.Index()];
    ASSERT(kingBucket < nn::NumKingBuckets);

    uint32_t inputOffset = kingBucket * 12 * 64;

    const auto writeKingRelativePieceFeatures = [&](const Bitboard bitboard, const uint32_t bitFlipMask) INLINE_LAMBDA
    {
        bitboard.Iterate([&](uint32_t square) INLINE_LAMBDA
        {
            outFeatures[numFeatures++] = (uint16_t)(inputOffset + (square ^ bitFlipMask));
        });
        inputOffset += 64;
    };

    writeKingRelativePieceFeatures(whites.pawns, bitFlipMask);
    writeKingRelativePieceFeatures(whites.knights, bitFlipMask);
    writeKingRelativePieceFeatures(whites.bishops, bitFlipMask);
    writeKingRelativePieceFeatures(whites.rooks, bitFlipMask);
    writeKingRelativePieceFeatures(whites.queens, bitFlipMask);
    writeKingRelativePieceFeatures(whites.king, bitFlipMask);

    writeKingRelativePieceFeatures(blacks.pawns, bitFlipMask);
    writeKingRelativePieceFeatures(blacks.knights, bitFlipMask);
    writeKingRelativePieceFeatures(blacks.bishops, bitFlipMask);
    writeKingRelativePieceFeatures(blacks.rooks, bitFlipMask);
    writeKingRelativePieceFeatures(blacks.queens, bitFlipMask);
    writeKingRelativePieceFeatures(blacks.king, bitFlipMask);

    return numFeatures;
}

template<Color perspective>
INLINE static uint32_t DirtyPieceToFeatureIndex(const Piece piece, const Color pieceColor, Square square, const Position& pos)
{
    // this must match PositionToFeaturesVector !!!

    Square kingSquare = pos.GetSide(perspective).GetKingSquare();

    // flip the according to the perspective
    if constexpr (perspective == Black)
    {
        square = square.FlippedRank();
        kingSquare = kingSquare.FlippedRank();
    }

    // flip the according to the king placement
    if (kingSquare.File() >= 4)
    {
        square = square.FlippedFile();
        // Note: no need to flip the file of the king square, because KingBucketIndex is symmetric
    }

    const uint32_t kingBucket = nn::KingBucketIndex[kingSquare.Index()];
    ASSERT(kingBucket < nn::NumKingBuckets);

    uint32_t index =
        kingBucket * 12 * 64 +
        ((uint32_t)piece - (uint32_t)Piece::Pawn) * 64 +
        square.Index();

    if (pieceColor != perspective)
    {
        index += 6 * 64;
    }

    ASSERT(index < nn::NumKingBuckets * 12 * 64);

    return index;
}

// threat accumulators of both perspectives from scratch
static void RefreshThreatInputs(const nn::PackedNeuralNetwork& network, const Position& pos, nn::Accumulator& stmThreatAccum, nn::Accumulator& nstmThreatAccum)
{
    uint16_t features[nn::MaxThreatFeatures];
    uint32_t numFeatures = PositionToThreatFeatures(pos, pos.GetSideToMove(), features);
    stmThreatAccum.RefreshThreats(network.threatWeights, numFeatures, features);

    numFeatures = PositionToThreatFeatures(pos, pos.GetSideToMove() ^ 1, features);
    nstmThreatAccum.RefreshThreats(network.threatWeights, numFeatures, features);
}

// the int16 sum the activation sees
static void SumAccumulators(const nn::Accumulator& accum, const nn::Accumulator& threatAccum, nn::Accumulator& outSum)
{
    for (uint32_t i = 0; i < nn::AccumulatorSize; ++i)
        outSum.values[i] = (nn::AccumulatorType)(accum.values[i] + threatAccum.values[i]);
}

int32_t NNEvaluator::Evaluate(const nn::PackedNeuralNetwork& network, const Position& pos)
{
    constexpr uint32_t maxFeatures = 64;

    uint16_t ourFeatures[maxFeatures];
    const uint32_t numOurFeatures = PositionToFeaturesVector(pos, ourFeatures, pos.GetSideToMove());
    ASSERT(numOurFeatures <= maxFeatures);

    uint16_t theirFeatures[maxFeatures];
    const uint32_t numTheirFeatures = PositionToFeaturesVector(pos, theirFeatures, pos.GetSideToMove() ^ 1);
    ASSERT(numTheirFeatures <= maxFeatures);

    uint16_t ourThreatFeatures[nn::MaxThreatFeatures];
    const uint32_t numThreatFeatures = PositionToThreatFeatures(pos, pos.GetSideToMove(), ourThreatFeatures);

    uint16_t theirThreatFeatures[nn::MaxThreatFeatures];
    const uint32_t numTheirThreatFeatures = PositionToThreatFeatures(pos, pos.GetSideToMove() ^ 1, theirThreatFeatures);
    ASSERT(numTheirThreatFeatures == numThreatFeatures);
    UNUSED(numTheirThreatFeatures);

    return network.Run(ourFeatures, numOurFeatures, theirFeatures, numTheirFeatures,
        ourThreatFeatures, theirThreatFeatures, numThreatFeatures, GetNetworkVariant(pos));
}

void NNEvaluator::Trace(const nn::PackedNeuralNetwork& network, const Position& pos, NNEvaluationTrace& outTrace)
{
    constexpr uint32_t maxFeatures = 64;

    uint16_t stmFeatures[maxFeatures];
    const uint32_t numStmFeatures = PositionToFeaturesVector(pos, stmFeatures, pos.GetSideToMove());
    ASSERT(numStmFeatures <= maxFeatures);

    uint16_t nstmFeatures[maxFeatures];
    const uint32_t numNstmFeatures = PositionToFeaturesVector(pos, nstmFeatures, pos.GetSideToMove() ^ 1);
    ASSERT(numNstmFeatures <= maxFeatures);

    nn::Accumulator stmAccum;
    stmAccum.Refresh(network.accumulatorWeights, network.accumulatorBiases, numStmFeatures, stmFeatures);

    nn::Accumulator nstmAccum;
    nstmAccum.Refresh(network.accumulatorWeights, network.accumulatorBiases, numNstmFeatures, nstmFeatures);

    nn::Accumulator stmThreatAccum, nstmThreatAccum;
    RefreshThreatInputs(network, pos, stmThreatAccum, nstmThreatAccum);

    nn::Accumulator stmSum, nstmSum;
    SumAccumulators(stmAccum, stmThreatAccum, stmSum);
    SumAccumulators(nstmAccum, nstmThreatAccum, nstmSum);

    static_assert(sizeof(outTrace.rawAccumulator[0]) == sizeof(stmSum.values), "accumulator size mismatch");
    memcpy(outTrace.rawAccumulator[0], stmSum.values, sizeof(stmSum.values));
    memcpy(outTrace.rawAccumulator[1], nstmSum.values, sizeof(nstmSum.values));

    // run the last layer for every output bucket variant
    for (uint32_t v = 0; v < nn::NumVariants; ++v)
        outTrace.bucketOutput[v] = network.Run(stmAccum, stmThreatAccum, nstmAccum, nstmThreatAccum, v);

    outTrace.selectedVariant = GetNetworkVariant(pos);
}

template<Color perspective>
INLINE static void UpdateAccumulator(const nn::PackedNeuralNetwork& network, const NodeInfo* prevAccumNode, NodeInfo& node, AccumulatorCache::KingBucket& cache)
{
    constexpr uint32_t color = (uint32_t)perspective;

    ASSERT(prevAccumNode != &node);
    ASSERT(node.nnContext.accumDirty[color]);

    constexpr uint32_t maxChangedFeatures = 64;
    uint32_t numAddedFeatures = 0;
    uint32_t numRemovedFeatures = 0;
    uint16_t addedFeatures[maxChangedFeatures];
    uint16_t removedFeatures[maxChangedFeatures];

    if (prevAccumNode)
    {
        ASSERT(!prevAccumNode->nnContext.accumDirty[color]);

        // Add feature to one list, or cancel it against the opposite list if already present.
        // This keeps both lists bounded by piece count on the board (max 64 squares), regardless of how many plies are walked.
        const auto addOrCancel = [](uint16_t featureIdx,
            uint16_t* targetList, uint32_t& targetCount,
            uint16_t* oppositeList, uint32_t& oppositeCount) INLINE_LAMBDA
        {
            for (uint32_t j = 0; j < oppositeCount; ++j)
            {
                if (oppositeList[j] == featureIdx)
                {
                    oppositeList[j] = oppositeList[--oppositeCount];
                    return;
                }
            }
            ASSERT(targetCount < maxChangedFeatures);
            targetList[targetCount++] = featureIdx;
        };

        // build a list of features to be updated
        for (const NodeInfo* nodePtr = &node; nodePtr != prevAccumNode; --nodePtr)
        {
            const NNEvaluatorContext& nnContext = nodePtr->nnContext;

            for (uint32_t i = 0; i < nnContext.numDirtyPieces; ++i)
            {
                const DirtyPiece& dirtyPiece = nnContext.dirtyPieces[i];

                if (dirtyPiece.toSquare.IsValid())
                {
                    const uint16_t featureIdx = (uint16_t)DirtyPieceToFeatureIndex<perspective>(dirtyPiece.piece, dirtyPiece.color, dirtyPiece.toSquare, node.position);
                    addOrCancel(featureIdx, addedFeatures, numAddedFeatures, removedFeatures, numRemovedFeatures);
                }
                if (dirtyPiece.fromSquare.IsValid())
                {
                    const uint16_t featureIdx = (uint16_t)DirtyPieceToFeatureIndex<perspective>(dirtyPiece.piece, dirtyPiece.color, dirtyPiece.fromSquare, node.position);
                    addOrCancel(featureIdx, removedFeatures, numRemovedFeatures, addedFeatures, numAddedFeatures);
                }
            }

            if (nodePtr->ply == 0)
            {
                // reached end of stack
                break;
            }
        }

#ifdef VALIDATE_NETWORK_OUTPUT
        {
            const uint32_t maxFeatures = 64;
            uint16_t referenceFeatures[maxFeatures];
            const uint32_t numReferenceFeatures = PositionToFeaturesVector(node.position, referenceFeatures, perspective);

            for (uint32_t i = 0; i < numAddedFeatures; ++i)
            {
                bool found = false;
                for (uint32_t j = 0; j < numReferenceFeatures; ++j)
                {
                    if (addedFeatures[i] == referenceFeatures[j]) found = true;
                }
                ASSERT(found);
            }
            for (uint32_t i = 0; i < numRemovedFeatures; ++i)
            {
                for (uint32_t j = 0; j < numReferenceFeatures; ++j)
                {
                    ASSERT(removedFeatures[i] != referenceFeatures[j]);
                }
            }
        }
#endif // VALIDATE_NETWORK_OUTPUT

#ifdef NN_ACCUMULATOR_STATS
        s_NumAccumulatorUpdates++;
#endif // NN_ACCUMULATOR_STATS
        
        if (numAddedFeatures == 0 && numRemovedFeatures == 0)
        {
            // accumulator is unchanged, just point to the previous accumulator
            node.accumulatorPtr[color] = prevAccumNode->accumulatorPtr[color];
        }
        else
        {
            node.accumulatorPtr[color] = &node.accumulatorData[color];
            nn::Accumulator::Update(
                node.accumulatorData[color],
                *(prevAccumNode->accumulatorPtr[color]),
                network.accumulatorWeights,
                numAddedFeatures, addedFeatures,
                numRemovedFeatures, removedFeatures);
        }
    }
    else // refresh accumulator
    {
        for (Color c = 0; c < 2; ++c)
        {
            const Position& pos = node.position;
            const Bitboard* bitboards = &pos.GetSide(c).pawns;
            for (uint32_t p = 0; p < 6; ++p)
            {
                const Bitboard prev = cache.pieces[c][p];
                const Bitboard curr = bitboards[p];
                const Piece piece = (Piece)(p + (uint32_t)Piece::Pawn);

                // additions
                (curr & ~prev).Iterate([&](const Square sq) INLINE_LAMBDA
                {
                    ASSERT(numAddedFeatures < maxChangedFeatures);
                    addedFeatures[numAddedFeatures++] = (uint16_t)DirtyPieceToFeatureIndex<perspective>(piece, c, sq, pos);
                });

                // removals
                (prev & ~curr).Iterate([&](const Square sq) INLINE_LAMBDA
                {
                    ASSERT(numRemovedFeatures < maxChangedFeatures);
                    removedFeatures[numRemovedFeatures++] = (uint16_t)DirtyPieceToFeatureIndex<perspective>(piece, c, sq, pos);
                });

                cache.pieces[c][p] = curr;
            }
        }

        nn::Accumulator::Update(
            cache.accum,
            node.accumulatorData[color],
            cache.accum,
            network.accumulatorWeights,
            numAddedFeatures, addedFeatures,
            numRemovedFeatures, removedFeatures);

        node.accumulatorPtr[color] = &node.accumulatorData[color];
    }

    // mark accumulator as computed
    node.nnContext.accumDirty[color] = false;
}

template<Color perspective>
INLINE static void RefreshAccumulator(const nn::PackedNeuralNetwork& network, NodeInfo& node, AccumulatorCache& cache)
{
    constexpr uint32_t color = (uint32_t)perspective;
    const Position& pos = node.position;

    uint32_t kingSide, kingBucket;
    if constexpr (perspective == White)
        GetKingSideAndBucket(pos.Whites().GetKingSquare(), kingSide, kingBucket);
    else
        GetKingSideAndBucket(pos.Blacks().GetKingSquare().FlippedRank(), kingSide, kingBucket);

    AccumulatorCache::KingBucket& kingBucketCache = cache.kingBuckets[color][kingBucket + kingSide * nn::NumKingBuckets];

    // find closest parent node that has valid accumulator
    NodeInfo* prevAccumNode = nullptr;
    for (NodeInfo* nodePtr = &node; ; --nodePtr)
    {
        uint32_t newKingSide, newKingBucket;
        if constexpr (perspective == White)
            GetKingSideAndBucket(static_cast<const Position&>(nodePtr->position).Whites().GetKingSquare(), newKingSide, newKingBucket);
        else
            GetKingSideAndBucket(static_cast<const Position&>(nodePtr->position).Blacks().GetKingSquare().FlippedRank(), newKingSide, newKingBucket);

        if (newKingSide != kingSide || newKingBucket != kingBucket)
        {
            // king moved, accumulator needs to be refreshed
            break;
        }

        if (!nodePtr->nnContext.accumDirty[color])
        {
            // found parent node with valid accumulator
            prevAccumNode = nodePtr;
            break;
        }

        if (nodePtr->ply == 0)
        {
            // reached end of stack
            break;
        }
    }

    if (prevAccumNode == &node)
    {
        // accumulator is already up to date (was cached)
        return;
    }

    if (prevAccumNode)
    {
        // Update every dirty accumulator on the path, from the closest valid ancestor down to this node.
        // Filling in the intermediate accumulators lets sibling nodes reuse them.
        for (NodeInfo* nodePtr = prevAccumNode + 1; nodePtr <= &node; ++nodePtr)
        {
            UpdateAccumulator<perspective>(network, nodePtr - 1, *nodePtr, kingBucketCache);
        }
    }
    else
    {
        // no valid ancestor found - refresh from the king bucket cache
        UpdateAccumulator<perspective>(network, nullptr, node, kingBucketCache);
    }
}

template<Color perspective>
INLINE static void GetPerspectiveKingBucket(const Position& pos, uint32_t& side, uint32_t& bucket)
{
    if constexpr (perspective == White)
        GetKingSideAndBucket(pos.Whites().GetKingSquare(), side, bucket);
    else
        GetKingSideAndBucket(pos.Blacks().GetKingSquare().FlippedRank(), side, bucket);
}

template<Color perspective>
INLINE static bool SameKingBucket(const Position& a, const Position& b)
{
    uint32_t sideA, bucketA, sideB, bucketB;
    GetPerspectiveKingBucket<perspective>(a, sideA, bucketA);
    GetPerspectiveKingBucket<perspective>(b, sideB, bucketB);
    return sideA == sideB && bucketA == bucketB;
}

// features changed by the node's own move (the node's parent has valid accumulators)
template<Color perspective>
INLINE static void GetMoveFeatures(const NodeInfo& node, uint32_t& numAdded, uint16_t* added, uint32_t& numRemoved, uint16_t* removed)
{
    const NNEvaluatorContext& nnContext = node.nnContext;
    for (uint32_t i = 0; i < nnContext.numDirtyPieces; ++i)
    {
        const DirtyPiece& dirtyPiece = nnContext.dirtyPieces[i];
        if (dirtyPiece.toSquare.IsValid())
            added[numAdded++] = (uint16_t)DirtyPieceToFeatureIndex<perspective>(dirtyPiece.piece, dirtyPiece.color, dirtyPiece.toSquare, node.position);
        if (dirtyPiece.fromSquare.IsValid())
            removed[numRemoved++] = (uint16_t)DirtyPieceToFeatureIndex<perspective>(dirtyPiece.piece, dirtyPiece.color, dirtyPiece.fromSquare, node.position);
    }
}

// The common case: both accumulators are one move away from the parent's. Both are updated in one pass.
INLINE static bool UpdateBothFromParent(const nn::PackedNeuralNetwork& network, NodeInfo& node)
{
    if (node.ply == 0 || !node.nnContext.accumDirty[White] || !node.nnContext.accumDirty[Black])
        return false;

    const NodeInfo& parent = *(&node - 1);
    if (parent.nnContext.accumDirty[White] || parent.nnContext.accumDirty[Black])
        return false;

    // a king move to another bucket needs a refresh
    if (!SameKingBucket<White>(parent.position, node.position) || !SameKingBucket<Black>(parent.position, node.position))
        return false;

    constexpr uint32_t maxChangedFeatures = 2 * MaxNumDirtyPieces;
    uint32_t numAddedW = 0, numRemovedW = 0, numAddedB = 0, numRemovedB = 0;
    uint16_t addedW[maxChangedFeatures], removedW[maxChangedFeatures], addedB[maxChangedFeatures], removedB[maxChangedFeatures];
    GetMoveFeatures<White>(node, numAddedW, addedW, numRemovedW, removedW);
    GetMoveFeatures<Black>(node, numAddedB, addedB, numRemovedB, removedB);

    if (numAddedW + numRemovedW == 0 || numAddedB + numRemovedB == 0)
        return false;

    nn::Accumulator::UpdatePair(network.accumulatorWeights,
        node.accumulatorData[White], *parent.accumulatorPtr[White], numAddedW, addedW, numRemovedW, removedW,
        node.accumulatorData[Black], *parent.accumulatorPtr[Black], numAddedB, addedB, numRemovedB, removedB);

    node.accumulatorPtr[White] = &node.accumulatorData[White];
    node.accumulatorPtr[Black] = &node.accumulatorData[Black];
    node.nnContext.accumDirty[White] = false;
    node.nnContext.accumDirty[Black] = false;
    return true;
}

#ifdef VALIDATE_THREAT_INPUTS
static void ValidateThreatAccumulator(const nn::PackedNeuralNetwork& network, const NodeInfo& node, const Color perspective)
{
    uint16_t features[nn::MaxThreatFeatures];
    const uint32_t numFeatures = PositionToThreatFeatures(node.position, perspective, features);
    nn::Accumulator reference;
    reference.RefreshThreats(network.threatWeights, numFeatures, features);
    ASSERT(memcmp(reference.values, node.threatAccumulatorPtr[perspective]->values, sizeof(reference.values)) == 0);
}
#endif // VALIDATE_THREAT_INPUTS

// Threat accumulators of both perspectives. Each perspective walks back to the closest node with a computed
// threat accumulator and applies the threat changes of every ply from there, filling the plies in between
// for their siblings; the changes of a ply are found once for both perspectives. The walk ends with a
// rebuild at the root or at a node where the perspective's king is on the other side of the d/e line,
// because there every feature has the other orientation.
static void UpdateThreatAccumulators(const nn::PackedNeuralNetwork& network, NodeInfo& node)
{
    const bool dirty[2] = { node.nnContext.threatAccumDirty[White], node.nnContext.threatAccumDirty[Black] };
    if (!dirty[White] && !dirty[Black])
        return;

    // first node to update incrementally, nullptr when the accumulator is rebuilt
    NodeInfo* firstNode[2] = { nullptr, nullptr };
    for (Color c = 0; c < 2; ++c)
    {
        if (!dirty[c])
            continue;

        const bool mirrored = IsThreatMirrored(node.position, c);
        for (NodeInfo* nodePtr = &node; IsThreatMirrored(nodePtr->position, c) == mirrored; --nodePtr)
        {
            if (!nodePtr->nnContext.threatAccumDirty[c])
            {
                firstNode[c] = nodePtr + 1;
                break;
            }
            if (nodePtr->ply == 0)
                break;
        }
    }

    const ThreatOrientation orientations[2] = { GetThreatOrientation(node.position, White), GetThreatOrientation(node.position, Black) };

    NodeInfo* walkStart = &node + 1;
    for (Color c = 0; c < 2; ++c)
    {
        if (firstNode[c] && firstNode[c] < walkStart)
            walkStart = firstNode[c];
#ifdef NN_ACCUMULATOR_STATS
        if (firstNode[c])
            s_NumThreatWalks++;
#endif // NN_ACCUMULATOR_STATS
    }

    for (NodeInfo* nodePtr = walkStart; nodePtr <= &node; ++nodePtr)
    {
        const NodeInfo& parent = *(nodePtr - 1);
        ThreatDeltas deltas;
        GetThreatDeltas(parent.position, nodePtr->position, deltas);

        const bool update[2] = { firstNode[White] && nodePtr >= firstNode[White], firstNode[Black] && nodePtr >= firstNode[Black] };

        uint16_t addedFeatures[2][nn::MaxChangedThreatFeatures];
        uint16_t removedFeatures[2][nn::MaxChangedThreatFeatures];
        uint32_t numAdded[2] = { 0, 0 };
        uint32_t numRemoved[2] = { 0, 0 };
        if (update[White] && update[Black])
        {
            ThreatRecordsToFeatures(deltas.added, deltas.numAdded, orientations, addedFeatures[White], addedFeatures[Black], numAdded);
            ThreatRecordsToFeatures(deltas.removed, deltas.numRemoved, orientations, removedFeatures[White], removedFeatures[Black], numRemoved);
        }
        else
        {
            const Color c = update[White] ? White : Black;
            numAdded[c] = ThreatRecordsToFeatures(deltas.added, deltas.numAdded, orientations[c], addedFeatures[c]);
            numRemoved[c] = ThreatRecordsToFeatures(deltas.removed, deltas.numRemoved, orientations[c], removedFeatures[c]);
        }

        for (Color c = 0; c < 2; ++c)
        {
            if (!update[c])
                continue;
            AppendPawnPairFeatures(deltas.addedPairs, deltas.numAddedPairs, orientations[c], addedFeatures[c], numAdded[c]);
            AppendPawnPairFeatures(deltas.removedPairs, deltas.numRemovedPairs, orientations[c], removedFeatures[c], numRemoved[c]);
        }

        // a perspective without changed features shares its parent's accumulator
        bool changed[2];
        for (Color c = 0; c < 2; ++c)
        {
            changed[c] = update[c] && (numAdded[c] != 0 || numRemoved[c] != 0);
            if (update[c])
                nodePtr->threatAccumulatorPtr[c] = changed[c] ? &nodePtr->accumulatorData[2 + c] : parent.threatAccumulatorPtr[c];
        }

        if (changed[White] && changed[Black])
        {
            nn::Accumulator::UpdateThreatsPair(network.threatWeights,
                nodePtr->accumulatorData[2 + White], *parent.threatAccumulatorPtr[White],
                numAdded[White], addedFeatures[White], numRemoved[White], removedFeatures[White],
                nodePtr->accumulatorData[2 + Black], *parent.threatAccumulatorPtr[Black],
                numAdded[Black], addedFeatures[Black], numRemoved[Black], removedFeatures[Black]);
        }
        else
        {
            for (Color c = 0; c < 2; ++c)
            {
                if (changed[c])
                    nn::Accumulator::UpdateThreats(nodePtr->accumulatorData[2 + c], *parent.threatAccumulatorPtr[c], network.threatWeights,
                        numAdded[c], addedFeatures[c], numRemoved[c], removedFeatures[c]);
            }
        }

        for (Color c = 0; c < 2; ++c)
        {
            if (!update[c])
                continue;

            ASSERT(nodePtr->nnContext.threatAccumDirty[c]);
            ASSERT(!parent.nnContext.threatAccumDirty[c]);
            nodePtr->nnContext.threatAccumDirty[c] = false;

#ifdef NN_ACCUMULATOR_STATS
            s_NumThreatUpdatedPlies++;
#endif // NN_ACCUMULATOR_STATS
#ifdef VALIDATE_THREAT_INPUTS
            ValidateThreatAccumulator(network, *nodePtr, c);
#endif // VALIDATE_THREAT_INPUTS
        }
    }

    const bool rebuild[2] = { dirty[White] && !firstNode[White], dirty[Black] && !firstNode[Black] };
    if (rebuild[White] || rebuild[Black])
    {
        ThreatRecord records[nn::MaxThreatRecords];
        const uint32_t numRecords = GetThreatRecords(node.position, records);
        ThreatRecord pairs[nn::MaxPawnPairRecords];
        const uint32_t numPairs = GetPawnPairRecords(node.position, pairs);

        for (Color c = 0; c < 2; ++c)
        {
            if (!rebuild[c])
                continue;

            uint16_t features[nn::MaxThreatFeatures];
            uint32_t numFeatures = ThreatRecordsToFeatures(records, numRecords, orientations[c], features);
            AppendPawnPairFeatures(pairs, numPairs, orientations[c], features, numFeatures);
            nn::Accumulator& target = node.accumulatorData[2 + c];
            target.RefreshThreats(network.threatWeights, numFeatures, features);
            node.threatAccumulatorPtr[c] = &target;
            node.nnContext.threatAccumDirty[c] = false;

#ifdef NN_ACCUMULATOR_STATS
            s_NumThreatRefreshes++;
#endif // NN_ACCUMULATOR_STATS
#ifdef VALIDATE_THREAT_INPUTS
            ValidateThreatAccumulator(network, node, c);
#endif // VALIDATE_THREAT_INPUTS
        }
    }
}

static void UpdateAccumulators(const nn::PackedNeuralNetwork& network, NodeInfo& node, AccumulatorCache& cache)
{
    if (!UpdateBothFromParent(network, node))
    {
        RefreshAccumulator<White>(network, node, cache);
        RefreshAccumulator<Black>(network, node, cache);
    }
    UpdateThreatAccumulators(network, node);
}

int32_t NNEvaluator::Evaluate(const nn::PackedNeuralNetwork& network, NodeInfo& node, AccumulatorCache& cache)
{
    UpdateAccumulators(network, node, cache);

    const Color stm = node.position.GetSideToMove();
    const nn::Accumulator& ourAccumulator = *node.accumulatorPtr[stm];
    const nn::Accumulator& theirAccumulator = *node.accumulatorPtr[stm ^ 1];
    const nn::Accumulator& ourThreatAccumulator = *node.threatAccumulatorPtr[stm];
    const nn::Accumulator& theirThreatAccumulator = *node.threatAccumulatorPtr[stm ^ 1];

    const int32_t nnOutput = network.Run(ourAccumulator, ourThreatAccumulator, theirAccumulator, theirThreatAccumulator, GetNetworkVariant(node.position));

#ifdef VALIDATE_NETWORK_OUTPUT
    {
        // validate that the incremental update produced the same result as a full evaluation
        const int32_t nnOutputReference = Evaluate(network, node.position);
        ASSERT(nnOutput == nnOutputReference);
    }
#endif // VALIDATE_NETWORK_OUTPUT

    // search-time statistics collection (disabled by default: single relaxed load + predicted-not-taken branch)
    if (s_collectAccumulatorStats.load(std::memory_order_relaxed)) [[unlikely]]
    {
        // the buffer is allocated at search start, so collection enabled during a search starts with the next one
        if (t_statsBuffer)
        {
            nn::Accumulator ourSum, theirSum;
            SumAccumulators(ourAccumulator, ourThreatAccumulator, ourSum);
            SumAccumulators(theirAccumulator, theirThreatAccumulator, theirSum);
            CollectAccumulatorStats(*t_statsBuffer, ourSum, theirSum, GetNetworkVariant(node.position));
        }
    }

    return nnOutput;
}

void NNEvaluator::EnsureAccumulatorUpdated(const nn::PackedNeuralNetwork& network, NodeInfo& node, AccumulatorCache& cache)
{
    UpdateAccumulators(network, node, cache);
}
