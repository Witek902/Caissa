#pragma once

#include "PackedNeuralNetwork.hpp"

#ifdef USE_SSE
    #include <immintrin.h>
#endif // USE_SSE

#ifdef USE_ARM_NEON
    #include <arm_neon.h>
#endif // USE_ARM_NEON

namespace caissa {

namespace nn {

#ifdef USE_VNNI
#define NN_USE_VNNI
#endif // USE_VNNI

#if defined(USE_AVX512)
    #define NN_USE_AVX512
    using Int16VecType = __m512i;
    constexpr const uint32_t VectorRegSize = 512;
    #define Int16VecLoad(ptr) _mm512_load_si512(reinterpret_cast<const Int16VecType*>(ptr))
    #define Int16VecStore(ptr,val) _mm512_store_si512(reinterpret_cast<Int16VecType*>(ptr), (val))
    #define Int16VecAdd _mm512_add_epi16
    #define Int16VecSub _mm512_sub_epi16
    #define Int16VecZero _mm512_setzero_si512
    INLINE Int16VecType Int8VecLoadWiden(const int8_t* ptr) { return _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr))); }

#elif defined(USE_AVX2)
    #define NN_USE_AVX2
    using Int16VecType = __m256i;
    constexpr const uint32_t VectorRegSize = 256;
    #define Int16VecLoad(ptr) _mm256_load_si256(reinterpret_cast<const Int16VecType*>(ptr))
    #define Int16VecStore(ptr,val) _mm256_store_si256(reinterpret_cast<Int16VecType*>(ptr), (val))
    #define Int16VecAdd _mm256_add_epi16
    #define Int16VecSub _mm256_sub_epi16
    #define Int16VecZero _mm256_setzero_si256
    INLINE Int16VecType Int8VecLoadWiden(const int8_t* ptr) { return _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(ptr))); }

#elif defined(USE_SSE2)
    #define NN_USE_SSE2
    using Int16VecType = __m128i;
    constexpr const uint32_t VectorRegSize = 128;
    #define Int16VecLoad(ptr) _mm_load_si128(reinterpret_cast<const Int16VecType*>(ptr))
    #define Int16VecStore(ptr,val) _mm_store_si128(reinterpret_cast<Int16VecType*>(ptr), (val))
    #define Int16VecAdd _mm_add_epi16
    #define Int16VecSub _mm_sub_epi16
    #define Int16VecZero _mm_setzero_si128
    // Each byte fills both halves of its 16-bit lane, then the arithmetic shift sign-extends it. SSE2 only:
    // the makefile's sse4 target compiles for core2, which has no SSE4.1 (pmovsxbw).
    INLINE Int16VecType Int8VecLoadWiden(const int8_t* ptr)
    {
        const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
        return _mm_srai_epi16(_mm_unpacklo_epi8(bytes, bytes), 8);
    }

#elif defined(USE_ARM_NEON)
    #define NN_USE_ARM_NEON
    using Int16VecType = int16x8_t;
    constexpr const uint32_t VectorRegSize = 128;
    #define Int16VecLoad(ptr) (*reinterpret_cast<const int16x8_t*>(ptr))
    #define Int16VecStore(ptr,val) ((*reinterpret_cast<int16x8_t*>(ptr)) = (val))
    #define Int16VecAdd vaddq_s16
    #define Int16VecSub vsubq_s16
    #define Int16VecZero() vdupq_n_s16(0)
    INLINE Int16VecType Int8VecLoadWiden(const int8_t* ptr) { return vmovl_s8(vld1_s8(ptr)); }

#endif // USE_ARM_NEON

#ifdef USE_SSE4
    #define NN_USE_SSE4
#endif // USE_SSE

#if defined(NN_USE_AVX512) || defined(NN_USE_AVX2) || defined(NN_USE_SSE2) || defined(NN_USE_ARM_NEON)
    // registers in one accumulator tile: the most that fit the budget and divide the accumulator evenly
    constexpr uint32_t GetTileRegisterCount(uint32_t maxRegisters)
    {
        constexpr uint32_t numChunks = AccumulatorSize / (VectorRegSize / 16);
        uint32_t count = maxRegisters;
        while (numChunks % count != 0)
            --count;
        return count;
    }
#endif // NN_USE_AVX512 || NN_USE_AVX2 || NN_USE_SSE2 || NN_USE_ARM_NEON

#if defined(NN_USE_AVX512)
    constexpr uint32_t OptimalRegisterCount = GetTileRegisterCount(16);
#elif defined(NN_USE_AVX2) || defined(NN_USE_SSE2) || defined(NN_USE_ARM_NEON)
    constexpr uint32_t OptimalRegisterCount = GetTileRegisterCount(8);
#endif // NN_USE_AVX512 || NN_USE_AVX2 || NN_USE_SSE2 || NN_USE_ARM_NEON

using AccumulatorType = int16_t;

struct alignas(CACHELINE_SIZE) Accumulator
{
    AccumulatorType values[AccumulatorSize];

    INLINE void Refresh(
        const FirstLayerWeightType* weights, const FirstLayerBiasType* biases,
        uint32_t numActiveFeatures, const uint16_t* activeFeatures)
    {
#ifndef CONFIGURATION_FINAL
        // check for duplicate features
        for (uint32_t i = 0; i < numActiveFeatures; ++i)
        {
            for (uint32_t j = i + 1; j < numActiveFeatures; ++j)
            {
                ASSERT(activeFeatures[i] != activeFeatures[j]);
            }
        }
#endif // CONFIGURATION_FINAL

#if defined(NN_USE_AVX512) || defined(NN_USE_AVX2) || defined(NN_USE_SSE2) || defined(NN_USE_ARM_NEON)

        constexpr uint32_t registerWidth = VectorRegSize / (8 * sizeof(AccumulatorType));
        static_assert(AccumulatorSize % registerWidth == 0);
        ASSERT((size_t)weights % 32 == 0);
        ASSERT((size_t)biases % 32 == 0);
        ASSERT((size_t)values % 32 == 0);

        constexpr uint32_t numChunks = AccumulatorSize / registerWidth;
        static_assert(numChunks % OptimalRegisterCount == 0, "");
        constexpr uint32_t numTiles = numChunks / OptimalRegisterCount;

        AccumulatorType* valuesStart = values;

        Int16VecType regs[OptimalRegisterCount];
        for (uint32_t tile = 0; tile < numTiles; ++tile)
        {
            const uint32_t chunkBase = tile * OptimalRegisterCount * registerWidth;

            for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
            {
                regs[i] = Int16VecLoad(biases);
                biases += registerWidth;
            }

            for (uint32_t j = 0; j < numActiveFeatures; ++j)
            {
                ASSERT(activeFeatures[j] < NumNetworkInputs);
                const FirstLayerWeightType* weightsStart = weights + (chunkBase + activeFeatures[j] * AccumulatorSize);
                ASSERT((size_t)weightsStart % 32 == 0); // make sure loads are aligned

                for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                {
                    regs[i] = Int16VecAdd(regs[i], Int16VecLoad(weightsStart + i * registerWidth));
                }
            }

            for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
            {
                Int16VecStore(valuesStart, regs[i]);
                valuesStart += registerWidth;
            }
        }

#else // no SIMD support

        int16_t regs[AccumulatorSize];

        for (uint32_t i = 0; i < AccumulatorSize; ++i)
        {
            regs[i] = biases[i];
        }

        for (uint32_t j = 0; j < numActiveFeatures; ++j)
        {
            const uint32_t weightsDataOffset = activeFeatures[j] * AccumulatorSize;

            for (uint32_t i = 0; i < AccumulatorSize; ++i)
            {
                static_assert(sizeof(AccumulatorType) == sizeof(int16_t) && AccumulatorType(-1) < 0);
                ASSERT(int32_t(regs[i]) + int32_t(weights[weightsDataOffset + i]) <= INT16_MAX);
                ASSERT(int32_t(regs[i]) + int32_t(weights[weightsDataOffset + i]) >= INT16_MIN);

                regs[i] += weights[weightsDataOffset + i];
            }
        }

        for (uint32_t i = 0; i < AccumulatorSize; ++i)
        {
            values[i] = static_cast<AccumulatorType>(regs[i]);
        }
#endif
    }

    template<bool WithExtraTarget>
    INLINE static void UpdateImpl(Accumulator& target, Accumulator* extraTarget, const Accumulator& source,
        const FirstLayerWeightType* weights,
        uint32_t numAddedFeatures, const uint16_t* addedFeatures,
        uint32_t numRemovedFeatures, const uint16_t* removedFeatures)
    {
#if defined(NN_USE_AVX512) || defined(NN_USE_AVX2) || defined(NN_USE_SSE2) || defined(NN_USE_ARM_NEON)

        constexpr uint32_t registerWidth = VectorRegSize / (8 * sizeof(AccumulatorType));
        static_assert(AccumulatorSize % registerWidth == 0);
        const uint32_t numChunks = AccumulatorSize / registerWidth;
        static_assert(numChunks % OptimalRegisterCount == 0);
        const uint32_t numTiles = numChunks / OptimalRegisterCount;
        ASSERT((size_t)weights % 32 == 0);
        ASSERT((size_t)source.values % 32 == 0);
        ASSERT((size_t)target.values % 32 == 0);
        if constexpr (WithExtraTarget) ASSERT((size_t)extraTarget->values % 32 == 0);

        Int16VecType regs[OptimalRegisterCount];
        for (uint32_t tile = 0; tile < numTiles; ++tile)
        {
            const uint32_t chunkBase = tile * OptimalRegisterCount * registerWidth;

            {
                const AccumulatorType* valuesStart = source.values + chunkBase;
                for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                {
                    regs[i] = Int16VecLoad(valuesStart + i * registerWidth);
                }
            }

            for (uint32_t j = 0; j < numRemovedFeatures; ++j)
            {
                ASSERT(removedFeatures[j] < NumNetworkInputs);
                const FirstLayerWeightType* weightsStart = weights + (chunkBase + removedFeatures[j] * AccumulatorSize);
                for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                {
                    regs[i] = Int16VecSub(regs[i], Int16VecLoad(weightsStart + i * registerWidth));
                }
            }

            for (uint32_t j = 0; j < numAddedFeatures; ++j)
            {
                ASSERT(addedFeatures[j] < NumNetworkInputs);
                const FirstLayerWeightType* weightsStart = weights + (chunkBase + addedFeatures[j] * AccumulatorSize);
                for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                {
                    regs[i] = Int16VecAdd(regs[i], Int16VecLoad(weightsStart + i * registerWidth));
                }
            }

            {
                AccumulatorType* valuesStart = target.values + chunkBase;
                for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                {
                    Int16VecStore(valuesStart + i * registerWidth, regs[i]);
                }
            }

            if constexpr (WithExtraTarget)
            {
                AccumulatorType* extraValuesStart = extraTarget->values + chunkBase;
                for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                {
                    Int16VecStore(extraValuesStart + i * registerWidth, regs[i]);
                }
            }
        }

#else // no SIMD support
        for (uint32_t i = 0; i < AccumulatorSize; ++i)
        {
            target.values[i] = source.values[i];
        }
        for (uint32_t j = 0; j < numRemovedFeatures; ++j)
        {
            ASSERT(removedFeatures[j] < NumNetworkInputs);
            const uint32_t weightsDataOffset = removedFeatures[j] * AccumulatorSize;

            for (uint32_t i = 0; i < AccumulatorSize; ++i)
            {
                target.values[i] -= weights[weightsDataOffset + i];
            }
        }
        for (uint32_t j = 0; j < numAddedFeatures; ++j)
        {
            ASSERT(addedFeatures[j] < NumNetworkInputs);
            const uint32_t weightsDataOffset = addedFeatures[j] * AccumulatorSize;

            for (uint32_t i = 0; i < AccumulatorSize; ++i)
            {
                target.values[i] += weights[weightsDataOffset + i];
            }
        }
        if constexpr (WithExtraTarget)
        {
            for (uint32_t i = 0; i < AccumulatorSize; ++i)
            {
                extraTarget->values[i] = target.values[i];
            }
        }
#endif
    }

    // Two independent updates in one tile loop, so the weight loads of both are in flight together.
    // The adds wrap, so the result does not depend on the order of the features.
    INLINE static void UpdatePair(const FirstLayerWeightType* weights,
        Accumulator& targetA, const Accumulator& sourceA,
        uint32_t numAddedA, const uint16_t* addedA, uint32_t numRemovedA, const uint16_t* removedA,
        Accumulator& targetB, const Accumulator& sourceB,
        uint32_t numAddedB, const uint16_t* addedB, uint32_t numRemovedB, const uint16_t* removedB)
    {
#if defined(NN_USE_AVX512) || defined(NN_USE_AVX2) || defined(NN_USE_SSE2) || defined(NN_USE_ARM_NEON)
        constexpr uint32_t registerWidth = VectorRegSize / (8 * sizeof(AccumulatorType));
        constexpr uint32_t numChunks = AccumulatorSize / registerWidth;
        static_assert(numChunks % OptimalRegisterCount == 0);
        constexpr uint32_t numTiles = numChunks / OptimalRegisterCount;

        const auto updateTile = [weights](uint32_t chunkBase, Accumulator& target, const Accumulator& source,
            uint32_t numAdded, const uint16_t* added, uint32_t numRemoved, const uint16_t* removed) INLINE_LAMBDA
        {
            Int16VecType regs[OptimalRegisterCount];
            for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                regs[i] = Int16VecLoad(source.values + chunkBase + i * registerWidth);
            for (uint32_t j = 0; j < numRemoved; ++j)
            {
                ASSERT(removed[j] < NumNetworkInputs);
                const FirstLayerWeightType* weightsStart = weights + (chunkBase + removed[j] * AccumulatorSize);
                for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                    regs[i] = Int16VecSub(regs[i], Int16VecLoad(weightsStart + i * registerWidth));
            }
            for (uint32_t j = 0; j < numAdded; ++j)
            {
                ASSERT(added[j] < NumNetworkInputs);
                const FirstLayerWeightType* weightsStart = weights + (chunkBase + added[j] * AccumulatorSize);
                for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                    regs[i] = Int16VecAdd(regs[i], Int16VecLoad(weightsStart + i * registerWidth));
            }
            for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                Int16VecStore(target.values + chunkBase + i * registerWidth, regs[i]);
        };

        for (uint32_t tile = 0; tile < numTiles; ++tile)
        {
            const uint32_t chunkBase = tile * OptimalRegisterCount * registerWidth;
            updateTile(chunkBase, targetA, sourceA, numAddedA, addedA, numRemovedA, removedA);
            updateTile(chunkBase, targetB, sourceB, numAddedB, addedB, numRemovedB, removedB);
        }
#else
        Update(targetA, sourceA, weights, numAddedA, addedA, numRemovedA, removedA);
        Update(targetB, sourceB, weights, numAddedB, addedB, numRemovedB, removedB);
#endif
    }

    INLINE static void Update(Accumulator& target, const Accumulator& source,
        const FirstLayerWeightType* weights,
        uint32_t numAddedFeatures, const uint16_t* addedFeatures,
        uint32_t numRemovedFeatures, const uint16_t* removedFeatures)
    {
        UpdateImpl<false>(target, nullptr, source, weights, numAddedFeatures, addedFeatures, numRemovedFeatures, removedFeatures);
    }

    INLINE static void Update(Accumulator& target, Accumulator& extraTarget, const Accumulator& source,
        const FirstLayerWeightType* weights,
        uint32_t numAddedFeatures, const uint16_t* addedFeatures,
        uint32_t numRemovedFeatures, const uint16_t* removedFeatures)
    {
        UpdateImpl<true>(target, &extraTarget, source, weights, numAddedFeatures, addedFeatures, numRemovedFeatures, removedFeatures);
    }

#if defined(NN_USE_AVX512) || defined(NN_USE_AVX2) || defined(NN_USE_SSE2) || defined(NN_USE_ARM_NEON)
    static constexpr uint32_t ThreatTileWidth = OptimalRegisterCount * (VectorRegSize / (8 * sizeof(AccumulatorType)));
    static_assert(AccumulatorSize % ThreatTileWidth == 0);

    // One register tile of a threat update, the int8 weights widened on load. Without a source the tile
    // starts from zero (threat accumulators have no bias).
    template<bool FromSource>
    INLINE static void UpdateThreatTile(uint32_t chunkBase, Accumulator& target, const Accumulator* source, const ThreatWeightType* weights,
        uint32_t numAddedFeatures, const uint16_t* addedFeatures,
        uint32_t numRemovedFeatures, const uint16_t* removedFeatures)
    {
        constexpr uint32_t registerWidth = VectorRegSize / (8 * sizeof(AccumulatorType));

        Int16VecType regs[OptimalRegisterCount];
        for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
        {
            if constexpr (FromSource)
                regs[i] = Int16VecLoad(source->values + chunkBase + i * registerWidth);
            else
                regs[i] = Int16VecZero();
        }

        for (uint32_t j = 0; j < numRemovedFeatures; ++j)
        {
            ASSERT(removedFeatures[j] < NumThreatInputs);
            const ThreatWeightType* row = weights + ((size_t)removedFeatures[j] * AccumulatorSize + chunkBase);
            for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                regs[i] = Int16VecSub(regs[i], Int8VecLoadWiden(row + i * registerWidth));
        }

        for (uint32_t j = 0; j < numAddedFeatures; ++j)
        {
            ASSERT(addedFeatures[j] < NumThreatInputs);
            const ThreatWeightType* row = weights + ((size_t)addedFeatures[j] * AccumulatorSize + chunkBase);
            for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
                regs[i] = Int16VecAdd(regs[i], Int8VecLoadWiden(row + i * registerWidth));
        }

        for (uint32_t i = 0; i < OptimalRegisterCount; ++i)
            Int16VecStore(target.values + chunkBase + i * registerWidth, regs[i]);
    }
#endif // NN_USE_AVX512 || NN_USE_AVX2 || NN_USE_SSE2 || NN_USE_ARM_NEON

    // Threat rows subtracted and added in register tiles. Without a source the accumulator starts from zero.
    template<bool FromSource>
    INLINE static void UpdateThreatsImpl(Accumulator& target, const Accumulator* source, const ThreatWeightType* weights,
        uint32_t numAddedFeatures, const uint16_t* addedFeatures,
        uint32_t numRemovedFeatures, const uint16_t* removedFeatures)
    {
        ASSERT(&target != source);

#if defined(NN_USE_AVX512) || defined(NN_USE_AVX2) || defined(NN_USE_SSE2) || defined(NN_USE_ARM_NEON)

        ASSERT((size_t)weights % 64 == 0);
        for (uint32_t chunkBase = 0; chunkBase < AccumulatorSize; chunkBase += ThreatTileWidth)
            UpdateThreatTile<FromSource>(chunkBase, target, source, weights, numAddedFeatures, addedFeatures, numRemovedFeatures, removedFeatures);

#else // no SIMD support

        for (uint32_t i = 0; i < AccumulatorSize; ++i)
        {
            if constexpr (FromSource)
                target.values[i] = source->values[i];
            else
                target.values[i] = 0;
        }
        for (uint32_t j = 0; j < numRemovedFeatures; ++j)
        {
            ASSERT(removedFeatures[j] < NumThreatInputs);
            const ThreatWeightType* row = weights + (size_t)removedFeatures[j] * AccumulatorSize;
            for (uint32_t i = 0; i < AccumulatorSize; ++i)
                target.values[i] = (AccumulatorType)(target.values[i] - row[i]);
        }
        for (uint32_t j = 0; j < numAddedFeatures; ++j)
        {
            ASSERT(addedFeatures[j] < NumThreatInputs);
            const ThreatWeightType* row = weights + (size_t)addedFeatures[j] * AccumulatorSize;
            for (uint32_t i = 0; i < AccumulatorSize; ++i)
                target.values[i] = (AccumulatorType)(target.values[i] + row[i]);
        }

#endif
    }

    // sum of the threat weight rows of the features
    INLINE void RefreshThreats(const ThreatWeightType* weights, uint32_t numFeatures, const uint16_t* features)
    {
        UpdateThreatsImpl<false>(*this, nullptr, weights, numFeatures, features, 0, nullptr);
    }

    INLINE static void UpdateThreats(Accumulator& target, const Accumulator& source, const ThreatWeightType* weights,
        uint32_t numAddedFeatures, const uint16_t* addedFeatures,
        uint32_t numRemovedFeatures, const uint16_t* removedFeatures)
    {
        UpdateThreatsImpl<true>(target, &source, weights, numAddedFeatures, addedFeatures, numRemovedFeatures, removedFeatures);
    }

    // Two independent threat updates in one tile loop, so the row loads of both are in flight together.
    INLINE static void UpdateThreatsPair(const ThreatWeightType* weights,
        Accumulator& targetA, const Accumulator& sourceA,
        uint32_t numAddedA, const uint16_t* addedA, uint32_t numRemovedA, const uint16_t* removedA,
        Accumulator& targetB, const Accumulator& sourceB,
        uint32_t numAddedB, const uint16_t* addedB, uint32_t numRemovedB, const uint16_t* removedB)
    {
#if defined(NN_USE_AVX512) || defined(NN_USE_AVX2) || defined(NN_USE_SSE2) || defined(NN_USE_ARM_NEON)
        ASSERT((size_t)weights % 64 == 0);
        for (uint32_t chunkBase = 0; chunkBase < AccumulatorSize; chunkBase += ThreatTileWidth)
        {
            UpdateThreatTile<true>(chunkBase, targetA, &sourceA, weights, numAddedA, addedA, numRemovedA, removedA);
            UpdateThreatTile<true>(chunkBase, targetB, &sourceB, weights, numAddedB, addedB, numRemovedB, removedB);
        }
#else
        UpdateThreats(targetA, sourceA, weights, numAddedA, addedA, numRemovedA, removedA);
        UpdateThreats(targetB, sourceB, weights, numAddedB, addedB, numRemovedB, removedB);
#endif
    }
};

} // namespace nn

} // namespace caissa
