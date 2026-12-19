#pragma once

#include <cstdint>
#include <stdlib.h>

#if defined(_WIN32)
    #define PLATFORM_WINDOWS
#elif defined(__GNUC__) || defined(__clang__)
    #define PLATFORM_LINUX
#endif

#if defined(PLATFORM_LINUX)
    #include <signal.h>
#endif

#if defined(PLATFORM_WINDOWS)
    #define DEBUG_BREAK() __debugbreak()
#elif defined(PLATFORM_LINUX)
    #define DEBUG_BREAK() raise(SIGINT)
#endif

#define UNUSED(x) (void)(x)

#ifndef CONFIGURATION_FINAL
    // prints the expression, returns true if the caller should break into the debugger (on Windows only when one is attached)
    namespace caissa { bool AssertionFailed(const char* expression, const char* file, int line); }
    #define ASSERT(x) do { if (!(x)) [[unlikely]] { if (::caissa::AssertionFailed(#x, __FILE__, __LINE__)) DEBUG_BREAK(); abort(); } } while (0)
    #define VERIFY(x) do { if (!(x)) [[unlikely]] { if (::caissa::AssertionFailed(#x, __FILE__, __LINE__)) DEBUG_BREAK(); abort(); } } while (0)
#else
    #define ASSERT(x) do { } while (0)
    #define VERIFY(x) (void)(x)
#endif

#define CACHELINE_SIZE 64u

#define USE_SYZYGY_TABLEBASES
// #define USE_GAVIOTA_TABLEBASES

#if defined(_MSC_VER) && !defined(__clang__)

    // "C++ nonstandard extension: nameless struct"
    #pragma warning(disable : 4201)

    // "unreferenced local function"
    #pragma warning(disable : 4505)

    // "structure was padded due to alignment specifier"
    #pragma warning(disable : 4324)

    #define INLINE __forceinline
    #define INLINE_LAMBDA [[msvc::forceinline]]
    #define NO_INLINE __declspec(noinline)

#elif defined(__GNUC__) || defined(__clang__)

    #define INLINE __attribute__((always_inline)) inline
    #define INLINE_LAMBDA
    #define NO_INLINE __attribute__((noinline))

#else //  defined(__GNUC__) || defined(__clang__)

#error "Unsupported compiler"

#endif

#if defined(__GNUC__)
    #define UNNAMED_STRUCT __extension__
#else
    #define UNNAMED_STRUCT
#endif

#if defined(__GNUC__) || defined(__clang__)
    #define EXPORT __attribute__((visibility("default")))
#else
    #define EXPORT
#endif

namespace caissa {

union MaterialKey;
class Position;
struct TTEntry;
struct Move;
struct PackedMove;
class Game;
class TranspositionTable;
struct NodeInfo;
struct NNEvaluatorContext;

static constexpr uint32_t MaxAllowedMoves = 280;

template<uint32_t MaxSize> class TMoveList;
using MoveList = TMoveList<MaxAllowedMoves>;

using Color = uint8_t;
static constexpr Color White = 0;
static constexpr Color Black = 1;

using ScoreType = int16_t;

static constexpr ScoreType InfValue             = 32767;
static constexpr ScoreType InvalidValue         = INT16_MAX;
static constexpr ScoreType CheckmateValue       = 32000;
static constexpr ScoreType TablebaseWinValue    = 31000;
static constexpr ScoreType KnownWinValue        = 20000;

static constexpr uint16_t MaxSearchDepth    = 256;

static constexpr ScoreType DrawScoreRandomness = 2;

// Written exactly like the standard library's versions (libstdc++ for GCC/Clang, the MSVC STL for MSVC):
// GCC predicts if/return branches differently from ?:, and the changed block frequency estimates make it
// compile other hot blocks for size (e.g. idiv for constant divisions in NegaMax).
#if defined(_MSC_VER) && !defined(__clang__)
template<typename T> constexpr const T& Min(const T& a, const T& b) { return b < a ? b : a; }
template<typename T> constexpr const T& Max(const T& a, const T& b) { return a < b ? b : a; }
template<typename T> constexpr const T& Clamp(const T& x, const T& lo, const T& hi) { return x < lo ? lo : hi < x ? hi : x; }
#else
template<typename T> constexpr const T& Min(const T& a, const T& b) { if (b < a) return b; return a; }
template<typename T> constexpr const T& Max(const T& a, const T& b) { if (a < b) return b; return a; }
template<typename T> constexpr const T& Clamp(const T& x, const T& lo, const T& hi) { return Min(Max(x, lo), hi); }
#endif

inline int Abs(int a) { return abs(a); }

// x / d (truncating towards zero). GCC compiles some hot NegaMax blocks for size and emits idiv even for constant
// divisors. For a constant d this is the sequence GCC emits when optimizing for speed: a rounding shift for a power
// of two, otherwise x * ceil(2^(31+s)/d) >> (31+s) with s = ceil(log2(d)), plus 1 for negative x (exact for any x,
// since the product is never a multiple of 2^(31+s) when d is not a power of two).
INLINE int32_t DivideBy(int32_t x, int32_t d)
{
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_constant_p(d) && d > 1)
    {
        if ((d & (d - 1)) == 0)
            return (x + ((x >> 31) & (d - 1))) >> __builtin_ctz((uint32_t)d);
        const uint32_t s = 32 - __builtin_clz((uint32_t)d - 1);
        const int64_t m = (int64_t)(((uint64_t(1) << (31 + s)) + (uint64_t)d - 1) / (uint64_t)d);
        return (int32_t)(((int64_t)x * m) >> (31 + s)) + (int32_t)((uint32_t)x >> 31);
    }
#endif
    return x / d;
}

template<typename T> struct RemoveReference { using Type = T; };
template<typename T> struct RemoveReference<T&> { using Type = T; };
template<typename T> struct RemoveReference<T&&> { using Type = T; };

// equivalents of std::move and std::forward
template<typename T> INLINE constexpr typename RemoveReference<T>::Type&& MoveTemp(T&& x) { return static_cast<typename RemoveReference<T>::Type&&>(x); }
template<typename T> INLINE constexpr T&& Forward(typename RemoveReference<T>::Type& x) { return static_cast<T&&>(x); }
template<typename T> INLINE constexpr T&& Forward(typename RemoveReference<T>::Type&& x) { return static_cast<T&&>(x); }

template<typename T> INLINE constexpr void Swap(T& a, T& b) { T tmp = MoveTemp(a); a = MoveTemp(b); b = MoveTemp(tmp); }

template<typename A, typename B> struct IsSame { static constexpr bool Value = false; };
template<typename A> struct IsSame<A, A> { static constexpr bool Value = true; };

// initialize all engine subsystems
EXPORT void InitEngine();

} // namespace caissa
