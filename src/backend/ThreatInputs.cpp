#include "ThreatInputs.hpp"

#include "containers/Sort.hpp"

#ifdef USE_AVX2
    #include <immintrin.h>
#endif // USE_AVX2

namespace {

static constexpr uint32_t NumPieceCodes = 16;
static constexpr uint32_t NumPieceTypes = 7;

// Slot of each victim type inside an attacker's feature block, -1 if the pair is not a feature.
// A pawn attacking a bishop or a queen, or a bishop or a rook attacking a queen,
// always implies the threat back. A pawn attacking a pawn is covered by the pawn pairs.
// Kings are neither attackers nor victims.
static constexpr int8_t c_victimSlot[NumPieceTypes][NumPieceTypes] =
{
    // -   P   N   B   R   Q   K        victim
    { -1, -1, -1, -1, -1, -1, -1 },  // none
    { -1, -1,  0, -1,  1, -1, -1 },  // pawn
    { -1,  0,  1,  2,  3,  4, -1 },  // knight
    { -1,  0,  1,  2,  3, -1, -1 },  // bishop
    { -1,  0,  1,  2,  3, -1, -1 },  // rook
    { -1,  0,  1,  2,  3,  4, -1 },  // queen
    { -1, -1, -1, -1, -1, -1, -1 },  // king
};

static constexpr uint32_t c_numVictimSlots[NumPieceTypes] = { 0, 2, 5, 4, 4, 5, 0 };

// All tables are indexed by perspective-relative piece codes and oriented squares.

// first feature of an (attacker, victim) block, by "from < to"; NumThreatInputs if the pair is not a feature
uint32_t s_featureBase[NumPieceCodes][NumPieceCodes][2];

// number of empty-board attacks of the attacker from all lower squares
uint16_t s_fromOffset[NumPieceCodes][64];

// empty-board attacks; pawns of the perspective's side attack towards rank 8
Bitboard s_emptyBoardAttacks[NumPieceCodes][64];

INLINE Piece CodeToPiece(const uint8_t code)
{
    return static_cast<Piece>(code & 7);
}

INLINE Color CodeToColor(const uint8_t code)
{
    return static_cast<Color>(code >> 3);
}

INLINE Bitboard GetPieceAttacks(const Piece piece, const Color color, const Square square, const Bitboard occupied)
{
    switch (piece)
    {
    case Piece::Pawn:   return Bitboard::GetPawnAttacks(square, color);
    case Piece::Knight: return Bitboard::GetKnightAttacks(square);
    case Piece::Bishop: return Bitboard::GenerateBishopAttacks(square, occupied);
    case Piece::Rook:   return Bitboard::GenerateRookAttacks(square, occupied);
    case Piece::Queen:  return Bitboard::GenerateQueenAttacks(square, occupied);
    default:            return 0;
    }
}

Bitboard GetEmptyBoardAttacks(const Piece piece, const Color color, const Square square)
{
    // pawns never stand on the first or the last rank
    if (piece == Piece::Pawn && (square.Rank() == 0 || square.Rank() == 7))
        return 0;
    return GetPieceAttacks(piece, color, square, 0);
}

constexpr uint32_t PieceBit(const Piece piece)
{
    return 1u << (uint32_t)piece;
}

// true if the victim types with a slot for the attacker are exactly the given set of piece bits
constexpr bool HasVictimTypes(const Piece attacker, const uint32_t victimTypes)
{
    for (uint32_t victim = 0; victim < NumPieceTypes; ++victim)
    {
        if ((c_victimSlot[(uint32_t)attacker][victim] >= 0) != (((victimTypes >> victim) & 1) != 0))
            return false;
    }
    return true;
}

static constexpr uint32_t c_nonKingTypes = PieceBit(Piece::Pawn) | PieceBit(Piece::Knight) | PieceBit(Piece::Bishop) | PieceBit(Piece::Rook) | PieceBit(Piece::Queen);

// the victim masks of ThreatBoards follow c_victimSlot
static_assert(HasVictimTypes(Piece::None, 0));
static_assert(HasVictimTypes(Piece::Pawn, PieceBit(Piece::Knight) | PieceBit(Piece::Rook)));
static_assert(HasVictimTypes(Piece::Knight, c_nonKingTypes));
static_assert(HasVictimTypes(Piece::Bishop, c_nonKingTypes & ~PieceBit(Piece::Queen)));
static_assert(HasVictimTypes(Piece::Rook, c_nonKingTypes & ~PieceBit(Piece::Queen)));
static_assert(HasVictimTypes(Piece::Queen, c_nonKingTypes));
static_assert(HasVictimTypes(Piece::King, 0));

// bits of ThreatPieceCode of the piece on each square: bits 0-2 the piece type, bit 3 the color
INLINE void GetCodePlanes(const Position& pos, uint64_t outPlanes[4])
{
    const SidePosition& whites = pos.Whites();
    const SidePosition& blacks = pos.Blacks();

    outPlanes[0] = whites.pawns | whites.bishops | whites.queens | blacks.pawns | blacks.bishops | blacks.queens;
    outPlanes[1] = whites.knights | whites.bishops | whites.king | blacks.knights | blacks.bishops | blacks.king;
    outPlanes[2] = whites.rooks | whites.queens | whites.king | blacks.rooks | blacks.queens | blacks.king;
    outPlanes[3] = blacks.Occupied();
}

// ThreatPieceCode of the piece on a square, 0 if empty
INLINE uint8_t GetCodeAt(const uint64_t planes[4], const uint32_t square)
{
    return (uint8_t)(((planes[0] >> square) & 1) | (((planes[1] >> square) & 1) << 1) |
        (((planes[2] >> square) & 1) << 2) | (((planes[3] >> square) & 1) << 3));
}

// squares whose piece differs, from the position bitboards: an XOR of code planes stored just before gets
// vectorized into a wide load of narrow stores, which stalls
INLINE Bitboard GetChangedSquares(const Position& before, const Position& after)
{
    const SidePosition& whitesBefore = before.Whites();
    const SidePosition& blacksBefore = before.Blacks();
    const SidePosition& whitesAfter = after.Whites();
    const SidePosition& blacksAfter = after.Blacks();
    return (whitesBefore.pawns ^ whitesAfter.pawns) | (whitesBefore.knights ^ whitesAfter.knights) |
        (whitesBefore.bishops ^ whitesAfter.bishops) | (whitesBefore.rooks ^ whitesAfter.rooks) |
        (whitesBefore.queens ^ whitesAfter.queens) | (whitesBefore.king ^ whitesAfter.king) |
        (blacksBefore.pawns ^ blacksAfter.pawns) | (blacksBefore.knights ^ blacksAfter.knights) |
        (blacksBefore.bishops ^ blacksAfter.bishops) | (blacksBefore.rooks ^ blacksAfter.rooks) |
        (blacksBefore.queens ^ blacksAfter.queens) | (blacksBefore.king ^ blacksAfter.king);
}

// Bitboards of a position computed once for all threat lookups. Records are written through uint8_t, which
// may alias the position, so reading the position directly would reload its bitboards after every record.
struct ThreatBoards
{
    Bitboard occupied;
    Bitboard nonKings;

    // squares of the pieces each attacker type has features against
    Bitboard victimMasks[NumPieceTypes];

    uint64_t codePlanes[4];

    explicit ThreatBoards(const Position& pos)
    {
        const SidePosition& whites = pos.Whites();
        const SidePosition& blacks = pos.Blacks();

        occupied = pos.Occupied();
        nonKings = whites.OccupiedExcludingKing() | blacks.OccupiedExcludingKing();

        const Bitboard nonQueens = nonKings & ~(whites.queens | blacks.queens);
        victimMasks[(uint32_t)Piece::None] = 0;
        victimMasks[(uint32_t)Piece::Pawn] = whites.knights | blacks.knights | whites.rooks | blacks.rooks;
        victimMasks[(uint32_t)Piece::Knight] = nonKings;
        victimMasks[(uint32_t)Piece::Bishop] = nonQueens;
        victimMasks[(uint32_t)Piece::Rook] = nonQueens;
        victimMasks[(uint32_t)Piece::Queen] = nonKings;
        victimMasks[(uint32_t)Piece::King] = 0;

        GetCodePlanes(pos, codePlanes);
    }

    INLINE uint8_t CodeAt(const Square square) const
    {
        const uint8_t code = GetCodeAt(codePlanes, square.Index());
        ASSERT(CodeToPiece(code) != Piece::None);
        return code;
    }
};

// non-king pieces attacking the square that have a feature against the victim type
Bitboard GetThreatAttackers(const Position& pos, const Square square, const Bitboard occupied, const Piece victim)
{
    const SidePosition& whites = pos.Whites();
    const SidePosition& blacks = pos.Blacks();
    const uint32_t v = (uint32_t)victim;

    const Bitboard rookRays = Bitboard::GenerateRookAttacks(square, occupied);
    const Bitboard bishopRays = Bitboard::GenerateBishopAttacks(square, occupied);

    Bitboard attackers = 0;
    if (c_victimSlot[(uint32_t)Piece::Pawn][v] >= 0)
        attackers |= (Bitboard::GetPawnAttacks(square, Black) & whites.pawns) | (Bitboard::GetPawnAttacks(square, White) & blacks.pawns);
    if (c_victimSlot[(uint32_t)Piece::Knight][v] >= 0)
        attackers |= Bitboard::GetKnightAttacks(square) & (whites.knights | blacks.knights);
    if (c_victimSlot[(uint32_t)Piece::Bishop][v] >= 0)
        attackers |= bishopRays & (whites.bishops | blacks.bishops);
    if (c_victimSlot[(uint32_t)Piece::Rook][v] >= 0)
        attackers |= rookRays & (whites.rooks | blacks.rooks);
    if (c_victimSlot[(uint32_t)Piece::Queen][v] >= 0)
        attackers |= (rookRays | bishopRays) & (whites.queens | blacks.queens);
    return attackers;
}

INLINE void AppendThreat(ThreatRecord* records, uint32_t& numRecords, const uint8_t attacker, const Square from, const uint8_t victim, const Square to)
{
    ASSERT(numRecords < nn::MaxChangedThreats);
    records[numRecords++] = { attacker, from.Index(), victim, to.Index() };
}

// threats with the attacker on a changed square, and threats onto a changed square from an unchanged one
void AppendChangedSquareThreats(const Position& pos, const ThreatBoards& boards, const Bitboard changed, ThreatRecord* records, uint32_t& numRecords)
{
    (changed & boards.nonKings).Iterate([&](const Square square) INLINE_LAMBDA
    {
        const uint8_t code = boards.CodeAt(square);
        const Piece piece = CodeToPiece(code);

        const Bitboard targets = GetPieceAttacks(piece, CodeToColor(code), square, boards.occupied) & boards.victimMasks[(uint32_t)piece];
        targets.Iterate([&](const Square to) INLINE_LAMBDA
        {
            AppendThreat(records, numRecords, code, square, boards.CodeAt(to), to);
        });

        const Bitboard attackers = GetThreatAttackers(pos, square, boards.occupied, piece) & ~changed;
        attackers.Iterate([&](const Square from) INLINE_LAMBDA
        {
            AppendThreat(records, numRecords, boards.CodeAt(from), from, code, square);
        });
    });
}

// Threats between pieces on unchanged squares change only for sliders whose ray passes a square whose
// occupancy changed; a square occupied in both positions stops the ray in both.
void AppendSliderThreatChanges(const Position& after, const ThreatBoards& boardsBefore, const ThreatBoards& boardsAfter,
    const Bitboard changed, ThreatDeltas& deltas)
{
    const Bitboard occupiedBefore = boardsBefore.occupied;
    const Bitboard occupiedAfter = boardsAfter.occupied;

    // unchanged squares hold the same pieces in both positions
    const SidePosition& whites = after.Whites();
    const SidePosition& blacks = after.Blacks();
    const Bitboard queens = (whites.queens | blacks.queens) & ~changed;
    const Bitboard rookLike = ((whites.rooks | blacks.rooks) & ~changed) | queens;
    const Bitboard bishopLike = ((whites.bishops | blacks.bishops) & ~changed) | queens;

    Bitboard sliders = 0;
    (occupiedBefore ^ occupiedAfter).Iterate([&](const Square square) INLINE_LAMBDA
    {
        sliders |= (Bitboard::GenerateRookAttacks(square, occupiedBefore) | Bitboard::GenerateRookAttacks(square, occupiedAfter)) & rookLike;
        sliders |= (Bitboard::GenerateBishopAttacks(square, occupiedBefore) | Bitboard::GenerateBishopAttacks(square, occupiedAfter)) & bishopLike;
    });

    if (!sliders)
        return;

    sliders.Iterate([&](const Square from) INLINE_LAMBDA
    {
        const uint8_t code = boardsAfter.CodeAt(from);
        const Piece piece = CodeToPiece(code);
        const Color color = CodeToColor(code);
        const Bitboard victims = boardsAfter.victimMasks[(uint32_t)piece] & ~changed;

        const Bitboard targetsBefore = GetPieceAttacks(piece, color, from, occupiedBefore) & victims;
        const Bitboard targetsAfter = GetPieceAttacks(piece, color, from, occupiedAfter) & victims;

        (targetsBefore & ~targetsAfter).Iterate([&](const Square to) INLINE_LAMBDA
        {
            AppendThreat(deltas.removed, deltas.numRemoved, code, from, boardsAfter.CodeAt(to), to);
        });

        (targetsAfter & ~targetsBefore).Iterate([&](const Square to) INLINE_LAMBDA
        {
            AppendThreat(deltas.added, deltas.numAdded, code, from, boardsAfter.CodeAt(to), to);
        });
    });
}

// Squares with pawn pairs. Non-standard positions can have white pawns on the first rank and black pawns on the last
// one; they have no pairs.
static constexpr uint64_t c_pawnPairSquares = 0x00FFFFFFFFFFFF00ull;

// squares of the possible partners of a pawn, by its file
struct PawnPairMasks
{
    uint64_t values[8];
};

constexpr PawnPairMasks MakePawnPairMasks()
{
    PawnPairMasks masks{};
    for (uint32_t pawnFile = 0; pawnFile < 8; ++pawnFile)
    {
        for (uint32_t square = 0; square < 64; ++square)
        {
            const uint32_t file = square % 8;
            if (((c_pawnPairSquares >> square) & 1) && file <= pawnFile + 1 && pawnFile <= file + 1)
                masks.values[pawnFile] |= 1ull << square;
        }
    }
    return masks;
}

static constexpr PawnPairMasks c_pawnPairMasks = MakePawnPairMasks();

// pairs with at least one pawn on the given squares, each pair once
void AppendPawnPairs(const Position& pos, const Bitboard squares, ThreatRecord* records, uint32_t& numRecords)
{
    constexpr uint8_t whitePawn = ThreatPieceCode(Piece::Pawn, White);
    constexpr uint8_t blackPawn = ThreatPieceCode(Piece::Pawn, Black);

    Bitboard whitePawns = pos.Whites().pawns;
    Bitboard blackPawns = pos.Blacks().pawns;

    (squares & Bitboard(c_pawnPairSquares)).Iterate([&](const Square square) INLINE_LAMBDA
    {
        const uint8_t code = (blackPawns & square) ? blackPawn : whitePawn;

        // no pairs of a pawn with itself or with a pawn that already got its pairs
        whitePawns &= ~square.GetBitboard();
        blackPawns &= ~square.GetBitboard();

        const Bitboard partners = c_pawnPairMasks.values[square.File()];
        (whitePawns & partners).Iterate([&](const Square partner) INLINE_LAMBDA
        {
            records[numRecords++] = { code, square.Index(), whitePawn, partner.Index() };
        });
        (blackPawns & partners).Iterate([&](const Square partner) INLINE_LAMBDA
        {
            records[numRecords++] = { code, square.Index(), blackPawn, partner.Index() };
        });
    });
}

INLINE void AppendPawnPairDeltas(const Position& before, const Position& after, ThreatDeltas& deltas)
{
    const Bitboard whitesBefore = before.Whites().pawns;
    const Bitboard blacksBefore = before.Blacks().pawns;
    const Bitboard whitesAfter = after.Whites().pawns;
    const Bitboard blacksAfter = after.Blacks().pawns;

    const Bitboard removed = (whitesBefore & ~whitesAfter) | (blacksBefore & ~blacksAfter);
    const Bitboard added = (whitesAfter & ~whitesBefore) | (blacksAfter & ~blacksBefore);

    if (removed)
        AppendPawnPairs(before, removed, deltas.removedPairs, deltas.numRemovedPairs);
    if (added)
        AppendPawnPairs(after, added, deltas.addedPairs, deltas.numAddedPairs);

    ASSERT(deltas.numRemovedPairs <= nn::MaxChangedPawnPairs);
    ASSERT(deltas.numAddedPairs <= nn::MaxChangedPawnPairs);
}

// threat deltas of any move; with AVX2 only castling and en passant come here
NO_INLINE void AppendScalarThreatDeltas(const Position& before, const Position& after, const Bitboard changed, ThreatDeltas& deltas)
{
    const ThreatBoards boardsBefore(before);
    const ThreatBoards boardsAfter(after);
    AppendChangedSquareThreats(before, boardsBefore, changed, deltas.removed, deltas.numRemoved);
    AppendChangedSquareThreats(after, boardsAfter, changed, deltas.added, deltas.numAdded);
    AppendSliderThreatChanges(after, boardsBefore, boardsAfter, changed, deltas);
}

#ifdef USE_AVX2

// Ray space of a square (87flowers' byteboard): 8 directions N, NE, E, SE, S, SW, W, NW of 8 slots each.
// Slot 0 is a knight square, slots 1-7 are the steps along the ray; direction d ^ 4 is opposite to d.
// A 256-bit vector holds 4 directions, one per 64-bit lane.
static constexpr uint32_t NumDirections = 8;

template<uint32_t Size>
struct alignas(Size < 32 ? Size : 32) ByteTable
{
    uint8_t values[Size];
};

INLINE __m256i Load32(const uint8_t* bytes)
{
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(bytes));
}

INLINE __m256i Broadcast16(const uint8_t* bytes)
{
    return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(bytes)));
}

// the 64 slot squares of each square, 0x80 for off-board slots
constexpr ByteTable<64 * 64> MakeSlotSquares()
{
    // (file, rank) offsets of the knight slot and of one ray step in each direction
    constexpr int32_t knightOffsets[NumDirections][2] = { { -1, 2 }, { 1, 2 }, { 2, 1 }, { 2, -1 }, { 1, -2 }, { -1, -2 }, { -2, -1 }, { -2, 1 } };
    constexpr int32_t rayOffsets[NumDirections][2] = { { 0, 1 }, { 1, 1 }, { 1, 0 }, { 1, -1 }, { 0, -1 }, { -1, -1 }, { -1, 0 }, { -1, 1 } };

    ByteTable<64 * 64> table{};
    for (int32_t square = 0; square < 64; ++square)
    {
        for (uint32_t slot = 0; slot < 64; ++slot)
        {
            const uint32_t d = slot / 8;
            const int32_t step = slot % 8;
            const int32_t file = square % 8 + (step ? step * rayOffsets[d][0] : knightOffsets[d][0]);
            const int32_t rank = square / 8 + (step ? step * rayOffsets[d][1] : knightOffsets[d][1]);
            table.values[64 * square + slot] = (uint8_t)((file >= 0 && file < 8 && rank >= 0 && rank < 8) ? file + 8 * rank : 0x80);
        }
    }
    return table;
}

static constexpr ByteTable<64 * 64> c_slotSquares = MakeSlotSquares();

// one-hot attacker classes
static constexpr uint8_t c_classWhitePawn = 0x01;
static constexpr uint8_t c_classBlackPawn = 0x02;
static constexpr uint8_t c_classKnight    = 0x04;
static constexpr uint8_t c_classBishop    = 0x08;
static constexpr uint8_t c_classRook      = 0x10;
static constexpr uint8_t c_classQueen     = 0x20;

constexpr uint8_t PieceClass(const uint32_t code)
{
    switch (code & 7)
    {
    case (uint32_t)Piece::Pawn:   return (code >> 3) ? c_classBlackPawn : c_classWhitePawn;
    case (uint32_t)Piece::Knight: return c_classKnight;
    case (uint32_t)Piece::Bishop: return c_classBishop;
    case (uint32_t)Piece::Rook:   return c_classRook;
    case (uint32_t)Piece::Queen:  return c_classQueen;
    default:                      return 0;
    }
}

constexpr bool IsPieceCode(const uint32_t code)
{
    return (code & 7) >= (uint32_t)Piece::Pawn && (code & 7) <= (uint32_t)Piece::King;
}

// the slots a piece on the center square attacks, one bit per slot
constexpr uint64_t OutgoingSlots(const uint32_t code)
{
    constexpr uint64_t knightSlots = 0x0101010101010101ull;
    constexpr uint64_t orthogonalSlots = 0x00FE00FE00FE00FEull;
    constexpr uint64_t diagonalSlots = 0xFE00FE00FE00FE00ull;
    // the first step of directions NE and NW, or SE and SW
    constexpr uint64_t whitePawnSlots = (1ull << (8 * 1 + 1)) | (1ull << (8 * 7 + 1));
    constexpr uint64_t blackPawnSlots = (1ull << (8 * 3 + 1)) | (1ull << (8 * 5 + 1));
    switch (code & 7)
    {
    case (uint32_t)Piece::Pawn:   return (code >> 3) ? blackPawnSlots : whitePawnSlots;
    case (uint32_t)Piece::Knight: return knightSlots;
    case (uint32_t)Piece::Bishop: return diagonalSlots;
    case (uint32_t)Piece::Rook:   return orthogonalSlots;
    case (uint32_t)Piece::Queen:  return orthogonalSlots | diagonalSlots;
    default:                      return 0;
    }
}

// per code: byte masks of the slots it attacks
constexpr ByteTable<NumPieceCodes * 64> MakeOutgoingSlotMasks()
{
    ByteTable<NumPieceCodes * 64> table{};
    for (uint32_t code = 0; code < NumPieceCodes; ++code)
    {
        for (uint32_t slot = 0; slot < 64; ++slot)
            table.values[64 * code + slot] = ((OutgoingSlots(code) >> slot) & 1) ? 0xFF : 0;
    }
    return table;
}

// per slot: the classes of the pieces attacking the center square from there, the slots the same piece of the
// other color attacks from the center
constexpr ByteTable<64> MakeAttackerSlotClasses()
{
    ByteTable<64> table{};
    for (uint32_t code = 0; code < NumPieceCodes; ++code)
    {
        for (uint32_t slot = 0; slot < 64; ++slot)
        {
            if ((OutgoingSlots(code ^ 8) >> slot) & 1)
                table.values[slot] |= PieceClass(code);
        }
    }
    return table;
}

// Per focus piece type, then code: bit 7 set for any piece, bit 6 if the focus piece has a feature against it,
// bits 0-5 its class if it has a feature against the focus piece.
constexpr ByteTable<NumPieceTypes * NumPieceCodes> MakeFocusBits()
{
    ByteTable<NumPieceTypes * NumPieceCodes> table{};
    for (uint32_t focus = 0; focus < NumPieceTypes; ++focus)
    {
        for (uint32_t code = 0; code < NumPieceCodes; ++code)
        {
            const uint32_t piece = code & 7;
            if (!IsPieceCode(code))
                continue;
            uint8_t& bits = table.values[NumPieceCodes * focus + code];
            bits = 0x80;
            if (c_victimSlot[focus][piece] >= 0)
                bits |= 0x40;
            if (c_victimSlot[piece][focus] >= 0)
                bits |= PieceClass(code);
        }
    }
    return table;
}

// Slider threats through an emptied square: slider bits 0x02 queen, 0x04 rook, 0x08 bishop; victim bits 0x02,
// 0x04, 0x08 if a queen, rook, bishop has a feature against the piece. Their AND is non-zero for a feature.
constexpr ByteTable<NumPieceCodes> MakeSliderBits(const bool victim)
{
    ByteTable<NumPieceCodes> table{};
    for (uint32_t code = 0; code < NumPieceCodes; ++code)
    {
        if (!IsPieceCode(code))
            continue;
        const uint32_t piece = code & 7;
        const Piece sliders[3] = { Piece::Queen, Piece::Rook, Piece::Bishop };
        for (uint32_t i = 0; i < 3; ++i)
        {
            if (victim ? c_victimSlot[(uint32_t)sliders[i]][piece] >= 0 : piece == (uint32_t)sliders[i])
                table.values[code] |= (uint8_t)(0x02 << i);
        }
    }
    return table;
}

// dword position of each direction's record after PackDirections
static constexpr uint8_t c_packedPositions[NumDirections] = { 0, 1, 4, 5, 2, 3, 6, 7 };

// per 8-bit direction mask: vpermd indices moving the records of its directions to the front
constexpr ByteTable<256 * 8> MakeCompactIndices()
{
    ByteTable<256 * 8> table{};
    for (uint32_t mask = 0; mask < 256; ++mask)
    {
        uint32_t n = 0;
        for (uint32_t d = 0; d < NumDirections; ++d)
        {
            if (mask & (1u << d))
                table.values[8 * mask + n++] = c_packedPositions[d];
        }
    }
    return table;
}

static constexpr ByteTable<NumPieceCodes * 64> c_outgoingSlotMasks = MakeOutgoingSlotMasks();
static constexpr ByteTable<64> c_attackerSlotClasses = MakeAttackerSlotClasses();
static constexpr ByteTable<NumPieceTypes * NumPieceCodes> c_focusBits = MakeFocusBits();
static constexpr ByteTable<NumPieceCodes> c_sliderBits = MakeSliderBits(false);
static constexpr ByteTable<NumPieceCodes> c_victimBits = MakeSliderBits(true);
static constexpr ByteTable<256 * 8> c_compactIndices = MakeCompactIndices();

// piece codes of all squares, each quarter broadcast to both 128-bit lanes for pshufb
struct ByteBoard
{
    __m256i quarters[4];

    explicit ByteBoard(const uint64_t planes[4])
    {
        // byte i takes byte i / 8 of a plane, the select mask then keeps bit i % 8
        const __m256i lowBytes = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i highBytes = _mm256_setr_epi8(4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7);
        const __m256i select = _mm256_set1_epi64x(0x8040201008040201ll);

        __m256i low = _mm256_setzero_si256();
        __m256i high = _mm256_setzero_si256();
        for (uint32_t i = 0; i < 4; ++i)
        {
            const __m256i plane = _mm256_set1_epi64x((int64_t)planes[i]);
            const __m256i weight = _mm256_set1_epi8((char)(1 << i));
            low = _mm256_or_si256(low, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(plane, lowBytes), select), select), weight));
            high = _mm256_or_si256(high, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(plane, highBytes), select), select), weight));
        }

        quarters[0] = _mm256_permute2x128_si256(low, low, 0x00);
        quarters[1] = _mm256_permute2x128_si256(low, low, 0x11);
        quarters[2] = _mm256_permute2x128_si256(high, high, 0x00);
        quarters[3] = _mm256_permute2x128_si256(high, high, 0x11);
    }

    // codes on the squares of 32 slots, 0 for off-board slots
    INLINE __m256i Lookup(const __m256i squares) const
    {
        // pshufb takes bits 0-3 of the square; bits 4 and 5 shifted to bit 7 select the quarter
        const __m256i bit4 = _mm256_slli_epi16(squares, 3);
        const __m256i bit5 = _mm256_slli_epi16(squares, 2);
        const __m256i low = _mm256_blendv_epi8(_mm256_shuffle_epi8(quarters[0], squares), _mm256_shuffle_epi8(quarters[1], squares), bit4);
        const __m256i high = _mm256_blendv_epi8(_mm256_shuffle_epi8(quarters[2], squares), _mm256_shuffle_epi8(quarters[3], squares), bit4);
        return _mm256_blendv_epi8(low, high, bit5);
    }
};

// one record per direction from the low 32 bits of the lanes of two vectors (directions 0-3 and 4-7)
INLINE __m256i PackDirections(const __m256i low, const __m256i high)
{
    return _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(low), _mm256_castsi256_ps(high), 0x88));
}

// appends the packed records of the directions in the mask; always writes 8 records
INLINE void AppendPackedRecords(ThreatRecord* records, uint32_t& numRecords, const __m256i packed, const uint32_t mask)
{
    ASSERT(numRecords + 8 <= nn::MaxChangedThreats);
    const __m256i indices = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c_compactIndices.values + 8 * mask)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(records + numRecords), _mm256_permutevar8x32_epi32(packed, indices));
    numRecords += PopCount(mask);
}

// one bit per direction with any byte set
INLINE uint32_t NonZeroDirections(const __m256i x)
{
    return ~(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(x, _mm256_setzero_si256()))) & 0xF;
}

// four directions around a focus square
struct FocusDirections
{
    __m256i rayPiece;       // code | square << 8 of the nearest ray piece
    __m256i knightPiece;    // the same for the knight slot
    __m256i openRays;       // all ones if the other changed square is not on the ray up to the nearest piece
    uint32_t outgoing;      // one bit per direction
    uint32_t incomingRay;
    uint32_t incomingKnight;
};

INLINE FocusDirections AnalyzeDirections(const __m256i codes, const __m256i squares, const __m256i focusBits,
    const __m256i attackerClasses, const __m256i outgoingSlots, const __m256i otherSquare)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i rayBytes = _mm256_set1_epi64x((int64_t)0xFFFFFFFFFFFFFF00ull);
    const __m256i knightByte = _mm256_set1_epi64x(0xFF);

    const __m256i bits = _mm256_shuffle_epi8(focusBits, codes);
    const __m256i occupied = _mm256_cmpgt_epi8(zero, bits);
    const __m256i changed = _mm256_cmpeq_epi8(squares, otherSquare);

    // the nearest ray piece: the lowest set bit of the occupied ray bytes, spread over its byte
    const __m256i rayOccupied = _mm256_and_si256(occupied, rayBytes);
    const __m256i lowestBit = _mm256_and_si256(rayOccupied, _mm256_sub_epi64(zero, rayOccupied));
    const __m256i aboveNearest = _mm256_slli_epi64(lowestBit, 8);
    const __m256i nearestRay = _mm256_sub_epi64(aboveNearest, lowestBit);
    const __m256i upToNearest = _mm256_sub_epi64(aboveNearest, _mm256_set1_epi64x(1));
    const __m256i knight = _mm256_and_si256(occupied, knightByte);
    const __m256i victims = _mm256_cmpgt_epi8(zero, _mm256_add_epi8(bits, bits));
    // a threat between two changed squares is an outgoing one of its attacker
    const __m256i nonAttackers = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, attackerClasses), zero), changed);

    FocusDirections result;
    result.outgoing = NonZeroDirections(_mm256_and_si256(_mm256_and_si256(_mm256_or_si256(nearestRay, knight), victims), outgoingSlots));
    result.incomingRay = NonZeroDirections(_mm256_andnot_si256(nonAttackers, nearestRay));
    result.incomingKnight = NonZeroDirections(_mm256_andnot_si256(nonAttackers, knight));
    result.openRays = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_and_si256(changed, rayBytes), upToNearest), zero);

    // psadbw sums the 8 bytes of a lane, which keeps the only one left
    result.rayPiece = _mm256_or_si256(_mm256_sad_epu8(_mm256_and_si256(codes, nearestRay), zero),
        _mm256_slli_epi64(_mm256_sad_epu8(_mm256_and_si256(squares, nearestRay), zero), 8));
    result.knightPiece = _mm256_or_si256(_mm256_and_si256(codes, knightByte), _mm256_slli_epi64(_mm256_and_si256(squares, knightByte), 8));
    return result;
}

// Threats of the piece on a changed square, from the squares and codes of its slots. With Discovered the square is
// empty in the other position and the other changed square occupied there; the slider threats through the square
// in the other position go to otherRecords.
template<bool Discovered>
INLINE void AppendSlotThreats(const __m256i squares0, const __m256i squares1, const __m256i codes0, const __m256i codes1,
    const uint32_t square, const uint8_t code, const uint32_t otherSquare,
    ThreatRecord* records, uint32_t& numRecords, ThreatRecord* otherRecords, uint32_t& numOtherRecords)
{
    const __m256i focusBits = Broadcast16(c_focusBits.values + NumPieceCodes * (code & 7));
    const __m256i other = _mm256_set1_epi8((char)otherSquare);
    const FocusDirections low = AnalyzeDirections(codes0, squares0, focusBits,
        Load32(c_attackerSlotClasses.values), Load32(c_outgoingSlotMasks.values + 64 * code), other);
    const FocusDirections high = AnalyzeDirections(codes1, squares1, focusBits,
        Load32(c_attackerSlotClasses.values + 32), Load32(c_outgoingSlotMasks.values + 64 * code + 32), other);

    // outgoing record: focus | piece << 16, incoming: piece | focus << 16; the focus piece attacks either knight
    // slots or ray slots
    const uint32_t focus = (uint32_t)code | (square << 8);
    const __m256i focusLow = _mm256_set1_epi64x(focus);
    const __m256i focusHigh = _mm256_set1_epi64x(focus << 16);
    const __m256i isKnight = _mm256_set1_epi32(-(int32_t)((code & 7) == (uint32_t)Piece::Knight));
    const __m256i outgoing = PackDirections(
        _mm256_or_si256(focusLow, _mm256_slli_epi64(_mm256_blendv_epi8(low.rayPiece, low.knightPiece, isKnight), 16)),
        _mm256_or_si256(focusLow, _mm256_slli_epi64(_mm256_blendv_epi8(high.rayPiece, high.knightPiece, isKnight), 16)));
    const __m256i incomingRay = PackDirections(_mm256_or_si256(focusHigh, low.rayPiece), _mm256_or_si256(focusHigh, high.rayPiece));
    const __m256i incomingKnight = PackDirections(_mm256_or_si256(focusHigh, low.knightPiece), _mm256_or_si256(focusHigh, high.knightPiece));

    AppendPackedRecords(records, numRecords, outgoing, low.outgoing | (high.outgoing << 4));
    AppendPackedRecords(records, numRecords, incomingRay, low.incomingRay | (high.incomingRay << 4));
    AppendPackedRecords(records, numRecords, incomingKnight, low.incomingKnight | (high.incomingKnight << 4));

    if constexpr (Discovered)
    {
        // a ray sees its nearest piece unless the other changed square is on the ray up to that piece
        const __m256i sliderBits = Broadcast16(c_sliderBits.values);
        const __m256i victimBits = Broadcast16(c_victimBits.values);
        const __m256i lowByte = _mm256_set1_epi64x(0xFF);
        // the sliders moving along the lanes' directions (N, NE, E, SE or S, SW, W, NW): queen and rook, queen and bishop
        const __m256i laneSliders = _mm256_setr_epi64x(0x06, 0x0A, 0x06, 0x0A);
        const __m256i slider0 = _mm256_and_si256(_mm256_shuffle_epi8(sliderBits, low.rayPiece), laneSliders);
        const __m256i slider1 = _mm256_and_si256(_mm256_shuffle_epi8(sliderBits, high.rayPiece), laneSliders);
        const __m256i victim0 = _mm256_and_si256(_mm256_shuffle_epi8(victimBits, low.rayPiece), lowByte);
        const __m256i victim1 = _mm256_and_si256(_mm256_shuffle_epi8(victimBits, high.rayPiece), lowByte);
        const __m256i open = _mm256_and_si256(low.openRays, high.openRays);

        // the slider on direction d attacks the victim on direction d ^ 4, in the other vector
        const uint32_t pairs = NonZeroDirections(_mm256_and_si256(_mm256_and_si256(slider0, victim1), open)) |
            (NonZeroDirections(_mm256_and_si256(_mm256_and_si256(slider1, victim0), open)) << 4);
        const __m256i pairRecords = PackDirections(
            _mm256_or_si256(low.rayPiece, _mm256_slli_epi64(high.rayPiece, 16)),
            _mm256_or_si256(high.rayPiece, _mm256_slli_epi64(low.rayPiece, 16)));
        AppendPackedRecords(otherRecords, numOtherRecords, pairRecords, pairs);
    }
    else
    {
        UNUSED(otherRecords);
        UNUSED(numOtherRecords);
    }
}

// Threat deltas of a move that empties one square and changes one more. The positions differ only on these two
// squares and no square is in its own slots, so all slots are looked up in the position before the move, with the
// emptied origin square cleared for the position after it.
void AppendMoveThreatDeltas(const uint64_t planesBefore[4], const uint32_t from, const uint32_t to, const uint8_t codeToAfter, ThreatDeltas& deltas)
{
    const uint8_t codeFrom = GetCodeAt(planesBefore, from);
    const uint8_t codeToBefore = GetCodeAt(planesBefore, to);
    const ByteBoard board(planesBefore);

    const __m256i fromSquares0 = Load32(c_slotSquares.values + 64 * from);
    const __m256i fromSquares1 = Load32(c_slotSquares.values + 64 * from + 32);
    AppendSlotThreats<true>(fromSquares0, fromSquares1, board.Lookup(fromSquares0), board.Lookup(fromSquares1), from, codeFrom, to,
        deltas.removed, deltas.numRemoved, deltas.added, deltas.numAdded);

    const __m256i toSquares0 = Load32(c_slotSquares.values + 64 * to);
    const __m256i toSquares1 = Load32(c_slotSquares.values + 64 * to + 32);
    const __m256i codesBefore0 = board.Lookup(toSquares0);
    const __m256i codesBefore1 = board.Lookup(toSquares1);
    const __m256i fromSquare = _mm256_set1_epi8((char)from);
    const __m256i codesAfter0 = _mm256_andnot_si256(_mm256_cmpeq_epi8(toSquares0, fromSquare), codesBefore0);
    const __m256i codesAfter1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(toSquares1, fromSquare), codesBefore1);
    if (codeToBefore == 0)
    {
        AppendSlotThreats<true>(toSquares0, toSquares1, codesAfter0, codesAfter1, to, codeToAfter, from,
            deltas.added, deltas.numAdded, deltas.removed, deltas.numRemoved);
    }
    else
    {
        AppendSlotThreats<false>(toSquares0, toSquares1, codesBefore0, codesBefore1, to, codeToBefore, from,
            deltas.removed, deltas.numRemoved, deltas.added, deltas.numAdded);
        AppendSlotThreats<false>(toSquares0, toSquares1, codesAfter0, codesAfter1, to, codeToAfter, from,
            deltas.added, deltas.numAdded, deltas.removed, deltas.numRemoved);
    }
}

#endif // USE_AVX2

// sorted feature lists: the features only in the first list
uint32_t SubtractSortedFeatures(const uint16_t* a, uint32_t numA, const uint16_t* b, uint32_t numB, uint16_t* outFeatures)
{
    uint32_t numFeatures = 0;
    uint32_t j = 0;
    for (uint32_t i = 0; i < numA; ++i)
    {
        while (j < numB && b[j] < a[i])
            ++j;
        if (j == numB || b[j] != a[i])
            outFeatures[numFeatures++] = a[i];
    }
    return numFeatures;
}

bool EqualFeatures(uint16_t* a, uint32_t numA, uint16_t* b, uint32_t numB)
{
    if (numA != numB)
        return false;

    const auto less = [](const uint16_t x, const uint16_t y) { return x < y; };
    Sort(a, a + numA, less);
    Sort(b, b + numB, less);

    for (uint32_t i = 0; i < numA; ++i)
    {
        if (a[i] != b[i])
            return false;
    }
    return true;
}

} // namespace

void InitThreatInputs()
{
    for (uint32_t attacker = 0; attacker < NumPieceCodes; ++attacker)
    {
        for (uint32_t victim = 0; victim < NumPieceCodes; ++victim)
        {
            s_featureBase[attacker][victim][0] = nn::NumThreatInputs;
            s_featureBase[attacker][victim][1] = nn::NumThreatInputs;
        }
    }

    // blocks ordered by attacker color (perspective's side first) and type, then victim color and type
    uint32_t blockStart = 0;
    for (Color attackerColor = 0; attackerColor < 2; ++attackerColor)
    {
        for (uint32_t a = (uint32_t)Piece::Pawn; a < (uint32_t)Piece::King; ++a)
        {
            const Piece attacker = (Piece)a;
            const uint8_t attackerCode = ThreatPieceCode(attacker, attackerColor);

            uint32_t numPairs = 0;
            for (uint32_t square = 0; square < 64; ++square)
            {
                const Bitboard attacks = GetEmptyBoardAttacks(attacker, attackerColor, Square(square));
                s_emptyBoardAttacks[attackerCode][square] = attacks;
                s_fromOffset[attackerCode][square] = (uint16_t)numPairs;
                numPairs += attacks.Count();
            }

            for (Color victimColor = 0; victimColor < 2; ++victimColor)
            {
                for (uint32_t v = (uint32_t)Piece::Pawn; v < (uint32_t)Piece::King; ++v)
                {
                    const int32_t slot = c_victimSlot[a][v];
                    if (slot < 0)
                        continue;

                    // pieces of the same type threaten each other both ways, so only the threat from the higher
                    // square is a feature
                    const bool mutual = a == v;

                    const uint32_t base = blockStart + (victimColor * c_numVictimSlots[a] + (uint32_t)slot) * numPairs;
                    const uint8_t victimCode = ThreatPieceCode((Piece)v, victimColor);
                    s_featureBase[attackerCode][victimCode][0] = base;
                    s_featureBase[attackerCode][victimCode][1] = mutual ? nn::NumThreatInputs : base;
                }
            }

            blockStart += 2 * c_numVictimSlots[a] * numPairs;
        }
    }

    ASSERT(blockStart == nn::NumThreatFeatures);
}

uint32_t GetThreatFeatureIndex(const ThreatRecord& record, const ThreatOrientation orientation)
{
    const uint32_t attacker = record.attacker ^ orientation.pieceXor;
    const uint32_t victim = record.victim ^ orientation.pieceXor;
    const uint32_t from = record.from ^ orientation.squareXor;
    const uint32_t to = record.to ^ orientation.squareXor;

    const Bitboard lowerSquares = (1ull << to) - 1;
    return s_featureBase[attacker][victim][from < to] + s_fromOffset[attacker][from] + (s_emptyBoardAttacks[attacker][from] & lowerSquares).Count();
}

uint32_t ThreatRecordsToFeatures(const ThreatRecord* records, uint32_t numRecords, const ThreatOrientation orientation, uint16_t* outFeatures)
{
    uint32_t numFeatures = 0;
    for (uint32_t i = 0; i < numRecords; ++i)
    {
        // always written, kept only if it is a feature
        const uint32_t index = GetThreatFeatureIndex(records[i], orientation);
        outFeatures[numFeatures] = (uint16_t)index;
        numFeatures += index < nn::NumThreatInputs;
    }
    return numFeatures;
}

void ThreatRecordsToFeatures(const ThreatRecord* records, uint32_t numRecords, const ThreatOrientation orientations[2],
    uint16_t* outWhiteFeatures, uint16_t* outBlackFeatures, uint32_t outNumFeatures[2])
{
    uint32_t numWhite = 0;
    uint32_t numBlack = 0;
    for (uint32_t i = 0; i < numRecords; ++i)
    {
        const uint32_t whiteIndex = GetThreatFeatureIndex(records[i], orientations[White]);
        const uint32_t blackIndex = GetThreatFeatureIndex(records[i], orientations[Black]);
        outWhiteFeatures[numWhite] = (uint16_t)whiteIndex;
        outBlackFeatures[numBlack] = (uint16_t)blackIndex;
        numWhite += whiteIndex < nn::NumThreatInputs;
        numBlack += blackIndex < nn::NumThreatInputs;
    }
    outNumFeatures[White] = numWhite;
    outNumFeatures[Black] = numBlack;
}

uint32_t GetPawnPairFeatureIndex(const ThreatRecord& record, const ThreatOrientation orientation)
{
    // 48 squares per color, the perspective's own pawns first
    const uint32_t a = 48 * ((record.attacker ^ orientation.pieceXor) >> 3) + (record.from ^ orientation.squareXor) - 8;
    const uint32_t b = 48 * ((record.victim ^ orientation.pieceXor) >> 3) + (record.to ^ orientation.squareXor) - 8;
    const uint32_t low = Min(a, b);
    const uint32_t high = Max(a, b);
    ASSERT(low < high && high < 96);
    return nn::NumThreatFeatures + high * (high - 1) / 2 + low;
}

void AppendPawnPairFeatures(const ThreatRecord* records, uint32_t numRecords, const ThreatOrientation orientation,
    uint16_t* features, uint32_t& numFeatures)
{
    for (uint32_t i = 0; i < numRecords; ++i)
        features[numFeatures++] = (uint16_t)GetPawnPairFeatureIndex(records[i], orientation);
}

uint32_t GetPawnPairRecords(const Position& pos, ThreatRecord* outRecords)
{
    uint32_t numRecords = 0;
    AppendPawnPairs(pos, pos.Whites().pawns | pos.Blacks().pawns, outRecords, numRecords);
    ASSERT(numRecords <= nn::MaxPawnPairRecords);
    return numRecords;
}

uint32_t GetThreatRecords(const Position& pos, ThreatRecord* outRecords)
{
    const ThreatBoards boards(pos);

    uint32_t numRecords = 0;
    for (Color color = 0; color < 2; ++color)
    {
        const SidePosition& side = pos.GetSide(color);
        for (uint32_t p = (uint32_t)Piece::Pawn; p < (uint32_t)Piece::King; ++p)
        {
            const Piece piece = (Piece)p;
            const uint8_t attackerCode = ThreatPieceCode(piece, color);

            side.GetPieceBitBoard(piece).Iterate([&](const Square from) INLINE_LAMBDA
            {
                const Bitboard targets = GetPieceAttacks(piece, color, from, boards.occupied) & boards.victimMasks[p];
                targets.Iterate([&](const Square to) INLINE_LAMBDA
                {
                    ASSERT(numRecords < nn::MaxThreatRecords);
                    outRecords[numRecords++] = { attackerCode, from.Index(), boards.CodeAt(to), to.Index() };
                });
            });
        }
    }
    return numRecords;
}

void GetThreatDeltas(const Position& before, const Position& after, ThreatDeltas& outDeltas)
{
    outDeltas.numAdded = 0;
    outDeltas.numRemoved = 0;
    outDeltas.numAddedPairs = 0;
    outDeltas.numRemovedPairs = 0;

    const Bitboard changed = GetChangedSquares(before, after);
    ASSERT(changed.Count() <= 4);
    if (!changed)
        return;

    AppendPawnPairDeltas(before, after, outDeltas);

#ifdef USE_AVX2
    uint64_t planesBefore[4];
    uint64_t planesAfter[4];
    GetCodePlanes(before, planesBefore);
    GetCodePlanes(after, planesAfter);

    // a move that empties one square and changes one more; castling and en passant change more squares
    const Bitboard emptied = changed.value & ~(planesAfter[0] | planesAfter[1] | planesAfter[2]);
    if (changed.Count() == 2 && emptied.Count() == 1)
    {
        const uint32_t to = FirstBitSet((changed & ~emptied).value);
        AppendMoveThreatDeltas(planesBefore, FirstBitSet(emptied.value), to, GetCodeAt(planesAfter, to), outDeltas);
        return;
    }
#endif // USE_AVX2

    AppendScalarThreatDeltas(before, after, changed, outDeltas);
}

uint32_t PositionToThreatFeatures(const Position& pos, const Color perspective, uint16_t* outFeatures)
{
    ThreatRecord records[nn::MaxThreatRecords];
    const uint32_t numRecords = GetThreatRecords(pos, records);
    ThreatRecord pairs[nn::MaxPawnPairRecords];
    const uint32_t numPairs = GetPawnPairRecords(pos, pairs);

    const ThreatOrientation orientation = GetThreatOrientation(pos, perspective);
    uint32_t numFeatures = ThreatRecordsToFeatures(records, numRecords, orientation, outFeatures);
    AppendPawnPairFeatures(pairs, numPairs, orientation, outFeatures, numFeatures);
    return numFeatures;
}

bool ValidateThreatDeltas(const Position& before, const Position& after, const Color perspective)
{
    // a mirror change refreshes all features instead
    if (IsThreatMirrored(before, perspective) != IsThreatMirrored(after, perspective))
        return true;

    uint16_t featuresBefore[nn::MaxThreatFeatures];
    uint16_t featuresAfter[nn::MaxThreatFeatures];
    const uint32_t numBefore = PositionToThreatFeatures(before, perspective, featuresBefore);
    const uint32_t numAfter = PositionToThreatFeatures(after, perspective, featuresAfter);

    const auto less = [](const uint16_t x, const uint16_t y) { return x < y; };
    Sort(featuresBefore, featuresBefore + numBefore, less);
    Sort(featuresAfter, featuresAfter + numAfter, less);

    uint16_t expectedAdded[nn::MaxThreatFeatures];
    uint16_t expectedRemoved[nn::MaxThreatFeatures];
    const uint32_t numExpectedAdded = SubtractSortedFeatures(featuresAfter, numAfter, featuresBefore, numBefore, expectedAdded);
    const uint32_t numExpectedRemoved = SubtractSortedFeatures(featuresBefore, numBefore, featuresAfter, numAfter, expectedRemoved);

    ThreatDeltas deltas;
    GetThreatDeltas(before, after, deltas);

    const ThreatOrientation orientation = GetThreatOrientation(after, perspective);
    uint16_t added[nn::MaxChangedThreatFeatures];
    uint16_t removed[nn::MaxChangedThreatFeatures];
    uint32_t numAdded = ThreatRecordsToFeatures(deltas.added, deltas.numAdded, orientation, added);
    uint32_t numRemoved = ThreatRecordsToFeatures(deltas.removed, deltas.numRemoved, orientation, removed);
    AppendPawnPairFeatures(deltas.addedPairs, deltas.numAddedPairs, orientation, added, numAdded);
    AppendPawnPairFeatures(deltas.removedPairs, deltas.numRemovedPairs, orientation, removed, numRemoved);

    return
        EqualFeatures(added, numAdded, expectedAdded, numExpectedAdded) &&
        EqualFeatures(removed, numRemoved, expectedRemoved, numExpectedRemoved);
}
