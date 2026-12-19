#pragma once

#include "Position.hpp"
#include "MoveList.hpp"
#include "Math.hpp"

namespace caissa {

enum class MoveGenerationMode
{
    Captures,   // captures and queen promotion
    Quiets,     // quiet moves and underpromotions
};

template<MoveGenerationMode mode, bool isCapture>
INLINE void GeneratePromotionsMoveList(const Square from, const Square to, MoveList::BatchWriter& writer)
{
    if constexpr (mode == MoveGenerationMode::Captures)
    {
        writer.Push(Move::Make(from, to, Piece::Pawn, Piece::Queen, isCapture));
    }
    else // generate underpromotions
    {
        writer.Push(Move::Make(from, to, Piece::Pawn, Piece::Knight, isCapture));
        writer.Push(Move::Make(from, to, Piece::Pawn, Piece::Bishop, isCapture));
        writer.Push(Move::Make(from, to, Piece::Pawn, Piece::Rook, isCapture));
    }
}

// targetMask limits the destination squares of all pawn moves except en passant
template<MoveGenerationMode mode, Color sideToMove>
INLINE void GeneratePawnMoveList(const Position& pos, const Bitboard targetMask, MoveList::BatchWriter& writer)
{
    const SidePosition& currentSide = pos.GetSide(sideToMove);
    const SidePosition& opponentSide = pos.GetSide(sideToMove ^ 1);

    const Bitboard occupiedByCurrent = currentSide.Occupied();
    const Bitboard occupiedByOpponent = opponentSide.Occupied();
    const Bitboard occupiedSquares = occupiedByCurrent | occupiedByOpponent;
    const Bitboard emptySquares = ~occupiedSquares;

    constexpr Direction pawnDirection = sideToMove == White ? Direction::North : Direction::South;
    constexpr Direction pawnRevDirection = sideToMove == White ? Direction::South : Direction::North;
    constexpr Bitboard promotionRank = sideToMove == White ? Bitboard::RankBitboard<7>() : Bitboard::RankBitboard<0>();
    constexpr Bitboard beforePromotionRank = sideToMove == White ? Bitboard::RankBitboard<6>() : Bitboard::RankBitboard<1>();

    if constexpr (mode == MoveGenerationMode::Quiets)
    {
        constexpr Bitboard doublePushesRank = sideToMove == White ? Bitboard::RankBitboard<3>() : Bitboard::RankBitboard<4>();
        const Bitboard allSinglePushes = currentSide.pawns.Shift<pawnDirection>() & emptySquares & ~promotionRank;
        const Bitboard doublePushes = allSinglePushes.Shift<pawnDirection>() & (emptySquares & doublePushesRank) & targetMask;
        const Bitboard singlePushes = allSinglePushes & targetMask;

        singlePushes.Iterate([&](uint32_t targetIndex) INLINE_LAMBDA
        {
            writer.Push(Move::Make(
                Square(targetIndex).Shift_Unsafe<pawnRevDirection>(),
                targetIndex, Piece::Pawn, Piece::None));
        });

        doublePushes.Iterate([&](uint32_t targetIndex) INLINE_LAMBDA
        {
            writer.Push(Move::Make(
                Square(targetIndex).Shift_Unsafe<pawnRevDirection>().template Shift_Unsafe<pawnRevDirection>(),
                targetIndex, Piece::Pawn, Piece::None));
        });
    }

    if constexpr (mode == MoveGenerationMode::Captures)
    {
        const Bitboard leftCaptures = currentSide.pawns.Shift<pawnDirection>().West() & occupiedByOpponent & ~promotionRank & targetMask;
        const Bitboard rightCaptures = currentSide.pawns.Shift<pawnDirection>().East() & occupiedByOpponent & ~promotionRank & targetMask;

        leftCaptures.Iterate([&](uint32_t targetIndex) INLINE_LAMBDA
        {
            writer.Push(Move::Make(
                Square(targetIndex).Shift_Unsafe<pawnRevDirection>().East_Unsafe(),
                targetIndex, Piece::Pawn, Piece::None, true));
        });
        rightCaptures.Iterate([&](uint32_t targetIndex) INLINE_LAMBDA
        {
            writer.Push(Move::Make(
                Square(targetIndex).Shift_Unsafe<pawnRevDirection>().West_Unsafe(),
                targetIndex, Piece::Pawn, Piece::None, true));
        });

        // en passant
        if (pos.GetEnPassantSquare().IsValid())
        {
            if (pos.GetEnPassantSquare().File() < 7)
            {
                const Square leftEpSquare = pos.GetEnPassantSquare().Shift<pawnRevDirection>().East_Unsafe();
                if (leftEpSquare.GetBitboard() & currentSide.pawns)
                {
                    writer.Push(Move::Make(leftEpSquare, pos.GetEnPassantSquare(), Piece::Pawn, Piece::None, true, true));
                }
            }

            if (pos.GetEnPassantSquare().File() > 0)
            {
                const Square rightEpSquare = pos.GetEnPassantSquare().Shift<pawnRevDirection>().West_Unsafe();
                if (rightEpSquare.GetBitboard() & currentSide.pawns)
                {
                    writer.Push(Move::Make(rightEpSquare, pos.GetEnPassantSquare(), Piece::Pawn, Piece::None, true, true));
                }
            }
        }
    }

    // promotions
    if (beforePromotionRank & currentSide.pawns)
    {
        const Bitboard promotions = currentSide.pawns.Shift<pawnDirection>() & emptySquares & promotionRank & targetMask;
        const Bitboard leftCapturePromotions = currentSide.pawns.Shift<pawnDirection>().West() & occupiedByOpponent & promotionRank & targetMask;
        const Bitboard rightCapturesPromotions = currentSide.pawns.Shift<pawnDirection>().East() & occupiedByOpponent & promotionRank & targetMask;

        promotions.Iterate([&](uint32_t targetIndex) INLINE_LAMBDA
        {
            GeneratePromotionsMoveList<mode,false>(Square(targetIndex).Shift_Unsafe<pawnRevDirection>(), targetIndex, writer);
        });
        leftCapturePromotions.Iterate([&](uint32_t targetIndex) INLINE_LAMBDA
        {
            GeneratePromotionsMoveList<mode,true>(Square(targetIndex).Shift_Unsafe<pawnRevDirection>().East_Unsafe(), targetIndex, writer);
        });
        rightCapturesPromotions.Iterate([&](uint32_t targetIndex) INLINE_LAMBDA
        {
            GeneratePromotionsMoveList<mode,true>(Square(targetIndex).Shift_Unsafe<pawnRevDirection>().West_Unsafe(), targetIndex, writer);
        });
    }
}

template<MoveGenerationMode mode, Color sideToMove>
INLINE void GeneratePawnMoveList(const Position& pos, MoveList& outMoveList)
{
    auto writer = outMoveList.BeginBatch();
    GeneratePawnMoveList<mode, sideToMove>(pos, Bitboard::Full(), writer);
    outMoveList.EndBatch(writer);
}

template<Color sideToMove>
inline void GenerateCastlingMoveList(const Position& pos, MoveList::BatchWriter& writer)
{
    const uint8_t currentSideCastlingRights = sideToMove == White ? pos.GetWhitesCastlingRights() : pos.GetBlacksCastlingRights();

    if (currentSideCastlingRights == 0u)
    {
        return;
    }

    const SidePosition& currentSide = pos.GetSide(sideToMove);
    const SidePosition& opponentSide = pos.GetSide(sideToMove ^ 1);

    ASSERT(currentSide.king);
    const Square kingSquare = currentSide.GetKingSquare();

    const Bitboard occupiedByOpponent = opponentSide.Occupied();
    const Bitboard opponentAttacks = pos.GetAttackedSquares(sideToMove ^ 1);

    // king can't be in check
    if ((currentSide.king & opponentAttacks) == 0u)
    {
        const Square longCastleRookSquare = pos.GetLongCastleRookSquare(kingSquare, currentSideCastlingRights);
        const Square shortCastleRookSquare = pos.GetShortCastleRookSquare(kingSquare, currentSideCastlingRights);

        if (longCastleRookSquare.IsValid() && shortCastleRookSquare.IsValid())
        {
            ASSERT(longCastleRookSquare.File() < shortCastleRookSquare.File());
        }

        // "long" castle
        if (longCastleRookSquare.IsValid())
        {
            ASSERT(longCastleRookSquare.File() < kingSquare.File());
            ASSERT(currentSide.rooks & longCastleRookSquare.GetBitboard());

            const Square targetKingSquare(2u, kingSquare.Rank());
            const Square targetRookSquare(3u, kingSquare.Rank());

            const Bitboard kingCrossedSquares = Bitboard::GetBetween(kingSquare, targetKingSquare) | targetKingSquare.GetBitboard();
            const Bitboard rookCrossedSquares = Bitboard::GetBetween(longCastleRookSquare, targetRookSquare) | targetRookSquare.GetBitboard();
            const Bitboard occupiedSquares = (currentSide.Occupied() | occupiedByOpponent) & ~longCastleRookSquare.GetBitboard() & ~kingSquare.GetBitboard();

            if (0u == (opponentAttacks & kingCrossedSquares) &&
                0u == (kingCrossedSquares & occupiedSquares) &&
                0u == (rookCrossedSquares & occupiedSquares))
            {
                writer.Push(Move::Make(kingSquare, longCastleRookSquare, Piece::King, Piece::None, false, false, true, false));
            }
        }

        if (shortCastleRookSquare.IsValid())
        {
            ASSERT(kingSquare.File() < shortCastleRookSquare.File());
            ASSERT(currentSide.rooks & shortCastleRookSquare.GetBitboard());

            const Square targetKingSquare(6u, kingSquare.Rank());
            const Square targetRookSquare(5u, kingSquare.Rank());

            const Bitboard kingCrossedSquares = Bitboard::GetBetween(kingSquare, targetKingSquare) | targetKingSquare.GetBitboard();
            const Bitboard rookCrossedSquares = Bitboard::GetBetween(shortCastleRookSquare, targetRookSquare) | targetRookSquare.GetBitboard();
            const Bitboard occupiedSquares = (currentSide.Occupied() | occupiedByOpponent) & ~shortCastleRookSquare.GetBitboard() & ~kingSquare.GetBitboard();

            if (0u == (opponentAttacks & kingCrossedSquares) &&
                0u == (kingCrossedSquares & occupiedSquares) &&
                0u == (rookCrossedSquares & occupiedSquares))
            {
                writer.Push(Move::Make(kingSquare, shortCastleRookSquare, Piece::King, Piece::None, false, false, false, true));
            }
        }
    }
}

template<Color sideToMove, uint32_t MaxSize>
inline void GenerateCastlingMoveList(const Position& pos, TMoveList<MaxSize>& outMoveList)
{
    auto writer = outMoveList.BeginBatch();
    GenerateCastlingMoveList<sideToMove>(pos, writer);
    outMoveList.EndBatch(writer);
}

template<MoveGenerationMode mode, Color sideToMove, bool inCheck = false>
INLINE void GenerateKingMoveList(const Position& pos, const Bitboard threats, MoveList::BatchWriter& writer)
{
    const SidePosition& currentSide = pos.GetSide(sideToMove);
    const SidePosition& opponentSide = pos.GetSide(sideToMove ^ 1);

    ASSERT(currentSide.king);
    const Square kingSquare = currentSide.GetKingSquare();
    const Bitboard occupiedByOpponent = opponentSide.Occupied();

    Bitboard attackBitboard = Bitboard::GetKingAttacks(kingSquare);
    attackBitboard &= ~currentSide.OccupiedExcludingKing(); // can't capture own piece
    attackBitboard &= ~threats; // can't move to a square controlled by the opponent
    attackBitboard &= mode == MoveGenerationMode::Captures ? occupiedByOpponent : ~occupiedByOpponent;

    // regular king moves
    attackBitboard.Iterate([&](uint32_t toIndex) INLINE_LAMBDA
    {
        writer.Push(Move::Make(kingSquare, Square(toIndex), Piece::King, Piece::None, mode == MoveGenerationMode::Captures));
    });

    if constexpr (mode == MoveGenerationMode::Quiets && !inCheck)
    {
        GenerateCastlingMoveList<sideToMove>(pos, writer);
    }
}

template<MoveGenerationMode mode, Color sideToMove, bool inCheck>
inline void GenerateMoveList(const Position& pos, const Bitboard threats, MoveList& outMoveList)
{
    constexpr const bool isCapture = mode == MoveGenerationMode::Captures;
    const SidePosition& currentSide = pos.GetSide(sideToMove);
    const SidePosition& opponentSide = pos.GetSide(sideToMove ^ 1);

    const Bitboard occupiedByCurrent = currentSide.Occupied();
    const Bitboard occupiedByOpponent = opponentSide.Occupied();
    const Bitboard occupiedSquares = occupiedByCurrent | occupiedByOpponent;

    Bitboard filter;
    if constexpr (isCapture)
        filter = occupiedByOpponent;
    else
        filter = ~occupiedSquares;

    auto writer = outMoveList.BeginBatch();

    Bitboard targetMask = Bitboard::Full();
    if constexpr (inCheck)
    {
        const Square kingSquare = currentSide.GetKingSquare();
        const Bitboard checkers =
            (Bitboard::GetPawnAttacks(kingSquare, sideToMove) & opponentSide.pawns) |
            (Bitboard::GetKnightAttacks(kingSquare) & opponentSide.knights) |
            (Bitboard::GenerateRookAttacks(kingSquare, occupiedSquares) & (opponentSide.rooks | opponentSide.queens)) |
            (Bitboard::GenerateBishopAttacks(kingSquare, occupiedSquares) & (opponentSide.bishops | opponentSide.queens));
        ASSERT(checkers);

        if (!IsPowerOfTwo(checkers.value)) // double check: only the king can move
        {
            GenerateKingMoveList<mode, sideToMove, true>(pos, threats, writer);
            outMoveList.EndBatch(writer);
            return;
        }

        // other pieces must capture or block the checker
        targetMask = checkers | Bitboard::GetBetween(kingSquare, Square(FirstBitSet(checkers.value)));
        filter &= targetMask;
    }

    GeneratePawnMoveList<mode, sideToMove>(pos, targetMask, writer);

    currentSide.knights.Iterate([&](uint32_t fromIndex) INLINE_LAMBDA
    {
        const Bitboard attackBitboard = Bitboard::GetKnightAttacks(Square(fromIndex)) & filter;
        attackBitboard.Iterate([&](uint32_t toIndex) INLINE_LAMBDA
        {
            writer.Push(Move::MakeSimple<Piece::Knight, isCapture>(fromIndex, Square(toIndex)));
        });
    });

    currentSide.rooks.Iterate([&](uint32_t fromIndex) INLINE_LAMBDA
    {
        const Bitboard attackBitboard = Bitboard::GenerateRookAttacks(Square(fromIndex), occupiedSquares) & filter;
        attackBitboard.Iterate([&](uint32_t toIndex) INLINE_LAMBDA
        {
            writer.Push(Move::MakeSimple<Piece::Rook, isCapture>(fromIndex, Square(toIndex)));
        });
    });

    currentSide.bishops.Iterate([&](uint32_t fromIndex) INLINE_LAMBDA
    {
        const Bitboard attackBitboard = Bitboard::GenerateBishopAttacks(Square(fromIndex), occupiedSquares) & filter;
        attackBitboard.Iterate([&](uint32_t toIndex) INLINE_LAMBDA
        {
            writer.Push(Move::MakeSimple<Piece::Bishop, isCapture>(fromIndex, Square(toIndex)));
        });
    });

    currentSide.queens.Iterate([&](uint32_t fromIndex) INLINE_LAMBDA
    {
        const Bitboard attackBitboard = filter & Bitboard::GenerateQueenAttacks(Square(fromIndex), occupiedSquares);
        attackBitboard.Iterate([&](uint32_t toIndex) INLINE_LAMBDA
        {
            writer.Push(Move::MakeSimple<Piece::Queen, isCapture>(fromIndex, Square(toIndex)));
        });
    });

    GenerateKingMoveList<mode, sideToMove, inCheck>(pos, threats, writer);

    outMoveList.EndBatch(writer);
}

template<MoveGenerationMode mode>
INLINE void GenerateMoveList(const Position& pos, const Bitboard threats, MoveList& outMoveList)
{
    if (pos.GetSideToMove() == White)
    {
        GenerateMoveList<mode, White, false>(pos, threats, outMoveList);
    }
    else
    {
        GenerateMoveList<mode, Black, false>(pos, threats, outMoveList);
    }
}

INLINE void GenerateMoveList(const Position& pos, const Bitboard threats, MoveList& outMoveList)
{
    GenerateMoveList<MoveGenerationMode::Captures>(pos, threats, outMoveList);
    GenerateMoveList<MoveGenerationMode::Quiets>(pos, threats, outMoveList);
}

// Side to move must be in check. Skips moves that neither capture nor block the checker,
// but the moves can still be illegal (pinned pieces, en passant).
template<MoveGenerationMode mode>
inline void GenerateEvasionList(const Position& pos, const Bitboard threats, MoveList& outMoveList)
{
    if (pos.GetSideToMove() == White)
    {
        GenerateMoveList<mode, White, true>(pos, threats, outMoveList);
    }
    else
    {
        GenerateMoveList<mode, Black, true>(pos, threats, outMoveList);
    }
}

INLINE void GenerateEvasionList(const Position& pos, const Bitboard threats, MoveList& outMoveList)
{
    GenerateEvasionList<MoveGenerationMode::Captures>(pos, threats, outMoveList);
    GenerateEvasionList<MoveGenerationMode::Quiets>(pos, threats, outMoveList);
}

INLINE void GenerateMoveList(const Position& pos, MoveList& outMoveList)
{
    GenerateMoveList(pos, Bitboard::GetKingAttacks(pos.GetOpponentSide().GetKingSquare()), outMoveList);
}

INLINE void GenerateKingMoveList(const Position& pos, const Bitboard threats, MoveList& outMoveList)
{
    auto writer = outMoveList.BeginBatch();
    if (pos.GetSideToMove() == White)
    {
        GenerateKingMoveList<MoveGenerationMode::Captures, White>(pos, threats, writer);
        GenerateKingMoveList<MoveGenerationMode::Quiets, White>(pos, threats, writer);
    }
    else
    {
        GenerateKingMoveList<MoveGenerationMode::Captures, Black>(pos, threats, writer);
        GenerateKingMoveList<MoveGenerationMode::Quiets, Black>(pos, threats, writer);
    }
    outMoveList.EndBatch(writer);
}

} // namespace caissa
