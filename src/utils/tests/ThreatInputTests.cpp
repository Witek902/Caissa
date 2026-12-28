#include "TestCommon.hpp"
#include "../TrainerCommon.hpp"
#include "../TrainingEntry.hpp"
#include "../../backend/MoveList.hpp"
#include "../../backend/NeuralNetworkEvaluator.hpp"
#include "../../backend/Position.hpp"
#include "../../backend/Search.hpp"
#include "../../backend/ThreatInputs.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <vector>

namespace {

std::vector<uint16_t> GetSortedThreatFeatures(const Position& pos, const Color perspective)
{
    uint16_t features[nn::MaxThreatFeatures];
    const uint32_t numFeatures = PositionToThreatFeatures(pos, perspective, features);
    std::vector<uint16_t> result(features, features + numFeatures);
    std::sort(result.begin(), result.end());
    return result;
}

bool IsFeaturePair(const Piece attacker, const Piece victim)
{
    if (victim == Piece::King) return false;
    if (attacker == Piece::Pawn) return victim == Piece::Knight || victim == Piece::Rook;
    if (attacker == Piece::Bishop || attacker == Piece::Rook) return victim != Piece::Queen;
    return true;
}

// every threat that fits on an empty board maps to its own feature, or to none if it is excluded
void TestFeatureLayout()
{
    const ThreatOrientation identity = { 0, 0 };

    std::vector<bool> used(nn::NumThreatInputs, false);
    uint32_t numUsed = 0;

    for (Color attackerColor = 0; attackerColor < 2; ++attackerColor)
    {
        for (uint32_t a = (uint32_t)Piece::Pawn; a <= (uint32_t)Piece::Queen; ++a)
        {
            const Piece attacker = (Piece)a;
            for (uint32_t from = 0; from < 64; ++from)
            {
                Bitboard attacks = 0;
                switch (attacker)
                {
                case Piece::Pawn:
                    if (Square(from).Rank() != 0 && Square(from).Rank() != 7)
                        attacks = Bitboard::GetPawnAttacks(Square(from), attackerColor);
                    break;
                case Piece::Knight: attacks = Bitboard::GetKnightAttacks(Square(from)); break;
                case Piece::Bishop: attacks = Bitboard::GenerateBishopAttacks(Square(from), 0); break;
                case Piece::Rook:   attacks = Bitboard::GenerateRookAttacks(Square(from), 0); break;
                default:            attacks = Bitboard::GenerateQueenAttacks(Square(from), 0); break;
                }

                attacks.Iterate([&](const uint32_t to)
                {
                    for (Color victimColor = 0; victimColor < 2; ++victimColor)
                    {
                        for (uint32_t v = (uint32_t)Piece::Pawn; v <= (uint32_t)Piece::King; ++v)
                        {
                            const Piece victim = (Piece)v;
                            const ThreatRecord record = { ThreatPieceCode(attacker, attackerColor), (uint8_t)from, ThreatPieceCode(victim, victimColor), (uint8_t)to };
                            const uint32_t index = GetThreatFeatureIndex(record, identity);

                            bool expectFeature = IsFeaturePair(attacker, victim);
                            if (attacker == victim)
                                expectFeature &= from > to;

                            TEST_EXPECT_EQ(index < nn::NumThreatInputs, expectFeature);
                            if (index < nn::NumThreatInputs)
                            {
                                TEST_EXPECT(!used[index]);
                                used[index] = true;
                                numUsed++;
                            }
                        }
                    }
                });
            }
        }
    }

    // the rest are the unused halves of the same-type blocks
    TEST_EXPECT_EQ(numUsed, 53312u);
}

// every pair of pawns on the same or adjacent files has its own feature after the threats, in either order
void TestPawnPairLayout()
{
    const ThreatOrientation identity = { 0, 0 };

    std::vector<uint32_t> useCount(nn::NumThreatInputs, 0);
    for (uint32_t a = 0; a < 128; ++a)
    {
        for (uint32_t b = 0; b < 128; ++b)
        {
            const Square squareA(a % 64), squareB(b % 64);
            if (squareA == squareB || squareA.Rank() == 0 || squareA.Rank() == 7 || squareB.Rank() == 0 || squareB.Rank() == 7)
                continue;
            if (std::abs((int32_t)squareA.File() - (int32_t)squareB.File()) > 1)
                continue;

            const ThreatRecord record =
            {
                ThreatPieceCode(Piece::Pawn, (Color)(a / 64)), squareA.Index(),
                ThreatPieceCode(Piece::Pawn, (Color)(b / 64)), squareB.Index()
            };
            const uint32_t index = GetPawnPairFeatureIndex(record, identity);
            TEST_EXPECT(index >= nn::NumThreatFeatures && index < nn::NumThreatInputs);
            useCount[index]++;
        }
    }

    TEST_EXPECT_EQ(std::count(useCount.begin(), useCount.end(), 2u), 1488);
    TEST_EXPECT_EQ(std::count(useCount.begin(), useCount.end(), 0u), (ptrdiff_t)nn::NumThreatInputs - 1488);
}

// index lists of another engine that uses the same threat layout, followed by the pawn pairs
void TestGoldenFeatures()
{
    {
        const std::vector<uint16_t> expected =
        {
            338,   357,   3710,  3711,  3731,  3732,  8183,  8281,
            9072,  9176,  15435, 15436, 15437, 18344, 32234, 32253,
            36363, 36364, 36384, 36385, 42454, 42552, 43351, 43455,
            53911, 53912, 53913, 56830, 59808, 59810, 59813, 59817,
            59822, 59828, 59835, 63636, 63637, 63724, 63725, 63726,
            63812, 63814, 63815, 63816, 63902, 63905, 63906, 63907,
            63993, 63997, 63998, 63999, 64085, 64090, 64091, 64092,
            64178, 64184, 64185, 64186, 64272, 64279, 64280, 64367,
        };

        const Position pos(Position::InitPositionFEN);
        TEST_EXPECT(GetSortedThreatFeatures(pos, White) == expected);
        TEST_EXPECT(GetSortedThreatFeatures(pos, Black) == expected);
    }

    {
        const std::vector<uint16_t> whiteExpected =
        {
            11,    437,   438,   440,   1108,  1866,  2206,  2208,
            2209,  4349,  8183,  8281,  15739, 15740, 15751, 17202,
            18653, 23022, 24491, 29943, 30152, 30155, 30471, 30473,
            30504, 32155, 32185, 33195, 35150, 36849, 37970, 42450,
            42552, 53709, 53714, 53718, 53719, 55169, 59808, 59810,
            59828, 59835, 59981, 60191, 60205, 61348, 61349, 62228,
            62229, 62230, 63048, 63049, 63050, 63104, 63213, 63230,
            63239, 63814, 63815, 63832, 63894, 63896, 63999, 64013,
            64022, 64077, 64091, 64092, 64114, 64156, 64178, 64279,
            64280, 64343,
        };
        const std::vector<uint16_t> blackExpected =
        {
            10,    13,    221,   413,   444,   1451,  2095,  2097,
            2125,  4322,  5439,  8187,  8281,  15584, 15585, 15590,
            15597, 17045, 30153, 30374, 30375, 30376, 32174, 32176,
            32179, 32850, 33404, 35181, 36876, 42454, 42552, 46224,
            47672, 53503, 53511, 53512, 54964, 56425, 59822, 59846,
            59865, 59867, 60248, 60250, 60313, 62090, 62091, 62097,
            62585, 62587, 62594, 62651, 63645, 63668, 63726, 63733,
            63756, 63812, 63815, 63822, 63824, 63888, 63902, 64090,
            64091, 64116, 64154, 64184, 64186, 64209, 64272, 64280,
            64303, 64367,
        };

        const Position pos("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        TEST_EXPECT(GetSortedThreatFeatures(pos, White) == whiteExpected);
        TEST_EXPECT(GetSortedThreatFeatures(pos, Black) == blackExpected);
    }
}

static const char* c_testPositions[] =
{
    Position::InitPositionFEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "rnbqkb1r/pp1p1ppp/5n2/2pPp3/8/8/PPP1PPPP/RNBQKBNR w KQkq c6 0 4",
    "k7/2n1n3/1nbNbn2/2NbRBn1/1nbRQR2/2NBRBN1/3N1N2/7K w - - 0 1",
    "K7/8/8/BNQNQNB1/N5N1/R1Q1q2r/n5n1/bnqnqnbk w - - 0 1",
    "1r6/1P4bk/3qr1p1/N6p/3pp2P/6R1/3Q1PP1/1R4K1 w - - 1 42",
    "3NkN2/BqnQQR2/r1qnB1Qn/1Pnqnp2/b1qNpQP1/1RNr1b2/3N4/4K3 b - - 0 1",
    "1k1bnrnb/3n3n/3r1q1r/BNRN3n/N3nrnb/R1Q1R3/N3N3/BNRNB1K1 w - - 0 1",
    "4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1",
    "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    "nrkb1qbr/pp1pppp1/5n2/7p/2p5/1N1NPP2/PPPP2PP/1RKB1QBR w HBhb - 0 9",
    "rnkrbbq1/pppppnp1/7p/8/1B1Q1p2/3P1P2/PPP1P1PP/RNKR1B1N w DAda - 2 9",
    "1r2k1r1/pppppppp/8/8/8/8/PPPPPPPP/1R2K1R1 w GBgb - 0 1",
    "4k3/8/8/pPpPpPpP/8/8/8/4K3 w - a6 0 1",
    "4k3/pppppppp/PpPpPpPp/pPpPpPpP/PpPpPpPp/pPpPpPpP/PPPPPPPP/4K3 w - - 0 1",
    "qQqQqQqk/QqQqQqbq/qQqQqQqQ/QqQqQqQq/qQqQqQqQ/QqQqQqQq/qQqQqQBQ/QqQqQqQK w - - 0 1",
};

// Pawns on their own first rank. Their threats share indices with other pawns, so the comparisons that need
// unique features don't use this position.
static const char* c_firstRankPawnsPosition = "4k1pp/1P4p1/8/8/8/8/1p4P1/PP2K1PP w - - 0 1";

std::vector<const char*> GetAllTestPositions()
{
    std::vector<const char*> positions(std::begin(c_testPositions), std::end(c_testPositions));
    positions.push_back(c_firstRankPawnsPosition);
    return positions;
}

// the features of a position and of its color-flipped twin are the same
void TestSymmetry()
{
    for (const char* fen : c_testPositions)
    {
        Position pos;
        TEST_EXPECT(pos.FromFEN(fen));
        const Position swapped = pos.SwappedColors();
        TEST_EXPECT(GetSortedThreatFeatures(pos, White) == GetSortedThreatFeatures(swapped, Black));
        TEST_EXPECT(GetSortedThreatFeatures(pos, Black) == GetSortedThreatFeatures(swapped, White));
        TEST_EXPECT(GetSortedThreatFeatures(pos, White).size() == GetSortedThreatFeatures(pos, Black).size());

        if (pos.GetWhitesCastlingRights() == 0 && pos.GetBlacksCastlingRights() == 0)
        {
            const Position mirrored = pos.MirroredHorizontally();
            TEST_EXPECT(GetSortedThreatFeatures(pos, White) == GetSortedThreatFeatures(mirrored, White));
            TEST_EXPECT(GetSortedThreatFeatures(pos, Black) == GetSortedThreatFeatures(mirrored, Black));
        }
    }
}

void ValidateMove(const Position& pos, const Move move)
{
    Position child = pos;
    if (!child.DoMove(move))
        return;

    TEST_EXPECT(ValidateThreatDeltas(pos, child, White));
    TEST_EXPECT(ValidateThreatDeltas(pos, child, Black));
}

// the threat deltas of every legal move match the difference of the full feature sets
void TestDeltasOfAllMoves()
{
    for (const char* fen : c_testPositions)
    {
        Position pos;
        TEST_EXPECT(pos.FromFEN(fen));

        MoveList moves;
        pos.GetNumLegalMoves(&moves);
        for (uint32_t i = 0; i < moves.Size(); ++i)
            ValidateMove(pos, moves.GetMove(i));

        // a null move changes no threats and no pawn pairs
        Position nullMovePos = pos;
        if (!pos.IsInCheck() && nullMovePos.DoNullMove())
        {
            ThreatDeltas deltas;
            GetThreatDeltas(pos, nullMovePos, deltas);
            TEST_EXPECT_EQ(deltas.numAdded, 0u);
            TEST_EXPECT_EQ(deltas.numRemoved, 0u);
            TEST_EXPECT_EQ(deltas.numAddedPairs, 0u);
            TEST_EXPECT_EQ(deltas.numRemovedPairs, 0u);
        }
    }
}

void TestDeltasInRandomGames()
{
    std::mt19937 gen(12345);

    for (const char* fen : c_testPositions)
    {
        for (uint32_t game = 0; game < 20; ++game)
        {
            Position pos;
            TEST_EXPECT(pos.FromFEN(fen));
            for (uint32_t ply = 0; ply < 200; ++ply)
            {
                MoveList moves;
                if (pos.GetNumLegalMoves(&moves) == 0)
                    break;

                const Move move = moves.GetMove(std::uniform_int_distribution<uint32_t>(0, moves.Size() - 1)(gen));
                ValidateMove(pos, move);

                TEST_EXPECT_EQ(GetSortedThreatFeatures(pos, White).size(), GetSortedThreatFeatures(pos, Black).size());

                VERIFY(pos.DoMove(move));
            }
        }
    }
}

// random weights, so every input row is different
std::unique_ptr<nn::PackedNeuralNetwork> CreateRandomNetwork(std::mt19937& gen)
{
    std::unique_ptr<nn::PackedNeuralNetwork> net = std::make_unique<nn::PackedNeuralNetwork>();
    const auto randomInt = [&gen](int32_t range) { return (int32_t)(gen() % (2 * range + 1)) - range; };

    for (auto& w : net->accumulatorWeights) w = (nn::FirstLayerWeightType)randomInt(64);
    for (auto& b : net->accumulatorBiases) b = (nn::FirstLayerBiasType)randomInt(64);
    for (auto& w : net->threatWeights) w = (nn::ThreatWeightType)randomInt(127);
    for (auto& subnet : net->outputSubnetVariants)
    {
        for (auto& w : subnet.l1Weights) w = (nn::HiddenLayerWeightType)randomInt(127);
        for (auto& b : subnet.l1Biases) b = randomInt(10000);
        for (auto& w : subnet.l2Weights) w = (nn::HiddenLayerWeightType)randomInt(127);
        for (auto& b : subnet.l2Biases) b = randomInt(10000);
        for (auto& w : subnet.l3Weights) w = (nn::LastLayerWeightType)randomInt(1000);
        subnet.l3Bias = randomInt(10000);
    }
    return net;
}

// The search's piece and threat accumulators equal a rebuild after any sequence of moves, null moves,
// returns to a lower ply and nodes left without evaluation, the way the search uses the node stack.
void TestIncrementalAccumulators()
{
    std::mt19937 gen(4242);
    const std::unique_ptr<nn::PackedNeuralNetwork> net = CreateRandomNetwork(gen);
    const std::unique_ptr<AccumulatorCache> cache = std::make_unique<AccumulatorCache>();
    cache->Init(net.get());

    constexpr uint32_t maxPly = 24;
    std::vector<NodeInfo> stack(maxPly + 1);
    std::vector<nn::Accumulator> accumulators((maxPly + 1) * NumNodeAccumulators);

    const auto checkAccumulators = [&](const NodeInfo& node)
    {
        for (Color perspective = 0; perspective < 2; ++perspective)
        {
            uint16_t features[64];
            const uint32_t numFeatures = PositionToFeaturesVector(node.position, features, perspective);
            nn::Accumulator reference;
            reference.Refresh(net->accumulatorWeights, net->accumulatorBiases, numFeatures, features);
            TEST_EXPECT(memcmp(reference.values, node.accumulatorPtr[perspective]->values, sizeof(reference.values)) == 0);

            // plain loop, independent of the engine's threat row kernels
            uint16_t threatFeatures[nn::MaxThreatFeatures];
            const uint32_t numThreatFeatures = PositionToThreatFeatures(node.position, perspective, threatFeatures);
            int16_t threatReference[nn::AccumulatorSize] = {};
            for (uint32_t j = 0; j < numThreatFeatures; ++j)
            {
                const nn::ThreatWeightType* row = net->threatWeights + (size_t)threatFeatures[j] * nn::AccumulatorSize;
                for (uint32_t i = 0; i < nn::AccumulatorSize; ++i)
                    threatReference[i] = (int16_t)(threatReference[i] + row[i]);
            }
            TEST_EXPECT(memcmp(threatReference, node.threatAccumulatorPtr[perspective]->values, sizeof(threatReference)) == 0);
        }
    };

    uint32_t numChecks = 0, numNullMoves = 0, numDirtyParents = 0, numMirroredFromRoot = 0;

    for (const char* fen : GetAllTestPositions())
    {
        for (uint32_t run = 0; run < 10; ++run)
        {
            for (uint32_t i = 0; i <= maxPly; ++i)
            {
                stack[i] = NodeInfo{};
                stack[i].accumulatorData = &accumulators[i * NumNodeAccumulators];
            }
            TEST_EXPECT(stack[0].position.FromFEN(fen));

            uint32_t ply = 0;
            for (uint32_t step = 0; step < 500; ++step)
            {
                NodeInfo& node = stack[ply];

                const uint32_t action = gen() % 100;
                if (action < 50)
                {
                    if (ply > 0 && stack[ply - 1].nnContext.threatAccumDirty[White]) numDirtyParents++;
                    if (IsThreatMirrored(node.position, White) != IsThreatMirrored(stack[0].position, White) ||
                        IsThreatMirrored(node.position, Black) != IsThreatMirrored(stack[0].position, Black)) numMirroredFromRoot++;

                    if (action < 40)
                    {
                        TEST_EXPECT_EQ(NNEvaluator::Evaluate(*net, node, *cache), NNEvaluator::Evaluate(*net, node.position));
                    }
                    else
                    {
                        NNEvaluator::EnsureAccumulatorUpdated(*net, node, *cache);
                    }
                    checkAccumulators(node);
                    numChecks++;
                }

                MoveList moves;
                const uint32_t numLegalMoves = node.position.GetNumLegalMoves(&moves);

                // back to a lower ply, as when the search continues with a sibling of an ancestor
                if (ply > 0 && (ply == maxPly || numLegalMoves == 0 || gen() % 4 == 0))
                {
                    ply -= 1 + gen() % std::min(ply, 3u);
                    continue;
                }
                if (numLegalMoves == 0)
                    break;

                NodeInfo& child = stack[ply + 1];
                child.Clear();
                child.ply = static_cast<uint16_t>(ply + 1);
                child.position = node.position;
                if (!node.position.IsInCheck() && gen() % 10 == 0)
                {
                    child.position.DoNullMove();
                    numNullMoves++;
                }
                else
                {
                    VERIFY(child.position.DoMove(moves.GetMove(gen() % numLegalMoves), child.nnContext));
                }
                ply++;
            }
        }
    }

    TEST_EXPECT(numChecks > 10000);
    TEST_EXPECT(numNullMoves > 1000);
    TEST_EXPECT(numDirtyParents > 1000);
    TEST_EXPECT(numMirroredFromRoot > 1000);
}

// random position the search could evaluate: no pawns on the first or last rank, neither side in check
bool GenerateEvaluablePosition(std::mt19937& gen, Position& outPos)
{
    static const Piece pieces[] = { Piece::Pawn, Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen };
    const Bitboard backRanks = Bitboard::RankBitboard<0>() | Bitboard::RankBitboard<7>();

    Position pos;
    Bitboard occupied = 0;
    const auto randomFreeSquare = [&](const Bitboard excluded)
    {
        for (;;)
        {
            const Square square(static_cast<uint32_t>(gen() % 64));
            if (!((occupied | excluded) & square))
                return square;
        }
    };

    const Square whiteKing = randomFreeSquare(0);
    occupied |= whiteKing.GetBitboard();
    const Square blackKing = randomFreeSquare(Bitboard::GetKingAttacks(whiteKing));
    occupied |= blackKing.GetBitboard();
    pos.SetPiece(whiteKing, Piece::King, White);
    pos.SetPiece(blackKing, Piece::King, Black);

    const uint32_t numPieces = static_cast<uint32_t>(gen() % 31);
    for (uint32_t i = 0; i < numPieces; ++i)
    {
        const Piece piece = pieces[gen() % 5];
        const Square square = randomFreeSquare(piece == Piece::Pawn ? backRanks : Bitboard(0));
        occupied |= square.GetBitboard();
        pos.SetPiece(square, piece, static_cast<Color>(gen() % 2));
    }

    pos.SetSideToMove(static_cast<Color>(gen() % 2));

    if (!pos.IsValid() || pos.IsInCheck(White) || pos.IsInCheck(Black))
        return false;

    outPos = pos;
    return true;
}

// MaxTrainingThreatFeatures holds the threats and pawn pairs of any position with at most 32 pieces, also of one with
// 20 pawns on neighboring files, which have the most pairs
void TestTrainingFeatureLimit()
{
    const char* fens[] =
    {
        "QQQQQ3/PPPP4/PPPP4/PPPP4/PPPP4/PPPP4/QQQQQ3/K6k w - - 0 1",
        "4k3/PPP5/PPP5/PPP5/PPP5/PPP5/PPPPP3/4K3 w - - 0 1",
    };
    for (const char* fen : fens)
    {
        Position pos;
        TEST_EXPECT(pos.FromFEN(fen));
        ThreatRecord threats[nn::MaxThreatRecords];
        ThreatRecord pairs[nn::MaxPawnPairRecords];
        TEST_EXPECT(GetThreatRecords(pos, threats) + GetPawnPairRecords(pos, pairs) <= MaxTrainingThreatFeatures);
    }

    // most pairs of n pawns with at most 6 on a file: file by file, by the number of pawns on the previous file
    int32_t maxPairs[7][31];
    std::fill(&maxPairs[0][0], &maxPairs[0][0] + 7 * 31, -1000);
    maxPairs[0][0] = 0;
    for (uint32_t file = 0; file < 8; ++file)
    {
        int32_t next[7][31];
        std::fill(&next[0][0], &next[0][0] + 7 * 31, -1000);
        for (int32_t previous = 0; previous <= 6; ++previous)
            for (int32_t n = 0; n <= 30; ++n)
                for (int32_t added = 0; added <= 6 && n + added <= 30; ++added)
                    next[added][n + added] = std::max(next[added][n + added], maxPairs[previous][n] + added * (added - 1) / 2 + added * previous);
        std::copy(&next[0][0], &next[0][0] + 7 * 31, &maxPairs[0][0]);
    }

    // a pawn threatens at most 2 pieces and a piece is threatened by at most 4 pawns; other pieces have 8 threats
    int32_t maxFeatures = 0;
    for (int32_t pawns = 0; pawns <= 30; ++pawns)
    {
        const int32_t pieces = 30 - pawns;
        for (int32_t last = 0; last <= 6; ++last)
            maxFeatures = std::max(maxFeatures, maxPairs[last][pawns] + std::min(2 * pawns, 4 * pieces) + 8 * pieces);
    }
    TEST_EXPECT_EQ(maxFeatures, (int32_t)MaxTrainingThreatFeatures);
}

// the inputs zeroed in saved nets are never active in a position the search evaluates
void TestUnreachableInputs()
{
    const std::vector<bool> unreachablePieceInputs = GetUnreachablePieceInputs();
    const std::vector<bool> unreachableThreatInputs = GetUnreachableThreatInputs();

    std::mt19937 gen(54321);
    for (uint32_t numPositions = 0; numPositions < 100000; )
    {
        Position pos;
        if (!GenerateEvaluablePosition(gen, pos))
            continue;

        for (Color perspective = 0; perspective < 2; ++perspective)
        {
            uint16_t features[64];
            const uint32_t numFeatures = PositionToFeaturesVector(pos, features, perspective);
            for (uint32_t i = 0; i < numFeatures; ++i)
                TEST_EXPECT(!unreachablePieceInputs[features[i]]);

            uint16_t threatFeatures[nn::MaxThreatFeatures];
            const uint32_t numThreatFeatures = PositionToThreatFeatures(pos, perspective, threatFeatures);
            for (uint32_t i = 0; i < numThreatFeatures; ++i)
                TEST_EXPECT(!unreachableThreatInputs[threatFeatures[i]]);
        }

        numPositions++;
    }
}

// Threats found by stepping each ray one square at a time, independent of the bitboard attack code.
// Records packed as (attacker, from, victim, to), sorted.
std::vector<uint32_t> GetNaiveThreatRecords(const Position& pos)
{
    struct Step { int32_t file, rank; };
    static const Step knightSteps[] = { { 1, 2 }, { 2, 1 }, { 2, -1 }, { 1, -2 }, { -1, -2 }, { -2, -1 }, { -2, 1 }, { -1, 2 } };
    static const Step bishopSteps[] = { { 1, 1 }, { 1, -1 }, { -1, 1 }, { -1, -1 } };
    static const Step rookSteps[] = { { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 } };

    const auto pieceAt = [&pos](const uint32_t square, Piece& outPiece, Color& outColor)
    {
        for (Color color = 0; color < 2; ++color)
        {
            outPiece = pos.GetSide(color).GetPieceAtSquare(Square(square));
            outColor = color;
            if (outPiece != Piece::None)
                return true;
        }
        return false;
    };

    std::vector<uint32_t> records;
    for (uint32_t from = 0; from < 64; ++from)
    {
        Piece piece;
        Color color;
        if (!pieceAt(from, piece, color) || piece == Piece::King)
            continue;

        const int32_t file = from % 8;
        const int32_t rank = from / 8;

        // false when the ray stops: off the board or at any piece, kings included
        const auto visit = [&](const int32_t targetFile, const int32_t targetRank)
        {
            if (targetFile < 0 || targetFile > 7 || targetRank < 0 || targetRank > 7)
                return false;
            const uint32_t to = targetRank * 8 + targetFile;
            Piece victim;
            Color victimColor;
            if (!pieceAt(to, victim, victimColor))
                return true;
            if (IsFeaturePair(piece, victim))
                records.push_back((uint32_t)ThreatPieceCode(piece, color) << 24 | from << 16 | (uint32_t)ThreatPieceCode(victim, victimColor) << 8 | to);
            return false;
        };

        const auto slide = [&](const Step* steps, const uint32_t numSteps)
        {
            for (uint32_t i = 0; i < numSteps; ++i)
                for (int32_t k = 1; visit(file + k * steps[i].file, rank + k * steps[i].rank); ++k) {}
        };

        switch (piece)
        {
        case Piece::Pawn:
            visit(file - 1, rank + (color == White ? 1 : -1));
            visit(file + 1, rank + (color == White ? 1 : -1));
            break;
        case Piece::Knight:
            for (const Step& step : knightSteps)
                visit(file + step.file, rank + step.rank);
            break;
        case Piece::Bishop: slide(bishopSteps, 4); break;
        case Piece::Rook: slide(rookSteps, 4); break;
        case Piece::Queen: slide(bishopSteps, 4); slide(rookSteps, 4); break;
        default: break;
        }
    }

    std::sort(records.begin(), records.end());
    return records;
}

// features of the pawn pairs found by comparing all squares, sorted
std::vector<uint16_t> GetNaivePawnPairFeatures(const Position& pos, const Color perspective, const uint32_t squareFlip)
{
    // 0-47 for the perspective's own pawns, 48-95 for the other side's
    std::vector<uint32_t> pawns;
    for (Color color = 0; color < 2; ++color)
    {
        for (uint32_t square = 0; square < 64; ++square)
        {
            // pawns on the first or last rank have no pairs
            if (square >= 8 && square < 56 && pos.GetSide(color).GetPieceAtSquare(Square(square)) == Piece::Pawn)
                pawns.push_back((color == perspective ? 0 : 48) + (square ^ squareFlip) - 8);
        }
    }
    std::sort(pawns.begin(), pawns.end());

    std::vector<uint16_t> features;
    for (size_t high = 0; high < pawns.size(); ++high)
    {
        for (size_t low = 0; low < high; ++low)
        {
            if (std::abs((int32_t)(pawns[high] % 8) - (int32_t)(pawns[low] % 8)) <= 1)
                features.push_back((uint16_t)(nn::NumThreatFeatures + pawns[high] * (pawns[high] - 1) / 2 + pawns[low]));
        }
    }
    std::sort(features.begin(), features.end());
    return features;
}

void CheckAgainstNaiveReference(const Position& pos)
{
    const std::vector<uint32_t> expected = GetNaiveThreatRecords(pos);

    ThreatRecord records[nn::MaxThreatRecords];
    const uint32_t numRecords = GetThreatRecords(pos, records);
    std::vector<uint32_t> actual;
    for (uint32_t i = 0; i < numRecords; ++i)
        actual.push_back((uint32_t)records[i].attacker << 24 | (uint32_t)records[i].from << 16 | (uint32_t)records[i].victim << 8 | records[i].to);
    std::sort(actual.begin(), actual.end());
    TEST_EXPECT(actual == expected);

    // of two same-type pieces threatening each other only the threat from the higher oriented square is a feature
    for (Color perspective = 0; perspective < 2; ++perspective)
    {
        const uint32_t squareFlip = (perspective == Black ? 56u : 0u) | (pos.GetSide(perspective).GetKingSquare().File() >= 4 ? 7u : 0u);
        uint32_t expectedFeatures = 0;
        for (const uint32_t record : expected)
        {
            const uint8_t attacker = (uint8_t)(record >> 24);
            const uint8_t victim = (uint8_t)(record >> 8);
            const uint32_t from = ((record >> 16) & 0xFF) ^ squareFlip;
            const uint32_t to = (record & 0xFF) ^ squareFlip;
            const bool mutual = (attacker & 7) == (victim & 7);
            expectedFeatures += !(mutual && from < to);
        }

        // the pawn pairs come after the threats
        const std::vector<uint16_t> features = GetSortedThreatFeatures(pos, perspective);
        const auto firstPair = std::lower_bound(features.begin(), features.end(), (uint16_t)nn::NumThreatFeatures);
        TEST_EXPECT_EQ(firstPair - features.begin(), (ptrdiff_t)expectedFeatures);
        TEST_EXPECT(std::vector<uint16_t>(firstPair, features.end()) == GetNaivePawnPairFeatures(pos, perspective, squareFlip));
    }
}

void TestNaiveReference()
{
    for (const char* fen : GetAllTestPositions())
    {
        Position pos;
        TEST_EXPECT(pos.FromFEN(fen));
        CheckAgainstNaiveReference(pos);
    }

    std::mt19937 gen(777);
    for (const char* fen : GetAllTestPositions())
    {
        for (uint32_t game = 0; game < 5; ++game)
        {
            Position pos;
            TEST_EXPECT(pos.FromFEN(fen));
            for (uint32_t ply = 0; ply < 200; ++ply)
            {
                MoveList moves;
                if (pos.GetNumLegalMoves(&moves) == 0)
                    break;
                VERIFY(pos.DoMove(moves.GetMove(std::uniform_int_distribution<uint32_t>(0, moves.Size() - 1)(gen))));
                CheckAgainstNaiveReference(pos);
            }
        }
    }

    for (uint32_t numPositions = 0; numPositions < 100000; )
    {
        Position pos;
        if (!GenerateEvaluablePosition(gen, pos))
            continue;
        CheckAgainstNaiveReference(pos);
        numPositions++;
    }
}

} // namespace

void RunThreatInputTests()
{
    TestFeatureLayout();
    TestPawnPairLayout();
    TestGoldenFeatures();
    TestSymmetry();
    TestNaiveReference();
    TestDeltasOfAllMoves();
    TestDeltasInRandomGames();
    TestIncrementalAccumulators();
    TestUnreachableInputs();
    TestTrainingFeatureLimit();
}
