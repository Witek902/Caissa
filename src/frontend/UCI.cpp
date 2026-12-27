#include "UCI.hpp"
#include "Playout.hpp"
#include "../backend/MoveGen.hpp"
#include "../backend/Evaluate.hpp"
#include "../backend/Tablebase.hpp"
#include "../backend/TimeManager.hpp"
#include "../backend/Thread.hpp"
#include "../backend/ThreatInputs.hpp"
#include "../backend/containers/Sort.hpp"

#include <atomic>
#include <ctype.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef CAISSA_VERSION
#define CAISSA_VERSION "unknown"
#endif // CAISSA_VERSION

#if defined(USE_AVX512) && defined(USE_BMI2) && defined(USE_VNNI) && defined(USE_VBMI2)
#define ArchitectureStr "AVX-512 ICL"
#elif defined(USE_AVX512)
#define ArchitectureStr "AVX-512"
#elif defined(USE_BMI2) && defined(USE_AVX2)
#define ArchitectureStr "BMI2"
#elif defined(USE_AVX2)
#define ArchitectureStr "AVX2"
#elif defined(USE_POPCNT) &&  defined(USE_SSE4) 
#define ArchitectureStr "POPCNT"
#elif defined(USE_ARM_NEON) 
#define ArchitectureStr "ARM NEON"
#else
#define ArchitectureStr "legacy"
#endif

#if defined(CONFIGURATION_FINAL)
#define ConfigurationStr ""
#elif defined(CONFIGURATION_RELEASE)
#define ConfigurationStr " RELEASE"
#elif defined(CONFIGURATION_DEBUG)
#define ConfigurationStr " DEBUG"
#else
#error "Unknown configuration"
#endif

#if defined(ENABLE_TUNING)
#define TuningStr " TUNING"
#else
#define TuningStr ""
#endif

static const char* c_EngineName = "Caissa " CAISSA_VERSION " " ArchitectureStr ConfigurationStr TuningStr;
static const char* c_Author = "Michal Witanowski";

// TODO set TT size based on current memory usage / total memory size
#ifndef _DEBUG
static const uint32_t c_DefaultTTSizeInMB = 64;
#else
static const uint32_t c_DefaultTTSizeInMB = 16;
#endif
static const uint32_t c_DefaultTTSize = 1024 * 1024 * c_DefaultTTSizeInMB;
#ifdef USE_GAVIOTA_TABLEBASES
static const uint32_t c_DefaultGaviotaTbCacheInMB = 64;
#endif // USE_GAVIOTA_TABLEBASES
static const uint32_t c_MaxNumThreads = 1024;

struct UniversalChessInterface::SearchThread
{
    Thread thread;
    Mutex mutex;
    ConditionVariable newSearchConditionVariable;
};

// reads a line from stdin without the line terminator, returns false at the end of input
static bool ReadLine(String& outLine)
{
    // stdout is fully buffered when a GUI reads it through a pipe: send the replies before waiting for a command
    fflush(stdout);

    outLine.Clear();

    char buffer[4096];
    bool readAnything = false;
    while (fgets(buffer, sizeof(buffer), stdin))
    {
        readAnything = true;
        uint32_t length = (uint32_t)strlen(buffer);
        const bool endOfLine = length > 0 && buffer[length - 1] == '\n';
        if (endOfLine) --length;
        outLine.Append(buffer, length);
        if (endOfLine) return true;
    }

    return readAnything;
}

UniversalChessInterface::UniversalChessInterface()
{
    mSearchThread = new SearchThread;
    VERIFY(mSearchThread->thread.Start([this]() { SearchThreadEntryFunc(); }));

    mGame.Reset(Position(Position::InitPositionFEN));
    mTranspositionTable.Resize(c_DefaultTTSize);

    TryLoadingDefaultEvalFile();

#ifdef USE_GAVIOTA_TABLEBASES
    // Note: this won't allocate memory immediately, but will be deferred once tablebase is loaded
    SetGaviotaCacheSize(1024 * 1024 * c_DefaultGaviotaTbCacheInMB);
#endif // USE_GAVIOTA_TABLEBASES
}

UniversalChessInterface::~UniversalChessInterface()
{
    StopSearchThread();
    delete mPlayout;
    delete mSearchCtx;
    delete mSearchThread;
}

void UniversalChessInterface::Loop(int argc, const char* argv[])
{
    for (int i = 1; i < argc; ++i)
    {
        if (argv[i])
        {
            String cmd = argv[i];

            // combine "bench"/"benchmark" with the next argument (depth) and "parallel" if present
            if ((cmd == "bench" || cmd == "benchmark") && i + 1 < argc && argv[i + 1])
            {
                cmd.Append(' ');
                cmd.Append(argv[++i]);
                if (i + 1 < argc && argv[i + 1] && strcmp(argv[i + 1], "parallel") == 0)
                {
                    cmd.Append(' ');
                    cmd.Append(argv[++i]);
                }
            }

            printf("CommandLine: %s\n", cmd.CStr());

            if (!ExecuteCommand(cmd))
            {
                return;
            }

            // "bench" command is used to run benchmark and exit immediately to comply with OpenBench
            if (cmd == "bench" || cmd == "benchmark" ||
                strncmp(cmd, "bench ", 6) == 0 || strncmp(cmd, "benchmark ", 10) == 0)
            {
                return;
            }
        }
    }

    String str;

    while (ReadLine(str))
    {
        if (!ExecuteCommand(str))
        {
            break;
        }
    }

    UnloadTablebase();
}

static void ParseCommandString(const char* str, CommandArgs& outArgList)
{
    String tmp;

    // tokenize command string, keep string in quotes as a single string
    for (size_t i = 0; str[i]; i++)
    {
        char c = str[i];
        if (c == ' ')
        {
            outArgList.PushBack(MoveTemp(tmp));
            tmp.Clear();
        }
        else if (c == '\"')
        {
            i++;
            while (str[i] && str[i] != '\"')
            {
                tmp.Append(str[i]);
                i++;
            }
            if (!str[i]) break;
        }
        else
        {
            tmp.Append(c);
        }
    }

    if (!tmp.Empty())
    {
        outArgList.PushBack(MoveTemp(tmp));
    }
}

bool UniversalChessInterface::ExecuteCommand(const char* commandString)
{
    CommandArgs& args = mCommandArgs;
    args.Clear();
    ParseCommandString(commandString, args);

    if (args.Empty())
    {
        printf("Invalid command\n");
        return true;
    }

    const String& command = args[0];

    if (command == "uci")
    {
        printf("id name %s\n", c_EngineName);
        printf("id author %s\n", c_Author);
        printf("option name Hash type spin default %u min 1 max 1048576\n", c_DefaultTTSizeInMB);
        printf("option name MultiPV type spin default 1 min 1 max %u\n", MaxAllowedMoves);
        printf("option name MoveOverhead type spin default %d min 0 max 10000\n", mOptions.moveOverhead);
        printf("option name Threads type spin default 1 min 1 max %u\n", c_MaxNumThreads);
        printf("option name Ponder type check default false\n");
        printf("option name EvalFile type string default %s\n", c_DefaultEvalFile);
        printf("option name EvalRandomization type spin default 0 min 0 max 100\n");
#ifdef USE_SYZYGY_TABLEBASES
        printf("option name SyzygyPath type string default <empty>\n");
        printf("option name SyzygyProbeLimit type spin default 6 min 4 max 7\n");
#endif // USE_SYZYGY_TABLEBASES
#ifdef USE_GAVIOTA_TABLEBASES
        printf("option name GaviotaTbPath type string default <empty>\n");
        printf("option name GaviotaTbCache type spin default %u min 1 max 1048576\n", c_DefaultGaviotaTbCacheInMB);
#endif // USE_GAVIOTA_TABLEBASES
        printf("option name UCI_Chess960 type check default false\n");
        printf("option name UCI_ShowWDL type check default false\n");
        printf("option name UseSAN type check default false\n");
        printf("option name ColorConsoleOutput type check default false\n");
#ifdef ENABLE_TUNING
        for (const TunableParameter& param : g_TunableParameters)
        {
            printf("option name %s type spin default %d min %d max %d\n", param.m_name.CStr(), param.m_value, param.m_min, param.m_max);
        }
#endif // ENABLE_TUNING
        printf("uciok\n");
    }
    else if (command == "isready")
    {
        printf("readyok\n");
    }
    else if (command == "ucinewgame")
    {
        mTranspositionTable.Clear();
        mSearch.Clear();
        mPrevSearchPosition = Position();
        mPrevSearchPvLine.Clear();
    }
    else if (command == "setoption")
    {
        if (args.Size() >= 4 && args[1] == "name" && args[3] == "value")
        {
            const char* value = strstr(commandString, "value");
            value += 5; // skip "value" string
            while (*value && isspace((unsigned char)*value))
            {
                value++;
            }

            Command_Stop();
            Command_SetOption(args[2], value);
        }
        else
        {
            printf("Invalid command\n");
        }
    }
    else if (command == "position")
    {
        Command_Stop();
        Command_Position(args);
    }
    else if (command == "go")
    {
        Command_Stop();
        Command_Go(args);
    }
    else if (command == "ponderhit")
    {
        Command_PonderHit();
    }
    else if (command == "stop")
    {
        Command_Stop();
    }
    else if (command == "quit" || command == "exit")
    {
        Command_Stop();
        return false;
    }
    else if (command == "perft")
    {
        Command_Perft(args);
    }
    else if (command == "print")
    {
        printf("Init:    %s\n", mGame.GetInitialPosition().ToFEN().CStr());
        printf("Moves:   %s\n", mGame.ToPGNMoveList().CStr());
        printf("Current: %s\n%s\n", mGame.GetPosition().ToFEN().CStr(), mGame.ToPGNMoveList().CStr());
        printf("%s\n", mGame.GetPosition().Print().CStr());
    }
    else if (command == "eval")
    {
        if (args.Size() >= 2 && (args[1] == "detail" || args[1] == "detailed"))
        {
            Command_EvalDetailed(args);
        }
        else
        {
            const ScoreType eval = Evaluate(mGame.GetPosition());
            printf("Evaluation: %d\n", (int32_t)eval);
            const uint32_t ply = mGame.GetPosition().GetMoveCount();
            const float w = EvalToWinProbability(eval / 100.0f, ply);
            const float l = EvalToWinProbability(-eval / 100.0f, ply);
            const float d = 1.0f - w - l;
            printf("W: %g, D: %g, L: %g\n", w, d, l);
        }
    }
    else if (command == "scoremoves")
    {
        Command_ScoreMoves();
    }
    else if (command == "threats" && args.Size() >= 2 && args[1] == "nn")
    {
        Command_ThreatFeatures(args);
    }
    else if (command == "threats")
    {
        Threats threats;
        mGame.GetPosition().ComputeThreats(threats);
        const auto printBitboard = [](const char* title, const Bitboard bitboard)
        {
            char buffer[Bitboard::PrintBufferSize];
            bitboard.Print(buffer);
            printf("%s\n%s\n", title, buffer);
        };
        printBitboard("Attacked by pawns", threats.attackedByPawns);
        printBitboard("Attacked by minors", threats.attackedByMinors);
        printBitboard("Attacked by rooks", threats.attackedByRooks);
        printBitboard("All threats:", threats.allThreats);
    }
    else if (command == "ttinfo")
    {
        mTranspositionTable.PrintInfo();
    }
    else if (command == "ttprobe")
    {
        Command_TranspositionTableProbe();
    }
    else if (command == "tbprobe")
    {
        Command_TablebaseProbe();
    }
    else if (command == "cacheprobe")
    {
        Command_NodeCacheProbe();
    }
    else if (command == "playout")
    {
        Command_Stop();
        Command_Playout(args);
    }
    else if (command == "bench" || command == "benchmark")
    {
        // "bench [depth] [parallel]": parallel searches the positions on all hardware threads (used for the PGO profile)
        uint32_t depth = 12;
        bool parallel = false;
        for (uint32_t i = 1; i < args.Size(); ++i)
        {
            if (args[i] == "parallel")
                parallel = true;
            else
                depth = Max(1u, static_cast<uint32_t>(atoi(args[i])));
        }
        Command_Benchmark(depth, parallel);
    }
#ifdef ENABLE_TUNING
    else if (command == "printparams")
    {
        PrintParametersForTuning();
    }
#endif // ENABLE_TUNING
#ifndef CONFIGURATION_FINAL
    else if (command == "moveordererstats")
    {
        mSearch.GetMoveOrderer().DebugPrint();
    }
#endif // CONFIGURATION_FINAL
    else if (command == "help")
    {
        // print all available commands
        printf("Available UCI commands:\n");
        printf(" * uci - print available UCI options list\n");
        printf(" * isready - print 'readyok' when the engine is ready\n");
        printf(" * ucinewgame - prepare for new game by clearing transposition table and search data\n");
        printf(" * setoption name <name> value <value> - set an UCI option\n");
        printf(" * position [startpos | fen <fenstring> ] moves <move1> ... <movei> - set position\n");
        printf(" * go [depth <depth> | movetime <time> | wtime <time> | btime <time> | winc <time> | binc <time> | movestogo <moves> | infinite] - start search\n");
        printf(" * ponderhit - start searching in pondering mode\n");
        printf(" * stop - stop searching\n");
        printf(" * quit|exit - quit the engine\n");
        printf(" * perft <depth> - run perft test on current position\n");
        printf(" * print - print current position\n");
        printf(" * eval [detailed [start|stop|reset]] - evaluate current position;\n");
        printf("       'detailed' prints NNUE accumulator stats for the current position,\n");
        printf("       'detailed start' begins gathering stats over a search ('go'); then 'eval detailed' prints aggregated stats\n");
        printf(" * scoremoves - print all legal moves with their move orderer scores\n");
        printf(" * threats - print squares attacked by the opponent\n");
        printf(" * threats nn [move] - print NNUE threat features of the current position for both perspectives;\n");
        printf("       with a move, print the threat changes it makes and check them against full feature sets\n");
        printf(" * ttinfo - print transposition table info\n");
        printf(" * ttprobe - probe transposition table with current position\n");
        printf(" * tbprobe - probe tablebases with current position\n");
        printf(" * cacheprobe - probe node cache\n");
        printf(" * bench|benchmark - run benchmark\n");
        printf(" * playout nodes <N> [games <M>] - play self-play games from the current position at N nodes per move\n");
        printf("       and report win/draw/loss statistics; runs until 'stop' if no game count is given\n");
    }
    else
    {
        printf("Invalid command\n");
    }

    return true;
}

bool UniversalChessInterface::Command_Position(const CommandArgs& args)
{
    uint32_t extraMovesStart = 0;

    Position pos;

    if (args.Size() >= 2 && args[1] == "startpos")
    {
        pos.FromFEN(Position::InitPositionFEN);

        if (args.Size() >= 4 && args[2] == "moves")
        {
            extraMovesStart = 2;
        }
    }
    else if (args.Size() > 2 && args[1] == "fen")
    {
        uint32_t numFenElements = 0;

        for (uint32_t i = 2; i < args.Size(); ++i)
        {
            if (args[i] == "moves")
            {
                extraMovesStart = i;
                break;
            }
            numFenElements++;
        }

        // [board] [sideToMove] [castling] [enPassant] [halfMoves] [fullmove]
        String fenString;
        for (uint32_t i = 0; i < numFenElements; ++i)
        {
            fenString.Append(args[2 + i]);
            if (i < 5) fenString.Append(' ');
        }

        if (numFenElements < 3)
        {
            printf("Invalid FEN\n");
            return false;
        }

        if (numFenElements < 4)
        {
            fenString.Append("- ");
        }

        if (numFenElements < 5)
        {
            fenString.Append("0 ");
        }

        if (numFenElements < 6)
        {
            fenString.Append("1");
        }

        if (!pos.FromFEN(fenString))
        {
            return false;
        }
    }
    else
    {
        return false;
    }

    Command_Stop();

    mGame.Reset(pos);

    if (extraMovesStart > 0)
    {
        for (uint32_t i = extraMovesStart + 1; i < args.Size(); ++i)
        {
            const Move move = mGame.GetPosition().MoveFromString(args[i]);

            if (!move.IsValid() || !mGame.GetPosition().IsMoveValid(move))
            {
                printf("Invalid move\n");
                return false;
            }

            if (!mGame.DoMove(move))
            {
                printf("Invalid move\n");
                return false;
            }
        }
    }

    return true;
}

bool UniversalChessInterface::Command_Go(const CommandArgs& args)
{
    Command_Stop();

    const TimePoint startTimePoint = TimePoint::GetCurrent();

    bool isInfinite = false;
    bool isPonder = false;
    bool verboseStats = false;
    bool waitForSearch = false;
    uint32_t maxDepth = UINT32_MAX;
    uint64_t maxNodes = UINT64_MAX;
    uint64_t maxNodesSoft = UINT64_MAX;
    int32_t moveTime = INT32_MAX;
    int32_t whiteRemainingTime = INT32_MAX;
    int32_t blacksRemainingTime = INT32_MAX;
    int32_t whiteTimeIncrement = 0;
    int32_t blacksTimeIncrement = 0;
    uint32_t movesToGo = UINT32_MAX;
    uint32_t mateSearchDepth = 0;

    DynArray<Move> excludedMoves;

    for (uint32_t i = 1; i < args.Size(); ++i)
    {
        if (args[i] == "depth" && i + 1 < args.Size())
        {
            maxDepth = atoi(args[i + 1]);
        }
        if (args[i] == "mate" && i + 1 < args.Size())
        {
            mateSearchDepth = atoi(args[i + 1]);
        }
        else if (args[i] == "infinite")
        {
            isInfinite = true;
        }
        else if (args[i] == "ponder")
        {
            isPonder = true;
        }
        else if (args[i] == "wait")
        {
            waitForSearch = true;
        }
        else if (args[i] == "verbosestats")
        {
            verboseStats = true;
        }
        else if (args[i] == "nodes" && i + 1 < args.Size())
        {
            maxNodes = strtoull(args[i + 1], nullptr, 10);
        }
        else if (args[i] == "nodes_soft" && i + 1 < args.Size())
        {
            maxNodesSoft = strtoull(args[i + 1], nullptr, 10);
        }
        else if (args[i] == "movetime" && i + 1 < args.Size())
        {
            moveTime = atoi(args[i + 1]);
        }
        else if (args[i] == "wtime" && i + 1 < args.Size())
        {
            whiteRemainingTime = atoi(args[i + 1]);
        }
        else if (args[i] == "btime" && i + 1 < args.Size())
        {
            blacksRemainingTime = atoi(args[i + 1]);
        }
        else if (args[i] == "winc" && i + 1 < args.Size())
        {
            whiteTimeIncrement = atoi(args[i + 1]);
        }
        else if (args[i] == "binc" && i + 1 < args.Size())
        {
            blacksTimeIncrement = atoi(args[i + 1]);
        }
        else if (args[i] == "searchmoves" && i + 1 < args.Size())
        {
            MoveList legalMoves;
            mGame.GetPosition().GetNumLegalMoves(&legalMoves);
            for (uint32_t j = 0; j < legalMoves.Size(); ++j)
            {
                excludedMoves.PushBack(legalMoves.GetMove(j));
            }

            for (uint32_t j = i + 1; j < args.Size(); ++j)
            {
                const Move move = mGame.GetPosition().MoveFromString(args[j]);
                if (move.IsValid())
                {
                    for (uint32_t k = excludedMoves.Size(); k-- > 0; )
                    {
                        if (excludedMoves[k] == move) excludedMoves.Erase(k);
                    }
                }
                else
                {
                    printf("Invalid move: %s\n", args[j].CStr());
                    return false;
                }
            }
        }
        else if (args[i] == "excludemoves" && i + 1 < args.Size())
        {
            // exclude moves from search
            for (uint32_t j = i + 1; j < args.Size(); ++j)
            {
                const Move move = mGame.GetPosition().MoveFromString(args[j]);
                if (move.IsValid())
                {
                    excludedMoves.PushBack(move);
                }
                else
                {
                    printf("Invalid move: %s\n", args[j].CStr());
                    return false;
                }
            }
        }
        else if (args[i] == "movestogo" && i + 1 < args.Size())
        {
            movesToGo = atoi(args[i + 1]);
        }
    }

    ASSERT(!mSearchCtx);
    mSearchCtx = new SearchTaskContext(mTranspositionTable);

    mSearchCtx->searchParam.limits.startTimePoint = startTimePoint;

    // calculate time for move based on total remaining time and other heuristics
    {

        TimeManagerInitData data;
        data.moveTime = moveTime;
        data.remainingTime = mGame.GetSideToMove() == White ? whiteRemainingTime : blacksRemainingTime;
        data.timeIncrement = mGame.GetSideToMove() == White ? whiteTimeIncrement : blacksTimeIncrement;
        data.theirRemainingTime = mGame.GetSideToMove() == White ? blacksRemainingTime : whiteRemainingTime;
        data.theirTimeIncrement = mGame.GetSideToMove() == White ? blacksTimeIncrement : whiteTimeIncrement;
        data.movesToGo = movesToGo;
        data.moveOverhead = mOptions.moveOverhead;

        // check if opponent played a move predicted by the previous search
        if (mPrevSearchPvLine.Size() >= 2)
        {
            Position pos = mPrevSearchPosition;
            if (pos.DoMove(mPrevSearchPvLine[0]))
                if (pos.DoMove(mPrevSearchPvLine[1]))
                    data.previousSearchHint = (mGame.GetPosition() == pos) ? PreviousSearchHint::Hit : PreviousSearchHint::Miss;
        }

        InitTimeManager(mGame, data, mSearchCtx->searchParam.limits);
    }

    if (mateSearchDepth > 0)
    {
        // mate depth is in moves, not plies
        maxDepth = 2 * mateSearchDepth;
    }

    // TODO
    // Instead of pondering on suggested move, maybe undo last move and ponder on opponent's position instead.
    // This way we can consider all possible opponent's replies, not just focus on predicted one... UCI is lame...
    mSearchCtx->searchParam.isPonder = isPonder;
    mSearchCtx->startedAsPondering = isPonder;

    mSearchCtx->searchParam.limits.maxDepth = (uint8_t)Min<uint32_t>(maxDepth, UINT8_MAX);
    mSearchCtx->searchParam.limits.maxNodes = maxNodes;
    mSearchCtx->searchParam.limits.maxNodesSoft = maxNodesSoft;
    mSearchCtx->searchParam.limits.mateSearch = mateSearchDepth > 0;
    mSearchCtx->searchParam.limits.isInfinite = isInfinite && !isPonder;
    mSearchCtx->searchParam.numPvLines = mOptions.multiPV;
    mSearchCtx->searchParam.numThreads = mOptions.threads;
    mSearchCtx->searchParam.evalRandomization = mOptions.evalRandomization;
    mSearchCtx->searchParam.excludedMoves = MoveTemp(excludedMoves);
    mSearchCtx->searchParam.verboseStats = verboseStats;
    mSearchCtx->searchParam.moveNotation = mOptions.useStandardAlgebraicNotation ? MoveNotation::SAN : MoveNotation::LAN;
    mSearchCtx->searchParam.colorConsoleOutput = mOptions.colorConsoleOutput;
    mSearchCtx->searchParam.showWDL = mOptions.showWDL;

    {
        ScopedLock lock(mSearchThread->mutex);
        mNewSearchContext = mSearchCtx;
        mSearchThread->newSearchConditionVariable.NotifyOne();
    }

    // make sure search thread actually started running before exiting from this function
    while (!mSearchCtx->searchStarted.load(std::memory_order_acquire))
        ;

    if (waitForSearch)
    {
        mSearchCtx->waitable.Wait();
    }

    return true;
}

void UniversalChessInterface::StopSearchThread()
{
    {
        ScopedLock lock(mSearchThread->mutex);
        mStopSearchThread = true;
        mSearchThread->newSearchConditionVariable.NotifyOne();
    }
    mSearchThread->thread.Join();
}

void UniversalChessInterface::SearchThreadEntryFunc()
{
    numa::PinCurrentThreadToNumaNode(0);

    for (;;)
    {
        {
            // wait for a new search or a request to stop the thread
            ScopedLock lock(mSearchThread->mutex);
            while (!mNewSearchContext && !mStopSearchThread)
            {
                mSearchThread->newSearchConditionVariable.Wait(mSearchThread->mutex);
            }
            mNewSearchContext = nullptr;
        }

        if (mStopSearchThread)
        {
            return;
        }

        DoSearch();
    }
}

#ifdef NN_ACCUMULATOR_STATS
static void PrintNNEvaluatorStats()
{
    uint64_t numUpdates = 0, numRefreshes = 0;
    NNEvaluator::GetStats(numUpdates, numRefreshes);
    printf("NN accumulator updates: %" PRIu64 "\n", numUpdates);
    printf("NN accumulator refreshes: %" PRIu64 "\n", numRefreshes);

    uint64_t numThreatPlies = 0, numThreatWalks = 0, numThreatRefreshes = 0;
    NNEvaluator::GetThreatStats(numThreatPlies, numThreatWalks, numThreatRefreshes);
    printf("NN threat accumulator plies updated: %" PRIu64 " in %" PRIu64 " walks\n", numThreatPlies, numThreatWalks);
    printf("NN threat accumulator rebuilds: %" PRIu64 "\n", numThreatRefreshes);
}
#endif // NN_ACCUMULATOR_STATS

void UniversalChessInterface::DoSearch()
{
    mSearchCtx->searchParam.stopSearch = false;
    mSearchCtx->searchStarted.store(true, std::memory_order_release);

    mTranspositionTable.NextGeneration();
    mSearch.DoSearch(mGame, mSearchCtx->searchParam, mSearchCtx->searchResult);

    // make sure we're not pondering (search was either stopped or 'ponderhit' was called)
    while (mSearchCtx->searchParam.isPonder.load(std::memory_order_acquire))
        ;

    // report best move
    {
        Move bestMove = Move::Invalid();
        if (!mSearchCtx->searchResult.Empty())
        {
            const auto& bestLine = mSearchCtx->searchResult[0].moves;
            const MoveNotation notation = mOptions.useStandardAlgebraicNotation ? MoveNotation::SAN : MoveNotation::LAN;

            if (!bestLine.Empty())
            {
                bestMove = bestLine[0];

                printf("bestmove %s", mGame.GetPosition().MoveToString(bestMove, notation).CStr());

                if (bestLine.Size() > 1)
                {
                    Position posAfterBestMove = mGame.GetPosition();
                    posAfterBestMove.DoMove(bestMove);
                    printf(" ponder %s", posAfterBestMove.MoveToString(bestLine[1], notation).CStr());
                }
            }
        }

        if (mSearchCtx->searchParam.verboseStats)
        {
            const float elapsedTime = (TimePoint::GetCurrent() - mSearchCtx->searchParam.limits.startTimePoint).ToSeconds();
            printf("\ninfo string total time %g seconds", elapsedTime);
        }

        if (!bestMove.IsValid()) // null move
        {
            printf("bestmove 0000");
        }

        printf("\n");
        fflush(stdout);

#ifdef NN_ACCUMULATOR_STATS
        PrintNNEvaluatorStats();
#endif // NN_ACCUMULATOR_STATS
    }

    // remember search result
    mPrevSearchPosition = mGame.GetPosition();
    if (!mSearchCtx->searchResult.Empty())
        mPrevSearchPvLine = MoveTemp(mSearchCtx->searchResult[0].moves);
    else
        mPrevSearchPvLine.Clear();
    
    mSearchCtx->waitable.OnFinished();
}

bool UniversalChessInterface::Command_Stop()
{
    if (mPlayout)
    {
        mPlayout->Stop();
        delete mPlayout;
        mPlayout = nullptr;
    }

    if (mSearchCtx)
    {
        // wait for previous search to complete
        mSearchCtx->searchParam.stopSearch = true;
        mSearchCtx->searchParam.isPonder = false;
        mSearchCtx->waitable.Wait();
    }

    delete mSearchCtx;
    mSearchCtx = nullptr;

    return true;
}

bool UniversalChessInterface::Command_PonderHit()
{
    if (mSearchCtx)
    {
        mSearchCtx->ponderHit = true;
        mSearchCtx->searchParam.isPonder.store(false, std::memory_order_release);
    }

    return true;
}

bool UniversalChessInterface::Command_Perft(const CommandArgs& args)
{
    if (args.Size() != 2)
    {
        printf("Invalid perft arguments\n");
        return false;
    }

    uint32_t maxDepth = atoi(args[1]);

    mGame.GetPosition().Perft(maxDepth, true);

    return true;
}

static String ToLower(const char* str)
{
    String result;
    for (; *str; ++str)
    {
        char c = *str;
        if (c <= 'Z' && c >= 'A')
        {
            c = (c - ('Z' - 'z'));
        }
        result.Append(c);
    }
    return result;
}

static bool ParseBool(const String& str, bool& outValue)
{
    if (str == "true" || str == "1")
    {
        outValue = true;
        return true;
    }
    else if (str == "false" || str == "0")
    {
        outValue = false;
        return true;
    }
    return false;
}

bool UniversalChessInterface::Command_SetOption(const String& name, const char* value)
{
    const String lowerCaseName = ToLower(name);
    const String lowerCaseValue = ToLower(value);

    if (lowerCaseName == "multipv")
    {
        mOptions.multiPV = Clamp((uint32_t)atoi(value), 1u, MaxAllowedMoves);
    }
    else if (lowerCaseName == "threads")
    {
        uint32_t newNumThreads = atoi(value);
        newNumThreads = Max(1u, Min(c_MaxNumThreads, newNumThreads));

        if (mOptions.threads != newNumThreads)
        {
            mSearch.StopWorkerThreads();
            mOptions.threads = newNumThreads;
            TranspositionTable::NumInitThreads = newNumThreads;
        }
    }
    else if (lowerCaseName == "moveoverhead")
    {
        mOptions.moveOverhead = Clamp(atoi(value), 0, 10000);
    }
    else if (lowerCaseName == "evalrandomization")
    {
        mOptions.evalRandomization = Clamp(atoi(value), 0, 100);
    }
    else if (lowerCaseName == "hash" || lowerCaseName == "hashsize")
    {
        size_t hashSize = 1024 * 1024 * static_cast<size_t>(Max(1, atoi(value)));
        mTranspositionTable.Resize(hashSize);
    }
    else if (lowerCaseName == "usesan" || lowerCaseName == "usestandardalgebraicnotation")
    {
        if (!ParseBool(lowerCaseValue, mOptions.useStandardAlgebraicNotation))
        {
            printf("Invalid value\n");
            return false;
        }
    }
    else if (lowerCaseName == "uci_chess960")
    {
        if (!ParseBool(lowerCaseValue, Position::s_enableChess960))
        {
            printf("Invalid value\n");
            return false;
        }
    }
    else if (lowerCaseName == "uci_showwdl")
    {
        if (!ParseBool(lowerCaseValue, mOptions.showWDL))
        {
            printf("Invalid value\n");
            return false;
        }
    }
#ifdef USE_SYZYGY_TABLEBASES
    else if (lowerCaseName == "syzygypath")
    {
        LoadSyzygyTablebase(value);
    }
    else if (lowerCaseName == "syzygyprobelimit")
    {
        g_syzygyProbeLimit = Clamp(atoi(value), 4, 7);
    }
#endif // USE_SYZYGY_TABLEBASES
#ifdef USE_GAVIOTA_TABLEBASES
    else if (lowerCaseName == "gaviotatbpath")
    {
        LoadGaviotaTablebase(value);
    }
    else if (lowerCaseName == "gaviotatbcache")
    {
        const size_t cacheSize = 1024 * 1024 * static_cast<size_t>(Max(1, atoi(value)));
        SetGaviotaCacheSize(cacheSize);
    }
#endif // USE_GAVIOTA_TABLEBASES
    else if (lowerCaseName == "evalfile")
    {
        LoadMainNeuralNetwork(value);
    }
    else if (lowerCaseName == "ponder")
    {
        // nothing special here
    }
    else if (lowerCaseName == "colorconsoleoutput")
    {
        if (!ParseBool(lowerCaseValue, mOptions.colorConsoleOutput))
        {
            printf("Invalid value\n");
            return false;
        }
    }
    else
    {
#ifdef ENABLE_TUNING
        for (const TunableParameter& param : g_TunableParameters)
        {
            if (strcmp(name, param.m_name) == 0)
            {
                param.m_value = Clamp(atoi(value), param.m_min, param.m_max);
                return true;
            }
        }
#endif // ENABLE_TUNING

        printf("Invalid option: %s\n", name.CStr());
        return false;
    }

    return true;
}

bool UniversalChessInterface::Command_TranspositionTableProbe()
{
    TTEntry ttEntry;

    printf("Hash:       %" PRIu64 "\n", mGame.GetPosition().GetHash());
    printf("PawnHash:   %" PRIu64 "\n", mGame.GetPosition().GetPawnsHash());
    printf("Non-Pawn Hash (Whites): %u\n", mGame.GetPosition().GetNonPawnsHash(White));
    printf("Non-Pawn Hash (Blacks): %u\n", mGame.GetPosition().GetNonPawnsHash(Black));

    if (mTranspositionTable.Read(mGame.GetPosition(), ttEntry))
    {
        const char* boundsStr =
            ttEntry.bounds == TTEntry::Bounds::Exact ? "exact" :
            ttEntry.bounds == TTEntry::Bounds::Upper ? "upper" :
            ttEntry.bounds == TTEntry::Bounds::Lower ? "lower" :
            "invalid";

        printf("Score:      %d\n", (int32_t)ttEntry.score);
        printf("StaticEval: %d\n", (int32_t)ttEntry.staticEval);
        printf("Depth:      %u\n", (uint32_t)ttEntry.depth);
        printf("Bounds:     %s\n", boundsStr);
        printf("Generation: %u\n", (uint32_t)ttEntry.generation);
        printf("Moves:      %s\n", ttEntry.move.ToString().CStr());
    }
    else
    {
        printf("(no entry found)\n");
    }

    return true;
}

bool UniversalChessInterface::Command_TablebaseProbe()
{
    {
        Move tbMove;
        int32_t wdl = 0;
        uint32_t dtz = 0;
        if (ProbeSyzygy_Root(mGame.GetPosition(), tbMove, &dtz, &wdl))
        {
            printf("Syzygy tablebase entry found!\n");
            printf("Score:            %d\n", wdl);
            printf("Distance to zero: %u\n", dtz);
            printf("Move:             %s\n", tbMove.ToString().CStr());
        }
        else if (ProbeSyzygy_WDL(mGame.GetPosition(), &wdl))
        {
            printf("Syzygy tablebase entry found!\n");
            printf("Score: %d\n", wdl);
        }
    }

    {
        int32_t wdl = 0;
        uint32_t dtm = 0;
        if (ProbeGaviota(mGame.GetPosition(), &dtm, &wdl))
        {
            printf("Gaviota tablebase entry found!\n");
            printf("Score:            %d\n", wdl);
            printf("Distance to mate: %u\n", dtm);
        }
    }

    return true;
}

bool UniversalChessInterface::Command_NodeCacheProbe()
{
    const NodeCacheEntry* entry = mSearch.GetNodeCache().TryGetEntry(mGame.GetPosition());

    if (entry)
    {
        printf("Node Cache entry found!\n");
        entry->PrintMoves();
    }
    else
    {
        printf("Node Cache not found\n");
    }

    return true;
}

bool UniversalChessInterface::Command_ScoreMoves()
{
    Threats threats;
    mGame.GetPosition().ComputeThreats(threats);

    MoveList moves;
    GenerateMoveList(mGame.GetPosition(), threats.allThreats, moves);

    NodeInfo nodeInfo;
    nodeInfo.position = mGame.GetPosition();
    mGame.GetPosition().ComputeThreats(nodeInfo.threats);

    const NodeCacheEntry* nodeCacheEntry = mSearch.GetNodeCache().TryGetEntry(mGame.GetPosition());

    mSearch.GetMoveOrderer().ScoreMoves(nodeInfo, moves, true, nodeCacheEntry);

    moves.Sort();
    PrintMoveList(mGame.GetPosition(), moves);

    return true;
}

// prints a threat as e.g. "wN f3 -> bP e5", a pawn pair as "wP e4 -- bP e5"
static void PrintThreat(const ThreatRecord& record, bool isPawnPair)
{
    const auto pieceName = [](const uint8_t code, char* outName)
    {
        outName[0] = (code >> 3) == White ? 'w' : 'b';
        outName[1] = PieceToChar(static_cast<Piece>(code & 7));
        outName[2] = 0;
    };

    char attacker[3];
    char victim[3];
    pieceName(record.attacker, attacker);
    pieceName(record.victim, victim);
    printf("%s %s %s %s %s", attacker, Square((uint32_t)record.from).ToString().CStr(), isPawnPair ? "--" : "->", victim, Square((uint32_t)record.to).ToString().CStr());
}

static void PrintSortedFeatures(const char* title, uint16_t* features, uint32_t numFeatures)
{
    Sort(features, features + numFeatures, [](const uint16_t a, const uint16_t b) { return a < b; });
    printf("  %s (%u):", title, numFeatures);
    for (uint32_t i = 0; i < numFeatures; ++i)
        printf(" %u", (uint32_t)features[i]);
    printf("\n");
}

bool UniversalChessInterface::Command_ThreatFeatures(const CommandArgs& args)
{
    const Position& pos = mGame.GetPosition();

    if (args.Size() < 3)
    {
        ThreatRecord records[nn::MaxThreatRecords];
        const uint32_t numRecords = GetThreatRecords(pos, records);
        ThreatRecord pairs[nn::MaxPawnPairRecords];
        const uint32_t numPairs = GetPawnPairRecords(pos, pairs);

        for (Color perspective = 0; perspective < 2; ++perspective)
        {
            const ThreatOrientation orientation = GetThreatOrientation(pos, perspective);

            struct Feature
            {
                uint32_t index;
                const ThreatRecord* record;
            };

            Feature features[nn::MaxThreatFeatures];
            uint32_t numFeatures = 0;
            for (uint32_t i = 0; i < numRecords; ++i)
            {
                const uint32_t index = GetThreatFeatureIndex(records[i], orientation);
                if (index < nn::NumThreatInputs)
                    features[numFeatures++] = { index, &records[i] };
            }
            for (uint32_t i = 0; i < numPairs; ++i)
                features[numFeatures++] = { GetPawnPairFeatureIndex(pairs[i], orientation), &pairs[i] };
            Sort(features, features + numFeatures, [](const Feature& a, const Feature& b) { return a.index < b.index; });

            printf("%s perspective (king %s, %s): %u threat features (%u pawn pairs)\n",
                perspective == White ? "White" : "Black",
                pos.GetSide(perspective).GetKingSquare().ToString().CStr(),
                IsThreatMirrored(pos, perspective) ? "mirrored" : "not mirrored",
                numFeatures, numPairs);

            for (uint32_t i = 0; i < numFeatures; ++i)
            {
                printf("  %5u  ", features[i].index);
                PrintThreat(*features[i].record, features[i].index >= nn::NumThreatFeatures);
                printf("\n");
            }
        }

        return true;
    }

    const Move move = pos.MoveFromString(args[2]);
    Position child = pos;
    if (!move.IsValid() || !pos.IsMoveValid(move) || !child.DoMove(move))
    {
        printf("Invalid move\n");
        return false;
    }

    ThreatDeltas deltas;
    GetThreatDeltas(pos, child, deltas);

    const auto printRecords = [](const char* title, const ThreatRecord* records, uint32_t numRecords, bool arePawnPairs)
    {
        printf("%s (%u):\n", title, numRecords);
        for (uint32_t i = 0; i < numRecords; ++i)
        {
            printf("  ");
            PrintThreat(records[i], arePawnPairs);
            printf("\n");
        }
    };
    printRecords("Removed threats", deltas.removed, deltas.numRemoved, false);
    printRecords("Added threats", deltas.added, deltas.numAdded, false);
    printRecords("Removed pawn pairs", deltas.removedPairs, deltas.numRemovedPairs, true);
    printRecords("Added pawn pairs", deltas.addedPairs, deltas.numAddedPairs, true);

    for (Color perspective = 0; perspective < 2; ++perspective)
    {
        const char* name = perspective == White ? "White" : "Black";

        if (IsThreatMirrored(pos, perspective) != IsThreatMirrored(child, perspective))
        {
            printf("%s perspective: king crosses the d/e line, all threat features are refreshed\n", name);
            continue;
        }

        const ThreatOrientation orientation = GetThreatOrientation(child, perspective);
        uint16_t removed[nn::MaxChangedThreatFeatures];
        uint16_t added[nn::MaxChangedThreatFeatures];
        uint32_t numRemoved = ThreatRecordsToFeatures(deltas.removed, deltas.numRemoved, orientation, removed);
        uint32_t numAdded = ThreatRecordsToFeatures(deltas.added, deltas.numAdded, orientation, added);
        AppendPawnPairFeatures(deltas.removedPairs, deltas.numRemovedPairs, orientation, removed, numRemoved);
        AppendPawnPairFeatures(deltas.addedPairs, deltas.numAddedPairs, orientation, added, numAdded);

        printf("%s perspective: %s\n", name, ValidateThreatDeltas(pos, child, perspective) ? "match" : "MISMATCH");
        PrintSortedFeatures("removed features", removed, numRemoved);
        PrintSortedFeatures("added features", added, numAdded);
    }

    return true;
}

// print the full detailed NNUE evaluation for a single position
static void PrintSinglePositionDetailedEval(const Position& pos, bool color)
{
    NNEvaluationTrace trace;
    NNEvaluator::Trace(*g_mainNeuralNetwork, pos, trace);

    const char* satOn = color ? "\033[91m" : "";   // bright red
    const char* satOff = color ? "\033[0m" : "";

    constexpr uint32_t columns = 16;
    constexpr uint32_t rows = nn::AccumulatorSize / columns;
    const char* perspectiveName[2] = { "side to move", "opponent" };

    // raw pre-activation accumulator values
    for (uint32_t p = 0; p < 2; ++p)
    {
        printf("\nRaw accumulator values (pre-activation) - perspective %u (%s):\n", p, perspectiveName[p]);
        const int16_t* vals = trace.rawAccumulator[p];
        for (uint32_t r = 0; r < rows; ++r)
        {
            char line[512];
            int off = snprintf(line, sizeof(line), "[%4u] ", r * columns);
            for (uint32_t c = 0; c < columns; ++c)
                off += snprintf(line + off, sizeof(line) - off, "%6d ", (int)vals[r * columns + c]);
            printf("%s\n", line);
        }
    }

    // post-activation values (clamped to [0,255]); zeros blanked, saturated highlighted
    for (uint32_t p = 0; p < 2; ++p)
    {
        printf("\nPost-activation values (clamp[0,255]; '.' = 0, %sred%s = saturated 255) - perspective %u (%s):\n",
            satOn, satOff, p, perspectiveName[p]);
        const int16_t* vals = trace.rawAccumulator[p];
        for (uint32_t r = 0; r < rows; ++r)
        {
            String line;
            char buf[64];
            snprintf(buf, sizeof(buf), "[%4u] ", r * columns);
            line.Append(buf);
            for (uint32_t c = 0; c < columns; ++c)
            {
                const int act = Clamp<int>(vals[r * columns + c], 0, nn::ActivationRangeScaling);
                if (act == 0)
                {
                    line.Append("     . ");
                }
                else
                {
                    snprintf(buf, sizeof(buf), "%6d ", act);
                    if (act >= nn::ActivationRangeScaling) { line.Append(satOn); line.Append(buf); line.Append(satOff); }
                    else { line.Append(buf); }
                }
            }
            printf("%s\n", line.CStr());
        }
    }

    // statistics
    printf("\nStatistics:\n");
    double totalActSum = 0.0;
    uint32_t totalNonAct = 0, totalSat = 0;
    for (uint32_t p = 0; p < 2; ++p)
    {
        const int16_t* vals = trace.rawAccumulator[p];
        uint32_t nonAct = 0, sat = 0;
        double sum = 0.0;
        for (uint32_t i = 0; i < nn::AccumulatorSize; ++i)
        {
            sum += Clamp<int>(vals[i], 0, nn::ActivationRangeScaling);
            if (vals[i] <= 0) nonAct++;
            if (vals[i] >= nn::ActivationRangeScaling) sat++;
        }
        totalNonAct += nonAct; totalSat += sat; totalActSum += sum;
        char buf[256];
        snprintf(buf, sizeof(buf),
            "  perspective %u: non-activated (<=0): %4u (%5.1f%%), saturated (>=255): %4u (%5.1f%%), mean activation: %6.2f\n",
            p, nonAct, 100.0 * nonAct / nn::AccumulatorSize, sat, 100.0 * sat / nn::AccumulatorSize, sum / nn::AccumulatorSize);
        printf("%s", buf);
    }
    {
        const uint32_t total = 2 * nn::AccumulatorSize;
        char buf[256];
        snprintf(buf, sizeof(buf),
            "  combined:      non-activated (<=0): %4u (%5.1f%%), saturated (>=255): %4u (%5.1f%%), mean activation: %6.2f\n",
            totalNonAct, 100.0 * totalNonAct / total, totalSat, 100.0 * totalSat / total, totalActSum / total);
        printf("%s", buf);
    }

    // output buckets (last layer evaluated for every variant)
    const int32_t cpDivisor = nn::OutputScale * nn::WeightScale / c_nnOutputToCentiPawns;
    printf("\nOutput buckets (last layer evaluated for every variant):\n");
    for (uint32_t v = 0; v < nn::NumVariants; ++v)
    {
        const int32_t internal = trace.bucketOutput[v];
        char buf[160];
        snprintf(buf, sizeof(buf), "  bucket %u: internal = %9d, eval = %+5d cp%s\n",
            v, internal, internal / cpDivisor, v == trace.selectedVariant ? "   <-- selected" : "");
        printf("%s", buf);
    }
    printf("  (eval is side-to-move relative, raw NN output before game-phase scaling)\n");

    // per-piece saliency map (NNUE derived piece values)
    printf("\nNNUE derived piece values (eval delta in pawns when each piece is removed, White's perspective):\n");
    const ScoreType baseEvalStm = Evaluate(pos);
    const int32_t baseEvalWhite = (pos.GetSideToMove() == White) ? baseEvalStm : -baseEvalStm;

    const char* border = "  +-------+-------+-------+-------+-------+-------+-------+-------+\n";
    for (int rank = 7; rank >= 0; --rank)
    {
        printf("%s", border);
        char l1[128], l2[128];
        int o1 = snprintf(l1, sizeof(l1), "%d |", rank + 1); // piece line carries the rank label
        int o2 = snprintf(l2, sizeof(l2), "  |");            // value line
        for (int file = 0; file < 8; ++file)
        {
            const Square sq(static_cast<uint8_t>(file), static_cast<uint8_t>(rank));
            Piece piece = pos.Whites().GetPieceAtSquare(sq);
            Color pieceColor = White;
            if (piece == Piece::None) { piece = pos.Blacks().GetPieceAtSquare(sq); pieceColor = Black; }

            if (piece == Piece::None)
            {
                o1 += snprintf(l1 + o1, sizeof(l1) - o1, "       |");
                o2 += snprintf(l2 + o2, sizeof(l2) - o2, "       |");
            }
            else
            {
                o1 += snprintf(l1 + o1, sizeof(l1) - o1, "   %c   |", PieceToChar(piece, pieceColor == White));
                if (piece == Piece::King)
                {
                    o2 += snprintf(l2 + o2, sizeof(l2) - o2, "       |"); // king can't be removed
                }
                else
                {
                    Position modified = pos;
                    modified.RemovePiece(sq, piece, pieceColor);
                    const ScoreType e = Evaluate(modified);
                    const int32_t eWhite = (pos.GetSideToMove() == White) ? e : -e;
                    o2 += snprintf(l2 + o2, sizeof(l2) - o2, "%+6.2f |", (baseEvalWhite - eWhite) / 100.0);
                }
            }
        }
        printf("%s\n%s\n", l1, l2);
    }
    printf("%s", border);
    {
        String header = "  ";
        for (int file = 0; file < 8; ++file) { char b[16]; snprintf(b, sizeof(b), "    %c   ", 'a' + file); header.Append(b); }
        printf("%s\n", header.CStr());
    }
    printf("  base eval (White's perspective): %d cp\n", baseEvalWhite);
    printf("  (positive value = the piece favors White; removing it lowers White's eval)\n");
}

// print aggregated NNUE accumulator statistics collected over a search
static void PrintAggregatedNNStats(bool color)
{
    NNAccumulatorStats stats;
    DynArray<uint64_t> perThreadPositions;
    NNEvaluator::GetMergedStats(stats, &perThreadPositions);

    if (stats.numPositions == 0)
    {
        printf("No positions collected yet. Use 'eval detailed start', run 'go', then 'eval detailed'.\n");
        return;
    }

    const char* satOn = color ? "\033[91m" : "";   // bright red
    const char* satOff = color ? "\033[0m" : "";
    const double N = (double)stats.numPositions;

    constexpr uint32_t columns = 16;
    constexpr uint32_t rows = nn::AccumulatorSize / columns;
    const char* perspectiveName[2] = { "side to move", "opponent" };

    printf("\nAggregated NNUE accumulator statistics over %" PRIu64 " evaluated positions.\n", (uint64_t)stats.numPositions);

    // per-neuron activation frequency grid
    for (uint32_t p = 0; p < 2; ++p)
    {
        printf("\nActivation frequency %% (value > 0; '.' = never, %sred%s = saturated in >=50%% of positions) - perspective %u (%s):\n",
            satOn, satOff, p, perspectiveName[p]);
        for (uint32_t r = 0; r < rows; ++r)
        {
            String line;
            char buf[64];
            snprintf(buf, sizeof(buf), "[%4u] ", r * columns);
            line.Append(buf);
            for (uint32_t c = 0; c < columns; ++c)
            {
                const uint32_t i = r * columns + c;
                if (stats.activationCount[p][i] == 0)
                {
                    line.Append("     . ");
                }
                else
                {
                    snprintf(buf, sizeof(buf), "%6.1f ", 100.0 * stats.activationCount[p][i] / N);
                    if (100.0 * stats.saturationCount[p][i] / N >= 50.0) { line.Append(satOn); line.Append(buf); line.Append(satOff); }
                    else { line.Append(buf); }
                }
            }
            printf("%s\n", line.CStr());
        }
    }

    // collect per-neuron references for ranking / outliers
    struct NeuronRef { uint32_t p, i; uint64_t act, sat; };
    DynArray<NeuronRef> neurons;
    neurons.Reserve(2 * nn::AccumulatorSize);
    uint64_t totalAct = 0, totalSat = 0;
    double totalSum = 0.0;
    uint32_t deadCount = 0, alwaysSatCount = 0;
    for (uint32_t p = 0; p < 2; ++p)
    {
        for (uint32_t i = 0; i < nn::AccumulatorSize; ++i)
        {
            const uint64_t a = stats.activationCount[p][i];
            const uint64_t s = stats.saturationCount[p][i];
            neurons.PushBack({ p, i, a, s });
            totalAct += a;
            totalSat += s;
            totalSum += (double)stats.sumActivation[p][i];
            if (a == 0) deadCount++;
            if (s == stats.numPositions) alwaysSatCount++;
        }
    }

    // global summary
    const double totalObs = N * 2.0 * nn::AccumulatorSize;
    printf("\nGlobal summary:\n");
    {
        char buf[256];
        snprintf(buf, sizeof(buf), "  positions evaluated: %llu\n", (unsigned long long)stats.numPositions);
        printf("%s", buf);
        snprintf(buf, sizeof(buf), "  mean non-activated (<=0): %5.1f%%, mean saturated (>=255): %5.1f%%, mean activation: %6.2f\n",
            100.0 * (1.0 - (double)totalAct / totalObs), 100.0 * (double)totalSat / totalObs, totalSum / totalObs);
        printf("%s", buf);
        snprintf(buf, sizeof(buf), "  dead neurons (never activated): %u / %u, always-saturated neurons: %u / %u\n",
            deadCount, 2 * nn::AccumulatorSize, alwaysSatCount, 2 * nn::AccumulatorSize);
        printf("%s", buf);
    }
    if (perThreadPositions.Size() > 1)
    {
        printf("  per-thread positions:");
        for (uint32_t t = 0; t < perThreadPositions.Size(); ++t)
        {
            printf(" [%u]=%" PRIu64, t, perThreadPositions[t]);
        }
        printf("\n");
    }

    // top-N and outliers
    const uint32_t topN = 16;
    const auto neuronLine = [&](const NeuronRef& n)
    {
        char buf[128];
        snprintf(buf, sizeof(buf), "    p%u[%4u]: activated %6.2f%%, saturated %6.2f%%, mean act %6.1f\n",
            n.p, n.i, 100.0 * n.act / N, 100.0 * n.sat / N, (double)stats.sumActivation[n.p][n.i] / N);
        printf("%s", buf);
    };

    Sort(neurons.begin(), neurons.end(), [](const NeuronRef& a, const NeuronRef& b) { return a.act > b.act; });
    printf("\nMost frequently activated neurons:\n");
    for (uint32_t k = 0; k < topN; ++k) neuronLine(neurons[k]);
    printf("Least frequently activated neurons:\n");
    for (uint32_t k = 0; k < topN; ++k) neuronLine(neurons[neurons.Size() - 1 - k]);

    Sort(neurons.begin(), neurons.end(), [](const NeuronRef& a, const NeuronRef& b) { return a.sat > b.sat; });
    printf("Most frequently saturated neurons:\n");
    for (uint32_t k = 0; k < topN; ++k) neuronLine(neurons[k]);

    // output bucket usage
    printf("\nOutput bucket usage:\n");
    for (uint32_t v = 0; v < nn::NumVariants; ++v)
    {
        char buf[96];
        snprintf(buf, sizeof(buf), "  bucket %u: %12llu  (%5.1f%%)\n",
            v, (unsigned long long)stats.bucketUsage[v], 100.0 * stats.bucketUsage[v] / N);
        printf("%s", buf);
    }
}

bool UniversalChessInterface::Command_EvalDetailed(const CommandArgs& args)
{
    const String sub = args.Size() >= 3 ? ToLower(args[2]) : String();

    if (sub == "start")
    {
        NNEvaluator::ResetStatsCollection();
        NNEvaluator::SetStatsCollectionEnabled(true);
        printf("NNUE accumulator statistics collection started. Run 'go', then 'eval detailed' to print aggregated stats.\n");
        return true;
    }
    if (sub == "stop")
    {
        NNEvaluator::SetStatsCollectionEnabled(false);
        NNEvaluator::ResetStatsCollection();
        printf("NNUE accumulator statistics collection stopped and cleared.\n");
        return true;
    }
    if (sub == "reset")
    {
        NNEvaluator::ResetStatsCollection();
        printf("NNUE accumulator statistics cleared.\n");
        return true;
    }

    if (!g_mainNeuralNetwork)
    {
        printf("No neural network loaded\n");
        return true;
    }

    // while collection is enabled, print aggregated search stats; otherwise the single-position detail
    if (NNEvaluator::IsStatsCollectionEnabled())
        PrintAggregatedNNStats(mOptions.colorConsoleOutput);
    else
        PrintSinglePositionDetailedEval(mGame.GetPosition(), mOptions.colorConsoleOutput);

    return true;
}

bool UniversalChessInterface::Command_Benchmark(uint32_t depth, bool parallel)
{
    const char* testPositions[] =
    {
        "1brr2k1/1p3p2/p7/P2N2p1/1P2p2p/2P1P2P/1Q2KPq1/R2R4 w - - 0 32",
        "1k2r3/1p2r2q/2b2b2/1pPpNp2/pP1P1Ppn/P2QP1Bp/7P/K1R1N1R1 w - - 10 35",
        "1k6/1pp1r2p/1n6/p1b1PQ2/P1P5/1q3NP1/3B2KP/4R3 w - - 1 36",
        "1k6/5R2/1pn1q1p1/2p3p1/3p4/1P1P1Q2/1KP2P2/8 w - - 6 33",
        "1kr5/1pp4R/3bNq2/3P4/1r4pP/6P1/2Q2PK1/3R4 w - - 13 39",
        "1r1qkbnr/2pppppp/pp6/8/P1PP4/N6N/1P1PBPbP/R1BQK2R w KQk - 0 3",
        "1r4k1/1b1np2p/p1q1pbp1/R1Pr4/2QB4/2P2N2/4BPPP/1R4K1 w - - 11 23",
        "1r4k1/1pNb1p1p/5b2/2pBnp2/p1P2p2/2P5/PP1R2PP/3R2K1 w - - 0 22",
        "1r4k1/1q4p1/3rpb1p/p1p1Np1b/2P2P2/RnBPRN2/1PQ3PP/7K w - - 2 27",
        "1r4k1/5bpp/8/2b1p3/8/2Nr4/1P4PP/R1B2R1K w - - 2 25",
        "1R6/1p3r2/1P1p2p1/3N2k1/3K2Pp/5P2/2b3P1/8 w - - 1 60",
        "1r6/6k1/2n1p1p1/p1Ppr1q1/P6p/2P4Q/KPB3P1/3R1R2 w - - 0 39",
        "1R6/8/5p1k/p3nB1P/6P1/8/5K2/r7 w - - 0 59",
        "1R6/8/8/1p5k/1P4p1/n1P5/2r2BK1/8 w - - 33 67",
        "1rbqkbnr/ppn1pppp/8/2p5/P1pP4/2N3PP/1P2PP2/R1BQKBNR w KQk - 0 2",
        "1rbr3k/2N1b1pp/p3P3/p4p2/1P6/6P1/4PKBP/3R3R w - - 0 24",
        "2b1k3/4b1p1/1pp1pn2/q2n1p2/3B1P2/1P1QPBP1/2NP1N2/4K3 w - - 0 17",
        "2k5/2p2p2/2n1p1p1/1pPrP3/p4P1p/P3n1rP/PB2R1P1/2R1N1K1 w - - 0 32",
        "2k5/2p3pp/1p2b3/p3Pp2/2P1rP2/1P1r3P/P1R1NKP1/5R2 w - - 6 27",
        "2r1k2r/1p2bp2/4pn1p/pN1pN1p1/3P4/2P3P1/P3PPqP/1R1QKR2 w k - 3 12",
        "2r3k1/7p/1P1B1R2/2Ppp3/pr6/4P3/P5P1/6K1 w - - 0 43",
        "2r3k1/pp2q1pn/7p/2PRpr2/2P1p3/2B1P2P/4QPP1/5RK1 w - - 3 19",
        "2r4k/8/7p/1PNpR3/3r2b1/P5Qq/6RP/7K w - - 1 39",
        "2r5/r1Pq1ppk/4p2p/P1R5/5Q2/4P2P/5PK1/2R5 w - - 3 44",
        "3b4/3qk3/p5p1/4P2p/3Q4/P7/5K2/8 w - - 0 54",
        "3k4/5p1p/2bp2pP/2p1p1P1/2P1P3/1K1P2P1/8/R7 w - - 16 89",
        "3q3k/r4bp1/5p1p/2pPp3/pr1nB3/3PN1P1/PP4QP/4RRK1 w - - 8 30",
        "3r2k1/4npp1/1pqrp2p/p1p4P/P1P2PP1/1PBP4/3RQ3/5RK1 w - - 1 26",
        "3r2k1/6b1/8/p4p2/N1p2P1p/2PpK2P/6P1/1R6 w - - 0 37",
        "3r4/4kp2/4p1p1/4P2p/1p2n3/1B1R2PP/1PK2P2/8 w - - 0 38",
        "3R4/8/8/3pn1P1/4bk2/8/8/3K4 w - - 0 77",
        "3rk2r/1bpqbp2/np1ppn1p/p5p1/2PPP3/P1N2NP1/1PQ2PBP/R1BR2K1 w k - 4 15",
        "4B3/8/3b2p1/4kp2/6rp/4B3/3R1KP1/8 w - - 2 64",
        "4Bb2/5P2/1p3K2/1P2P3/8/5k2/8/8 w - - 3 113",
        "4k3/p6Q/2p5/2P2rP1/3Pq3/4p2K/P5R1/8 w - - 13 48",
        "4r1k1/P2R4/5p2/3K1P2/5P2/8/8/8 w - - 1 64",
        "4r3/5p2/3pp3/pPkp1p1p/P4PrP/K1PRR1P1/8/8 w - - 54 100",
        "4rk2/3n1p2/3r3p/q1pPpB1n/1pP1P2B/p5Q1/P4PP1/2RR2K1 w - - 1 36",
        "4rrk1/1R3pb1/p2p2p1/3nn1B1/6qP/6P1/3NNP2/3Q1RK1 w - - 5 21",
        "5k2/1p2b1p1/p1pn1p1p/P6P/1P2PPN1/2PQ2P1/q3B1K1/8 w - - 2 44",
        "5k2/3np3/3p1n2/7p/7P/1Q6/6P1/6K1 w - - 35 58",
        "5n2/4kp2/NR2p1p1/4P3/b1B2P2/4K1P1/8/8 w - - 3 40",
        "5qk1/1pn3bp/1n1p2p1/r3p3/2PPPPb1/p2BQNP1/P1P1N3/1K1R3R w - - 0 19",
        "5rk1/R4ppp/3p1b2/1r1n4/2pp4/6P1/1P2PPBP/2B2RK1 w - - 1 25",
        "6B1/8/7p/1pk1p1p1/4KbP1/5P2/8/8 w - - 4 46",
        "6k1/5pp1/4p2p/8/3PqP2/4P2P/6P1/3Q2K1 w - - 0 29",
        "6k1/6p1/8/5P2/4K3/R3B2r/8/5r2 w - - 36 70",
        "6k1/6p1/8/P5q1/1P6/7Q/3r2B1/6K1 w - - 11 45",
        "6k1/BBn2p1p/6p1/p7/P2R4/1bP1K3/6PP/5r2 w - - 6 27",
        "6k1/p3b2p/1p4p1/1Ppp2P1/3P4/P2RP3/2r3r1/1K1N3R w - - 0 33",
        "6R1/2p5/1p3p2/1P6/6pk/2BP1r2/4K3/8 w - - 3 59",
        "7k/7P/8/P1b3p1/2P1B1P1/1K3P2/8/8 w - - 1 80",
        "7r/1p1rqpk1/pR2p3/P2pP2p/1P3QpP/2pBP3/2Pn1PP1/3R2K1 w - - 3 25",
        "8/1k6/3R1p1p/2P1n3/3N1r2/8/4K3/8 w - - 4 88",
        "8/1N3kp1/5p1p/4n3/6P1/3P4/5K2/8 w - - 5 48",
        "8/1p3k2/1b1r1pp1/7p/4pP1B/PRP5/4K1PP/8 w - - 0 29",
        "8/1p4r1/p2P3p/P1R3p1/6P1/5k1P/5P2/5K2 w - - 0 52",
        "8/1p5p/p1p1kpp1/P7/1P1R1PP1/4P2P/6K1/1r6 w - - 8 40",
        "8/1p6/p4pk1/P2p2p1/1Pq1b2p/2P1P2P/3Qn1PK/3R4 w - - 4 39",
        "8/1q4k1/5pp1/8/1N3P2/pQ4P1/1b1K4/8 w - - 6 73",
        "8/1r2pk2/3p3R/1p1P3P/P5P1/1P6/6K1/8 w - - 0 37",
        "8/2B2p2/4bP2/7p/p3k2P/3p2P1/1P1K4/8 w - - 21 108",
        "8/2R5/6k1/3N4/4Ppb1/3p2p1/3Nn1P1/4K3 w - - 0 47",
        "8/3k4/5PP1/5K2/3p4/r7/4P3/8 w - - 0 62",
        "8/3q1pkp/1p3p2/2pr4/1p1p1P1P/1P1Q2P1/P3RP2/6K1 w - - 5 25",
        "8/4kpp1/6p1/2br2P1/1p2pP2/pP2P2P/K1P1R3/2B5 w - - 4 33",
        "8/4p1k1/3p4/3P4/5P1p/2b2K1B/8/8 w - - 32 102",
        "8/4p1k1/4Q1p1/p3P2p/1b3P2/6PP/P5K1/3r4 w - - 7 46",
        "8/4R3/P1Bk4/1P6/r7/3K4/8/6b1 w - - 15 78",
        "8/5k2/p5p1/P2p4/2nB1PP1/4P1KP/8/8 w - - 3 50",
        "8/5p2/8/4pk2/6R1/4P2P/n2PKP1P/1r6 w - - 4 36",
        "8/6p1/2k4p/4p1PP/4N3/b3PK2/1p1N4/2n5 w - - 0 56",
        "8/6pk/4p1q1/r1n4p/2R5/6P1/3NQ2K/8 w - - 2 32",
        "8/8/1R6/1p6/1bk2B2/8/5p2/3n1K2 w - - 3 114",
        "8/8/3r4/p3n3/4k3/1P5Q/P7/2K5 w - - 1 55",
        "8/8/4k1p1/1R6/4r1pP/6P1/5P2/5K2 w - - 76 100",
        "8/8/5k2/1R4p1/4Kn2/7b/2B4P/8 w - - 26 70",
        "8/8/6b1/6k1/3r2p1/4K3/p7/7R w - - 0 94",
        "8/8/7P/5NK1/5PP1/3k1q2/4p3/8 w - - 0 107",
        "8/8/8/1Rp1r3/P1r2PK1/1N1k4/8/8 w - - 1 79",
        "N1b2k1r/pp1pqpp1/5n2/3P2p1/1b2p2n/4P3/PPPB1PP1/R2QKB1R w KQ - 0 12",
        "r1b1k2r/1pq1n1pp/p4n2/3p1p2/Pb1Pp3/1PN1P2P/2Q1BPP1/RNB1K2R w KQkq - 5 14",
        "r1b2rk1/1pq1p1b1/2p1p1pn/p2p2Np/N2P4/6PP/PPPQ1PB1/4RRK1 w - - 0 17",
        "r1bqk2r/1p2pnbp/2p3p1/3p1p2/p2PnP2/P1PN2P1/1P1NP1BP/R1BQ1RK1 w kq - 2 7",
        "r1bqkb1r/1p4pp/2p2n2/p2n1p2/5P2/2N1P2P/PP2N1P1/R1BQKB1R w KQkq - 0 8",
        "r1bqkb1r/pp3ppp/2n1pn2/2Pp4/3P1B2/5N2/PP1N1PPP/R2QKB1R w KQkq - 1 9",
        "r1br2k1/1p3ppp/5n2/2p5/1R2P3/P4NP1/4PPBP/4K2R w K - 0 17",
        "r1br4/2p2pk1/P1R3pn/3Pp2p/n3P3/8/P2NBPPP/3R2K1 w - - 3 25",
        "r1q2bk1/1b3ppp/2p1p3/pp6/3PPP2/8/PP3PBP/R2Q1RK1 w - - 0 19",
        "r2q1rk1/1bpp1pp1/1p2pn1p/p7/PbPP1P2/1P2PN2/R3B1PP/2BQ1RK1 w - - 1 8",
        "r2q1rk1/p2nbpp1/2n1b2p/1p2p3/1P1pP3/P2P1NPP/3N1PB1/1RBQ1RK1 w - - 0 14",
        "r2q2k1/1pp1br2/2n1bpp1/3Np2p/2PpP1nP/PN1P2P1/5PB1/1RBQ1RK1 w - - 1 16",
        "r2qk1nr/pp2b1pp/6n1/2pB3Q/P3N1b1/1P6/2PP1PPP/1RB1K2R w Kkq - 1 7",
        "r2qk1nr/ppp3b1/3pp1pp/8/b1P1P3/4B2P/PP2NPP1/R1Q1KB1R w KQkq - 0 9",
        "r2qkb1r/1bpn1p1p/pp4n1/3p4/3QNB2/7P/PPP2PP1/2KR1BNR w kq - 1 8",
        "r2qkbnr/3n1ppp/ppbp4/4p3/1P6/P1N1P2P/1BPQ1PP1/R3KBNR w KQkq - 2 7",
        "r3k1nr/ppbb2pp/4p3/2Bp4/P2P1q1P/2PB4/1P3P2/RN1QK2R w KQkq - 0 11",
        "r3k2r/1p2q1p1/2p2n1p/p2p4/Nb1PpBbP/1Q4P1/PP2PP2/R2K1BR1 w kq - 6 16",
        "r3k2r/pp2qppp/2p1b3/2b1P3/4B3/2P5/PPP3PP/R1BQR2K w kq - 0 15",
        "r3k2r/ppp1q1pp/2nbbp2/3p4/8/2PQ1N2/PPP2BPP/2KR1B1R w kq - 6 12",
        "r3kb1r/ppp1qp1p/2npbnp1/8/4PP2/2N1Q3/PPPB2PP/2KR1BNR w kq - 0 9",
        "r4bk1/2p2p1p/4p1p1/2nnP1NP/8/P1q3P1/2B2PK1/2BQR3 w - - 5 28",
        "r4rk1/1pp2p1p/6p1/n3q3/1pB1P1b1/8/P1QN1PPP/R4RK1 w - - 0 17",
        "r4rk1/2qn1pbp/3Npnp1/p1Pb2B1/1p1P4/1P3NP1/2Q2PBP/R2R2K1 w - - 2 18",
        "r4rk1/p1pq2bp/2pp2p1/4p1B1/4P3/2NP2PP/PPPQ4/R3K2b w Q - 0 14",
        "r5k1/1p3pp1/2p4p/3n1b2/2Nb4/P7/5PPP/2RBR1K1 w - - 4 24",
        "r5kr/ppB2ppp/8/2n5/5Pb1/3B4/PPP3PP/R3K2R w KQ - 1 20",
        "r6k/2p2q2/2n2p1p/2Np1bp1/3P3n/2B1P2P/4BPP1/3Q1RK1 w - - 5 24",
        "r7/1p4k1/3Prnpp/pP6/3B4/6P1/4P2P/5QK1 w - - 1 26",
        "r7/3r4/k2p1p2/2pPp1p1/p1N1PnPp/Pp3P1P/1P1K4/3R3R w - - 48 60",
        "rn1qk1nr/1p1b1p2/p2p2pb/2pPp2p/P1P1P2P/2NB1P2/1P1BN1P1/R2QK2R w KQkq - 5 13",
        "rn1qr1k1/2pb1ppp/1p3n2/p2pN3/Pb1P1P2/2NB4/1PPQ2PP/R1B2RK1 w - - 7 8",
        "rn2k1nr/1b3ppp/1p1qp3/1P1p4/1p6/3PPN2/P3BPPP/RN1Q1RK1 w kq - 2 7",
        "rn2k2r/pp2b1p1/2p1bq1p/3p1p2/3Pp3/PN2P1P1/2P1BP1P/RN1QK2R w KQkq - 3 12",
        "rn2kbnr/1p1bqp2/p1pp2p1/7p/P2P4/2N3N1/1PP1BPPP/R1BQK2R w KQkq - 0 5",
        "rn2r1k1/pb2bppp/1p1p1n2/3P1q2/1PP5/P4B2/1B1N1PPP/R2Q1RK1 w - - 5 9",
        "rn3rk1/p5p1/2P2ppp/8/1bpq2P1/7P/1P1NPPB1/R2QK2R w KQ - 0 15",
        "rnb1k2r/pp1pbpp1/2p1p2p/7B/4P2n/3P3P/q1PN1PPB/1R1QK1NR w Kkq - 4 5",
        "rnbq1rk1/ppp1bppp/4p3/3n4/2B1N3/5N2/PPPP1PPP/R1BQR1K1 w - - 8 9",
        "rnbqkb1r/1p3p2/p3p1p1/2ppP1P1/3P2P1/2P4p/PP5P/RNBQKB1R w KQkq - 0 6",
        "3r3k/7p/2Q5/8/2B2PK1/6P1/4P3/5q2 b - - 98 99",
        "nnrkbbqr/pppppppp/8/8/8/8/PPPPPPPP/RNBNQKRB w GAhc - 0 1",
        "rkbbrqnn/pppppppp/8/8/8/8/PPPPPPPP/QRKNBRNB w FBea - 0 1",
        "brkbqnrn/pppppppp/8/8/8/8/PPPPPPPP/RKBRNQNB w DAgb - 0 1",
        "brkqrbnn/pppppppp/8/8/8/8/PPPPPPPP/NRKQRBBN w EBeb - 0 1",
        "rkbbnnrq/pppppppp/8/8/8/8/PPPPPPPP/RBKRNNBQ w DAga - 0 1",
        "qnbrnbkr/pppppppp/8/8/8/8/PPPPPPPP/NQRNBKRB w GChd - 0 1",
        "rkrqbbnn/pppppppp/8/8/8/8/PPPPPPPP/BBRKNNQR w HCca - 0 1",
        "nrbbnqkr/pppppppp/8/8/8/8/PPPPPPPP/NRBBQKNR w HBhb - 0 1",
        "bnqrkbrn/pppppppp/8/8/8/8/PPPPPPPP/RKNRNQBB w DAgd - 0 1",
        "rqbnkrnb/pppppppp/8/8/8/8/PPPPPPPP/BRKBNNRQ w GBfa - 0 1",
    };

    constexpr uint32_t numPositions = sizeof(testPositions) / sizeof(testPositions[0]);

    struct PositionResult
    {
        Move move = Move::Invalid();
        uint64_t nodes = 0;
        double time = 0.0;
    };
    PositionResult results[numPositions];

    // every position starts from a cleared search and TT, so the results do not depend on the order
    const auto benchPosition = [&](uint32_t index, Search& search, TranspositionTable& tt)
    {
        Position pos;
        VERIFY(pos.FromFEN(testPositions[index]));

        Game game;
        game.Reset(pos);

        search.Clear();
        tt.Clear();

        SearchParam searchParam{ tt };
        searchParam.debugLog = false;
        searchParam.limits.maxDepth = static_cast<uint16_t>(depth);

        const TimePoint startTimePoint = TimePoint::GetCurrent();

        SearchStats stats;
        SearchResult searchResult;
        search.DoSearch(game, searchParam, searchResult, &stats);

        results[index] = { searchResult[0].moves.Front(), stats.nodes, (TimePoint::GetCurrent() - startTimePoint).ToSeconds() };
    };

    const auto printResult = [&](uint32_t index)
    {
        const PositionResult& result = results[index];
        printf(" Move: %s, Nodes: %" PRId64 ", Time: %.2f MNPS: %.2f\n",
            result.move.ToString().CStr(), result.nodes, result.time, result.nodes / result.time / 1000000.0);
    };

    uint64_t totalNodes = 0;
    double totalTime = 0.0;

    if (parallel)
    {
        // one search and TT per worker, positions handed out one at a time
        const uint32_t numWorkers = Min(numPositions, Max(1u, Thread::GetNumLogicalProcessors()));
        std::atomic<uint32_t> nextPosition = 0;
        const TimePoint startTimePoint = TimePoint::GetCurrent();

        DynArray<Thread> workers(numWorkers);
        for (Thread& worker : workers)
        {
            VERIFY(worker.Start([&]()
            {
                Search search;
                TranspositionTable tt(8 * 1024 * 1024);
                for (uint32_t index; (index = nextPosition.fetch_add(1)) < numPositions; )
                    benchPosition(index, search, tt);
            }));
        }
        for (Thread& worker : workers)
            worker.Join();

        // throughput of the whole run
        totalTime = (TimePoint::GetCurrent() - startTimePoint).ToSeconds();

        for (uint32_t i = 0; i < numPositions; ++i)
        {
            printf("Benchmarking position: %s ...", testPositions[i]);
            printResult(i);
            totalNodes += results[i].nodes;
        }
    }
    else
    {
        Search search;
        TranspositionTable tt(8 * 1024 * 1024);

        for (uint32_t i = 0; i < numPositions; ++i)
        {
            printf("Benchmarking position: %s ...", testPositions[i]);
            benchPosition(i, search, tt);
            printResult(i);
            totalNodes += results[i].nodes;
            totalTime += results[i].time;
        }
    }

    printf("%" PRIu64 " nodes %" PRId64 " nps\n", totalNodes, static_cast<int64_t>(totalNodes / totalTime));

#ifdef NN_ACCUMULATOR_STATS
    PrintNNEvaluatorStats();
#endif // NN_ACCUMULATOR_STATS

    return true;
}

bool UniversalChessInterface::Command_Playout(const CommandArgs& args)
{
    uint64_t softNodeLimit = 0;
    uint64_t maxGames = 0;
    bool validArgs = true;

    for (uint32_t i = 1; i < args.Size(); ++i)
    {
        if (args[i] == "nodes" && i + 1 < args.Size())
            softNodeLimit = strtoull(args[++i], nullptr, 10);
        else if (args[i] == "games" && i + 1 < args.Size())
            maxGames = strtoull(args[++i], nullptr, 10);
        else
            validArgs = false;
    }

    if (!validArgs || softNodeLimit == 0)
    {
        printf("Usage: playout nodes <N> [games <M>]\n");
        return true;
    }

    ASSERT(!mPlayout);
    mPlayout = new PlayoutRunner();

    if (!mPlayout->Start(mGame.GetPosition(), softNodeLimit, maxGames))
    {
        delete mPlayout;
        mPlayout = nullptr;
    }

    return true;
}

int main(int argc, const char* argv[])
{
    printf("%s by %s\n", c_EngineName, c_Author);

    InitEngine();

    UniversalChessInterface uci;
    uci.Loop(argc, argv);

    return 0;
}
