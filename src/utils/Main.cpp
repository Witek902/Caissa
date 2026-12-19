#include "../backend/Tablebase.hpp"
#include "../backend/Evaluate.hpp"

#include <iostream>
#include <vector>
#include <string>

namespace caissa {

extern void RunUnitTests(const std::vector<std::string>& args);
extern void SelfPlay(const std::vector<std::string>& args);
extern void PrepareTrainingData(const std::vector<std::string>& args);
extern void PlainTextToTrainingData(const std::vector<std::string>& args);
extern void DumpGames(const std::vector<std::string>& args);
extern void PgnToTrainingData(const std::vector<std::string>& args);
extern void GenerateEndgamePositions();
extern void GenerateRandomPositions(const std::vector<std::string>& args);
extern void ValidateEndgame();
extern void AnalyzeGames();
extern void FindMagics();
extern bool PermuteNet(const std::vector<std::string>& args);

#ifdef USE_CUDA
extern bool TrainCudaNetwork(const std::vector<std::string>& args);
#endif // USE_CUDA

} // namespace caissa

int main(int argc, const char* argv[])
{
    using namespace caissa;

#ifdef _MSC_VER
    // increase max open files limit (required for neural net training)
    _setmaxstdio(8192);
#endif // _MSC_VER

    std::vector<std::string> args;
    {
        for (int32_t i = 1; i < argc; ++i)
        {
            args.push_back(argv[i]);
        }
    }

    InitEngine();

    // a net from --evalFile replaces the default one
    std::string evalFile;
    for (size_t i = 0; i + 1 < args.size(); ++i)
    {
        if (args[i] == "--evalFile")
        {
            evalFile = args[i + 1];
            args.erase(args.begin() + i, args.begin() + i + 2);
            break;
        }
    }

    if (evalFile.empty())
        TryLoadingDefaultEvalFile();
    else if (!LoadMainNeuralNetwork(evalFile.c_str()))
        return 1;

    // load optional syzygy
    for (size_t i = 0; i < args.size(); ++i)
    {
        if ((args[i] == "--syzygy") && (i + i < args.size()))
        {
            LoadSyzygyTablebase(args[i + 1].c_str());
            args.erase(args.begin() + i, args.begin() + i + 2);
        }
    }

    if (args.empty())
    {
        std::cerr << "Missing argument" << std::endl;
        return 1;
    }

    const std::string toolName = args[0];
    args.erase(args.begin());

    if (toolName == "unittest")
        RunUnitTests(args);
    else if (toolName == "selfplay")
        SelfPlay(args);
    else if (toolName == "prepareTrainingData")
        PrepareTrainingData(args);
    else if (toolName == "plainTextToTrainingData")
        PlainTextToTrainingData(args);
    else if (toolName == "dumpGames")
        DumpGames(args);
    else if (toolName == "pgnToTrainingData")
        PgnToTrainingData(args);
    else if (toolName == "validateEndgame")
        ValidateEndgame();
    else if (toolName == "analyzeGames")
        AnalyzeGames();
    else if (toolName == "findMagics")
        FindMagics();
    else if (toolName == "permuteNet")
        PermuteNet(args);
#ifdef USE_CUDA
    else if (toolName == "trainCudaNetwork")
        TrainCudaNetwork(args);
#endif // USE_CUDA
    else if (toolName == "generateEndgamePositions")
        GenerateEndgamePositions();
    else if (toolName == "generateRandomPositions")
        GenerateRandomPositions(args);
    else
    {
        std::cerr << "Unknown option: " << args[0] << std::endl;
        return 1;
    }

    return 0;
}
