#pragma once

#include <cstdint>

// Threat features (pawn pairs included) per perspective of a position with at most 32 pieces; positions with more are
// skipped. The maximum over all pawn counts is at 20 pawns: 130 pairs and 40 threats by them, and 8 threats by each of the
// 10 other pieces.
static constexpr uint32_t MaxTrainingThreatFeatures = 130 + 40 + 8 * 10;
static_assert(MaxTrainingThreatFeatures <= 255, "TrainingEntry::numThreatFeatures is 8-bit");

// Threat feature slots per position in a batch's threat feature list (both perspectives). A batch
// overflows only if its positions average more than 48 threat features per perspective; training
// positions average 25.
static constexpr uint32_t TrainingThreatFeatureBudget = 2 * 48;

struct TrainingEntry
{
    uint8_t variant;
    uint8_t numWhiteFeatures;
    uint8_t numBlackFeatures;
    uint8_t numThreatFeatures;      // the same for both perspectives
    uint32_t threatFeaturesOffset;  // in the batch's threat feature list: white features, then black features
    uint16_t whiteFeatures[32];
    uint16_t blackFeatures[32];
    float targetOutput;
};

static_assert(sizeof(TrainingEntry) == 140, "TrainingEntry must not contain padding");
