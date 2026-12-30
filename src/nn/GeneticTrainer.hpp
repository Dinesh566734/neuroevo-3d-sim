#pragma once

#include "nn/NeuralNetwork.hpp"

#include <random>
#include <vector>

namespace nn {

struct TrainerConfig {
    int populationSize = 60;
    int eliteCount = 6;
    int tournamentSize = 4;
    double crossoverRate = 0.7;
    double mutationRate = 0.12;
    double mutationStdDev = 0.25;
};

struct GenerationStats {
    int generation = 0;
    double bestFitness = 0.0;
    double avgFitness = 0.0;
    double worstFitness = 0.0;
};

/**
 * @brief Neuroevolution trainer using elitism, tournament selection,
 *        crossover, and Gaussian weight mutation.
 */
class GeneticTrainer {
public:
    GeneticTrainer(const std::vector<int>& layerSizes,
                   const TrainerConfig& config,
                   unsigned int seed = 42);

    /// Seed the initial population from a pre-trained brain (optional).
    void seedFrom(const NeuralNetwork& brain);

    /// Access current candidate brains for evaluation.
    const std::vector<NeuralNetwork>& population() const { return population_; }

    /// Advance one generation using the fitness score for each candidate.
    GenerationStats evolve(const std::vector<double>& fitnessScores);

    const NeuralNetwork& bestBrain() const { return bestBrain_; }
    double bestFitness() const { return bestFitness_; }
    int generation() const { return generation_; }

private:
    const NeuralNetwork& tournamentSelect(const std::vector<size_t>& sortedIndices,
                                            const std::vector<double>& fitnessScores);
    std::vector<double> crossoverAndMutate(const std::vector<double>& parentA,
                                           const std::vector<double>& parentB);

    TrainerConfig config_;
    std::vector<int> layerSizes_;
    std::vector<NeuralNetwork> population_;
    NeuralNetwork bestBrain_;
    double bestFitness_ = -1e18;
    int generation_ = 0;
    std::mt19937 rng_;
};

} // namespace nn

