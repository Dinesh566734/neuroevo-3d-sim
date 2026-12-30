#include "nn/GeneticTrainer.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace nn {

GeneticTrainer::GeneticTrainer(const std::vector<int>& layerSizes,
                               const TrainerConfig& config,
                               unsigned int seed)
    : config_(config),
      layerSizes_(layerSizes),
      bestBrain_(layerSizes),
      rng_(seed) {
    population_.reserve(static_cast<size_t>(config_.populationSize));
    for (int i = 0; i < config_.populationSize; ++i) {
        NeuralNetwork net(layerSizes_);
        net.randomize(rng_);
        population_.push_back(std::move(net));
    }
    bestBrain_ = population_.front();
}

void GeneticTrainer::seedFrom(const NeuralNetwork& brain) {
    if (population_.empty()) {
        return;
    }
    population_[0] = brain;
    bestBrain_ = brain;
    std::vector<double> baseWeights = brain.getWeights();
    std::normal_distribution<double> noise(0.0, config_.mutationStdDev * 0.5);
    for (size_t i = 1; i < population_.size(); ++i) {
        std::vector<double> mutated = baseWeights;
        for (double& w : mutated) {
            if (std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < config_.mutationRate) {
                w += noise(rng_);
            }
        }
        population_[i].setWeights(mutated);
    }
}

GenerationStats GeneticTrainer::evolve(const std::vector<double>& fitnessScores) {
    if (fitnessScores.size() != population_.size()) {
        throw std::invalid_argument("Fitness score count must match population size.");
    }

    std::vector<size_t> indices(population_.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
        return fitnessScores[a] > fitnessScores[b];
    });

    double sum = std::accumulate(fitnessScores.begin(), fitnessScores.end(), 0.0);
    double genBest = fitnessScores[indices.front()];
    double genWorst = fitnessScores[indices.back()];

    if (genBest > bestFitness_) {
        bestFitness_ = genBest;
        bestBrain_ = population_[indices.front()];
    }

    GenerationStats stats;
    stats.generation = generation_;
    stats.bestFitness = genBest;
    stats.avgFitness = sum / static_cast<double>(fitnessScores.size());
    stats.worstFitness = genWorst;

    std::vector<NeuralNetwork> nextPop;
    nextPop.reserve(population_.size());

    // 1. Elitism: carry top performers unchanged
    int elites = std::min(config_.eliteCount, static_cast<int>(population_.size()));
    for (int i = 0; i < elites; ++i) {
        nextPop.push_back(population_[indices[static_cast<size_t>(i)]]);
    }

    // 2. Crossover + Mutation for the rest
    while (nextPop.size() < population_.size()) {
        const auto& parentA = tournamentSelect(indices, fitnessScores);
        const auto& parentB = tournamentSelect(indices, fitnessScores);

        std::vector<double> childWeights =
            crossoverAndMutate(parentA.getWeights(), parentB.getWeights());

        NeuralNetwork child(layerSizes_);
        child.setWeights(childWeights);
        nextPop.push_back(std::move(child));
    }

    population_ = std::move(nextPop);
    ++generation_;
    return stats;
}

const NeuralNetwork& GeneticTrainer::tournamentSelect(
    const std::vector<size_t>& sortedIndices,
    const std::vector<double>& fitnessScores) {
    std::uniform_int_distribution<size_t> pick(0, sortedIndices.size() - 1);
    size_t bestIdx = pick(rng_);
    for (int i = 1; i < config_.tournamentSize; ++i) {
        size_t candidate = pick(rng_);
        if (fitnessScores[candidate] > fitnessScores[bestIdx]) {
            bestIdx = candidate;
        }
    }
    return population_[bestIdx];
}

std::vector<double> GeneticTrainer::crossoverAndMutate(
    const std::vector<double>& parentA,
    const std::vector<double>& parentB) {
    std::uniform_real_distribution<double> prob(0.0, 1.0);
    std::normal_distribution<double> mutateNoise(0.0, config_.mutationStdDev);

    bool doCrossover = prob(rng_) < config_.crossoverRate;
    std::vector<double> child(parentA.size());

    for (size_t i = 0; i < parentA.size(); ++i) {
        if (doCrossover) {
            child[i] = (prob(rng_) < 0.5) ? parentA[i] : parentB[i];
        } else {
            child[i] = parentA[i];
        }

        if (prob(rng_) < config_.mutationRate) {
            child[i] += mutateNoise(rng_);
        }
    }
    return child;
}

} // namespace nn

