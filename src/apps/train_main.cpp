#include "nn/GeneticTrainer.hpp"
#include "nn/NeuralNetwork.hpp"
#include "sim/Car.hpp"
#include "sim/Human.hpp"
#include "sim/HumanWorldSim.hpp"
#include "sim/TrafficSim.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct TrainOptions {
    bool carMode = false;
    int generations = 100;
    int population = 60;
    int steps = 720;     // 720 * (1/60)s = 12s simulated time per episode
    int humans = 8;
    int cars = 10;
    double dt = 1.0 / 60.0;
    unsigned int seed = 42;
    std::string outputPath = "weights/human_best.nn";
    bool outputExplicit = false;
    std::string resumePath;
    bool hasWaypoint = false;
    sim::Vec2 waypoint{};
};

TrainOptions parseArgs(int argc, char* argv[]) {
    TrainOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--generations" && i + 1 < argc) {
            opts.generations = std::atoi(argv[++i]);
        } else if (arg == "--population" && i + 1 < argc) {
            opts.population = std::atoi(argv[++i]);
        } else if (arg == "--steps" && i + 1 < argc) {
            opts.steps = std::atoi(argv[++i]);
        } else if (arg == "--humans" && i + 1 < argc) {
            opts.humans = std::atoi(argv[++i]);
            opts.carMode = false;
        } else if (arg == "--cars" && i + 1 < argc) {
            opts.cars = std::atoi(argv[++i]);
            opts.carMode = true;
        } else if (arg == "--mode" && i + 1 < argc) {
            std::string m = argv[++i];
            opts.carMode = (m == "car" || m == "cars");
        } else if (arg == "--seed" && i + 1 < argc) {
            opts.seed = static_cast<unsigned int>(std::atoi(argv[++i]));
        } else if (arg == "--output" && i + 1 < argc) {
            opts.outputPath = argv[++i];
            opts.outputExplicit = true;
        } else if (arg == "--resume" && i + 1 < argc) {
            opts.resumePath = argv[++i];
        } else if (arg == "--waypoint" && i + 2 < argc) {
            opts.hasWaypoint = true;
            opts.waypoint.x = std::atof(argv[++i]);
            opts.waypoint.z = std::atof(argv[++i]);
        } else if (arg == "--help") {
            std::cout << "Usage: train_runner [options]\n"
                      << "  --mode car|human  Simulation mode (default: human; --cars selects car)\n"
                      << "  --cars N          Cars per sim episode (selects car mode, default: 10)\n"
                      << "  --humans N        Humans per sim episode (selects human mode, default: 8)\n"
                      << "  --generations N   Number of generations (default: 100)\n"
                      << "  --population N    Population size (default: 60)\n"
                      << "  --steps N         Sim steps per episode (default: 720)\n"
                      << "  --waypoint X Z    Target waypoint\n"
                      << "  --output PATH     Output weights path\n"
                      << "  --resume PATH     Resume from existing weights file\n"
                      << "  --seed N          Random seed (default: 42)\n";
            std::exit(0);
        }
    }
    if (!opts.outputExplicit) {
        opts.outputPath = opts.carMode ? "weights/best_brain.nn" : "weights/human_best.nn";
    }
    return opts;
}

struct EvalResult {
    double avgFitness = 0.0;
    int falls = 0;
    int buttFalls = 0;
    int backFalls = 0;
    int waypoints = 0;
};

EvalResult evaluateBrain(const nn::NeuralNetwork& brain,
                         const TrainOptions& opts,
                         unsigned int episodeSeed) {
    sim::HumanWorldSim sim;
    sim.reset(opts.humans, &brain, episodeSeed);

    if (opts.hasWaypoint) {
        sim.setAllWaypoints(opts.waypoint);
    } else {
        double angle = static_cast<double>(episodeSeed % 360) * (sim::PI / 180.0);
        sim.setAllWaypoints({std::cos(angle) * 20.0, std::sin(angle) * 20.0});
    }

    for (int s = 0; s < opts.steps; ++s) {
        sim.step(opts.dt);
        if (sim.stats().activeHumans == 0) {
            break;
        }
    }

    double totalFitness = 0.0;
    for (const auto& h : sim.humans()) {
        totalFitness += h.fitness();
    }

    sim::HumanSimStats st = sim.stats();
    EvalResult res;
    res.avgFitness = (st.totalHumans > 0) ? (totalFitness / static_cast<double>(st.totalHumans)) : 0.0;
    res.falls = st.falls;
    res.buttFalls = st.buttFalls;
    res.backFalls = st.backFalls;
    res.waypoints = st.waypointsReached;
    return res;
}

struct CarEvalResult {
    double avgFitness = 0.0;
    int collisions = 0;
    int redLights = 0;
    int laneViolations = 0;
};

CarEvalResult evaluateCarBrain(const nn::NeuralNetwork& brain,
                               const TrainOptions& opts,
                               unsigned int episodeSeed) {
    sim::TrafficSim sim;
    sim.setResetOnRedLight(true);
    sim.reset(opts.cars, &brain, episodeSeed, true);

    if (opts.hasWaypoint) {
        sim.setAllWaypoints(opts.waypoint);
    }

    for (int s = 0; s < opts.steps; ++s) {
        sim.step(opts.dt);
        if (sim.stats().activeCars == 0) {
            break;
        }
    }

    double totalFitness = 0.0;
    for (const auto& c : sim.cars()) {
        totalFitness += c.fitness();
    }

    sim::SimStats st = sim.stats();
    CarEvalResult res;
    res.avgFitness = (st.totalCars > 0) ? (totalFitness / static_cast<double>(st.totalCars)) : 0.0;
    res.collisions = st.collisions;
    res.redLights = st.redLightViolations;
    res.laneViolations = st.laneViolations;
    return res;
}

} // namespace

int main(int argc, char* argv[]) {
    TrainOptions opts = parseArgs(argc, argv);

    std::vector<int> topology = opts.carMode
        ? std::vector<int>{sim::NN_INPUT_COUNT, 16, 12, sim::NN_OUTPUT_COUNT}
        : std::vector<int>{sim::HUMAN_NN_INPUT_COUNT, 24, 16, sim::HUMAN_NN_OUTPUT_COUNT};
    nn::TrainerConfig config;
    config.populationSize = opts.population;
    config.eliteCount = std::max(2, opts.population / 10);
    config.mutationRate = 0.08;
    config.mutationStdDev = 0.14;

    nn::GeneticTrainer trainer(topology, config, opts.seed);

    if (!opts.resumePath.empty()) {
        nn::NeuralNetwork loaded;
        if (loaded.load(opts.resumePath)) {
            trainer.seedFrom(loaded);
            std::cout << "[Trainer] Resumed from: " << opts.resumePath << "\n";
        } else {
            std::cerr << "[Trainer] Warning: could not load " << opts.resumePath
                      << ", starting fresh.\n";
        }
    }

    if (opts.carMode) {
        std::cout << "=== NN Car Traffic Training Runner ===\n"
                  << "Topology: " << sim::NN_INPUT_COUNT << " -> 16 -> 12 -> " << sim::NN_OUTPUT_COUNT << "\n"
                  << "Generations: " << opts.generations
                  << " | Population: " << opts.population
                  << " | Cars/Sim: " << opts.cars
                  << " | Steps: " << opts.steps << "\n"
                  << "Output: " << opts.outputPath << "\n\n";
    } else {
        std::cout << "=== NN Human Running Training Runner ===\n"
                  << "Topology: " << sim::HUMAN_NN_INPUT_COUNT << " -> 24 -> 16 -> " << sim::HUMAN_NN_OUTPUT_COUNT << "\n"
                  << "Generations: " << opts.generations
                  << " | Population: " << opts.population
                  << " | Humans/Sim: " << opts.humans
                  << " | Steps: " << opts.steps << "\n"
                  << "Output: " << opts.outputPath << "\n\n";
    }

    double prevBest = -1e18;

    for (int gen = 0; gen < opts.generations; ++gen) {
        const auto& pop = trainer.population();
        std::vector<double> scores(pop.size(), 0.0);

        int bestFalls = 0;
        int bestWP = 0;
        int bestCol = 0;
        int bestRed = 0;
        int bestLane = 0;
        double bestScore = -1e18;

        unsigned int seedA = opts.seed + static_cast<unsigned int>(gen * 131);
        unsigned int seedB = opts.seed + static_cast<unsigned int>(gen * 131 + 7919);

        for (size_t i = 0; i < pop.size(); ++i) {
            if (opts.carMode) {
                CarEvalResult r1 = evaluateCarBrain(pop[i], opts, seedA);
                CarEvalResult r2 = evaluateCarBrain(pop[i], opts, seedB);
                scores[i] = 0.5 * (r1.avgFitness + r2.avgFitness);

                if (i == 0 || scores[i] > bestScore) {
                    bestScore = scores[i];
                    bestCol = r1.collisions + r2.collisions;
                    bestRed = r1.redLights + r2.redLights;
                    bestLane = r1.laneViolations + r2.laneViolations;
                }
            } else {
                EvalResult r1 = evaluateBrain(pop[i], opts, seedA);
                EvalResult r2 = evaluateBrain(pop[i], opts, seedB);
                scores[i] = 0.5 * (r1.avgFitness + r2.avgFitness);

                if (i == 0 || scores[i] > bestScore) {
                    bestScore = scores[i];
                    bestFalls = r1.falls + r2.falls;
                    bestWP = r1.waypoints + r2.waypoints;
                }
            }
        }

        nn::GenerationStats stats = trainer.evolve(scores);

        bool saved = false;
        if (trainer.bestFitness() > prevBest) {
            prevBest = trainer.bestFitness();
            saved = trainer.bestBrain().save(opts.outputPath);
        }

        if (opts.carMode) {
            std::cout << "Gen " << std::setw(3) << stats.generation
                      << " | Best: " << std::setw(8) << std::fixed << std::setprecision(2) << stats.bestFitness
                      << " | Avg: " << std::setw(8) << stats.avgFitness
                      << " | Col: " << std::setw(2) << bestCol
                      << " | RedLt: " << std::setw(2) << bestRed
                      << " | Lane: " << std::setw(2) << bestLane
                      << (saved ? "  [SAVED]" : "")
                      << "\n";
        } else {
            std::cout << "Gen " << std::setw(3) << stats.generation
                      << " | Best: " << std::setw(8) << std::fixed << std::setprecision(2) << stats.bestFitness
                      << " | Avg: " << std::setw(8) << stats.avgFitness
                      << " | Falls(best): " << std::setw(2) << bestFalls
                      << " | WP: " << std::setw(2) << bestWP
                      << (saved ? "  [SAVED]" : "")
                      << "\n";
        }
    }

    if (trainer.bestBrain().save(opts.outputPath)) {
        std::cout << "\nTraining complete! Best brain saved to: " << opts.outputPath << "\n";
    } else {
        std::cerr << "\nError: Failed to save weights to " << opts.outputPath << "\n";
        return 1;
    }

    return 0;
}
