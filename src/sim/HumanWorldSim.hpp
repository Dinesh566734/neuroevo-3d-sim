#pragma once

#include "nn/NeuralNetwork.hpp"
#include "sim/Human.hpp"

#include <random>
#include <vector>

namespace sim {

struct HumanSimStats {
    int activeHumans = 0;
    int totalHumans = 0;
    int falls = 0;
    int buttFalls = 0;
    int backFalls = 0;
    int waypointsReached = 0;
    double elapsedTime = 0.0;
};

/**
 * @brief Headless multi-human 3D arena simulation (no cars or traffic lights).
 *        Shared by train_runner and world_runner.
 */
class HumanWorldSim {
public:
    HumanWorldSim() = default;

    /// Reset arena and spawn `humanCount` humans using `sharedBrain`.
    void reset(int humanCount, const nn::NeuralNetwork* sharedBrain, unsigned int seed = 100);

    /// Spawn a single extra human at a free spot.
    bool spawnHuman(const nn::NeuralNetwork* brain, unsigned int seed);

    /// Advance all humans by `dt` seconds.
    void step(double dt);

    /// Assign or clear waypoints.
    void setHumanWaypoint(int index, const Vec2& wp);
    void clearHumanWaypoint(int index);
    void setAllWaypoints(const Vec2& wp);
    void setAutoRespawnWaypoints(bool enabled) { autoRespawnWaypoints_ = enabled; }

    double arenaHalfSize() const { return arenaHalfSize_; }
    const std::vector<Human>& humans() const { return humans_; }
    std::vector<Human>& humansMutable() { return humans_; }
    HumanSimStats stats() const;

private:
    double arenaHalfSize_ = 45.0;
    std::vector<Human> humans_;
    double elapsedTime_ = 0.0;
    int nextHumanId_ = 1;
    bool autoRespawnWaypoints_ = true;
    std::mt19937 wpRng_{42};

    Vec2 randomWaypoint();
};

} // namespace sim
