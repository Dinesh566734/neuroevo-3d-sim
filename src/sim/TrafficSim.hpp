#pragma once

#include "nn/NeuralNetwork.hpp"
#include "sim/Car.hpp"
#include "sim/RoadNetwork.hpp"

#include <vector>

namespace sim {

struct SimStats {
    int activeCars = 0;
    int totalCars = 0;
    int collisions = 0;
    int redLightViolations = 0;
    int laneViolations = 0;
    double elapsedTime = 0.0;
};

/**
 * @brief Headless multi-car traffic simulation.
 *        Shared by both the NN training runner and the 3D world runner.
 */
class TrafficSim {
public:
    TrafficSim() = default;

    /// Reset world and spawn `count` cars using `sharedBrain`.
    void reset(int carCount, const nn::NeuralNetwork* sharedBrain,
               unsigned int seed = 100, bool resetLights = true);

    /// Spawn a single extra car at a free spawn point (used in 3D world).
    bool spawnCar(const nn::NeuralNetwork* brain, unsigned int seed);

    /// Advance the simulation by `dt` seconds.
    void step(double dt);

    /// When true, crossing a red light immediately deactivates the car.
    void setResetOnRedLight(bool enabled) { resetOnRedLight_ = enabled; }
    bool resetOnRedLight() const { return resetOnRedLight_; }

    /// Assign or clear a waypoint for a specific car index (or all cars).
    void setCarWaypoint(int carIndex, const Vec2& wp);
    void clearCarWaypoint(int carIndex);
    void setAllWaypoints(const Vec2& wp);

    const RoadNetwork& road() const { return road_; }
    const std::vector<Car>& cars() const { return cars_; }
    std::vector<Car>& carsMutable() { return cars_; }
    SimStats stats() const;

private:
    RoadNetwork road_;
    std::vector<Car> cars_;
    int collisions_ = 0;
    double elapsedTime_ = 0.0;
    int nextCarId_ = 1;
    bool resetOnRedLight_ = false;
};

} // namespace sim

