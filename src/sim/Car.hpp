#pragma once

#include "nn/NeuralNetwork.hpp"
#include "sim/Math.hpp"
#include "sim/RoadNetwork.hpp"

#include <array>
#include <vector>

namespace sim {

constexpr int NUM_RAY_SENSORS = 7;
constexpr int NN_INPUT_COUNT = 15;
constexpr int NN_OUTPUT_COUNT = 2;

class Car {
public:
    Car() = default;
    Car(int id, double x, double z, double heading, int colorId = 0);

    void setBrain(const nn::NeuralNetwork* brain) { brain_ = brain; }
    const nn::NeuralNetwork* brain() const { return brain_; }

    /// Compute sensor inputs, run NN forward pass, and apply physics.
    void step(double dt, const RoadNetwork& road, const std::vector<Car>& allCars,
              bool resetOnRuleViolation = false);

    // Waypoint navigation
    void setWaypoint(const Vec2& wp);
    void clearWaypoint();
    bool hasWaypoint() const { return hasWaypoint_; }
    const Vec2& waypoint() const { return waypoint_; }
    bool reachedWaypoint() const { return reachedWaypoint_; }
    bool violatedRedLight() const { return violatedRedLight_; }
    bool violatedLane() const { return violatedLane_; }
    int laneViolations() const { return laneViolations_; }

    // State accessors
    int id() const { return id_; }
    double x() const { return x_; }
    double z() const { return z_; }
    double heading() const { return heading_; }
    double speed() const { return speed_; }
    double radius() const { return radius_; }
    int colorId() const { return colorId_; }

    bool isAlive() const { return alive_; }
    bool hasCrashed() const { return crashed_; }
    void markCrashed() {
        crashed_ = true;
        alive_ = false;
        speed_ = 0.0;
    }

    int redLightViolations() const { return redLightViolations_; }
    double distanceTraveled() const { return distanceTraveled_; }
    double fitness() const { return fitness_; }
    double points() const { return fitness_; }
    void addFitness(double delta) { fitness_ += delta; }

    // Debug / visualization data
    const std::array<double, NUM_RAY_SENSORS>& rayDistances() const { return rayDistances_; }
    const std::array<double, NUM_RAY_SENSORS>& rayAngles() const;
    double lastThrottle() const { return lastThrottle_; }
    double lastSteer() const { return lastSteer_; }
    const LaneLightQuery& lastQuery() const { return lastQuery_; }
    const std::vector<std::vector<double>>& lastActivations() const { return lastActivations_; }

    static constexpr double MAX_RAY_RANGE = 28.0;
    static constexpr double MAX_SPEED = 14.0;
    static constexpr double MAX_REVERSE_SPEED = 6.0;

private:
    int id_ = 0;
    double x_ = 0.0;
    double z_ = 0.0;
    double heading_ = 0.0;
    double speed_ = 0.0;
    double radius_ = 1.35; // Collision radius
    int colorId_ = 0;

    bool alive_ = true;
    bool crashed_ = false;
    bool violatedRedLight_ = false;
    bool violatedLane_ = false;
    int redLightViolations_ = 0;
    int laneViolations_ = 0;
    int lastViolatedLightIdx_ = -1;
    bool wasOutsideIntersection_ = true;

    bool hasWaypoint_ = false;
    bool reachedWaypoint_ = false;
    Vec2 waypoint_;
    double prevWaypointDist_ = 0.0;

    double distanceTraveled_ = 0.0;
    double fitness_ = 0.0;

    double lastThrottle_ = 0.0;
    double lastSteer_ = 0.0;
    LaneLightQuery lastQuery_;
    std::array<double, NUM_RAY_SENSORS> rayDistances_{};

    const nn::NeuralNetwork* brain_ = nullptr;
    std::vector<std::vector<double>> lastActivations_;

    std::vector<double> buildInputs(const RoadNetwork& road, const std::vector<Car>& allCars);
    void applyPhysics(double dt, double throttle, double steer);
};

} // namespace sim

