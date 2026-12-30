#include "sim/TrafficSim.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace sim {

void TrafficSim::reset(int carCount, const nn::NeuralNetwork* sharedBrain,
                       unsigned int seed, bool resetLights) {
    cars_.clear();
    collisions_ = 0;
    elapsedTime_ = 0.0;
    nextCarId_ = 1;

    if (resetLights) {
        road_.resetLights(seed);
    }

    std::vector<SpawnPose> poses = road_.getSpawnPoses();
    std::mt19937 rng(seed);
    std::shuffle(poses.begin(), poses.end(), rng);

    int toSpawn = std::min(carCount, static_cast<int>(poses.size()));
    for (int i = 0; i < toSpawn; ++i) {
        Car car(nextCarId_++, poses[i].x, poses[i].z, poses[i].heading, i % 6);
        car.setBrain(sharedBrain);
        cars_.push_back(std::move(car));
    }
}

bool TrafficSim::spawnCar(const nn::NeuralNetwork* brain, unsigned int seed) {
    std::vector<SpawnPose> poses = road_.getSpawnPoses();
    std::mt19937 rng(seed);
    std::shuffle(poses.begin(), poses.end(), rng);

    for (const auto& p : poses) {
        bool occupied = false;
        for (const auto& c : cars_) {
            if (!c.isAlive()) continue;
            double dx = c.x() - p.x;
            double dz = c.z() - p.z;
            if (dx * dx + dz * dz < 16.0) {
                occupied = true;
                break;
            }
        }
        if (!occupied) {
            Car car(nextCarId_++, p.x, p.z, p.heading, nextCarId_ % 6);
            car.setBrain(brain);
            cars_.push_back(std::move(car));
            return true;
        }
    }
    return false;
}

void TrafficSim::step(double dt) {
    elapsedTime_ += dt;
    road_.updateLights(dt);

    // 1. Step all alive cars
    for (auto& car : cars_) {
        car.step(dt, road_, cars_, resetOnRedLight_);
    }

    // 2. Check off-road / building collisions
    for (auto& car : cars_) {
        if (!car.isAlive()) continue;
        if (!road_.isOnRoad(car.x(), car.z())) {
            car.addFitness(-120.0);
            car.markCrashed();
            ++collisions_;
        }
    }

    // 3. Check car-to-car collisions
    for (size_t i = 0; i < cars_.size(); ++i) {
        if (!cars_[i].isAlive()) continue;
        for (size_t j = i + 1; j < cars_.size(); ++j) {
            if (!cars_[j].isAlive()) continue;
            double dx = cars_[i].x() - cars_[j].x();
            double dz = cars_[i].z() - cars_[j].z();
            double minDist = cars_[i].radius() + cars_[j].radius();
            if (dx * dx + dz * dz < minDist * minDist) {
                cars_[i].addFitness(-120.0);
                cars_[j].addFitness(-120.0);
                cars_[i].markCrashed();
                cars_[j].markCrashed();
                collisions_ += 2;
            }
        }
    }
}

SimStats TrafficSim::stats() const {
    SimStats s;
    s.totalCars = static_cast<int>(cars_.size());
    s.collisions = collisions_;
    s.elapsedTime = elapsedTime_;
    for (const auto& c : cars_) {
        if (c.isAlive()) ++s.activeCars;
        s.redLightViolations += c.redLightViolations();
        s.laneViolations += c.laneViolations();
    }
    return s;
}

void TrafficSim::setCarWaypoint(int carIndex, const Vec2& wp) {
    if (carIndex >= 0 && carIndex < static_cast<int>(cars_.size())) {
        cars_[static_cast<size_t>(carIndex)].setWaypoint(wp);
    }
}

void TrafficSim::clearCarWaypoint(int carIndex) {
    if (carIndex >= 0 && carIndex < static_cast<int>(cars_.size())) {
        cars_[static_cast<size_t>(carIndex)].clearWaypoint();
    }
}

void TrafficSim::setAllWaypoints(const Vec2& wp) {
    for (auto& c : cars_) {
        c.setWaypoint(wp);
    }
}

} // namespace sim

