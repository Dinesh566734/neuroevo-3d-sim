#include "sim/HumanWorldSim.hpp"

#include <cmath>

namespace sim {

Vec2 HumanWorldSim::randomWaypoint() {
    std::uniform_real_distribution<double> dist(-arenaHalfSize_ * 0.65, arenaHalfSize_ * 0.65);
    return {dist(wpRng_), dist(wpRng_)};
}

void HumanWorldSim::reset(int humanCount, const nn::NeuralNetwork* sharedBrain, unsigned int seed) {
    humans_.clear();
    elapsedTime_ = 0.0;
    nextHumanId_ = 1;
    wpRng_.seed(seed + 991);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> posDist(-18.0, 18.0);
    std::uniform_real_distribution<double> headDist(-PI, PI);

    for (int i = 0; i < humanCount; ++i) {
        double angle = (humanCount > 1) ? (2.0 * PI * i / humanCount) : 0.0;
        double radius = (humanCount > 1) ? 6.0 : 0.0;
        double hx = std::cos(angle) * radius + posDist(rng) * 0.15;
        double hz = std::sin(angle) * radius + posDist(rng) * 0.15;
        double heading = headDist(rng);

        Human h(nextHumanId_++, hx, hz, heading, i % 6);
        h.setBrain(sharedBrain);
        humans_.push_back(std::move(h));
    }
}

bool HumanWorldSim::spawnHuman(const nn::NeuralNetwork* brain, unsigned int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> posDist(-15.0, 15.0);
    std::uniform_real_distribution<double> headDist(-PI, PI);

    Human h(nextHumanId_++, posDist(rng), posDist(rng), headDist(rng), nextHumanId_ % 6);
    h.setBrain(brain);
    h.setWaypoint(randomWaypoint());
    humans_.push_back(std::move(h));
    return true;
}

void HumanWorldSim::step(double dt) {
    elapsedTime_ += dt;

    // 1. Step all humans (both alive NN-controlled and fallen passive ragdolls)
    for (auto& h : humans_) {
        h.step(dt);

        // Keep inside arena bounds
        if (h.isAlive() && (std::abs(h.x()) > arenaHalfSize_ || std::abs(h.z()) > arenaHalfSize_)) {
            h.addFitness(-50.0);
        }

        // Auto-assign a new waypoint once reached so they keep running
        if (autoRespawnWaypoints_ && h.isAlive() && h.reachedWaypoint() && !h.hasWaypoint()) {
            h.setWaypoint(randomWaypoint());
        }
    }

    // 2. Human-to-human 3D ragdoll body collisions
    for (size_t i = 0; i < humans_.size(); ++i) {
        for (size_t j = i + 1; j < humans_.size(); ++j) {
            humans_[i].resolveCollisionWith(humans_[j]);
        }
    }
}

HumanSimStats HumanWorldSim::stats() const {
    HumanSimStats s;
    s.totalHumans = static_cast<int>(humans_.size());
    s.elapsedTime = elapsedTime_;
    for (const auto& h : humans_) {
        if (h.isAlive()) {
            ++s.activeHumans;
        } else if (h.hasFallen()) {
            ++s.falls;
            if (h.fallReason() == FallReason::FELL_ON_BUTT) ++s.buttFalls;
            if (h.fallReason() == FallReason::FELL_ON_BACK) ++s.backFalls;
        }
        s.waypointsReached += h.waypointsReachedCount();
    }
    return s;
}

void HumanWorldSim::setHumanWaypoint(int index, const Vec2& wp) {
    if (index >= 0 && index < static_cast<int>(humans_.size())) {
        humans_[static_cast<size_t>(index)].setWaypoint(wp);
    }
}

void HumanWorldSim::clearHumanWaypoint(int index) {
    if (index >= 0 && index < static_cast<int>(humans_.size())) {
        humans_[static_cast<size_t>(index)].clearWaypoint();
    }
}

void HumanWorldSim::setAllWaypoints(const Vec2& wp) {
    for (auto& h : humans_) {
        h.setWaypoint(wp);
    }
}

} // namespace sim
