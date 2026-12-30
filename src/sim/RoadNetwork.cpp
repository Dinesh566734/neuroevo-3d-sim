#include "sim/RoadNetwork.hpp"

#include <cmath>
#include <limits>
#include <random>

namespace sim {

void TrafficLight::update(double dt) {
    auto phaseLimit = [this](int p) {
        if (p == 0 || p == 3) return greenDuration;
        if (p == 1 || p == 4) return yellowDuration;
        return allRedDuration;
    };

    timer += dt;
    double limit = phaseLimit(phase);
    while (timer >= limit) {
        timer -= limit;
        phase = (phase + 1) % 6;
        limit = phaseLimit(phase);
    }
}

LightColor TrafficLight::northSouthColor() const {
    if (phase == 0) return LightColor::GREEN;
    if (phase == 1) return LightColor::YELLOW;
    return LightColor::RED;
}

LightColor TrafficLight::eastWestColor() const {
    if (phase == 3) return LightColor::GREEN;
    if (phase == 4) return LightColor::YELLOW;
    return LightColor::RED;
}

RoadNetwork::RoadNetwork() {
    roadCoords_ = {-45.0, 0.0, 45.0};
    resetLights(123);
    buildBuildings();
}

void RoadNetwork::resetLights(unsigned int seed) {
    lights_.clear();
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> phaseDist(0, 5);
    // Random green duration in [5.5, 8.5]s -> opposing red = green + yellow(2s) + 2*allRed(1.5s) ~= 10s
    std::uniform_real_distribution<double> greenDist(5.5, 8.5);
    std::uniform_real_distribution<double> timerDist(0.0, 5.0);

    for (double rx : roadCoords_) {
        for (double rz : roadCoords_) {
            TrafficLight light;
            light.center = Vec2(rx, rz);
            light.phase = phaseDist(rng);
            light.greenDuration = greenDist(rng);
            light.timer = timerDist(rng);
            lights_.push_back(light);
        }
    }
}

void RoadNetwork::updateLights(double dt) {
    for (auto& light : lights_) {
        light.update(dt);
    }
}

void RoadNetwork::buildBuildings() {
    buildings_.clear();
    // Place buildings inside each block between roadCoords_[-45, 0] and [0, 45]
    struct Block {
        double minX, maxX, minZ, maxZ;
    };
    std::vector<Block> blocks;
    for (size_t i = 0; i + 1 < roadCoords_.size(); ++i) {
        for (size_t j = 0; j + 1 < roadCoords_.size(); ++j) {
            double margin = roadHalfWidth_ + 3.5;
            blocks.push_back({
                roadCoords_[i] + margin,
                roadCoords_[i + 1] - margin,
                roadCoords_[j] + margin,
                roadCoords_[j + 1] - margin
            });
        }
    }

    std::mt19937 rng(777);
    std::uniform_real_distribution<double> heightDist(10.0, 28.0);
    std::uniform_int_distribution<int> colorDist(0, 4);

    // 2x2 sub-buildings per city block
    for (const auto& b : blocks) {
        double midX = 0.5 * (b.minX + b.maxX);
        double midZ = 0.5 * (b.minZ + b.maxZ);
        double gap = 2.0;

        Building subs[4] = {
            {b.minX, midX - gap, b.minZ, midZ - gap, heightDist(rng), colorDist(rng)},
            {midX + gap, b.maxX, b.minZ, midZ - gap, heightDist(rng), colorDist(rng)},
            {b.minX, midX - gap, midZ + gap, b.maxZ, heightDist(rng), colorDist(rng)},
            {midX + gap, b.maxX, midZ + gap, b.maxZ, heightDist(rng), colorDist(rng)}
        };
        for (const auto& sb : subs) {
            buildings_.push_back(sb);
        }
    }
}

bool RoadNetwork::isOnRoad(double x, double z) const {
    if (std::abs(x) > mapLimit_ || std::abs(z) > mapLimit_) {
        return false;
    }
    for (double rx : roadCoords_) {
        if (std::abs(x - rx) <= roadHalfWidth_) {
            return true;
        }
    }
    for (double rz : roadCoords_) {
        if (std::abs(z - rz) <= roadHalfWidth_) {
            return true;
        }
    }
    return false;
}

double RoadNetwork::raycastRoadEdge(const Vec2& origin, const Vec2& dir, double maxDist) const {
    // Fast step-marching with binary refinement
    const double step = 1.0;
    double d = 0.0;
    while (d < maxDist) {
        d += step;
        Vec2 p = origin + dir * d;
        if (!isOnRoad(p.x, p.z)) {
            double lo = std::max(0.0, d - step);
            double hi = d;
            for (int iter = 0; iter < 5; ++iter) {
                double mid = 0.5 * (lo + hi);
                Vec2 mp = origin + dir * mid;
                if (isOnRoad(mp.x, mp.z)) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }
    }
    return maxDist;
}

LaneLightQuery RoadNetwork::queryLaneAndLight(double x, double z, double heading) const {
    LaneLightQuery q;

    // 1. Find closest road axis (NS along Z or EW along X)
    double bestRoadDist = 1e9;
    bool onNSRoad = true;
    double roadCoord = 0.0;

    for (double rx : roadCoords_) {
        double d = std::abs(x - rx);
        if (d < bestRoadDist) {
            bestRoadDist = d;
            onNSRoad = true;
            roadCoord = rx;
        }
    }
    for (double rz : roadCoords_) {
        double d = std::abs(z - rz);
        if (d < bestRoadDist) {
            bestRoadDist = d;
            onNSRoad = false;
            roadCoord = rz;
        }
    }

    // Check if inside an intersection box
    for (size_t i = 0; i < lights_.size(); ++i) {
        if (std::abs(x - lights_[i].center.x) <= roadHalfWidth_ &&
            std::abs(z - lights_[i].center.z) <= roadHalfWidth_) {
            q.inIntersection = true;
            q.intersectionIdx = static_cast<int>(i);
            break;
        }
    }

    // Determine desired lane direction based on current heading
    Vec2 fwd(std::cos(heading), std::sin(heading));
    double targetHeading = 0.0;

    if (onNSRoad) {
        // North-South road (along Z).
        // Going +Z (South): right-hand lane is at x = roadCoord - laneCenterOffset_
        // Going -Z (North): right-hand lane is at x = roadCoord + laneCenterOffset_
        bool goingPlusZ = (fwd.z >= 0.0);
        // At map borders, encourage turning onto the perpendicular road
        if (goingPlusZ && z > 43.0) {
            targetHeading = (x >= 0.0) ? PI : 0.0;
        } else if (!goingPlusZ && z < -43.0) {
            targetHeading = (x <= 0.0) ? 0.0 : PI;
        } else {
            targetHeading = goingPlusZ ? (PI * 0.5) : (-PI * 0.5);
            double laneX = goingPlusZ ? (roadCoord - laneCenterOffset_)
                                      : (roadCoord + laneCenterOffset_);
            q.laneOffset = goingPlusZ ? (x - laneX) : (laneX - x);
        }
    } else {
        // East-West road (along X).
        // Going +X (East): right-hand lane is at z = roadCoord + laneCenterOffset_
        // Going -X (West): right-hand lane is at z = roadCoord - laneCenterOffset_
        bool goingPlusX = (fwd.x >= 0.0);
        if (goingPlusX && x > 43.0) {
            targetHeading = (z >= 0.0) ? (-PI * 0.5) : (PI * 0.5);
        } else if (!goingPlusX && x < -43.0) {
            targetHeading = (z <= 0.0) ? (PI * 0.5) : (-PI * 0.5);
        } else {
            targetHeading = goingPlusX ? 0.0 : PI;
            double laneZ = goingPlusX ? (roadCoord + laneCenterOffset_)
                                      : (roadCoord - laneCenterOffset_);
            q.laneOffset = goingPlusX ? (laneZ - z) : (z - laneZ);
        }
    }

    q.headingError = normalizeAngle(targetHeading - heading);

    // 2. Find nearest upcoming traffic light stop line ahead of the car
    double bestLightDist = 100.0;
    for (size_t i = 0; i < lights_.size(); ++i) {
        const auto& light = lights_[i];
        Vec2 toLight(light.center.x - x, light.center.z - z);
        double along = toLight.dot(fwd);
        double perp = std::abs(toLight.x * (-fwd.z) + toLight.z * fwd.x);

        // Stop line is at roadHalfWidth_ + 1.0 before intersection center
        double stopDist = along - (roadHalfWidth_ + 1.0);
        if (perp <= roadHalfWidth_ && stopDist >= -1.0 && stopDist < bestLightDist) {
            bestLightDist = std::max(0.0, stopDist);
            q.distToStopLine = bestLightDist;
            q.intersectionIdx = static_cast<int>(i);

            // Check whether car is traveling NS or EW
            if (std::abs(fwd.z) > std::abs(fwd.x)) {
                q.lightColor = light.northSouthColor();
            } else {
                q.lightColor = light.eastWestColor();
            }
        }
    }

    return q;
}

std::vector<SpawnPose> RoadNetwork::getSpawnPoses() const {
    std::vector<SpawnPose> poses;
    double mids[2] = {-22.5, 22.5};

    for (double rx : roadCoords_) {
        for (double mz : mids) {
            poses.push_back({rx - laneCenterOffset_, mz, PI * 0.5});  // +Z
            poses.push_back({rx + laneCenterOffset_, mz, -PI * 0.5}); // -Z
        }
    }
    for (double rz : roadCoords_) {
        for (double mx : mids) {
            poses.push_back({mx, rz + laneCenterOffset_, 0.0}); // +X
            poses.push_back({mx, rz - laneCenterOffset_, PI});  // -X
        }
    }
    return poses;
}

} // namespace sim

