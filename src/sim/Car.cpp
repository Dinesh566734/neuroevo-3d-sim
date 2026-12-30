#include "sim/Car.hpp"

#include <cmath>

namespace sim {

const std::array<double, NUM_RAY_SENSORS>& Car::rayAngles() const {
    static const std::array<double, NUM_RAY_SENSORS> angles = {
        -1.22, // -70 deg
        -0.70, // -40 deg
        -0.31, // -18 deg
         0.00, //   0 deg (straight ahead)
         0.31, // +18 deg
         0.70, // +40 deg
         1.22  // +70 deg
    };
    return angles;
}

Car::Car(int id, double x, double z, double heading, int colorId)
    : id_(id), x_(x), z_(z), heading_(heading), speed_(4.0), colorId_(colorId) {
    rayDistances_.fill(MAX_RAY_RANGE);
}

void Car::setWaypoint(const Vec2& wp) {
    waypoint_ = wp;
    hasWaypoint_ = true;
    reachedWaypoint_ = false;
    prevWaypointDist_ = Vec2(wp.x - x_, wp.z - z_).length();
}

void Car::clearWaypoint() {
    hasWaypoint_ = false;
    reachedWaypoint_ = false;
}

std::vector<double> Car::buildInputs(const RoadNetwork& road, const std::vector<Car>& allCars) {
    std::vector<double> inputs(NN_INPUT_COUNT, 0.0);

    const auto& angles = rayAngles();
    Vec2 pos(x_, z_);

    // 1. 7 Raycast sensors (cars + road edges/buildings)
    for (int i = 0; i < NUM_RAY_SENSORS; ++i) {
        double rayAngle = heading_ + angles[i];
        Vec2 dir(std::cos(rayAngle), std::sin(rayAngle));

        double minDist = road.raycastRoadEdge(pos, dir, MAX_RAY_RANGE);
        for (const auto& other : allCars) {
            if (other.id() == id_ || !other.isAlive()) {
                continue;
            }
            double hit = rayCircleIntersect(pos, dir, Vec2(other.x(), other.z()),
                                            other.radius(), minDist);
            if (hit < minDist) {
                minDist = hit;
            }
        }
        rayDistances_[i] = minDist;
        inputs[i] = 1.0 - clamp(minDist / MAX_RAY_RANGE, 0.0, 1.0);
    }

    // 2. Navigation & traffic light query
    lastQuery_ = road.queryLaneAndLight(x_, z_, heading_);

    inputs[7] = clamp(speed_ / MAX_SPEED, -1.0, 1.0);
    inputs[8] = clamp(lastQuery_.laneOffset / 3.0, -1.0, 1.0);
    inputs[9] = clamp(lastQuery_.headingError / PI, -1.0, 1.0);

    double lightProx = 1.0 - clamp(lastQuery_.distToStopLine / 30.0, 0.0, 1.0);
    inputs[10] = lightProx;

    double lightStateVal = 0.0;
    if (lastQuery_.lightColor == LightColor::YELLOW) lightStateVal = 0.5;
    if (lastQuery_.lightColor == LightColor::RED) lightStateVal = 1.0;
    inputs[11] = lightStateVal;

    // 3. Closest car directly ahead in forward corridor
    Vec2 fwd(std::cos(heading_), std::sin(heading_));
    double minAhead = 25.0;
    for (const auto& other : allCars) {
        if (other.id() == id_ || !other.isAlive()) {
            continue;
        }
        Vec2 toOther(other.x() - x_, other.z() - z_);
        double along = toOther.dot(fwd);
        double perp = std::abs(toOther.x * (-fwd.z) + toOther.z * fwd.x);
        if (along > 0.0 && along < minAhead && perp < 2.6) {
            minAhead = along;
        }
    }
    inputs[12] = 1.0 - clamp(minAhead / 25.0, 0.0, 1.0);

    // 4. Waypoint guidance (inputs 13 & 14)
    if (hasWaypoint_) {
        Vec2 toWp(waypoint_.x - x_, waypoint_.z - z_);
        double dist = toWp.length();
        double wpAngle = std::atan2(toWp.z, toWp.x);
        inputs[13] = clamp(normalizeAngle(wpAngle - heading_) / PI, -1.0, 1.0);
        inputs[14] = clamp(dist / 60.0, 0.0, 1.0);
    } else {
        inputs[13] = 0.0;
        inputs[14] = 0.0;
    }

    return inputs;
}

void Car::applyPhysics(double dt, double throttle, double steer) {
    lastThrottle_ = clamp(throttle, -1.0, 1.0);
    lastSteer_ = clamp(steer, -1.0, 1.0);

    // Forward acceleration, braking, and reverse
    if (lastThrottle_ >= 0.0) {
        double accel = (speed_ < 0.0) ? 18.0 : 10.0;
        speed_ += lastThrottle_ * accel * dt;
    } else {
        double decel = (speed_ > 0.0) ? 18.0 : 8.0;
        speed_ += lastThrottle_ * decel * dt;
    }
    speed_ = clamp(speed_, -MAX_REVERSE_SPEED, MAX_SPEED);

    // Steering effectiveness scales with |speed|; invert steer direction in reverse
    double steerFactor = clamp(std::abs(speed_) / 3.5, 0.0, 1.0);
    double dirSign = (speed_ >= 0.0) ? 1.0 : -1.0;
    double maxTurnRate = 2.4; // rad/s
    heading_ = normalizeAngle(heading_ + lastSteer_ * dirSign * maxTurnRate * steerFactor * dt);

    double dx = std::cos(heading_) * speed_ * dt;
    double dz = std::sin(heading_) * speed_ * dt;
    x_ += dx;
    z_ += dz;
    distanceTraveled_ += std::sqrt(dx * dx + dz * dz);
}

void Car::step(double dt, const RoadNetwork& road, const std::vector<Car>& allCars,
               bool resetOnRuleViolation) {
    if (!alive_) {
        return;
    }

    std::vector<double> inputs = buildInputs(road, allCars);
    double throttle = 0.0;
    double steer = 0.0;

    if (brain_) {
        std::vector<double> out = brain_->forwardWithTrace(inputs, lastActivations_);
        if (out.size() >= 2) {
            throttle = out[0];
            steer = out[1];
        }
    }

    bool prevInIntersection = lastQuery_.inIntersection;
    LightColor approachingColor = lastQuery_.lightColor;
    int approachingIdx = lastQuery_.intersectionIdx;

    applyPhysics(dt, throttle, steer);

    // Refresh intersection status after movement for red-light, lane & fitness checks
    LaneLightQuery after = road.queryLaneAndLight(x_, z_, heading_);

    // Red-light violation check: entered an intersection while approaching light was RED
    if (!prevInIntersection && after.inIntersection &&
        approachingColor == LightColor::RED &&
        approachingIdx != lastViolatedLightIdx_) {
        ++redLightViolations_;
        violatedRedLight_ = true;
        lastViolatedLightIdx_ = approachingIdx;
        fitness_ -= 80.0;
        if (resetOnRuleViolation) {
            alive_ = false;
            speed_ = 0.0;
            return;
        }
    }

    // No-lane-change rule (outside intersections): car must stay inside its 5m lane
    if (!after.inIntersection && std::abs(after.laneOffset) > 2.2) {
        ++laneViolations_;
        violatedLane_ = true;
        fitness_ -= 80.0;
        if (resetOnRuleViolation) {
            alive_ = false;
            speed_ = 0.0;
            return;
        }
    }

    // Fitness shaping
    if (approachingColor == LightColor::RED && lastQuery_.distToStopLine < 8.0 && !after.inIntersection) {
        // Reward stopping / slowing down cleanly before a red light
        if (speed_ < 1.0) {
            fitness_ += 1.5 * dt;
        }
    } else {
        // Reward forward progress along the lane
        double alignment = std::cos(after.headingError);
        double lanePenalty = std::abs(after.laneOffset) * 0.45;
        fitness_ += (speed_ * 0.25 * alignment - lanePenalty) * dt;
    }

    // Waypoint points system: reward getting closer + closeness + arrival bonus
    if (hasWaypoint_) {
        double newDist = Vec2(waypoint_.x - x_, waypoint_.z - z_).length();
        double delta = prevWaypointDist_ - newDist;
        fitness_ += delta * 2.5;
        fitness_ += clamp(1.0 - newDist / 60.0, 0.0, 1.0) * 1.5 * dt;
        prevWaypointDist_ = newDist;
        if (newDist < 3.5) {
            reachedWaypoint_ = true;
            fitness_ += 200.0;
            hasWaypoint_ = false;
        }
    }

    wasOutsideIntersection_ = !after.inIntersection;
}

} // namespace sim

