#pragma once

#include "sim/Math.hpp"

#include <vector>

namespace sim {

enum class LightColor {
    GREEN = 0,
    YELLOW = 1,
    RED = 2
};

struct TrafficLight {
    Vec2 center;
    double timer = 0.0;
    // 0: NS Green, 1: NS Yellow, 2: All Red, 3: EW Green, 4: EW Yellow, 5: All Red
    int phase = 0;

    double greenDuration = 7.0;
    double yellowDuration = 2.0;
    double allRedDuration = 1.5;

    void update(double dt);
    LightColor northSouthColor() const;
    LightColor eastWestColor() const;
};

struct Building {
    double minX = 0.0;
    double maxX = 0.0;
    double minZ = 0.0;
    double maxZ = 0.0;
    double height = 12.0;
    int colorId = 0;
};

struct LaneLightQuery {
    double laneOffset = 0.0;    // Signed distance from lane center
    double headingError = 0.0;  // Angle difference to lane forward direction [-PI, PI]
    double distToStopLine = 100.0;
    LightColor lightColor = LightColor::GREEN;
    int intersectionIdx = -1;
    bool inIntersection = false;
};

struct SpawnPose {
    double x = 0.0;
    double z = 0.0;
    double heading = 0.0;
};

/**
 * @brief City road grid with two-way lanes, traffic-light intersections, and buildings.
 */
class RoadNetwork {
public:
    RoadNetwork();

    void updateLights(double dt);
    void resetLights(unsigned int seed);

    bool isOnRoad(double x, double z) const;
    double raycastRoadEdge(const Vec2& origin, const Vec2& dir, double maxDist) const;

    LaneLightQuery queryLaneAndLight(double x, double z, double heading) const;

    const std::vector<double>& roadPositions() const { return roadCoords_; }
    const std::vector<TrafficLight>& lights() const { return lights_; }
    const std::vector<Building>& buildings() const { return buildings_; }
    std::vector<SpawnPose> getSpawnPoses() const;

    double roadHalfWidth() const { return roadHalfWidth_; }
    double laneCenterOffset() const { return laneCenterOffset_; }
    double mapLimit() const { return mapLimit_; }

private:
    std::vector<double> roadCoords_;
    double roadHalfWidth_ = 5.0;
    double laneCenterOffset_ = 2.5; // Right-hand driving
    double mapLimit_ = 50.0;        // Outer boundary [-50, 50]

    std::vector<TrafficLight> lights_;
    std::vector<Building> buildings_;

    void buildBuildings();
};

} // namespace sim

