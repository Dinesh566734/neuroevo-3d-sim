#pragma once

#include "sim/HumanWorldSim.hpp"
#include "sim/TrafficSim.hpp"
#include "raylib.h"

namespace render {

struct RenderOptions {
    bool paused = false;
    float speedMultiplier = 1.0f; // Supports 0.25x slow-mo up to 8x
    int followHumanIndex = -1;
    int followCarIndex = -1;

    // Visual 3D training HUD fields
    bool showNetwork = false;
    bool trainMode = false;
    int trainGen = 0;
    int trainCandidate = 0;
    int trainPopSize = 0;
    double trainBestFitness = 0.0;
    int trainResets = 0;
    bool hasTrainWaypoint = false;
    sim::Vec2 trainWaypoint{};
};

/**
 * @brief Renders the 3D training arena, waypoints, and custom procedural
 *        15-part articulated ragdoll humanoid models.
 */
class WorldRenderer {
public:
    void init();
    void shutdown();

    void drawWorld(const sim::HumanWorldSim& sim, const RenderOptions& opts) const;
    void drawHud(const sim::HumanWorldSim& sim, const RenderOptions& opts, bool weightsLoaded) const;

    void drawWorld(const sim::TrafficSim& sim, const RenderOptions& opts) const;
    void drawHud(const sim::TrafficSim& sim, const RenderOptions& opts, bool weightsLoaded) const;

    void drawNetworkPanel(const nn::NeuralNetwork& brain,
                          const std::vector<std::vector<double>>& activations,
                          const std::vector<const char*>& outputLabels,
                          const char* subtitle) const;

private:
    Font uiFont_{};
    bool hasCustomFont_ = false;

    // Procedural humanoid meshes & materials
    Mesh unitSphere_{};
    Mesh unitCylinder_{};
    Mesh taperedTorso_{};
    Material matPrimary_{};
    Material matJoint_{};
    Material matAccent_{};
    bool hasMeshes_ = false;

    void drawUiText(const char* text, float x, float y, float size, Color col) const;
    void drawArena(const sim::HumanWorldSim& sim) const;
    void drawWaypoints(const sim::HumanWorldSim& sim, const RenderOptions& opts) const;
    void drawHumans(const sim::HumanWorldSim& sim, const RenderOptions& opts) const;
    void drawLimbSegment(Vector3 a, Vector3 b, float rA, float rB, Color col) const;

    void drawRoadNetwork(const sim::RoadNetwork& road) const;
    void drawCars(const sim::TrafficSim& sim, const RenderOptions& opts) const;
};

} // namespace render
