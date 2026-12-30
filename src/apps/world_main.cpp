#include "nn/GeneticTrainer.hpp"
#include "nn/NeuralNetwork.hpp"
#include "render/WorldRenderer.hpp"
#include "sim/Car.hpp"
#include "sim/Human.hpp"
#include "sim/HumanWorldSim.hpp"
#include "sim/TrafficSim.hpp"

#include "raylib.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

struct WorldOptions {
    bool carMode = false;
    std::string weightsPath = "weights/human_best.nn";
    bool weightsExplicit = false;
    int initialHumans = 8;
    int initialCars = 12;
    bool carsExplicit = false;
    unsigned int seed = 2026;
    bool trainMode = false;
    int population = 30;
    int maxStepsPerCand = 720; // 12 seconds at 60Hz
};

WorldOptions parseArgs(int argc, char* argv[]) {
    WorldOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--weights" && i + 1 < argc) {
            opts.weightsPath = argv[++i];
            opts.weightsExplicit = true;
        } else if (arg == "--humans" && i + 1 < argc) {
            opts.initialHumans = std::atoi(argv[++i]);
            opts.carMode = false;
        } else if (arg == "--cars" && i + 1 < argc) {
            opts.initialCars = std::atoi(argv[++i]);
            opts.carsExplicit = true;
            opts.carMode = true;
        } else if (arg == "--mode" && i + 1 < argc) {
            std::string m = argv[++i];
            opts.carMode = (m == "car" || m == "cars");
        } else if (arg == "--seed" && i + 1 < argc) {
            opts.seed = static_cast<unsigned int>(std::atoi(argv[++i]));
        } else if (arg == "--train") {
            opts.trainMode = true;
            if (opts.initialHumans == 8) {
                opts.initialHumans = 4; // Cleaner view during live 3D training
            }
            if (!opts.carsExplicit) {
                opts.initialCars = 4;
            }
        } else if (arg == "--population" && i + 1 < argc) {
            opts.population = std::atoi(argv[++i]);
        }
    }
    if (!opts.weightsExplicit) {
        opts.weightsPath = opts.carMode ? "weights/best_brain.nn" : "weights/human_best.nn";
    }
    return opts;
}

int pickCarIndex(Ray ray, const sim::TrafficSim& sim) {
    int bestIdx = -1;
    float bestDist = 1e9f;
    const auto& cars = sim.cars();
    for (size_t i = 0; i < cars.size(); ++i) {
        Vector3 center = {static_cast<float>(cars[i].x()), 0.5f, static_cast<float>(cars[i].z())};
        RayCollision hit = GetRayCollisionSphere(ray, center, 1.8f);
        if (hit.hit && hit.distance < bestDist) {
            bestDist = hit.distance;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

int pickHumanIndex(Ray ray, const sim::HumanWorldSim& sim) {
    int bestIdx = -1;
    float bestDist = 1e9f;
    const auto& humans = sim.humans();
    for (size_t i = 0; i < humans.size(); ++i) {
        if (!humans[i].isAlive()) continue;
        Vector3 center = {static_cast<float>(humans[i].x()), 0.9f, static_cast<float>(humans[i].z())};
        RayCollision hit = GetRayCollisionSphere(ray, center, 1.0f);
        if (hit.hit && hit.distance < bestDist) {
            bestDist = hit.distance;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

bool pickGroundPoint(Ray ray, double arenaHalfSize, sim::Vec2& outPt) {
    if (std::abs(ray.direction.y) < 1e-5f) {
        return false;
    }
    float t = -ray.position.y / ray.direction.y;
    if (t <= 0.0f) {
        return false;
    }
    double x = static_cast<double>(ray.position.x + ray.direction.x * t);
    double z = static_cast<double>(ray.position.z + ray.direction.z * t);
    if (std::abs(x) > arenaHalfSize || std::abs(z) > arenaHalfSize) {
        return false;
    }
    outPt = sim::Vec2(x, z);
    return true;
}

} // namespace

int runHumanWorld(const WorldOptions& wOpts) {

    // 1. Load or initialize Neural Network
    nn::NeuralNetwork sharedBrain({sim::HUMAN_NN_INPUT_COUNT, 24, 16, sim::HUMAN_NN_OUTPUT_COUNT});
    bool weightsLoaded = sharedBrain.load(wOpts.weightsPath);
    if (!weightsLoaded) {
        std::mt19937 rng(wOpts.seed);
        sharedBrain.randomize(rng);
        std::cout << "[World] Could not load '" << wOpts.weightsPath
                  << "'. Using random weights.\n";
    } else {
        std::cout << "[World] Loaded brain from: " << wOpts.weightsPath << "\n";
    }

    // Optional 3D visual trainer state
    nn::TrainerConfig tCfg;
    tCfg.populationSize = wOpts.population;
    tCfg.eliteCount = std::max(2, wOpts.population / 10);
    tCfg.mutationRate = 0.08;
    tCfg.mutationStdDev = 0.14;
    nn::GeneticTrainer trainer({sim::HUMAN_NN_INPUT_COUNT, 24, 16, sim::HUMAN_NN_OUTPUT_COUNT}, tCfg, wOpts.seed);
    if (wOpts.trainMode && weightsLoaded) {
        trainer.seedFrom(sharedBrain);
    }

    std::vector<double> genScores(static_cast<size_t>(tCfg.populationSize), 0.0);
    int candIdx = 0;
    int candSteps = 0;

    // 2. Initialize simulation
    sim::HumanWorldSim sim;
    render::RenderOptions rOpts;
    rOpts.showNetwork = wOpts.trainMode;
    rOpts.trainMode = wOpts.trainMode;
    rOpts.trainPopSize = tCfg.populationSize;

    auto startTrainEpisode = [&](unsigned int epSeed) {
        sim.reset(wOpts.initialHumans, &trainer.population()[static_cast<size_t>(candIdx)], epSeed);
        if (rOpts.hasTrainWaypoint) {
            sim.setAllWaypoints(rOpts.trainWaypoint);
        }
        candSteps = 0;
    };

    if (wOpts.trainMode) {
        rOpts.hasTrainWaypoint = true;
        rOpts.trainWaypoint = {18.0, 12.0};
        startTrainEpisode(wOpts.seed);
    } else {
        sim.reset(wOpts.initialHumans, &sharedBrain, wOpts.seed);
        sim.setAllWaypoints({18.0, 12.0});
    }

    // 3. Initialize 3D window
    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(1280, 800, wOpts.trainMode ? "NN Human Sim - 3D Training World"
                                          : "NN Human Sim - 3D Testing World");
    SetTargetFPS(60);

    Camera3D camera = {};
    camera.position = {0.0f, 16.0f, 24.0f};
    camera.target = {0.0f, 1.0f, 0.0f};
    camera.up = {0.0f, 1.0f, 0.0f};
    camera.fovy = 45.0f;
    camera.projection = CAMERA_PERSPECTIVE;

    float camYaw = 0.0f;
    float camPitch = 0.55f;
    float camDist = 26.0f;

    render::WorldRenderer renderer;
    renderer.init();
    unsigned int spawnCounter = 1;

    while (!WindowShouldClose()) {
        if (IsKeyPressed(KEY_SPACE)) rOpts.paused = !rOpts.paused;
        if (IsKeyPressed(KEY_V)) rOpts.showNetwork = !rOpts.showNetwork;
        if (IsKeyPressed(KEY_ZERO)) rOpts.speedMultiplier = 0.25f;
        if (IsKeyPressed(KEY_ONE)) rOpts.speedMultiplier = 1.0f;
        if (IsKeyPressed(KEY_TWO)) rOpts.speedMultiplier = 2.0f;
        if (IsKeyPressed(KEY_FOUR)) rOpts.speedMultiplier = 4.0f;
        if (wOpts.trainMode && IsKeyPressed(KEY_EIGHT)) rOpts.speedMultiplier = 8.0f;

        if (IsKeyPressed(KEY_C)) {
            if (wOpts.trainMode) {
                rOpts.hasTrainWaypoint = false;
                for (auto& h : sim.humansMutable()) h.clearWaypoint();
            } else if (rOpts.followHumanIndex >= 0) {
                sim.clearHumanWaypoint(rOpts.followHumanIndex);
            }
        }

        if (!wOpts.trainMode) {
            if (IsKeyPressed(KEY_R)) {
                sim.reset(wOpts.initialHumans, &sharedBrain, wOpts.seed + spawnCounter++);
                sim.setAllWaypoints({18.0, 12.0});
                rOpts.followHumanIndex = -1;
            }
            if (IsKeyPressed(KEY_N)) {
                sim.spawnHuman(&sharedBrain, wOpts.seed + spawnCounter++);
            }
            if (IsKeyPressed(KEY_TAB)) {
                if (sim.humans().empty()) {
                    rOpts.followHumanIndex = -1;
                } else {
                    rOpts.followHumanIndex++;
                    if (rOpts.followHumanIndex >= static_cast<int>(sim.humans().size())) {
                        rOpts.followHumanIndex = -1;
                    }
                }
            }
        }

        // Mouse picking: Left-Click to select human or set waypoint on ground
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
            Ray mouseRay = GetMouseRay(GetMousePosition(), camera);
            if (wOpts.trainMode) {
                sim::Vec2 wp;
                if (pickGroundPoint(mouseRay, sim.arenaHalfSize(), wp)) {
                    rOpts.hasTrainWaypoint = true;
                    rOpts.trainWaypoint = wp;
                    sim.setAllWaypoints(wp);
                }
            } else {
                int hitHuman = pickHumanIndex(mouseRay, sim);
                if (hitHuman >= 0) {
                    rOpts.followHumanIndex = hitHuman;
                } else if (rOpts.followHumanIndex >= 0) {
                    sim::Vec2 wp;
                    if (pickGroundPoint(mouseRay, sim.arenaHalfSize(), wp)) {
                        sim.setHumanWaypoint(rOpts.followHumanIndex, wp);
                    }
                } else {
                    sim::Vec2 wp;
                    if (pickGroundPoint(mouseRay, sim.arenaHalfSize(), wp)) {
                        sim.setAllWaypoints(wp);
                    }
                }
            }
        }

        // Camera orbit / pan / zoom
        if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
            Vector2 delta = GetMouseDelta();
            camYaw -= delta.x * 0.006f;
            camPitch += delta.y * 0.006f;
            if (camPitch < 0.10f) camPitch = 0.10f;
            if (camPitch > 1.45f) camPitch = 1.45f;
        }
        float wheel = GetMouseWheelMove();
        if (wheel != 0.0f) {
            camDist -= wheel * 2.5f;
            if (camDist < 4.0f) camDist = 4.0f;
            if (camDist > 120.0f) camDist = 120.0f;
        }

        if (!wOpts.trainMode && rOpts.followHumanIndex >= 0 &&
            rOpts.followHumanIndex < static_cast<int>(sim.humans().size())) {
            const auto& targetH = sim.humans()[static_cast<size_t>(rOpts.followHumanIndex)];
            camera.target = {static_cast<float>(targetH.x()), 1.0f, static_cast<float>(targetH.z())};
        } else {
            float panSpeed = 25.0f * GetFrameTime();
            float fwdX = -std::sin(camYaw);
            float fwdZ = -std::cos(camYaw);
            float rightX = std::cos(camYaw);
            float rightZ = -std::sin(camYaw);

            if (IsKeyDown(KEY_W)) { camera.target.x += fwdX * panSpeed; camera.target.z += fwdZ * panSpeed; }
            if (IsKeyDown(KEY_S)) { camera.target.x -= fwdX * panSpeed; camera.target.z -= fwdZ * panSpeed; }
            if (IsKeyDown(KEY_D)) { camera.target.x += rightX * panSpeed; camera.target.z += rightZ * panSpeed; }
            if (IsKeyDown(KEY_A)) { camera.target.x -= rightX * panSpeed; camera.target.z -= rightZ * panSpeed; }
        }

        camera.position.x = camera.target.x + camDist * std::cos(camPitch) * std::sin(camYaw);
        camera.position.y = camera.target.y + camDist * std::sin(camPitch);
        camera.position.z = camera.target.z + camDist * std::cos(camPitch) * std::cos(camYaw);

        // Step simulation
        if (!rOpts.paused) {
            const double fixedDt = (rOpts.speedMultiplier < 1.0f) ? (1.0 / 60.0) * rOpts.speedMultiplier : (1.0 / 60.0);
            int subIters = (rOpts.speedMultiplier >= 1.0f) ? static_cast<int>(rOpts.speedMultiplier) : 1;
            for (int step = 0; step < subIters; ++step) {
                sim.step(fixedDt);

                if (wOpts.trainMode) {
                    ++candSteps;
                    sim::HumanSimStats st = sim.stats();
                    bool resetTriggered = (st.falls > 0 || st.activeHumans == 0 ||
                                           candSteps >= wOpts.maxStepsPerCand);
                    if (resetTriggered) {
                        if (st.falls > 0) {
                            ++rOpts.trainResets;
                        }
                        double totalFit = 0.0;
                        for (const auto& h : sim.humans()) {
                            totalFit += h.fitness();
                        }
                        genScores[static_cast<size_t>(candIdx)] =
                            (st.totalHumans > 0) ? (totalFit / static_cast<double>(st.totalHumans)) : 0.0;

                        ++candIdx;
                        if (candIdx >= tCfg.populationSize) {
                            trainer.evolve(genScores);
                            trainer.bestBrain().save(wOpts.weightsPath);
                            candIdx = 0;
                            rOpts.trainGen = trainer.generation();
                            rOpts.trainBestFitness = trainer.bestFitness();
                        }
                        rOpts.trainCandidate = candIdx;
                        startTrainEpisode(wOpts.seed + static_cast<unsigned int>(rOpts.trainGen * 131 + candIdx));
                    }
                }
            }
        }

        // Render
        BeginDrawing();
        ClearBackground({135, 195, 235, 255});

        BeginMode3D(camera);
        renderer.drawWorld(sim, rOpts);
        EndMode3D();

        renderer.drawHud(sim, rOpts, weightsLoaded);
        if (rOpts.showNetwork && !sim.humans().empty()) {
            int visIdx = rOpts.followHumanIndex;
            if (visIdx < 0 || visIdx >= static_cast<int>(sim.humans().size())) {
                visIdx = 0;
                for (size_t i = 0; i < sim.humans().size(); ++i) {
                    if (sim.humans()[i].isAlive()) {
                        visIdx = static_cast<int>(i);
                        break;
                    }
                }
            }
            const auto& visH = sim.humans()[static_cast<size_t>(visIdx)];
            const nn::NeuralNetwork& visBrain = visH.brain() ? *visH.brain() : sharedBrain;
            static const std::vector<const char*> humanLabels = {
                "HipL", "KneeL", "AnkL", "HipR", "KneeR", "AnkR", "TorsoP", "TorsoR", "Arms"
            };
            char subBuf[64];
            std::snprintf(subBuf, sizeof(subBuf), "Runner #%d", visH.id());
            renderer.drawNetworkPanel(visBrain, visH.lastActivations(), humanLabels, subBuf);
        }
        EndDrawing();
    }

    if (wOpts.trainMode) {
        trainer.bestBrain().save(wOpts.weightsPath);
    }

    renderer.shutdown();
    CloseWindow();
    return 0;
}

int runCarWorld(const WorldOptions& wOpts) {
    // 1. Load or initialize Neural Network
    nn::NeuralNetwork sharedBrain({sim::NN_INPUT_COUNT, 16, 12, sim::NN_OUTPUT_COUNT});
    bool weightsLoaded = sharedBrain.load(wOpts.weightsPath);
    if (!weightsLoaded) {
        std::mt19937 rng(wOpts.seed);
        sharedBrain.randomize(rng);
        std::cout << "[World] Could not load '" << wOpts.weightsPath
                  << "'. Using random weights.\n";
    } else {
        std::cout << "[World] Loaded car brain from: " << wOpts.weightsPath << "\n";
    }

    nn::TrainerConfig tCfg;
    tCfg.populationSize = wOpts.population;
    tCfg.eliteCount = std::max(2, wOpts.population / 10);
    tCfg.mutationRate = 0.08;
    tCfg.mutationStdDev = 0.14;
    nn::GeneticTrainer trainer({sim::NN_INPUT_COUNT, 16, 12, sim::NN_OUTPUT_COUNT}, tCfg, wOpts.seed);
    if (wOpts.trainMode && weightsLoaded) {
        trainer.seedFrom(sharedBrain);
    }

    std::vector<double> genScores(static_cast<size_t>(tCfg.populationSize), 0.0);
    int candIdx = 0;
    int candSteps = 0;

    // 2. Initialize simulation
    sim::TrafficSim sim;
    sim.setResetOnRedLight(wOpts.trainMode);

    render::RenderOptions rOpts;
    rOpts.showNetwork = wOpts.trainMode;
    rOpts.trainMode = wOpts.trainMode;
    rOpts.trainPopSize = tCfg.populationSize;

    auto startTrainEpisode = [&](unsigned int epSeed) {
        sim.reset(wOpts.initialCars, &trainer.population()[static_cast<size_t>(candIdx)], epSeed, true);
        if (rOpts.hasTrainWaypoint) {
            sim.setAllWaypoints(rOpts.trainWaypoint);
        }
        candSteps = 0;
    };

    if (wOpts.trainMode) {
        startTrainEpisode(wOpts.seed);
    } else {
        sim.reset(wOpts.initialCars, &sharedBrain, wOpts.seed, true);
    }

    // 3. Initialize 3D window
    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(1280, 800, wOpts.trainMode ? "NN Car Sim - 3D Training World"
                                          : "NN Car Sim - 3D Testing World");
    SetTargetFPS(60);

    Camera3D camera = {};
    camera.position = {0.0f, 38.0f, 44.0f};
    camera.target = {0.0f, 0.0f, 0.0f};
    camera.up = {0.0f, 1.0f, 0.0f};
    camera.fovy = 45.0f;
    camera.projection = CAMERA_PERSPECTIVE;

    float camYaw = 0.45f;
    float camPitch = 0.72f;
    float camDist = 56.0f;

    render::WorldRenderer renderer;
    renderer.init();
    unsigned int spawnCounter = 1;

    while (!WindowShouldClose()) {
        if (IsKeyPressed(KEY_SPACE)) rOpts.paused = !rOpts.paused;
        if (IsKeyPressed(KEY_V)) rOpts.showNetwork = !rOpts.showNetwork;
        if (IsKeyPressed(KEY_ZERO)) rOpts.speedMultiplier = 0.25f;
        if (IsKeyPressed(KEY_ONE)) rOpts.speedMultiplier = 1.0f;
        if (IsKeyPressed(KEY_TWO)) rOpts.speedMultiplier = 2.0f;
        if (IsKeyPressed(KEY_FOUR)) rOpts.speedMultiplier = 4.0f;
        if (wOpts.trainMode && IsKeyPressed(KEY_EIGHT)) rOpts.speedMultiplier = 8.0f;

        if (IsKeyPressed(KEY_C)) {
            if (wOpts.trainMode) {
                rOpts.hasTrainWaypoint = false;
                for (auto& c : sim.carsMutable()) c.clearWaypoint();
            } else if (rOpts.followCarIndex >= 0) {
                sim.clearCarWaypoint(rOpts.followCarIndex);
            }
        }

        if (!wOpts.trainMode) {
            if (IsKeyPressed(KEY_R)) {
                sim.reset(wOpts.initialCars, &sharedBrain, wOpts.seed + spawnCounter++, true);
                rOpts.followCarIndex = -1;
            }
            if (IsKeyPressed(KEY_N)) {
                sim.spawnCar(&sharedBrain, wOpts.seed + spawnCounter++);
            }
            if (IsKeyPressed(KEY_TAB)) {
                if (sim.cars().empty()) {
                    rOpts.followCarIndex = -1;
                } else {
                    rOpts.followCarIndex++;
                    if (rOpts.followCarIndex >= static_cast<int>(sim.cars().size())) {
                        rOpts.followCarIndex = -1;
                    }
                }
            }
        }

        // Mouse picking: Left-Click to select car or set waypoint on road/ground
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
            Ray mouseRay = GetMouseRay(GetMousePosition(), camera);
            if (wOpts.trainMode) {
                sim::Vec2 wp;
                if (pickGroundPoint(mouseRay, sim.road().mapLimit(), wp)) {
                    rOpts.hasTrainWaypoint = true;
                    rOpts.trainWaypoint = wp;
                    sim.setAllWaypoints(wp);
                }
            } else {
                int hitCar = pickCarIndex(mouseRay, sim);
                if (hitCar >= 0) {
                    rOpts.followCarIndex = hitCar;
                } else if (rOpts.followCarIndex >= 0) {
                    sim::Vec2 wp;
                    if (pickGroundPoint(mouseRay, sim.road().mapLimit(), wp)) {
                        sim.setCarWaypoint(rOpts.followCarIndex, wp);
                    }
                } else {
                    sim::Vec2 wp;
                    if (pickGroundPoint(mouseRay, sim.road().mapLimit(), wp)) {
                        sim.setAllWaypoints(wp);
                    }
                }
            }
        }

        // Camera orbit / pan / zoom
        if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
            Vector2 delta = GetMouseDelta();
            camYaw -= delta.x * 0.006f;
            camPitch += delta.y * 0.006f;
            if (camPitch < 0.10f) camPitch = 0.10f;
            if (camPitch > 1.45f) camPitch = 1.45f;
        }
        float wheel = GetMouseWheelMove();
        if (wheel != 0.0f) {
            camDist -= wheel * 3.5f;
            if (camDist < 6.0f) camDist = 6.0f;
            if (camDist > 160.0f) camDist = 160.0f;
        }

        if (!wOpts.trainMode && rOpts.followCarIndex >= 0 &&
            rOpts.followCarIndex < static_cast<int>(sim.cars().size())) {
            const auto& targetC = sim.cars()[static_cast<size_t>(rOpts.followCarIndex)];
            camera.target = {static_cast<float>(targetC.x()), 0.5f, static_cast<float>(targetC.z())};
        } else {
            float panSpeed = 35.0f * GetFrameTime();
            float fwdX = -std::sin(camYaw);
            float fwdZ = -std::cos(camYaw);
            float rightX = std::cos(camYaw);
            float rightZ = -std::sin(camYaw);

            if (IsKeyDown(KEY_W)) { camera.target.x += fwdX * panSpeed; camera.target.z += fwdZ * panSpeed; }
            if (IsKeyDown(KEY_S)) { camera.target.x -= fwdX * panSpeed; camera.target.z -= fwdZ * panSpeed; }
            if (IsKeyDown(KEY_D)) { camera.target.x += rightX * panSpeed; camera.target.z += rightZ * panSpeed; }
            if (IsKeyDown(KEY_A)) { camera.target.x -= rightX * panSpeed; camera.target.z -= rightZ * panSpeed; }
        }

        camera.position.x = camera.target.x + camDist * std::cos(camPitch) * std::sin(camYaw);
        camera.position.y = camera.target.y + camDist * std::sin(camPitch);
        camera.position.z = camera.target.z + camDist * std::cos(camPitch) * std::cos(camYaw);

        // Step simulation
        if (!rOpts.paused) {
            const double fixedDt = (rOpts.speedMultiplier < 1.0f) ? (1.0 / 60.0) * rOpts.speedMultiplier : (1.0 / 60.0);
            int subIters = (rOpts.speedMultiplier >= 1.0f) ? static_cast<int>(rOpts.speedMultiplier) : 1;
            for (int step = 0; step < subIters; ++step) {
                sim.step(fixedDt);

                if (wOpts.trainMode) {
                    ++candSteps;
                    sim::SimStats st = sim.stats();
                    bool resetTriggered = (st.activeCars == 0 || candSteps >= wOpts.maxStepsPerCand);
                    if (resetTriggered) {
                        if (st.activeCars == 0) {
                            ++rOpts.trainResets;
                        }
                        double totalFit = 0.0;
                        for (const auto& c : sim.cars()) {
                            totalFit += c.fitness();
                        }
                        genScores[static_cast<size_t>(candIdx)] =
                            (st.totalCars > 0) ? (totalFit / static_cast<double>(st.totalCars)) : 0.0;

                        ++candIdx;
                        if (candIdx >= tCfg.populationSize) {
                            trainer.evolve(genScores);
                            trainer.bestBrain().save(wOpts.weightsPath);
                            candIdx = 0;
                            rOpts.trainGen = trainer.generation();
                            rOpts.trainBestFitness = trainer.bestFitness();
                        }
                        rOpts.trainCandidate = candIdx;
                        startTrainEpisode(wOpts.seed + static_cast<unsigned int>(rOpts.trainGen * 131 + candIdx));
                    }
                }
            }
        }

        // Render
        BeginDrawing();
        ClearBackground({135, 195, 235, 255});

        BeginMode3D(camera);
        renderer.drawWorld(sim, rOpts);
        EndMode3D();

        renderer.drawHud(sim, rOpts, weightsLoaded);
        if (rOpts.showNetwork && !sim.cars().empty()) {
            int visIdx = rOpts.followCarIndex;
            if (visIdx < 0 || visIdx >= static_cast<int>(sim.cars().size())) {
                visIdx = 0;
                for (size_t i = 0; i < sim.cars().size(); ++i) {
                    if (sim.cars()[i].isAlive()) {
                        visIdx = static_cast<int>(i);
                        break;
                    }
                }
            }
            const auto& visC = sim.cars()[static_cast<size_t>(visIdx)];
            const nn::NeuralNetwork& visBrain = visC.brain() ? *visC.brain() : sharedBrain;
            static const std::vector<const char*> carLabels = {
                "Throttle", "Steer"
            };
            char subBuf[64];
            std::snprintf(subBuf, sizeof(subBuf), "Car #%d", visC.id());
            renderer.drawNetworkPanel(visBrain, visC.lastActivations(), carLabels, subBuf);
        }
        EndDrawing();
    }

    if (wOpts.trainMode) {
        trainer.bestBrain().save(wOpts.weightsPath);
    }

    renderer.shutdown();
    CloseWindow();
    return 0;
}

int main(int argc, char* argv[]) {
    WorldOptions wOpts = parseArgs(argc, argv);
    if (wOpts.carMode) {
        return runCarWorld(wOpts);
    }
    return runHumanWorld(wOpts);
}
