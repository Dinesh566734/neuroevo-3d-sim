#include "render/WorldRenderer.hpp"

#include "raymath.h"
#include "rlgl.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace render {

namespace {

Color getRunnerColor(int colorId, bool alive) {
    if (!alive) {
        return {105, 105, 115, 255};
    }
    static const Color palette[6] = {
        {225, 65, 70, 255},   // Crimson
        {55, 145, 240, 255},  // Cobalt
        {245, 175, 45, 255},  // Amber
        {50, 200, 125, 255},  // Emerald
        {170, 85, 235, 255},  // Violet
        {45, 205, 220, 255}   // Cyan
    };
    return palette[colorId % 6];
}

Vector3 toV3(const sim::Vec3& v) {
    return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)};
}

Matrix makeBasisMatrix(Vector3 X, Vector3 Y, Vector3 Z, Vector3 T) {
    Matrix m = MatrixIdentity();
    m.m0 = X.x; m.m4 = Y.x; m.m8  = Z.x; m.m12 = T.x;
    m.m1 = X.y; m.m5 = Y.y; m.m9  = Z.y; m.m13 = T.y;
    m.m2 = X.z; m.m6 = Y.z; m.m10 = Z.z; m.m14 = T.z;
    return m;
}

/// Build a unit cylinder along +Y from y=0 to y=1 with top radius rTop/rBot taper
Mesh genTaperedLimbMesh(float rBot, float rTop, int slices = 16) {
    Mesh m = {};
    int triCount = slices * 2;
    int vertCount = triCount * 3;
    std::vector<float> verts;
    std::vector<float> norms;
    std::vector<float> uvs;
    verts.reserve(vertCount * 3);
    norms.reserve(vertCount * 3);
    uvs.reserve(vertCount * 2);

    auto pushV = [&](float x, float y, float z, float nx, float ny, float nz, float u, float v) {
        verts.push_back(x); verts.push_back(y); verts.push_back(z);
        norms.push_back(nx); norms.push_back(ny); norms.push_back(nz);
        uvs.push_back(u); uvs.push_back(v);
    };

    for (int i = 0; i < slices; ++i) {
        float a0 = (2.0f * PI * i) / slices;
        float a1 = (2.0f * PI * (i + 1)) / slices;
        float c0 = std::cos(a0), s0 = std::sin(a0);
        float c1 = std::cos(a1), s1 = std::sin(a1);

        // Two triangles per quad
        pushV(c0 * rBot, 0.0f, s0 * rBot, c0, 0.0f, s0, 0.0f, 0.0f);
        pushV(c0 * rTop, 1.0f, s0 * rTop, c0, 0.0f, s0, 0.0f, 1.0f);
        pushV(c1 * rTop, 1.0f, s1 * rTop, c1, 0.0f, s1, 1.0f, 1.0f);

        pushV(c0 * rBot, 0.0f, s0 * rBot, c0, 0.0f, s0, 0.0f, 0.0f);
        pushV(c1 * rTop, 1.0f, s1 * rTop, c1, 0.0f, s1, 1.0f, 1.0f);
        pushV(c1 * rBot, 0.0f, s1 * rBot, c1, 0.0f, s1, 1.0f, 0.0f);
    }

    m.vertexCount = vertCount;
    m.triangleCount = triCount;
    m.vertices = static_cast<float*>(MemAlloc(verts.size() * sizeof(float)));
    m.normals = static_cast<float*>(MemAlloc(norms.size() * sizeof(float)));
    m.texcoords = static_cast<float*>(MemAlloc(uvs.size() * sizeof(float)));
    std::copy(verts.begin(), verts.end(), m.vertices);
    std::copy(norms.begin(), norms.end(), m.normals);
    std::copy(uvs.begin(), uvs.end(), m.texcoords);
    UploadMesh(&m, false);
    return m;
}

} // namespace

void WorldRenderer::init() {
    const char* candidates[] = {
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf"
    };
    for (const char* path : candidates) {
        if (FileExists(path)) {
            uiFont_ = LoadFontEx(path, 24, nullptr, 0);
            if (uiFont_.texture.id > 0) {
                SetTextureFilter(uiFont_.texture, TEXTURE_FILTER_BILINEAR);
                hasCustomFont_ = true;
                break;
            }
        }
    }
    if (!hasCustomFont_) {
        uiFont_ = GetFontDefault();
    }

    unitSphere_ = GenMeshSphere(1.0f, 16, 12);
    unitCylinder_ = genTaperedLimbMesh(1.0f, 1.0f, 14);
    taperedTorso_ = genTaperedLimbMesh(0.76f, 1.05f, 16); // V-taper athletic torso
    matPrimary_ = LoadMaterialDefault();
    matJoint_ = LoadMaterialDefault();
    matAccent_ = LoadMaterialDefault();
    hasMeshes_ = true;
}

void WorldRenderer::shutdown() {
    if (hasMeshes_) {
        UnloadMesh(unitSphere_);
        UnloadMesh(unitCylinder_);
        UnloadMesh(taperedTorso_);
        hasMeshes_ = false;
    }
    if (hasCustomFont_) {
        UnloadFont(uiFont_);
        hasCustomFont_ = false;
    }
}

void WorldRenderer::drawUiText(const char* text, float x, float y, float size, Color col) const {
    if (hasCustomFont_) {
        DrawTextEx(uiFont_, text, {x, y}, size, 0.8f, col);
    } else {
        DrawText(text, static_cast<int>(x), static_cast<int>(y), static_cast<int>(size), col);
    }
}

void WorldRenderer::drawWorld(const sim::HumanWorldSim& sim, const RenderOptions& opts) const {
    drawArena(sim);
    drawWaypoints(sim, opts);
    drawHumans(sim, opts);
}

void WorldRenderer::drawArena(const sim::HumanWorldSim& sim) const {
    float half = static_cast<float>(sim.arenaHalfSize());
    DrawPlane({0.0f, 0.0f, 0.0f}, {half * 2.2f, half * 2.2f}, {56, 98, 64, 255});
    DrawGrid(45, 2.0f);
    DrawCubeWires({0.0f, 0.25f, 0.0f}, half * 2.0f, 0.5f, half * 2.0f, Fade(RAYWHITE, 0.45f));
}

void WorldRenderer::drawWaypoints(const sim::HumanWorldSim& sim, const RenderOptions& opts) const {
    auto drawBeacon = [](float wx, float wz, Color col) {
        DrawCylinder({wx, 0.0f, wz}, 1.0f, 1.0f, 0.08f, 18, Fade(col, 0.55f));
        DrawCylinder({wx, 0.05f, wz}, 0.07f, 0.07f, 2.6f, 10, col);
        DrawSphere({wx, 2.75f, wz}, 0.26f, col);
    };

    if (opts.trainMode && opts.hasTrainWaypoint) {
        drawBeacon(static_cast<float>(opts.trainWaypoint.x),
                   static_cast<float>(opts.trainWaypoint.z),
                   GOLD);
    }

    const auto& humans = sim.humans();
    for (size_t i = 0; i < humans.size(); ++i) {
        const auto& h = humans[i];
        if (!h.hasWaypoint() || !h.isAlive()) continue;

        float wx = static_cast<float>(h.waypoint().x);
        float wz = static_cast<float>(h.waypoint().z);
        bool isSelected = (static_cast<int>(i) == opts.followHumanIndex);
        Color col = isSelected ? SKYBLUE : Fade(SKYBLUE, 0.50f);

        if (!opts.trainMode) {
            drawBeacon(wx, wz, col);
        }
        DrawLine3D({static_cast<float>(h.x()), 0.25f, static_cast<float>(h.z())},
                   {wx, 0.25f, wz},
                   col);
    }
}

void WorldRenderer::drawLimbSegment(Vector3 a, Vector3 b, float rA, float rB, Color col) const {
    Vector3 diff = Vector3Subtract(b, a);
    float len = Vector3Length(diff);
    if (len < 1e-4f) return;

    Vector3 Y = Vector3Scale(diff, 1.0f / len);
    Vector3 ref = (std::abs(Y.y) < 0.92f) ? Vector3{0.0f, 1.0f, 0.0f} : Vector3{1.0f, 0.0f, 0.0f};
    Vector3 X = Vector3Normalize(Vector3CrossProduct(ref, Y));
    Vector3 Z = Vector3CrossProduct(Y, X);

    float avgR = 0.5f * (rA + rB);
    Matrix m = makeBasisMatrix(Vector3Scale(X, avgR), Vector3Scale(Y, len), Vector3Scale(Z, avgR), a);

    Material mat = matPrimary_;
    mat.maps[MATERIAL_MAP_DIFFUSE].color = col;
    DrawMesh(unitCylinder_, mat, m);
}

void WorldRenderer::drawHumans(const sim::HumanWorldSim& sim, const RenderOptions& opts) const {
    const auto& humans = sim.humans();
    Color jointCol = {42, 46, 54, 255};
    Color skinCol  = {232, 194, 165, 255};
    Color visorCol = {22, 26, 34, 255};
    Color soleCol  = {240, 240, 245, 255};

    for (size_t idx = 0; idx < humans.size(); ++idx) {
        const auto& h = humans[idx];
        Color suitCol = getRunnerColor(h.colorId(), h.isAlive());
        Color limbCol = h.isAlive() ? Color{58, 64, 76, 255} : Color{85, 85, 92, 255};
        bool isFollowed = (static_cast<int>(idx) == opts.followHumanIndex);

        const auto& n = h.nodes();
        Vector3 pelvis = toV3(n[sim::NODE_PELVIS].pos);
        Vector3 chest  = toV3(n[sim::NODE_CHEST].pos);
        Vector3 head   = toV3(n[sim::NODE_HEAD].pos);
        Vector3 kneeL  = toV3(n[sim::NODE_KNEE_L].pos);
        Vector3 ankleL = toV3(n[sim::NODE_ANKLE_L].pos);
        Vector3 toeL   = toV3(n[sim::NODE_TOE_L].pos);
        Vector3 kneeR  = toV3(n[sim::NODE_KNEE_R].pos);
        Vector3 ankleR = toV3(n[sim::NODE_ANKLE_R].pos);
        Vector3 toeR   = toV3(n[sim::NODE_TOE_R].pos);
        Vector3 elbowL = toV3(n[sim::NODE_ELBOW_L].pos);
        Vector3 handL  = toV3(n[sim::NODE_HAND_L].pos);
        Vector3 elbowR = toV3(n[sim::NODE_ELBOW_R].pos);
        Vector3 handR  = toV3(n[sim::NODE_HAND_R].pos);

        Vector3 tUp    = Vector3Normalize(toV3(h.torsoUp()));
        Vector3 tFwd   = Vector3Normalize(toV3(h.torsoForward()));
        Vector3 tRight = Vector3Normalize(toV3(h.torsoRight()));

        // 1. Soft ground shadow under pelvis
        DrawCylinder({pelvis.x, 0.005f, pelvis.z}, 0.32f, 0.32f, 0.01f, 16, Fade(BLACK, 0.35f));

        // Foot-strike contact rings
        if (h.isAlive()) {
            if (n[sim::NODE_ANKLE_L].onGround || n[sim::NODE_TOE_L].onGround) {
                DrawCylinderWires({ankleL.x, 0.01f, ankleL.z}, 0.14f, 0.14f, 0.01f, 12, Fade(SKYBLUE, 0.65f));
            }
            if (n[sim::NODE_ANKLE_R].onGround || n[sim::NODE_TOE_R].onGround) {
                DrawCylinderWires({ankleR.x, 0.01f, ankleR.z}, 0.14f, 0.14f, 0.01f, 12, Fade(GOLD, 0.65f));
            }
        }

        // 2. Pelvis & V-Tapered Athletic Torso
        Vector3 hipL = Vector3Add(pelvis, Vector3Scale(tRight, -static_cast<float>(sim::Human::HIP_HALF_WIDTH)));
        Vector3 hipR = Vector3Add(pelvis, Vector3Scale(tRight,  static_cast<float>(sim::Human::HIP_HALF_WIDTH)));
        Vector3 shL  = Vector3Add(chest,  Vector3Scale(tRight, -static_cast<float>(sim::Human::SHOULDER_HALF_WIDTH)));
        Vector3 shR  = Vector3Add(chest,  Vector3Scale(tRight,  static_cast<float>(sim::Human::SHOULDER_HALF_WIDTH)));

        // Pelvis capsule
        drawLimbSegment(hipL, hipR, 0.105f, 0.105f, limbCol);
        DrawSphere(pelvis, 0.115f, suitCol);

        // V-tapered chest mesh aligned from pelvis to chest
        float torsoLen = Vector3Distance(pelvis, chest);
        Matrix torsoM = makeBasisMatrix(
            Vector3Scale(tRight, 0.17f),
            Vector3Scale(tUp, torsoLen),
            Vector3Scale(tFwd, 0.115f),
            pelvis
        );
        Material torsoMat = matPrimary_;
        torsoMat.maps[MATERIAL_MAP_DIFFUSE].color = suitCol;
        DrawMesh(taperedTorso_, torsoMat, torsoM);

        // Shoulder bar & NN chest core emblem
        drawLimbSegment(shL, shR, 0.075f, 0.075f, suitCol);
        Vector3 chestCore = Vector3Add(Vector3Lerp(pelvis, chest, 0.68f), Vector3Scale(tFwd, 0.115f));
        DrawSphere(chestCore, 0.042f, h.isAlive() ? SKYBLUE : DARKGRAY);

        // 3. Neck, Head & Forward Visor
        drawLimbSegment(chest, head, 0.055f, 0.048f, skinCol);
        DrawSphere(head, 0.115f, h.isAlive() ? suitCol : jointCol);
        Vector3 visorPos = Vector3Add(head, Vector3Add(Vector3Scale(tFwd, 0.085f), Vector3Scale(tUp, 0.015f)));
        DrawSphere(visorPos, 0.068f, visorCol);

        // 4. Legs (Hip sphere -> Thigh -> Knee sphere -> Shin -> Ankle sphere -> Athletic Shoe)
        auto drawLeg = [&](Vector3 hip, Vector3 knee, Vector3 ankle, Vector3 toe) {
            DrawSphere(hip, 0.085f, jointCol);
            drawLimbSegment(hip, knee, 0.082f, 0.062f, limbCol);
            DrawSphere(knee, 0.068f, suitCol);
            drawLimbSegment(knee, ankle, 0.060f, 0.044f, limbCol);
            DrawSphere(ankle, 0.048f, jointCol);
            // Shoe upper + white sole
            drawLimbSegment(ankle, toe, 0.048f, 0.042f, suitCol);
            DrawSphere(toe, 0.044f, soleCol);
        };
        drawLeg(hipL, kneeL, ankleL, toeL);
        drawLeg(hipR, kneeR, ankleR, toeR);

        // 5. 2-Segment Arms (Shoulder sphere -> Upper Arm -> Elbow sphere -> Forearm -> Hand)
        auto drawArm = [&](Vector3 shoulder, Vector3 elbow, Vector3 hand) {
            DrawSphere(shoulder, 0.068f, suitCol);
            drawLimbSegment(shoulder, elbow, 0.052f, 0.044f, suitCol);
            DrawSphere(elbow, 0.048f, jointCol);
            drawLimbSegment(elbow, hand, 0.042f, 0.034f, skinCol);
            DrawSphere(hand, 0.045f, suitCol);
        };
        drawArm(shL, elbowL, handL);
        drawArm(shR, elbowR, handR);

        if (isFollowed) {
            DrawCylinderWires({pelvis.x, 0.05f, pelvis.z}, 0.55f, 0.55f, 1.8f, 14, LIME);
        }
    }
}

void WorldRenderer::drawHud(const sim::HumanWorldSim& sim,
                            const RenderOptions& opts,
                            bool weightsLoaded) const {
    sim::HumanSimStats st = sim.stats();

    DrawRectangle(12, 12, 420, 226, Fade(BLACK, 0.76f));
    DrawRectangleLines(12, 12, 420, 226, Fade(RAYWHITE, 0.3f));

    drawUiText(opts.trainMode ? "3D Ragdoll NN Training World" : "3D Ragdoll NN Testing World",
               22, 18, 22, opts.trainMode ? GOLD : RAYWHITE);

    char buf[128];
    if (opts.trainMode) {
        double avgPts = 0.0;
        if (!sim.humans().empty()) {
            for (const auto& h : sim.humans()) avgPts += h.points();
            avgPts /= static_cast<double>(sim.humans().size());
        }

        std::snprintf(buf, sizeof(buf), "Gen %d | Cand %d/%d | Best Pts: %.1f",
                      opts.trainGen, opts.trainCandidate + 1, opts.trainPopSize, opts.trainBestFitness);
        drawUiText(buf, 22, 46, 17, LIME);

        std::snprintf(buf, sizeof(buf), "Current Pts: %.1f | Resets: %d | %.2fx %s",
                      avgPts, opts.trainResets, opts.speedMultiplier, opts.paused ? "[PAUSED]" : "");
        drawUiText(buf, 22, 68, 17, SKYBLUE);

        std::snprintf(buf, sizeof(buf), "Falls: %d (Butt: %d, Back: %d) | WP: %d",
                      st.falls, st.buttFalls, st.backFalls, st.waypointsReached);
        drawUiText(buf, 22, 90, 16, (st.falls > 0) ? ORANGE : GREEN);

        if (opts.hasTrainWaypoint) {
            std::snprintf(buf, sizeof(buf), "Train Waypoint: (%.1f, %.1f)",
                          opts.trainWaypoint.x, opts.trainWaypoint.z);
            drawUiText(buf, 22, 114, 16, GOLD);
        } else {
            drawUiText("Click ground to set training waypoint!", 22, 114, 16, ORANGE);
        }

        drawUiText("[LMB Ground] Set Waypoint   [C] Clear Waypoint", 22, 144, 15, LIGHTGRAY);
        drawUiText("[SPACE] Pause   [0] 0.25x  [1/2/4/8] Speed", 22, 164, 15, LIGHTGRAY);
        drawUiText("[RMB Drag] Orbit   [WASD] Pan   [Scroll] Zoom", 22, 184, 15, LIGHTGRAY);
        drawUiText("Auto-resets on fall, butt-fall, or back-fall", 22, 206, 15, GREEN);
    } else {
        drawUiText(weightsLoaded ? "Brain: weights/human_best.nn (Loaded)" : "Brain: Untrained (Random)",
                   22, 46, 16, weightsLoaded ? LIME : ORANGE);

        std::snprintf(buf, sizeof(buf), "Humans: %d / %d alive | Speed: %.2fx %s",
                      st.activeHumans, st.totalHumans, opts.speedMultiplier,
                      opts.paused ? "[PAUSED]" : "");
        drawUiText(buf, 22, 68, 17, SKYBLUE);

        std::snprintf(buf, sizeof(buf), "Falls: %d (Butt: %d, Back: %d) | WP: %d",
                      st.falls, st.buttFalls, st.backFalls, st.waypointsReached);
        drawUiText(buf, 22, 90, 17, (st.falls > 0) ? ORANGE : GREEN);

        if (opts.followHumanIndex >= 0 && opts.followHumanIndex < static_cast<int>(sim.humans().size())) {
            const auto& h = sim.humans()[static_cast<size_t>(opts.followHumanIndex)];
            std::snprintf(buf, sizeof(buf), "Runner #%d: %.1f m/s | Pts: %.1f",
                          h.id(), h.speed(), h.points());
            drawUiText(buf, 22, 114, 16, YELLOW);
        } else {
            drawUiText("Click a runner (or TAB) to select", 22, 114, 16, LIGHTGRAY);
        }

        drawUiText("[LMB Runner] Select   [LMB Ground] Set Waypoint", 22, 144, 15, SKYBLUE);
        drawUiText("[C] Clear Waypoint   [TAB] Cycle Runner", 22, 164, 15, LIGHTGRAY);
        drawUiText("[SPACE] Pause  [0] 0.25x  [1/2/4] Speed  [N] Spawn  [R] Reset", 22, 184, 15, LIGHTGRAY);
        drawUiText("[RMB Drag] Orbit   [WASD] Pan   [Scroll] Zoom", 22, 204, 15, LIGHTGRAY);
    }
}

void WorldRenderer::drawWorld(const sim::TrafficSim& sim, const RenderOptions& opts) const {
    drawRoadNetwork(sim.road());
    drawCars(sim, opts);
}

void WorldRenderer::drawRoadNetwork(const sim::RoadNetwork& road) const {
    float mapLimit = static_cast<float>(road.mapLimit());
    float roadHalf = static_cast<float>(road.roadHalfWidth());
    float roadWidth = roadHalf * 2.0f;
    float mapSize = mapLimit * 2.0f;

    // Ground plane
    DrawPlane({0.0f, -0.02f, 0.0f}, {mapSize * 1.1f, mapSize * 1.1f}, {62, 98, 66, 255});

    // Roads along X and Z
    Color asphalt = {48, 52, 58, 255};
    Color intersectionCol = {56, 60, 68, 255};
    const auto& coords = road.roadPositions();

    for (double c : coords) {
        float cf = static_cast<float>(c);
        DrawCube({0.0f, 0.0f, cf}, mapSize, 0.02f, roadWidth, asphalt);
        DrawCube({cf, 0.002f, 0.0f}, roadWidth, 0.02f, mapSize, asphalt);

        // Dashed yellow centerlines
        for (float p = -mapLimit + 1.5f; p < mapLimit; p += 4.0f) {
            DrawCube({p, 0.015f, cf}, 1.8f, 0.01f, 0.14f, GOLD);
            DrawCube({cf, 0.015f, p}, 0.14f, 0.01f, 1.8f, GOLD);
        }
    }

    // Intersection pads
    for (double rx : coords) {
        for (double rz : coords) {
            DrawCube({static_cast<float>(rx), 0.008f, static_cast<float>(rz)},
                     roadWidth, 0.02f, roadWidth, intersectionCol);
        }
    }

    // Buildings
    static const Color bldgPalette[4] = {
        {135, 145, 160, 255},
        {155, 138, 125, 255},
        {118, 132, 148, 255},
        {148, 152, 138, 255}
    };
    for (const auto& b : road.buildings()) {
        float cx = static_cast<float>(0.5 * (b.minX + b.maxX));
        float cz = static_cast<float>(0.5 * (b.minZ + b.maxZ));
        float sx = static_cast<float>(b.maxX - b.minX);
        float sz = static_cast<float>(b.maxZ - b.minZ);
        float sy = static_cast<float>(b.height);
        Color col = bldgPalette[b.colorId % 4];
        DrawCube({cx, sy * 0.5f, cz}, sx, sy, sz, col);
        DrawCubeWires({cx, sy * 0.5f, cz}, sx, sy, sz, Fade(BLACK, 0.35f));
    }

    // Traffic lights at intersections (cast to int to avoid raylib GREEN/YELLOW/RED macro expansion)
    auto lightToColor = [](sim::LightColor lc) -> Color {
        switch (static_cast<int>(lc)) {
            case 0: return GREEN;
            case 1: return GOLD;
            case 2: return RED;
        }
        return GREEN;
    };

    for (const auto& tl : road.lights()) {
        float ix = static_cast<float>(tl.center.x);
        float iz = static_cast<float>(tl.center.z);
        float off = roadHalf + 0.8f;

        Color nsCol = lightToColor(tl.northSouthColor());
        Color ewCol = lightToColor(tl.eastWestColor());

        // Pole at NE corner of intersection
        DrawCylinder({ix + off, 0.0f, iz - off}, 0.10f, 0.10f, 3.6f, 8, DARKGRAY);
        DrawSphere({ix + off, 3.7f, iz - off}, 0.32f, nsCol);

        // Pole at SW corner of intersection
        DrawCylinder({ix - off, 0.0f, iz + off}, 0.10f, 0.10f, 3.6f, 8, DARKGRAY);
        DrawSphere({ix - off, 3.7f, iz + off}, 0.32f, ewCol);
    }

    // Map boundary wire
    DrawCubeWires({0.0f, 0.5f, 0.0f}, mapSize, 1.0f, mapSize, Fade(RAYWHITE, 0.25f));
}

void WorldRenderer::drawCars(const sim::TrafficSim& sim, const RenderOptions& opts) const {
    const auto& cars = sim.cars();
    for (size_t i = 0; i < cars.size(); ++i) {
        const auto& car = cars[i];
        bool isFollowed = (static_cast<int>(i) == opts.followCarIndex);
        Color bodyCol = getRunnerColor(car.colorId(), car.isAlive());

        float cx = static_cast<float>(car.x());
        float cz = static_cast<float>(car.z());
        float deg = static_cast<float>(-car.heading() * RAD2DEG);

        rlPushMatrix();
        rlTranslatef(cx, 0.0f, cz);
        rlRotatef(deg, 0.0f, 1.0f, 0.0f);

        // Chassis & cabin (local +X is forward)
        DrawCube({0.0f, 0.42f, 0.0f}, 3.2f, 0.55f, 1.6f, bodyCol);
        DrawCubeWires({0.0f, 0.42f, 0.0f}, 3.2f, 0.55f, 1.6f, Fade(BLACK, 0.4f));
        DrawCube({-0.15f, 0.85f, 0.0f}, 1.7f, 0.42f, 1.32f, ColorBrightness(bodyCol, 0.18f));
        DrawCube({0.68f, 0.82f, 0.0f}, 0.18f, 0.32f, 1.24f, {30, 40, 52, 255}); // Windshield

        // Headlights
        DrawCube({1.61f, 0.44f, -0.52f}, 0.06f, 0.16f, 0.28f, car.isAlive() ? YELLOW : DARKGRAY);
        DrawCube({1.61f, 0.44f,  0.52f}, 0.06f, 0.16f, 0.28f, car.isAlive() ? YELLOW : DARKGRAY);

        // 4 Wheels
        Color wheelCol = {28, 30, 34, 255};
        DrawCube({ 1.0f, 0.22f, -0.82f}, 0.62f, 0.44f, 0.22f, wheelCol);
        DrawCube({ 1.0f, 0.22f,  0.82f}, 0.62f, 0.44f, 0.22f, wheelCol);
        DrawCube({-1.0f, 0.22f, -0.82f}, 0.62f, 0.44f, 0.22f, wheelCol);
        DrawCube({-1.0f, 0.22f,  0.82f}, 0.62f, 0.44f, 0.22f, wheelCol);

        rlPopMatrix();

        if (isFollowed) {
            DrawCylinderWires({cx, 0.06f, cz}, 2.0f, 2.0f, 0.9f, 18, LIME);
            if (car.isAlive()) {
                const auto& dists = car.rayDistances();
                const auto& angles = car.rayAngles();
                for (int r = 0; r < sim::NUM_RAY_SENSORS; ++r) {
                    double rayA = car.heading() + angles[r];
                    float ex = cx + static_cast<float>(std::cos(rayA) * dists[r]);
                    float ez = cz + static_cast<float>(std::sin(rayA) * dists[r]);
                    Color rayCol = (dists[r] < 6.0) ? RED : Fade(SKYBLUE, 0.55f);
                    DrawLine3D({cx, 0.45f, cz}, {ex, 0.45f, ez}, rayCol);
                }
            }
        }

        if (car.hasWaypoint() && car.isAlive()) {
            float wx = static_cast<float>(car.waypoint().x);
            float wz = static_cast<float>(car.waypoint().z);
            Color wpCol = isFollowed ? SKYBLUE : Fade(SKYBLUE, 0.45f);
            DrawCylinder({wx, 0.02f, wz}, 1.2f, 1.2f, 0.08f, 18, Fade(wpCol, 0.55f));
            DrawCylinder({wx, 0.05f, wz}, 0.08f, 0.08f, 2.6f, 10, wpCol);
            DrawSphere({wx, 2.75f, wz}, 0.28f, wpCol);
            DrawLine3D({cx, 0.35f, cz}, {wx, 0.35f, wz}, wpCol);
        }
    }
}

void WorldRenderer::drawHud(const sim::TrafficSim& sim,
                            const RenderOptions& opts,
                            bool weightsLoaded) const {
    sim::SimStats st = sim.stats();

    DrawRectangle(12, 12, 440, 226, Fade(BLACK, 0.76f));
    DrawRectangleLines(12, 12, 440, 226, Fade(RAYWHITE, 0.3f));

    drawUiText(opts.trainMode ? "3D Car Traffic NN Training World" : "3D Car Traffic NN Testing World",
               22, 18, 22, opts.trainMode ? GOLD : RAYWHITE);

    char buf[128];
    if (opts.trainMode) {
        double avgPts = 0.0;
        if (!sim.cars().empty()) {
            for (const auto& c : sim.cars()) avgPts += c.points();
            avgPts /= static_cast<double>(sim.cars().size());
        }

        std::snprintf(buf, sizeof(buf), "Gen %d | Cand %d/%d | Best Pts: %.1f",
                      opts.trainGen, opts.trainCandidate + 1, opts.trainPopSize, opts.trainBestFitness);
        drawUiText(buf, 22, 46, 17, LIME);

        std::snprintf(buf, sizeof(buf), "Current Pts: %.1f | Resets: %d | %.2fx %s",
                      avgPts, opts.trainResets, opts.speedMultiplier, opts.paused ? "[PAUSED]" : "");
        drawUiText(buf, 22, 68, 17, SKYBLUE);

        std::snprintf(buf, sizeof(buf), "Active: %d/%d | Collisions: %d | RedLt: %d | Lane: %d",
                      st.activeCars, st.totalCars, st.collisions, st.redLightViolations, st.laneViolations);
        drawUiText(buf, 22, 90, 16, (st.collisions > 0 || st.redLightViolations > 0) ? ORANGE : GREEN);

        drawUiText("Evaluating candidate brains on city road grid...", 22, 114, 16, GOLD);
        drawUiText("[LMB Road] Set Waypoint   [C] Clear Waypoint", 22, 144, 15, LIGHTGRAY);
        drawUiText("[SPACE] Pause   [0] 0.25x  [1/2/4/8] Speed", 22, 164, 15, LIGHTGRAY);
        drawUiText("[RMB Drag] Orbit   [WASD] Pan   [Scroll] Zoom", 22, 184, 15, LIGHTGRAY);
        drawUiText("Auto-resets when all cars crash or time expires", 22, 206, 15, GREEN);
    } else {
        drawUiText(weightsLoaded ? "Brain: weights/best_brain.nn (Loaded)" : "Brain: Untrained (Random)",
                   22, 46, 16, weightsLoaded ? LIME : ORANGE);

        std::snprintf(buf, sizeof(buf), "Cars: %d / %d alive | Speed: %.2fx %s",
                      st.activeCars, st.totalCars, opts.speedMultiplier,
                      opts.paused ? "[PAUSED]" : "");
        drawUiText(buf, 22, 68, 17, SKYBLUE);

        std::snprintf(buf, sizeof(buf), "Collisions: %d | Red Lights: %d | Lane: %d",
                      st.collisions, st.redLightViolations, st.laneViolations);
        drawUiText(buf, 22, 90, 17, (st.collisions > 0 || st.redLightViolations > 0) ? ORANGE : GREEN);

        if (opts.followCarIndex >= 0 && opts.followCarIndex < static_cast<int>(sim.cars().size())) {
            const auto& c = sim.cars()[static_cast<size_t>(opts.followCarIndex)];
            std::snprintf(buf, sizeof(buf), "Car #%d: %.1f m/s | Pts: %.1f %s",
                          c.id(), c.speed(), c.points(), c.isAlive() ? "" : "[CRASHED]");
            drawUiText(buf, 22, 114, 16, YELLOW);
        } else {
            drawUiText("Click a car (or TAB) to select & show rays", 22, 114, 16, LIGHTGRAY);
        }

        drawUiText("[LMB Car] Select   [LMB Road] Set Waypoint", 22, 144, 15, SKYBLUE);
        drawUiText("[C] Clear Waypoint   [TAB] Cycle Car", 22, 164, 15, LIGHTGRAY);
        drawUiText("[SPACE] Pause  [0] 0.25x  [1/2/4] Speed  [N] Spawn  [R] Reset", 22, 184, 15, LIGHTGRAY);
        drawUiText("[RMB Drag] Orbit   [WASD] Pan   [Scroll] Zoom", 22, 204, 15, LIGHTGRAY);
    }
}

void WorldRenderer::drawNetworkPanel(const nn::NeuralNetwork& brain,
                                     const std::vector<std::vector<double>>& activations,
                                     const std::vector<const char*>& outputLabels,
                                     const char* subtitle) const {
    const auto& layerSizes = brain.layerSizes();
    if (layerSizes.size() < 2) return;

    int screenW = GetScreenWidth();
    int screenH = GetScreenHeight();
    float panelW = 470.0f;
    float panelH = static_cast<float>(screenH - 24);
    if (panelH > 580.0f) panelH = 580.0f;
    if (panelH < 320.0f) panelH = 320.0f;
    float px = static_cast<float>(screenW) - panelW - 12.0f;
    float py = 12.0f;

    // Dark-glass backdrop
    DrawRectangleRounded({px, py, panelW, panelH}, 0.03f, 8, {10, 14, 22, 218});
    DrawRectangleRoundedLines({px, py, panelW, panelH}, 0.03f, 8, 1.5f, Fade(SKYBLUE, 0.45f));

    drawUiText("Neural Network Live Brain", px + 16.0f, py + 12.0f, 20, GOLD);

    // Topology string
    std::string topoStr = "Layers: ";
    for (size_t l = 0; l < layerSizes.size(); ++l) {
        topoStr += std::to_string(layerSizes[l]);
        if (l + 1 < layerSizes.size()) topoStr += " -> ";
    }
    if (subtitle && subtitle[0] != '\0') {
        topoStr += "  |  ";
        topoStr += subtitle;
    }
    drawUiText(topoStr.c_str(), px + 16.0f, py + 36.0f, 15, SKYBLUE);
    drawUiText("[V] Toggle NN View", px + panelW - 142.0f, py + 14.0f, 14, LIGHTGRAY);

    // Graph area
    float gx0 = px + 34.0f;
    float gx1 = px + panelW - 118.0f; // Leave room on right for output decision labels & bars
    float gy0 = py + 76.0f;
    float gy1 = py + panelH - 36.0f;
    float gh = gy1 - gy0;

    size_t numLayers = layerSizes.size();
    std::vector<std::vector<Vector2>> nodePos(numLayers);
    for (size_t l = 0; l < numLayers; ++l) {
        float lx = gx0 + (gx1 - gx0) * (static_cast<float>(l) / static_cast<float>(numLayers - 1));
        int count = layerSizes[l];
        nodePos[l].resize(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            float t = (count > 1) ? (static_cast<float>(i) / static_cast<float>(count - 1)) : 0.5f;
            float ly = gy0 + t * gh;
            nodePos[l][static_cast<size_t>(i)] = {lx, ly};
        }
    }

    auto getAct = [&](size_t l, int i) -> float {
        if (l < activations.size() && static_cast<size_t>(i) < activations[l].size()) {
            double v = activations[l][static_cast<size_t>(i)];
            if (v > 1.0) v = 1.0;
            if (v < -1.0) v = -1.0;
            return static_cast<float>(v);
        }
        return 0.0f;
    };

    // 1. Synaptic connections (glow with signal = srcAct * weight)
    const auto& weights = brain.weights();
    for (size_t l = 0; l + 1 < numLayers && l < weights.size(); ++l) {
        int inCount = layerSizes[l];
        int outCount = layerSizes[l + 1];
        const auto& W = weights[l];

        for (int i = 0; i < inCount; ++i) {
            float srcAct = getAct(l, i);
            Vector2 pA = nodePos[l][static_cast<size_t>(i)];
            for (int j = 0; j < outCount; ++j) {
                float w = static_cast<float>(W[static_cast<size_t>(i) * outCount + j]);
                float signal = srcAct * w;
                float absSig = std::abs(signal);

                // Base faint structural wire + glowing active signal
                if (absSig < 0.08f) {
                    if (std::abs(w) > 0.35f) {
                        DrawLineEx(pA, nodePos[l + 1][static_cast<size_t>(j)], 1.0f, Fade(DARKGRAY, 0.14f));
                    }
                    continue;
                }

                float strength = std::min(1.0f, absSig / 1.5f);
                Color sigCol = (signal >= 0.0f) ? Color{55, 235, 195, 255} : Color{255, 105, 70, 255};
                float thick = 1.0f + strength * 2.2f;
                DrawLineEx(pA, nodePos[l + 1][static_cast<size_t>(j)], thick, Fade(sigCol, 0.15f + 0.65f * strength));
            }
        }
    }

    // 2. Neurons with glowing activation lights
    for (size_t l = 0; l < numLayers; ++l) {
        int count = layerSizes[l];
        bool isOutput = (l + 1 == numLayers);
        bool isInput = (l == 0);
        float baseR = isOutput ? 8.5f : (count > 20 ? 4.6f : 6.2f);

        // Layer column title
        const char* layerTitle = isInput ? "Input" : (isOutput ? "Decision" : (l == 1 ? "Hidden 1" : "Hidden 2"));
        float titleX = nodePos[l][0].x - (isOutput ? 26.0f : 22.0f);
        drawUiText(layerTitle, titleX, gy0 - 22.0f, 13, isOutput ? GOLD : LIGHTGRAY);

        for (int i = 0; i < count; ++i) {
            Vector2 p = nodePos[l][static_cast<size_t>(i)];
            float act = getAct(l, i);
            float mag = std::abs(act);

            auto lerpCol = [](Color a, Color b, float t) -> Color {
                return {
                    static_cast<unsigned char>(a.r + (b.r - a.r) * t),
                    static_cast<unsigned char>(a.g + (b.g - a.g) * t),
                    static_cast<unsigned char>(a.b + (b.b - a.b) * t),
                    255
                };
            };
            Color glowCol = (act >= 0.0f) ? Color{55, 240, 190, 255} : Color{255, 105, 70, 255};
            Color coreCol = (mag < 0.06f) ? Color{45, 52, 66, 255} : lerpCol({60, 70, 88, 255}, glowCol, std::min(1.0f, 0.25f + mag * 0.85f));

            // Multi-layer radial glow halo
            if (mag > 0.06f) {
                float haloMult = isOutput ? 2.8f : 2.1f;
                DrawCircleV(p, baseR * (1.4f + mag * haloMult), Fade(glowCol, 0.10f * mag));
                DrawCircleV(p, baseR * (1.15f + mag * (haloMult * 0.55f)), Fade(glowCol, 0.22f * mag));
            }

            DrawCircleV(p, baseR, coreCol);
            DrawCircleLines(static_cast<int>(p.x), static_cast<int>(p.y), baseR,
                            isOutput ? Fade(RAYWHITE, 0.75f) : Fade(RAYWHITE, 0.35f));

            // Bright white center spark for strong activations/decisions
            if (mag > 0.45f) {
                DrawCircleV(p, baseR * 0.42f, Fade(WHITE, 0.4f + 0.5f * mag));
            }

            // Output decision labels & live [-1, +1] meter bars
            if (isOutput) {
                const char* lbl = (static_cast<size_t>(i) < outputLabels.size()) ? outputLabels[static_cast<size_t>(i)] : "Out";
                drawUiText(lbl, p.x + 15.0f, p.y - 12.0f, 13, RAYWHITE);

                float barX = p.x + 15.0f;
                float barY = p.y + 4.0f;
                float barW = 84.0f;
                float barH = 6.0f;
                DrawRectangle(static_cast<int>(barX), static_cast<int>(barY),
                              static_cast<int>(barW), static_cast<int>(barH), {35, 42, 54, 255});
                float midX = barX + barW * 0.5f;
                float fillW = (barW * 0.5f) * mag;
                float fillX = (act >= 0.0f) ? midX : (midX - fillW);
                DrawRectangle(static_cast<int>(fillX), static_cast<int>(barY),
                              static_cast<int>(fillW), static_cast<int>(barH), glowCol);
                DrawLine(static_cast<int>(midX), static_cast<int>(barY - 1),
                         static_cast<int>(midX), static_cast<int>(barY + barH + 1), Fade(WHITE, 0.5f));
            }
        }
    }
}

} // namespace render
