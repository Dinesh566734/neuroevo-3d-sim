#pragma once

#include "nn/NeuralNetwork.hpp"
#include "sim/Math.hpp"

#include <array>
#include <vector>

namespace sim {

constexpr int HUMAN_NN_INPUT_COUNT = 28;
constexpr int HUMAN_NN_OUTPUT_COUNT = 9;

enum class FallReason {
    NONE = 0,
    FELL_ON_BUTT,
    FELL_ON_BACK,
    FELL_DOWN,
    STALLED
};

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vec3() = default;
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }

    double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3 cross(const Vec3& o) const {
        return {
            y * o.z - z * o.y,
            z * o.x - x * o.z,
            x * o.y - y * o.x
        };
    }
    double lengthSq() const { return x * x + y * y + z * z; }
    double length() const { return std::sqrt(lengthSq()); }
    Vec3 normalized() const {
        double len = length();
        return (len > 1e-9) ? Vec3(x / len, y / len, z / len) : Vec3(0.0, 1.0, 0.0);
    }
};

enum RagdollNodeId {
    NODE_PELVIS = 0,
    NODE_CHEST,
    NODE_HEAD,
    NODE_KNEE_L,
    NODE_ANKLE_L,
    NODE_TOE_L,
    NODE_KNEE_R,
    NODE_ANKLE_R,
    NODE_TOE_R,
    NODE_ELBOW_L,
    NODE_HAND_L,
    NODE_ELBOW_R,
    NODE_HAND_R,
    NODE_COUNT
};

struct RagdollNode {
    Vec3 pos;
    Vec3 prevPos;
    Vec3 vel;
    double invMass = 1.0;
    double radius = 0.07;
    bool onGround = false;
};

/**
 * @brief 13-node / 12-bone 3D XPBD Ragdoll Human with anatomical joint limits,
 *        heel-toe ground traction, gravity, collisions, and NN muscle control.
 */
class Human {
public:
    Human() = default;
    Human(int id, double x, double z, double heading, int colorId = 0);

    void setBrain(const nn::NeuralNetwork* brain) { brain_ = brain; }
    const nn::NeuralNetwork* brain() const { return brain_; }
    const std::vector<std::vector<double>>& lastActivations() const { return lastActivations_; }

    /// Run NN forward pass (if alive), step 3D ragdoll physics + gravity + collisions.
    void step(double dt);

    /// Collide ragdoll body nodes against another human's ragdoll nodes.
    void resolveCollisionWith(Human& other);

    // Waypoint navigation
    void setWaypoint(const Vec2& wp);
    void clearWaypoint();
    bool hasWaypoint() const { return hasWaypoint_; }
    const Vec2& waypoint() const { return waypoint_; }
    bool reachedWaypoint() const { return reachedWaypoint_; }
    int waypointsReachedCount() const { return waypointsReachedCount_; }

    // State accessors
    int id() const { return id_; }
    double x() const { return nodes_[NODE_PELVIS].pos.x; }
    double y() const { return nodes_[NODE_PELVIS].pos.y; }
    double z() const { return nodes_[NODE_PELVIS].pos.z; }
    double heading() const { return heading_; }
    double pitch() const { return pitch_; }
    double roll() const { return roll_; }
    double speed() const { return speed_; }
    double radius() const { return 0.42; }
    int colorId() const { return colorId_; }

    // Joint & contact accessors
    double hipL() const { return hipL_; }
    double hipR() const { return hipR_; }
    double kneeL() const { return kneeL_; }
    double kneeR() const { return kneeR_; }
    double ankleL() const { return ankleL_; }
    double ankleR() const { return ankleR_; }
    bool footContactL() const { return nodes_[NODE_ANKLE_L].onGround || nodes_[NODE_TOE_L].onGround; }
    bool footContactR() const { return nodes_[NODE_ANKLE_R].onGround || nodes_[NODE_TOE_R].onGround; }

    const std::array<RagdollNode, NODE_COUNT>& nodes() const { return nodes_; }
    Vec3 torsoForward() const { return torsoFwd_; }
    Vec3 torsoUp() const { return torsoUp_; }
    Vec3 torsoRight() const { return torsoRight_; }

    bool isAlive() const { return alive_; }
    bool hasFallen() const { return fallen_; }
    FallReason fallReason() const { return fallReason_; }

    double distanceTraveled() const { return distanceTraveled_; }
    double fitness() const { return fitness_; }
    double points() const { return fitness_; }
    void addFitness(double delta) { fitness_ += delta; }

    // Anatomical proportions (~1.76m athletic runner)
    static constexpr double HIP_HALF_WIDTH = 0.11;
    static constexpr double SHOULDER_HALF_WIDTH = 0.20;
    static constexpr double THIGH_LEN = 0.41;
    static constexpr double SHIN_LEN = 0.40;
    static constexpr double FOOT_LEN = 0.16;
    static constexpr double TORSO_LEN = 0.48;
    static constexpr double HEAD_LEN = 0.25;
    static constexpr double UPPER_ARM_LEN = 0.28;
    static constexpr double FOREARM_LEN = 0.26;
    static constexpr double STAND_PELVIS_Y = 0.86;

private:
    int id_ = 0;
    int colorId_ = 0;

    std::array<RagdollNode, NODE_COUNT> nodes_{};

    // Derived orientation & joint angles
    double heading_ = 0.0;
    double yawVel_ = 0.0;
    double pitch_ = 0.0;
    double roll_ = 0.0;
    double pitchVel_ = 0.0;
    double rollVel_ = 0.0;
    double speed_ = 0.0;
    Vec3 torsoFwd_{1.0, 0.0, 0.0};
    Vec3 torsoUp_{0.0, 1.0, 0.0};
    Vec3 torsoRight_{0.0, 0.0, 1.0};

    double hipL_ = 0.0;
    double hipR_ = 0.0;
    double kneeL_ = 0.12;
    double kneeR_ = 0.12;
    double ankleL_ = 0.0;
    double ankleR_ = 0.0;
    double prevKneeL_ = 0.12;
    double prevKneeR_ = 0.12;
    double kneeVelL_ = 0.0;
    double kneeVelR_ = 0.0;

    bool prevFootContactL_ = true;
    bool prevFootContactR_ = true;
    int lastStepFoot_ = 0; // 0 = none, 1 = left, 2 = right
    double gaitPhase_ = 0.0;
    double stallTimer_ = 0.0;
    double prevAction_[HUMAN_NN_OUTPUT_COUNT]{};

    bool alive_ = true;
    bool fallen_ = false;
    FallReason fallReason_ = FallReason::NONE;

    bool hasWaypoint_ = false;
    bool reachedWaypoint_ = false;
    int waypointsReachedCount_ = 0;
    Vec2 waypoint_{};
    double prevWaypointDist_ = 0.0;

    double distanceTraveled_ = 0.0;
    double fitness_ = 0.0;

    const nn::NeuralNetwork* brain_ = nullptr;
    std::vector<std::vector<double>> lastActivations_;

    void initRagdoll(double x, double z, double heading);
    void solveDistanceConstraint(int a, int b, double targetDist, double compliance = 0.0);
    void solveSocketDistanceConstraint(int ownerIdx, const Vec3& socketOffset,
                                       int childIdx, double targetDist,
                                       double& outYawCorr, double compliance = 0.0);
    void solveKneeHingeConstraint(const Vec3& hipOffset, int kneeIdx, int ankleIdx,
                                  const Vec3& legRight, double& outYawCorr);
    void solveAnkleHingeConstraint(int kneeIdx, int ankleIdx, int toeIdx, const Vec3& legRight);
    void solveElbowHingeConstraint(const Vec3& shOffset, int elbowIdx, int handIdx, const Vec3& armRight);
    void solveConeConstraint(int rootIdx, int tipIdx, const Vec3& refDir,
                             double maxAngleRad, double boneLen, double compliance = 0.0);
    void updateDerivedOrientation(double dt = 0.0);
    std::vector<double> buildInputs() const;
    void stepRagdollPhysics(double dt, const std::vector<double>* actions);
    bool checkFall();
};

} // namespace sim
