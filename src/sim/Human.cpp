#include "sim/Human.hpp"

#include <algorithm>
#include <cmath>

namespace sim {

namespace {
constexpr double PELVIS_YAW_INERTIA = 0.35;
constexpr double PELVIS_INV_YAW_INERTIA = 1.0 / PELVIS_YAW_INERTIA;
} // namespace

Human::Human(int id, double x, double z, double heading, int colorId)
    : id_(id), colorId_(colorId), heading_(heading) {
    initRagdoll(x, z, heading);
}

void Human::initRagdoll(double x, double z, double heading) {
    heading_ = heading;
    yawVel_ = 0.0;
    pitchVel_ = 0.0;
    rollVel_ = 0.0;
    kneeVelL_ = 0.0;
    kneeVelR_ = 0.0;

    double fx = std::cos(heading);
    double fz = std::sin(heading);
    double rx = -fz;
    double rz = fx;

    auto setNode = [&](int idx, const Vec3& p, double mass, double radius) {
        nodes_[idx].pos = p;
        nodes_[idx].prevPos = p;
        nodes_[idx].vel = {0.0, 0.0, 0.0};
        nodes_[idx].invMass = (mass > 0.0) ? (1.0 / mass) : 0.0;
        nodes_[idx].radius = radius;
        nodes_[idx].onGround = false;
    };

    double py = STAND_PELVIS_Y;
    // Center COM over mid-foot (ankle at 0.0, toe at +FOOT_LEN) for natural balanced stance
    double comX = x + fx * 0.04;
    double comZ = z + fz * 0.04;
    setNode(NODE_PELVIS, {comX, py, comZ}, 16.0, 0.13);
    setNode(NODE_CHEST,  {comX, py + TORSO_LEN, comZ}, 20.0, 0.15);
    setNode(NODE_HEAD,   {comX, py + TORSO_LEN + HEAD_LEN, comZ}, 5.0, 0.11);

    // Left leg (hip -> knee -> ankle -> toe) with slight natural knee bend
    double lx = x - rx * HIP_HALF_WIDTH;
    double lz = z - rz * HIP_HALF_WIDTH;
    setNode(NODE_KNEE_L,  {lx + fx * 0.065, py - THIGH_LEN, lz + fz * 0.065}, 6.0, 0.075);
    setNode(NODE_ANKLE_L, {lx, 0.05, lz}, 3.0, 0.05);
    setNode(NODE_TOE_L,   {lx + fx * FOOT_LEN, 0.05, lz + fz * FOOT_LEN}, 1.5, 0.05);

    // Right leg
    double rxPos = x + rx * HIP_HALF_WIDTH;
    double rzPos = z + rz * HIP_HALF_WIDTH;
    setNode(NODE_KNEE_R,  {rxPos + fx * 0.065, py - THIGH_LEN, rzPos + fz * 0.065}, 6.0, 0.075);
    setNode(NODE_ANKLE_R, {rxPos, 0.05, rzPos}, 3.0, 0.05);
    setNode(NODE_TOE_R,   {rxPos + fx * FOOT_LEN, 0.05, rzPos + fz * FOOT_LEN}, 1.5, 0.05);

    // Left & Right arms (slightly bent elbow)
    double shY = py + TORSO_LEN;
    setNode(NODE_ELBOW_L, {comX - rx * SHOULDER_HALF_WIDTH, shY - UPPER_ARM_LEN, comZ - rz * SHOULDER_HALF_WIDTH}, 2.5, 0.055);
    setNode(NODE_HAND_L,  {comX - rx * SHOULDER_HALF_WIDTH + fx * 0.08, shY - UPPER_ARM_LEN - FOREARM_LEN * 0.94, comZ - rz * SHOULDER_HALF_WIDTH + fz * 0.08}, 1.5, 0.05);

    setNode(NODE_ELBOW_R, {comX + rx * SHOULDER_HALF_WIDTH, shY - UPPER_ARM_LEN, comZ + rz * SHOULDER_HALF_WIDTH}, 2.5, 0.055);
    setNode(NODE_HAND_R,  {comX + rx * SHOULDER_HALF_WIDTH + fx * 0.08, shY - UPPER_ARM_LEN - FOREARM_LEN * 0.94, comZ + rz * SHOULDER_HALF_WIDTH + fz * 0.08}, 1.5, 0.05);

    nodes_[NODE_ANKLE_L].onGround = true;
    nodes_[NODE_TOE_L].onGround = true;
    nodes_[NODE_ANKLE_R].onGround = true;
    nodes_[NODE_TOE_R].onGround = true;
    updateDerivedOrientation(0.0);
    prevKneeL_ = kneeL_;
    prevKneeR_ = kneeR_;
}

void Human::setWaypoint(const Vec2& wp) {
    waypoint_ = wp;
    hasWaypoint_ = true;
    reachedWaypoint_ = false;
    prevWaypointDist_ = Vec2(wp.x - x(), wp.z - z()).length();
    stallTimer_ = 0.0;
}

void Human::clearWaypoint() {
    hasWaypoint_ = false;
    reachedWaypoint_ = false;
}

void Human::solveDistanceConstraint(int a, int b, double targetDist, double compliance) {
    Vec3 delta = nodes_[b].pos - nodes_[a].pos;
    double dist = delta.length();
    if (dist < 1e-7) return;

    double wSum = nodes_[a].invMass + nodes_[b].invMass + compliance;
    if (wSum < 1e-9) return;

    double diff = (dist - targetDist) / dist;
    Vec3 corr = delta * (diff / wSum);
    nodes_[a].pos = nodes_[a].pos + corr * nodes_[a].invMass;
    nodes_[b].pos = nodes_[b].pos - corr * nodes_[b].invMass;
}

void Human::solveSocketDistanceConstraint(int ownerIdx, const Vec3& socketOffset,
                                          int childIdx, double targetDist,
                                          double& outYawCorr, double compliance) {
    Vec3 socketPos = nodes_[ownerIdx].pos + socketOffset;
    Vec3 delta = nodes_[childIdx].pos - socketPos;
    double dist = delta.length();
    if (dist < 1e-7) return;

    Vec3 n = delta * (1.0 / dist);
    double rCrossN = socketOffset.cross(n).dot(torsoUp_);
    double wOwnerAng = (ownerIdx == NODE_PELVIS) ? (PELVIS_INV_YAW_INERTIA * rCrossN * rCrossN) : 0.0;
    double wSum = nodes_[ownerIdx].invMass + wOwnerAng + nodes_[childIdx].invMass + compliance;
    if (wSum < 1e-9) return;

    double lambda = (dist - targetDist) / wSum;
    Vec3 impulseDir = n * lambda;
    nodes_[ownerIdx].pos = nodes_[ownerIdx].pos + impulseDir * nodes_[ownerIdx].invMass;
    nodes_[childIdx].pos = nodes_[childIdx].pos - impulseDir * nodes_[childIdx].invMass;

    if (ownerIdx == NODE_PELVIS) {
        // Torque tau = r x (+impulseDir) along torsoUp_ decreases heading_
        double torqueUp = socketOffset.cross(impulseDir).dot(torsoUp_);
        outYawCorr -= torqueUp * PELVIS_INV_YAW_INERTIA;
    }
}

void Human::solveConeConstraint(int rootIdx, int tipIdx, const Vec3& refDir,
                                double maxAngleRad, double boneLen, double compliance) {
    Vec3 d = nodes_[tipIdx].pos - nodes_[rootIdx].pos;
    double len = d.length();
    if (len < 1e-7) return;

    Vec3 u = d * (1.0 / len);
    double cosAng = u.dot(refDir);
    double cosMax = std::cos(maxAngleRad);
    if (cosAng >= cosMax) return;

    // Project u onto plane perpendicular to refDir and clamp to cone boundary
    Vec3 perp = u - refDir * cosAng;
    double perpLen = perp.length();
    Vec3 clampedDir = (perpLen > 1e-6)
        ? (refDir * cosMax + perp * (std::sin(maxAngleRad) / perpLen)).normalized()
        : refDir;

    Vec3 targetTip = nodes_[rootIdx].pos + clampedDir * boneLen;
    Vec3 corr = targetTip - nodes_[tipIdx].pos;
    double wSum = nodes_[rootIdx].invMass + nodes_[tipIdx].invMass + compliance;
    if (wSum < 1e-9) return;

    Vec3 scaled = corr * (1.0 / wSum);
    nodes_[tipIdx].pos = nodes_[tipIdx].pos + scaled * nodes_[tipIdx].invMass;
    nodes_[rootIdx].pos = nodes_[rootIdx].pos - scaled * nodes_[rootIdx].invMass;
}

void Human::solveKneeHingeConstraint(const Vec3& hipOffset, int kneeIdx, int ankleIdx,
                                     const Vec3& legRight, double& outYawCorr) {
    Vec3 hipPos = nodes_[NODE_PELVIS].pos + hipOffset;
    Vec3 thigh = nodes_[kneeIdx].pos - hipPos;
    Vec3 shin = nodes_[ankleIdx].pos - nodes_[kneeIdx].pos;
    double thighLen = thigh.length();
    double shinLen = shin.length();
    if (thighLen < 1e-6 || shinLen < 1e-6) return;

    Vec3 uThigh = thigh * (1.0 / thighLen);
    Vec3 uShin = shin * (1.0 / shinLen);

    // 1. Keep shin in the sagittal plane (perpendicular to legRight)
    double lat = shin.dot(legRight);
    if (std::abs(lat) > 1e-5) {
        Vec3 latCorr = legRight * (lat * 0.65);
        double wSum = nodes_[kneeIdx].invMass + nodes_[ankleIdx].invMass;
        if (wSum > 1e-9) {
            nodes_[ankleIdx].pos = nodes_[ankleIdx].pos - latCorr * (nodes_[ankleIdx].invMass / wSum);
            nodes_[kneeIdx].pos  = nodes_[kneeIdx].pos  + latCorr * (nodes_[kneeIdx].invMass / wSum);
        }
    }

    // 2. Prevent forward hyperextension (knee bends backward only: uShin . legFwd <= 0.02)
    Vec3 legFwd = legRight.cross(uThigh).normalized();
    double fwdDot = uShin.dot(legFwd);
    if (fwdDot > 0.02) {
        double excess = (fwdDot - 0.02) * shinLen;
        Vec3 corr = legFwd * (excess * 0.85);
        double wSum = nodes_[kneeIdx].invMass + nodes_[ankleIdx].invMass;
        if (wSum > 1e-9) {
            nodes_[ankleIdx].pos = nodes_[ankleIdx].pos - corr * (nodes_[ankleIdx].invMass / wSum);
            nodes_[kneeIdx].pos  = nodes_[kneeIdx].pos  + corr * (nodes_[kneeIdx].invMass / wSum);
        }
    }

    // 3. Prevent over-flexion (> 135 deg) via minimum hip-to-ankle distance
    constexpr double MAX_KNEE_FLEX = 2.35;
    double minHipAnkle = std::sqrt(
        THIGH_LEN * THIGH_LEN + SHIN_LEN * SHIN_LEN -
        2.0 * THIGH_LEN * SHIN_LEN * std::cos(PI - MAX_KNEE_FLEX)
    );
    Vec3 ha = nodes_[ankleIdx].pos - hipPos;
    double haLen = ha.length();
    if (haLen > 1e-6 && haLen < minHipAnkle) {
        Vec3 n = ha * (1.0 / haLen);
        double wSum = nodes_[NODE_PELVIS].invMass + nodes_[ankleIdx].invMass;
        if (wSum > 1e-9) {
            Vec3 corr = n * ((minHipAnkle - haLen) / wSum);
            nodes_[ankleIdx].pos = nodes_[ankleIdx].pos + corr * nodes_[ankleIdx].invMass;
            nodes_[NODE_PELVIS].pos = nodes_[NODE_PELVIS].pos - corr * nodes_[NODE_PELVIS].invMass;
            outYawCorr += hipOffset.cross(corr * nodes_[NODE_PELVIS].invMass).dot(torsoUp_) * PELVIS_INV_YAW_INERTIA;
        }
    }
}

void Human::solveAnkleHingeConstraint(int kneeIdx, int ankleIdx, int toeIdx, const Vec3& legRight) {
    Vec3 shin = nodes_[ankleIdx].pos - nodes_[kneeIdx].pos;
    Vec3 foot = nodes_[toeIdx].pos - nodes_[ankleIdx].pos;
    double shinLen = shin.length();
    double footLen = foot.length();
    if (shinLen < 1e-6 || footLen < 1e-6) return;

    // 1. Keep foot aligned in the leg's sagittal plane
    double lat = foot.dot(legRight);
    if (std::abs(lat) > 1e-5) {
        Vec3 latCorr = legRight * (lat * 0.65);
        double wSum = nodes_[ankleIdx].invMass + nodes_[toeIdx].invMass;
        if (wSum > 1e-9) {
            nodes_[toeIdx].pos   = nodes_[toeIdx].pos   - latCorr * (nodes_[toeIdx].invMass / wSum);
            nodes_[ankleIdx].pos = nodes_[ankleIdx].pos + latCorr * (nodes_[ankleIdx].invMass / wSum);
        }
    }

    // 2. Plantar/dorsiflexion limit: foot must point generally forward relative to shin
    Vec3 uShin = shin * (1.0 / shinLen);
    Vec3 shinFwd = legRight.cross(uShin).normalized();
    Vec3 uFoot = (nodes_[toeIdx].pos - nodes_[ankleIdx].pos) * (1.0 / footLen);
    double fwdDot = uFoot.dot(shinFwd);
    if (fwdDot < 0.35) {
        double deficit = (0.35 - fwdDot) * footLen;
        Vec3 corr = shinFwd * (deficit * 0.75);
        double wSum = nodes_[ankleIdx].invMass + nodes_[toeIdx].invMass;
        if (wSum > 1e-9) {
            nodes_[toeIdx].pos   = nodes_[toeIdx].pos   + corr * (nodes_[toeIdx].invMass / wSum);
            nodes_[ankleIdx].pos = nodes_[ankleIdx].pos - corr * (nodes_[ankleIdx].invMass / wSum);
        }
    }
}

void Human::solveElbowHingeConstraint(const Vec3& shOffset, int elbowIdx, int handIdx, const Vec3& armRight) {
    Vec3 shPos = nodes_[NODE_CHEST].pos + shOffset;
    Vec3 upper = nodes_[elbowIdx].pos - shPos;
    Vec3 fore = nodes_[handIdx].pos - nodes_[elbowIdx].pos;
    double upperLen = upper.length();
    double foreLen = fore.length();
    if (upperLen < 1e-6 || foreLen < 1e-6) return;

    Vec3 uUpper = upper * (1.0 / upperLen);
    Vec3 uFore = fore * (1.0 / foreLen);

    // Real human elbow bends forward only (uFore . armFwd >= 0.02)
    Vec3 armFwd = armRight.cross(uUpper).normalized();
    double fwdDot = uFore.dot(armFwd);
    if (fwdDot < 0.02) {
        double deficit = (0.02 - fwdDot) * foreLen;
        Vec3 corr = armFwd * (deficit * 0.7);
        double wSum = nodes_[elbowIdx].invMass + nodes_[handIdx].invMass;
        if (wSum > 1e-9) {
            nodes_[handIdx].pos  = nodes_[handIdx].pos  + corr * (nodes_[handIdx].invMass / wSum);
            nodes_[elbowIdx].pos = nodes_[elbowIdx].pos - corr * (nodes_[elbowIdx].invMass / wSum);
        }
    }

    // Prevent over-flexion (> 140 deg)
    constexpr double MAX_ELBOW_FLEX = 2.45;
    double minShHand = std::sqrt(
        UPPER_ARM_LEN * UPPER_ARM_LEN + FOREARM_LEN * FOREARM_LEN -
        2.0 * UPPER_ARM_LEN * FOREARM_LEN * std::cos(PI - MAX_ELBOW_FLEX)
    );
    Vec3 shHand = nodes_[handIdx].pos - shPos;
    double shHandLen = shHand.length();
    if (shHandLen > 1e-6 && shHandLen < minShHand) {
        Vec3 n = shHand * (1.0 / shHandLen);
        double wSum = nodes_[NODE_CHEST].invMass + nodes_[handIdx].invMass;
        if (wSum > 1e-9) {
            Vec3 corr = n * ((minShHand - shHandLen) / wSum);
            nodes_[handIdx].pos  = nodes_[handIdx].pos  + corr * nodes_[handIdx].invMass;
            nodes_[NODE_CHEST].pos = nodes_[NODE_CHEST].pos - corr * nodes_[NODE_CHEST].invMass;
        }
    }
}

void Human::updateDerivedOrientation(double dt) {
    Vec3 pelvis = nodes_[NODE_PELVIS].pos;
    Vec3 chest = nodes_[NODE_CHEST].pos;

    Vec3 up = (chest - pelvis).normalized();
    torsoUp_ = up;

    Vec3 hFwd(std::cos(heading_), 0.0, std::sin(heading_));
    Vec3 hRight(-hFwd.z, 0.0, hFwd.x);

    Vec3 right = up.cross(hFwd);
    if (right.lengthSq() < 1e-6) {
        right = hRight;
    } else {
        right = right.normalized();
        if (right.dot(hRight) < 0.0) right = right * -1.0;
    }
    torsoRight_ = right;
    // up x right points forward (+hFwd when upright)
    torsoFwd_ = up.cross(right).normalized();

    double prevPitch = pitch_;
    double prevRoll = roll_;
    pitch_ = std::atan2(up.dot(hFwd), up.y);
    roll_ = std::atan2(up.dot(hRight), up.y);

    if (dt > 1e-6) {
        pitchVel_ = (pitch_ - prevPitch) / dt;
        rollVel_  = (roll_ - prevRoll) / dt;
    }

    auto computeLegAngles = [&](int kneeIdx, int ankleIdx, int toeIdx, double sideSign,
                                double& outHip, double& outKnee, double& outAnkle) {
        Vec3 hipPos = pelvis + torsoRight_ * (HIP_HALF_WIDTH * sideSign);
        Vec3 thigh = nodes_[kneeIdx].pos - hipPos;
        Vec3 shin = nodes_[ankleIdx].pos - nodes_[kneeIdx].pos;
        Vec3 foot = nodes_[toeIdx].pos - nodes_[ankleIdx].pos;

        // Measure thigh relative to torso frame (body-local joint angles!)
        double thighAng = std::atan2(thigh.dot(torsoFwd_), -thigh.dot(torsoUp_));
        double shinAng = std::atan2(shin.dot(torsoFwd_), -shin.dot(torsoUp_));
        double footAng = std::atan2(foot.dot(torsoUp_), foot.dot(torsoFwd_));

        outHip = clamp(thighAng, -1.4, 1.8);
        outKnee = clamp(thighAng - shinAng, 0.0, 2.35);
        outAnkle = clamp(footAng, -0.8, 0.8);
    };

    prevKneeL_ = kneeL_;
    prevKneeR_ = kneeR_;
    computeLegAngles(NODE_KNEE_L, NODE_ANKLE_L, NODE_TOE_L, -1.0, hipL_, kneeL_, ankleL_);
    computeLegAngles(NODE_KNEE_R, NODE_ANKLE_R, NODE_TOE_R,  1.0, hipR_, kneeR_, ankleR_);
    if (dt > 1e-6) {
        kneeVelL_ = (kneeL_ - prevKneeL_) / dt;
        kneeVelR_ = (kneeR_ - prevKneeR_) / dt;
    }
}

std::vector<double> Human::buildInputs() const {
    std::vector<double> in(HUMAN_NN_INPUT_COUNT, 0.0);

    const Vec3& pVel = nodes_[NODE_PELVIS].vel;
    double fwdX = std::cos(heading_);
    double fwdZ = std::sin(heading_);
    double rightX = -fwdZ;
    double rightZ = fwdX;

    double vFwd = pVel.x * fwdX + pVel.z * fwdZ;
    double vLat = pVel.x * rightX + pVel.z * rightZ;

    in[0] = clamp((y() - STAND_PELVIS_Y) / 0.5, -1.0, 1.0);
    in[1] = clamp(pVel.y / 5.0, -1.0, 1.0);
    in[2] = clamp(vFwd / 8.0, -1.0, 1.0);
    in[3] = clamp(vLat / 4.0, -1.0, 1.0);
    in[4] = clamp(pitch_ / PI, -1.0, 1.0);
    in[5] = clamp(roll_ / PI, -1.0, 1.0);
    in[6] = clamp(pitchVel_ / 6.0, -1.0, 1.0);
    in[7] = clamp(rollVel_ / 6.0, -1.0, 1.0);

    Vec3 cVel = nodes_[NODE_CHEST].vel - pVel;
    in[8] = clamp((cVel.x * fwdX + cVel.z * fwdZ) / 4.0, -1.0, 1.0);
    in[9] = clamp((cVel.x * rightX + cVel.z * rightZ) / 4.0, -1.0, 1.0);

    in[10] = clamp(hipL_ / 1.4, -1.0, 1.0);
    in[11] = clamp(hipR_ / 1.4, -1.0, 1.0);
    in[12] = clamp(kneeVelL_ / 8.0, -1.0, 1.0);
    in[13] = clamp(kneeVelR_ / 8.0, -1.0, 1.0);
    in[14] = clamp((kneeL_ - 0.9) / 1.1, -1.0, 1.0);
    in[15] = clamp((kneeR_ - 0.9) / 1.1, -1.0, 1.0);
    in[16] = clamp((nodes_[NODE_ANKLE_L].vel.x * fwdX + nodes_[NODE_ANKLE_L].vel.z * fwdZ) / 6.0, -1.0, 1.0);
    in[17] = clamp((nodes_[NODE_ANKLE_R].vel.x * fwdX + nodes_[NODE_ANKLE_R].vel.z * fwdZ) / 6.0, -1.0, 1.0);
    in[18] = clamp(ankleL_ / 0.8, -1.0, 1.0);
    in[19] = clamp(ankleR_ / 0.8, -1.0, 1.0);

    // Heel and Toe ground contact sensors
    in[20] = nodes_[NODE_ANKLE_L].onGround ? 1.0 : -1.0;
    in[21] = nodes_[NODE_TOE_L].onGround ? 1.0 : -1.0;
    in[22] = nodes_[NODE_ANKLE_R].onGround ? 1.0 : -1.0;
    in[23] = nodes_[NODE_TOE_R].onGround ? 1.0 : -1.0;

    if (hasWaypoint_) {
        Vec2 toWp(waypoint_.x - x(), waypoint_.z - z());
        double dist = toWp.length();
        double wpAngle = std::atan2(toWp.z, toWp.x);
        in[24] = clamp(normalizeAngle(wpAngle - heading_) / PI, -1.0, 1.0);
        in[25] = clamp(dist / 40.0, 0.0, 1.0);
    } else {
        in[24] = 0.0;
        in[25] = 0.0;
    }

    in[26] = std::sin(gaitPhase_);
    in[27] = std::cos(gaitPhase_);

    return in;
}

void Human::stepRagdollPhysics(double dt, const std::vector<double>* actions) {
    const double gravity = -9.81;
    const int subSteps = 6;
    const double subDt = dt / subSteps;

    double targetHipL = 0.0, targetHipR = 0.0;
    double targetKneeL = 0.14, targetKneeR = 0.14;
    double targetAnkleL = 0.0, targetAnkleR = 0.0;
    double targetHipRoll = 0.0, targetLean = 0.0, targetHipYaw = 0.0;

    if (actions && actions->size() >= HUMAN_NN_OUTPUT_COUNT) {
        targetHipL    = 0.08 + clamp((*actions)[0], -1.0, 1.0) * 0.95;
        targetHipR    = 0.08 + clamp((*actions)[1], -1.0, 1.0) * 0.95;
        targetKneeL   = clamp(0.16 + (*actions)[2] * 0.85, 0.04, 1.50);
        targetKneeR   = clamp(0.16 + (*actions)[3] * 0.85, 0.04, 1.50);
        targetAnkleL  = clamp((*actions)[4], -1.0, 1.0) * 0.45;
        targetAnkleR  = clamp((*actions)[5], -1.0, 1.0) * 0.45;
        targetHipRoll = clamp((*actions)[6], -1.0, 1.0) * 0.25;
        targetLean    = clamp((*actions)[7], -1.0, 1.0) * 0.25;
        targetHipYaw  = clamp((*actions)[8], -1.0, 1.0) * 0.35;
    }

    Vec3 prevPelvis = nodes_[NODE_PELVIS].pos;

    for (int sub = 0; sub < subSteps; ++sub) {
        // 1. Gravity
        for (int i = 0; i < NODE_COUNT; ++i) {
            nodes_[i].vel.y += gravity * subDt;
        }

        // 2. Pure Internal Body-Frame Muscle Forces (Newton's 3rd Law, zero world-up skyhook!)
        if (alive_ && actions) {
            // Recompute local torso basis from current nodes
            Vec3 tUp = (nodes_[NODE_CHEST].pos - nodes_[NODE_PELVIS].pos).normalized();
            Vec3 hFwd(std::cos(heading_), 0.0, std::sin(heading_));
            Vec3 hRight(-hFwd.z, 0.0, hFwd.x);
            Vec3 tRight = tUp.cross(hFwd);
            tRight = (tRight.lengthSq() > 1e-6) ? tRight.normalized() : hRight;
            if (tRight.dot(hRight) < 0.0) tRight = tRight * -1.0;
            Vec3 tFwd = tUp.cross(tRight).normalized();

            // Internal rotational/linear muscle helper: equal & opposite impulse between two nodes
            auto applyInternalSpring = [&](int childIdx, int parentIdx, const Vec3& targetOffset,
                                           double kp, double kd, const Vec3& parentOffset = {0, 0, 0}) {
                Vec3 curOffset = nodes_[childIdx].pos - (nodes_[parentIdx].pos + parentOffset);
                Vec3 relVel = nodes_[childIdx].vel - nodes_[parentIdx].vel;
                Vec3 force = (targetOffset - curOffset) * kp - relVel * kd;

                double wSum = nodes_[childIdx].invMass + nodes_[parentIdx].invMass;
                if (wSum < 1e-9) return;
                Vec3 impulse = force * subDt;
                nodes_[childIdx].vel = nodes_[childIdx].vel + impulse * nodes_[childIdx].invMass;
                nodes_[parentIdx].vel = nodes_[parentIdx].vel - impulse * nodes_[parentIdx].invMass;

                // Physical reaction yaw torque when acting at a pelvis hip socket
                if (parentIdx == NODE_PELVIS && parentOffset.lengthSq() > 1e-8) {
                    double torqueUp = parentOffset.cross(impulse * -1.0).dot(tUp);
                    yawVel_ -= torqueUp * PELVIS_INV_YAW_INERTIA;
                }
            };

            // Neck muscle (keeps head aligned to torsoUp_ in body frame)
            applyInternalSpring(NODE_HEAD, NODE_CHEST, tUp * HEAD_LEN, 550.0, 42.0);

            // Legs: all joint targets are defined purely in the torso/pelvis body frame!
            auto actuateLeg = [&](int kneeIdx, int ankleIdx, int toeIdx, double sideSign,
                                  double tHip, double tKnee, double tAnkle, double tRoll, double tYaw) {
                // Slight internal/external hip rotation for physical steering
                double cY = std::cos(tYaw);
                double sY = std::sin(tYaw);
                Vec3 legFwd = (tFwd * cY + tRight * sY).normalized();
                Vec3 legRight = (tRight * cY - tFwd * sY).normalized();

                double thighPitch = tHip + targetLean;
                double thighRoll = tRoll * sideSign;
                double shinPitch = thighPitch - tKnee;

                Vec3 hipSocket = tRight * (HIP_HALF_WIDTH * sideSign);
                Vec3 thighDir = (legFwd * std::sin(thighPitch)
                               - tUp * std::cos(thighPitch)
                               + legRight * std::sin(thighRoll)).normalized();
                Vec3 shinDir = (legFwd * std::sin(shinPitch)
                              - tUp * std::cos(shinPitch)).normalized();
                Vec3 footDir = (legFwd * std::cos(tAnkle)
                              + tUp * std::sin(tAnkle)).normalized();

                // Hip muscle acts between thigh (knee) and pelvis
                applyInternalSpring(kneeIdx, NODE_PELVIS, thighDir * THIGH_LEN, 1950.0, 120.0, hipSocket);
                // Hip-to-torso muscle: weight support by ground contact (stance leg supports torso, swing leg swings freely)
                bool isLeftLeg = (sideSign < 0.0);
                bool thisContact = isLeftLeg ? footContactL() : footContactR();
                bool otherContact = isLeftLeg ? footContactR() : footContactL();
                double supportWeight = thisContact ? 1.0 : (otherContact ? 0.15 : 0.65);
                Vec3 legRefUp = (nodes_[kneeIdx].pos - (nodes_[NODE_PELVIS].pos + hipSocket)).normalized() * -1.0;
                Vec3 desiredTorsoFromLeg = (legRefUp
                                          + legFwd * std::sin(thighPitch)
                                          + legRight * std::sin(thighRoll)).normalized();
                applyInternalSpring(NODE_CHEST, NODE_PELVIS, desiredTorsoFromLeg * TORSO_LEN,
                                    1350.0 * supportWeight, 95.0 * supportWeight);

                // Knee muscle acts between knee and ankle
                applyInternalSpring(ankleIdx, kneeIdx, shinDir * SHIN_LEN, 1700.0, 95.0);
                // Ankle muscle acts between ankle and toe (key for standing balance!)
                applyInternalSpring(toeIdx, ankleIdx, footDir * FOOT_LEN, 800.0, 45.0);
            };

            actuateLeg(NODE_KNEE_L, NODE_ANKLE_L, NODE_TOE_L, -1.0,
                       targetHipL, targetKneeL, targetAnkleL, targetHipRoll, targetHipYaw);
            actuateLeg(NODE_KNEE_R, NODE_ANKLE_R, NODE_TOE_R,  1.0,
                       targetHipR, targetKneeR, targetAnkleR, -targetHipRoll, targetHipYaw);

            // Light natural arm muscle tone + counter-swing in torso frame
            auto actuateArm = [&](int elbowIdx, int handIdx, double sideSign, double swingAng) {
                double elbowBend = 0.45 + std::max(0.0, swingAng) * 0.40;
                double forearmAng = swingAng + elbowBend;

                Vec3 shSocket = tRight * (SHOULDER_HALF_WIDTH * sideSign);
                Vec3 upperDir = (tFwd * std::sin(swingAng)
                               - tUp * std::cos(swingAng)
                               + tRight * (0.08 * sideSign)).normalized();
                Vec3 foreDir = (tFwd * std::sin(forearmAng)
                              - tUp * std::cos(forearmAng)).normalized();

                applyInternalSpring(elbowIdx, NODE_CHEST, upperDir * UPPER_ARM_LEN, 220.0, 18.0, shSocket);
                applyInternalSpring(handIdx, elbowIdx, foreDir * FOREARM_LEN, 160.0, 15.0);
            };

            actuateArm(NODE_ELBOW_L, NODE_HAND_L, -1.0, -targetHipL * 0.70);
            actuateArm(NODE_ELBOW_R, NODE_HAND_R,  1.0, -targetHipR * 0.70);
        }

        // Velocity safety clamp & XPBD predict
        yawVel_ = clamp(yawVel_, -10.0, 10.0);
        double prevHeading = heading_;
        heading_ = normalizeAngle(heading_ + yawVel_ * subDt);

        for (int i = 0; i < NODE_COUNT; ++i) {
            double spd = nodes_[i].vel.length();
            if (spd > 14.0) {
                nodes_[i].vel = nodes_[i].vel * (14.0 / spd);
            }
            nodes_[i].prevPos = nodes_[i].pos;
            nodes_[i].pos = nodes_[i].pos + nodes_[i].vel * subDt;
        }

        // 3. Solve Pure Ragdoll Bone & Anatomical Joint Constraints (8 XPBD iterations)
        const double legSpread = 2.0 * HIP_HALF_WIDTH;

        for (int iter = 0; iter < 8; ++iter) {
            Vec3 tUp = (nodes_[NODE_CHEST].pos - nodes_[NODE_PELVIS].pos).normalized();
            Vec3 hFwd(std::cos(heading_), 0.0, std::sin(heading_));
            Vec3 hRight(-hFwd.z, 0.0, hFwd.x);
            Vec3 tRight = tUp.cross(hFwd);
            tRight = (tRight.lengthSq() > 1e-6) ? tRight.normalized() : hRight;
            if (tRight.dot(hRight) < 0.0) tRight = tRight * -1.0;

            Vec3 hipOffL = tRight * (-HIP_HALF_WIDTH);
            Vec3 hipOffR = tRight * ( HIP_HALF_WIDTH);
            Vec3 shOffL  = tRight * (-SHOULDER_HALF_WIDTH);
            Vec3 shOffR  = tRight * ( SHOULDER_HALF_WIDTH);

            // Spine & Neck
            solveDistanceConstraint(NODE_PELVIS, NODE_CHEST, TORSO_LEN);
            solveDistanceConstraint(NODE_CHEST, NODE_HEAD, HEAD_LEN);
            solveConeConstraint(NODE_CHEST, NODE_HEAD, tUp, 0.70, HEAD_LEN, 0.002);

            // Hip sockets -> Knees -> Ankles -> Toes
            double yawCorr = 0.0;
            solveSocketDistanceConstraint(NODE_PELVIS, hipOffL, NODE_KNEE_L, THIGH_LEN, yawCorr);
            solveSocketDistanceConstraint(NODE_PELVIS, hipOffR, NODE_KNEE_R, THIGH_LEN, yawCorr);
            solveDistanceConstraint(NODE_KNEE_L, NODE_ANKLE_L, SHIN_LEN);
            solveDistanceConstraint(NODE_KNEE_R, NODE_ANKLE_R, SHIN_LEN);
            solveDistanceConstraint(NODE_ANKLE_L, NODE_TOE_L, FOOT_LEN);
            solveDistanceConstraint(NODE_ANKLE_R, NODE_TOE_R, FOOT_LEN);

            // Anatomical Knee & Ankle Hinges (no hyperextension, sagittal plane)
            solveKneeHingeConstraint(hipOffL, NODE_KNEE_L, NODE_ANKLE_L, tRight, yawCorr);
            solveKneeHingeConstraint(hipOffR, NODE_KNEE_R, NODE_ANKLE_R, tRight, yawCorr);
            solveAnkleHingeConstraint(NODE_KNEE_L, NODE_ANKLE_L, NODE_TOE_L, tRight);
            solveAnkleHingeConstraint(NODE_KNEE_R, NODE_ANKLE_R, NODE_TOE_R, tRight);

            heading_ = normalizeAngle(heading_ + clamp(yawCorr, -0.15, 0.15));

            // Prevent left/right legs from scissoring into each other
            if ((nodes_[NODE_KNEE_R].pos - nodes_[NODE_KNEE_L].pos).length() < legSpread * 0.78) {
                solveDistanceConstraint(NODE_KNEE_L, NODE_KNEE_R, legSpread * 0.78, 0.008);
            }
            if ((nodes_[NODE_ANKLE_R].pos - nodes_[NODE_ANKLE_L].pos).length() < legSpread * 0.65) {
                solveDistanceConstraint(NODE_ANKLE_L, NODE_ANKLE_R, legSpread * 0.65, 0.008);
            }

            // Shoulders -> Elbows -> Hands + Anatomical Elbow Hinge
            double dummyYaw = 0.0;
            solveSocketDistanceConstraint(NODE_CHEST, shOffL, NODE_ELBOW_L, UPPER_ARM_LEN, dummyYaw, 0.002);
            solveSocketDistanceConstraint(NODE_CHEST, shOffR, NODE_ELBOW_R, UPPER_ARM_LEN, dummyYaw, 0.002);
            solveDistanceConstraint(NODE_ELBOW_L, NODE_HAND_L, FOREARM_LEN);
            solveDistanceConstraint(NODE_ELBOW_R, NODE_HAND_R, FOREARM_LEN);
            solveElbowHingeConstraint(shOffL, NODE_ELBOW_L, NODE_HAND_L, tRight);
            solveElbowHingeConstraint(shOffR, NODE_ELBOW_R, NODE_HAND_R, tRight);

            // Arm-to-torso self-collision (keep elbows/hands outside torso/pelvis)
            const int armNodes[4] = {NODE_ELBOW_L, NODE_HAND_L, NODE_ELBOW_R, NODE_HAND_R};
            const int torsoNodes[2] = {NODE_PELVIS, NODE_CHEST};
            for (int aIdx : armNodes) {
                for (int tIdx : torsoNodes) {
                    Vec3 diff = nodes_[aIdx].pos - nodes_[tIdx].pos;
                    double minD = nodes_[aIdx].radius + nodes_[tIdx].radius;
                    double dSq = diff.lengthSq();
                    if (dSq < minD * minD && dSq > 1e-8) {
                        double d = std::sqrt(dSq);
                        Vec3 n = diff * (1.0 / d);
                        double wSum = nodes_[aIdx].invMass + nodes_[tIdx].invMass;
                        Vec3 corr = n * ((minD - d) / wSum);
                        nodes_[aIdx].pos = nodes_[aIdx].pos + corr * nodes_[aIdx].invMass;
                        nodes_[tIdx].pos = nodes_[tIdx].pos - corr * nodes_[tIdx].invMass;
                    }
                }
            }

            // 4. Ground Plane Collisions (y >= radius) + XPBD Static/Coulomb Ground Friction
            for (int i = 0; i < NODE_COUNT; ++i) {
                double minY = nodes_[i].radius;
                if (nodes_[i].pos.y <= minY + 0.002) {
                    double pen = (minY + 0.002) - nodes_[i].pos.y;
                    bool liftingUp = (nodes_[i].pos.y > nodes_[i].prevPos.y + 0.0002);
                    nodes_[i].pos.y = minY;
                    nodes_[i].onGround = true;

                    if (!liftingUp) {
                        bool isFoot = (i == NODE_ANKLE_L || i == NODE_TOE_L ||
                                       i == NODE_ANKLE_R || i == NODE_TOE_R);
                        double dx = nodes_[i].pos.x - nodes_[i].prevPos.x;
                        double dz = nodes_[i].pos.z - nodes_[i].prevPos.z;
                        double slip = std::sqrt(dx * dx + dz * dz);
                        double maxStaticSlip = (isFoot ? 1.15 : 0.60) * std::max(pen, 0.5 * 9.81 * subDt * subDt);
                        if (slip > 1e-8) {
                            double grip = (slip <= maxStaticSlip)
                                ? (isFoot ? 0.94 : 0.70)
                                : (isFoot ? (0.85 * maxStaticSlip / slip) : (0.55 * maxStaticSlip / slip));
                            grip = clamp(grip, 0.0, isFoot ? 0.94 : 0.70);
                            nodes_[i].pos.x -= dx * grip;
                            nodes_[i].pos.z -= dz * grip;
                        }
                    }
                } else {
                    nodes_[i].onGround = false;
                }
            }
        }

        // 5. Update linear & yaw velocities from XPBD position delta + ground friction
        yawVel_ = clamp(normalizeAngle(heading_ - prevHeading) / subDt, -10.0, 10.0);
        if (nodes_[NODE_PELVIS].onGround || (footContactL() && footContactR())) {
            yawVel_ *= std::exp(-6.0 * subDt);
        } else {
            yawVel_ *= 0.996;
        }

        for (int i = 0; i < NODE_COUNT; ++i) {
            nodes_[i].vel = (nodes_[i].pos - nodes_[i].prevPos) * (1.0 / subDt);
            if (nodes_[i].onGround && nodes_[i].vel.y <= 0.05) {
                bool isFoot = (i == NODE_ANKLE_L || i == NODE_TOE_L ||
                               i == NODE_ANKLE_R || i == NODE_TOE_R);
                double horizSpd = std::sqrt(nodes_[i].vel.x * nodes_[i].vel.x +
                                            nodes_[i].vel.z * nodes_[i].vel.z);
                if (isFoot && horizSpd < 0.12) {
                    // Static ground friction holds stance foot firmly
                    nodes_[i].vel.x = 0.0;
                    nodes_[i].vel.z = 0.0;
                } else {
                    double damp = isFoot ? std::exp(-20.0 * subDt) : std::exp(-10.0 * subDt);
                    nodes_[i].vel.x *= damp;
                    nodes_[i].vel.z *= damp;
                }
                if (nodes_[i].vel.y < 0.0) nodes_[i].vel.y = 0.0;
            } else {
                nodes_[i].vel = nodes_[i].vel * 0.995;
            }
        }
    }

    Vec3 dp = nodes_[NODE_PELVIS].pos - prevPelvis;
    double horizMove = std::sqrt(dp.x * dp.x + dp.z * dp.z);
    distanceTraveled_ += horizMove;
    speed_ = horizMove / std::max(dt, 1e-5);

    gaitPhase_ += dt * 5.5;
    if (gaitPhase_ > 2.0 * PI) gaitPhase_ -= 2.0 * PI;

    updateDerivedOrientation(dt);
}

void Human::resolveCollisionWith(Human& other) {
    const int checkNodes[7] = {
        NODE_PELVIS, NODE_CHEST, NODE_HEAD,
        NODE_KNEE_L, NODE_KNEE_R, NODE_ELBOW_L, NODE_ELBOW_R
    };
    for (int idxA : checkNodes) {
        for (int idxB : checkNodes) {
            RagdollNode& a = nodes_[idxA];
            RagdollNode& b = other.nodes_[idxB];
            Vec3 delta = b.pos - a.pos;
            double minDist = a.radius + b.radius;
            double dSq = delta.lengthSq();
            if (dSq < minDist * minDist && dSq > 1e-9) {
                double d = std::sqrt(dSq);
                Vec3 n = delta * (1.0 / d);
                double pen = minDist - d;
                double wSum = a.invMass + b.invMass;
                if (wSum > 1e-9) {
                    Vec3 corr = n * (pen / wSum);
                    a.pos = a.pos - corr * a.invMass;
                    b.pos = b.pos + corr * b.invMass;

                    Vec3 relVel = b.vel - a.vel;
                    double vn = relVel.dot(n);
                    if (vn < 0.0) {
                        double j = -1.2 * vn / wSum;
                        a.vel = a.vel - n * (j * a.invMass);
                        b.vel = b.vel + n * (j * b.invMass);
                    }
                }
            }
        }
    }
}

bool Human::checkFall() {
    // Fall, fall-on-butt, and fall-on-back termination conditions toggled off
    constexpr bool ENABLE_FALL_CHECK = false;
    if (!ENABLE_FALL_CHECK) {
        return false;
    }

    double py = nodes_[NODE_PELVIS].pos.y;
    double cy = nodes_[NODE_CHEST].pos.y;
    double hy = nodes_[NODE_HEAD].pos.y;

    // 1. Fell on butt (pelvis hits or sits on ground)
    if (nodes_[NODE_PELVIS].onGround || py <= 0.34) {
        fallen_ = true;
        alive_ = false;
        fallReason_ = FallReason::FELL_ON_BUTT;
        return true;
    }

    // 2. Fell on back (torso pitched backward past ~50 deg or chest near ground while leaning back)
    if (pitch_ < -0.88 || (pitch_ < -0.50 && cy < 0.55)) {
        fallen_ = true;
        alive_ = false;
        fallReason_ = FallReason::FELL_ON_BACK;
        return true;
    }

    // 3. General collapse / faceplant / side fall
    if (pitch_ > 1.05 || std::abs(roll_) > 1.05 || hy < 0.85 || py < 0.48) {
        fallen_ = true;
        alive_ = false;
        fallReason_ = FallReason::FELL_DOWN;
        return true;
    }

    return false;
}

void Human::step(double dt) {
    prevFootContactL_ = footContactL();
    prevFootContactR_ = footContactR();

    if (!alive_ || !brain_) {
        stepRagdollPhysics(dt, nullptr);
        if (alive_) checkFall();
        return;
    }

    std::vector<double> inputs = buildInputs();
    std::vector<double> actions(HUMAN_NN_OUTPUT_COUNT, 0.0);

    std::vector<double> out = brain_->forwardWithTrace(inputs, lastActivations_);
    for (size_t i = 0; i < actions.size() && i < out.size(); ++i) {
        // Muscle activation lag (low-pass filter mimics neuromuscular dynamics)
        actions[i] = prevAction_[i] * 0.60 + out[i] * 0.40;
    }

    stepRagdollPhysics(dt, &actions);

    // Rule 1: Reset & penalize if human falls, falls on butt, or falls on back
    if (checkFall()) {
        fitness_ -= 100.0;
        return;
    }

    // Rule 4a: Upright balance & posture reward (modest baseline; main reward comes from walking)
    double torsoUpY = torsoUp_.y;
    double heightScore = clamp(1.0 - std::abs(y() - STAND_PELVIS_Y) / 0.35, 0.0, 1.0);
    double moveScale = clamp(speed_ / 1.2, 0.0, 1.0);
    fitness_ += 0.35 * heightScore * std::max(0.0, torsoUpY) * dt;
    fitness_ += (1.0 * heightScore + 0.8 * std::max(0.0, torsoUpY)) * moveScale * dt;

    // Penalize dragging/sliding feet along the ground instead of lifting them
    auto footSlideSpeed = [&](int idx) {
        if (!nodes_[idx].onGround) return 0.0;
        return std::sqrt(nodes_[idx].vel.x * nodes_[idx].vel.x +
                         nodes_[idx].vel.z * nodes_[idx].vel.z);
    };
    double slidePenalty = std::max(0.0, footSlideSpeed(NODE_ANKLE_L) - 0.25)
                        + std::max(0.0, footSlideSpeed(NODE_ANKLE_R) - 0.25);
    fitness_ -= 0.8 * slidePenalty * dt;

    // Rule 4b: Alternating stride (one step after another!) & swing foot clearance
    double legSep = std::abs(hipL_ - hipR_);
    bool contactL = footContactL();
    bool contactR = footContactR();
    double ankleLeadL = (nodes_[NODE_ANKLE_L].pos - nodes_[NODE_ANKLE_R].pos).dot(torsoFwd_);

    // Single-support phase reward: one foot planted, the other lifted and swinging
    if (contactL != contactR) {
        int swingAnkle = contactL ? NODE_ANKLE_R : NODE_ANKLE_L;
        double swingFwdVel = nodes_[swingAnkle].vel.dot(torsoFwd_);
        double pelvisFwdVel = nodes_[NODE_PELVIS].vel.dot(torsoFwd_);
        fitness_ += 1.6 * clamp(legSep, 0.0, 1.0) * dt;
        if (swingFwdVel > 0.2 && pelvisFwdVel > 0.1) {
            fitness_ += 2.2 * dt;
        }
    }

    // Strict alternating foot-strike reward: Left -> Right -> Left -> Right
    if (contactL && !prevFootContactL_) {
        if (lastStepFoot_ != 1 && ankleLeadL > 0.12) {
            fitness_ += (lastStepFoot_ == 2) ? 6.0 : 2.0;
            lastStepFoot_ = 1;
        }
    }
    if (contactR && !prevFootContactR_) {
        if (lastStepFoot_ != 2 && ankleLeadL < -0.12) {
            fitness_ += (lastStepFoot_ == 1) ? 6.0 : 2.0;
            lastStepFoot_ = 2;
        }
    }

    // Rule 4c: Joint smoothness penalty
    double actionJitter = 0.0;
    for (int i = 0; i < HUMAN_NN_OUTPUT_COUNT; ++i) {
        double d = actions[i] - prevAction_[i];
        actionJitter += d * d;
        prevAction_[i] = actions[i];
    }
    fitness_ -= 0.02 * actionJitter * dt;

    // Rules 2, 3, and 4d: Waypoint following, closeness points, and speed-toward-waypoint
    if (hasWaypoint_) {
        Vec2 toWp(waypoint_.x - x(), waypoint_.z - z());
        double newDist = toWp.length();
        Vec2 dirToWp = toWp.normalized();

        double delta = prevWaypointDist_ - newDist;
        const Vec3& pVel = nodes_[NODE_PELVIS].vel;
        double vTowardWp = pVel.x * dirToWp.x + pVel.z * dirToWp.z;

        // Rule 3: Closer they get to the target, the more points they gain
        fitness_ += delta * 15.0;
        if (vTowardWp > 0.1) {
            fitness_ += clamp(1.0 - newDist / 40.0, 0.0, 1.0) * 4.0 * dt;
        }

        // Rule 2 & 4d: Facing & moving fast toward waypoint
        double wpAngle = std::atan2(toWp.z, toWp.x);
        double bearingErr = normalizeAngle(wpAngle - heading_);
        fitness_ += std::cos(bearingErr) * 1.2 * moveScale * dt;
        if (vTowardWp > 0.0) {
            fitness_ += (vTowardWp * 3.0 + 0.5 * vTowardWp * vTowardWp) * dt;
        }

        prevWaypointDist_ = newDist;
        if (newDist < 1.5) {
            reachedWaypoint_ = true;
            ++waypointsReachedCount_;
            fitness_ += 250.0;
            hasWaypoint_ = false;
        }
    }
}

} // namespace sim
