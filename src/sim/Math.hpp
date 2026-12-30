#pragma once

#include <algorithm>
#include <cmath>

namespace sim {

constexpr double PI = 3.14159265358979323846;

struct Vec2 {
    double x = 0.0;
    double z = 0.0;

    Vec2() = default;
    Vec2(double x_, double z_) : x(x_), z(z_) {}

    Vec2 operator+(const Vec2& o) const { return {x + o.x, z + o.z}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, z - o.z}; }
    Vec2 operator*(double s) const { return {x * s, z * s}; }

    double dot(const Vec2& o) const { return x * o.x + z * o.z; }
    double lengthSq() const { return x * x + z * z; }
    double length() const { return std::sqrt(lengthSq()); }

    Vec2 normalized() const {
        double len = length();
        return (len > 1e-9) ? Vec2(x / len, z / len) : Vec2(0.0, 0.0);
    }
};

inline double clamp(double v, double lo, double hi) {
    return std::max(lo, std::min(v, hi));
}

inline double normalizeAngle(double a) {
    while (a > PI) a -= 2.0 * PI;
    while (a < -PI) a += 2.0 * PI;
    return a;
}

/// Ray-circle intersection distance in [0, maxDist], or maxDist if no hit.
inline double rayCircleIntersect(const Vec2& origin,
                                 const Vec2& dir,
                                 const Vec2& center,
                                 double radius,
                                 double maxDist) {
    Vec2 oc = origin - center;
    double b = oc.dot(dir);
    double c = oc.dot(oc) - radius * radius;
    double disc = b * b - c;
    if (disc < 0.0) {
        return maxDist;
    }
    double sqrtDisc = std::sqrt(disc);
    double t = -b - sqrtDisc;
    if (t >= 0.0 && t <= maxDist) {
        return t;
    }
    return maxDist;
}

} // namespace sim

