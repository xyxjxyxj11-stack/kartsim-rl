#pragma once
#include "env.h"

namespace gates {
using namespace kart;
inline Vec3 delta(Vec3 a, Vec3 b) {
    return vec(f32(a.x-b.x), f32(a.y-b.y), f32(a.z-b.z));
}

// Gate tests use world.cpp's x,z,y float32 accumulation order. An engine
// transition inferred only from the gate beyond the next one is insufficient.
inline double gateDot(Vec3 a, Vec3 b) {
    return f32(f32(f32(a.x*b.x) + f32(a.z*b.z)) + f32(a.y*b.y));
}
inline Vec3 gateCross(Vec3 a, Vec3 b) {
    return vec(f32(f32(a.y*b.z)-f32(a.z*b.y)), f32(f32(a.z*b.x)-f32(a.x*b.z)),
               f32(f32(a.x*b.y)-f32(a.y*b.x)));
}
inline bool crosses(const RouteGate &g, Vec3 from, Vec3 move, double &fraction) {
    if (gateDot(move,g.normal) <= 0) return false;
    for (const auto &tri : g.triangles) {
        const Vec3 a = delta(tri[1],tri[0]), b = delta(tri[2],tri[0]);
        const Vec3 p = gateCross(move,b);
        const double det = gateDot(a,p);
        if (det > -f32(.0001) && det < .0001) continue;
        const double inv = f32(1/det);
        const Vec3 d = delta(from,tri[0]);
        const double u = f32(gateDot(d,p)*inv);
        if (u < 0 || u > 1) continue;
        const Vec3 q = gateCross(d,a);
        const double v = f32(gateDot(move,q)*inv);
        if (v < 0 || f32(u+v) > 1) continue;
        fraction = f32(gateDot(b,q)*inv);
        if (fraction >= 0 && fraction <= 1) return true;
    }
    return false;
}
inline bool nextLap(const Scene &s, const RouteEdge &edge, double lap) {
    return edge.section == s.firstSection || (edge.gate.final && s.hasLapTarget && lap == s.lapTarget);
}
inline int countGates(const Scene &s, const RouteState &before, const RouteState &after,
                      Vec3 from, Vec3 move) {
    int section = before.section;
    double lap = before.lap;
    if (section == after.section && lap == after.lap) return 0;
    double last = 0;
    for (size_t n = 1; n <= s.sections.size()+1; ++n) {
        bool hit = false;
        for (const auto &edge : s.sections[section].outgoing) {
            double at = 0;
            if (!crosses(edge.gate,from,move,at)) continue;
            if (at + 1e-5 < last) return -1;
            last = at;
            section = edge.section;
            lap += nextLap(s,edge,before.lap);
            if (section == after.section && lap == after.lap) return int(n);
            hit = true;
            break;
        }
        if (!hit) break;
    }
    return -1;
}
} // namespace gates
