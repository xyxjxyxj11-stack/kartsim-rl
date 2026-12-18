#pragma once
// Optional search aids. These read the current simulation snapshot and predict
// steering alternatives and their merits. They never write to vehicle state.
// Approach the threshold with feedback on yaw velocity, slip and available power.
static double lateralTarget(const N &b, double slip) {
    const auto &e = b.r.env;
    const auto &r = e.v.runtime;
    double normal = r.physicsState == 2    ? 68.2
                    : r.physicsState == 10 ? 64.3
                    : r.physicsState == 3  ? 61.9
                    : r.physicsState == 1  ? 48.0
                                           : 33.1;
    if (r.instantAccelerationActive) {
        normal *= 1.11;
        if (r.cachedDisplaySpeedKmh < 200.)
            normal *= 1.72;
    }
    normal += clamp((slip - .884) * 51., -5., 13.);
    return normal / max(35., r.bodySpeed);
}
static double centerGain = 0, baseSlip = .879;
int directed(const N &b, int action, int k) {
    if (k != 6 && k != 8 && k != 10 && k != 11 && k != 13)
        return action;
    auto &e = b.r.env;
    auto &t = e.v.state;
    auto &r = e.v.runtime;
    double z = abs(t.slipAngle);
    if (r.triggerTimer > .040 || z < .72 || r.bodySpeed < 29.0)
        return action;
    double sg = copysign(1., t.slipAngle);
    double omega = -sg * t.yawRate;
    if (omega < .16 && z < .878)
        return action;
    int c[5];
    decodeAction(action, c);
    double goal = baseSlip;
    bool need = r.driftLifecycleB50 < .0001;
    bool low = r.physicsState == 0 || (r.physicsState == 2 && r.driftLifecycleB44 < .21);
    if (k == 8)
        goal = need ? .8756 : baseSlip + .001;
    else if (k == 10)
        goal = need && low ? .8750 : baseSlip + .004;
    else if (k == 11)
        goal = need ? .8700 : baseSlip + .011;
    else if (k == 13)
        goal = .886;
    double desired = lateralTarget(b, z);
    double error = goal - z;
    double eq = desired;
    if (z < .8759 && !r.oneSubstepDrift) {
        eq = desired + clamp((goal - z) * 1.8, -.04, .16);
        if (r.driftDecay <= 0 && !r.activeDrift && z < .861)
            return action;
    } else {
        if (abs(error) < .010)
            eq += error * 10.;
        else if (error < 0)
            eq -= min(.75, sqrt(1.16 * (-error)) - .007);
        else
            eq += min(.64, sqrt(2.3 * error) - .04);
    }
    if (r.physicsState == 3 && r.stateRemainingMs > 1960 && r.stateRemainingMs < 2070)
        eq += .051;
    if (r.driftLifecycleB50 > .0 && (c[1] == 0 || low))
        eq += min(.18, max(0., 68. / max(35., r.bodySpeed) - desired));
    double adjust = eq - omega + .0182 * omega;
    double margin = k == 11 ? .009 : .0152;
    if (abs(adjust) > margin)
        c[0] = (adjust * sg > 0) ? 2 : 1;
    else
        c[0] = 0;
    c[2] = 0;
    if (k == 10 || k == 8) {
        if (e.held.up && r.driftLifecycleB50 > .0) {
            bool take =
                r.physicsState == 0 ||
                (r.physicsState == 2 && (r.driftLifecycleB44 < .017 ||
                                         (r.driftLifecycleB50 < .017 && r.driftLifecycleB44 < .3)));
            if (r.physicsState > 2 &&
                (k == 10 || r.driftLifecycleB50 < .017 || r.stateRemainingMs < 110))
                take = true;
            c[1] = take ? 0 : 1;
            if (take)
                c[3] = 0;
        }
    }
    return encodeAction(c);
}
static double closeScore(const N &b) {
    auto &p = b.p;
    auto &r = b.r.env.v.runtime;
    double z = abs(p.slip);
    if (!r.oneSubstepDrift || z > .965)
        return 0;
    double vel = copysign(1., p.slip) * p.yaw;
    double a = abs(vel - lateralTarget(b, z));
    return centerGain * clamp((.924 - z) * 32., 0., 1.) * clamp(1. - a * 2.5, 0., 1.);
}

// Smoothing of the time-to-reach estimate. Offset and velocity are evaluated in road coordinates.
Pace pairValue;
Network student;
double pairWeight = 0, railWeight = 0, inertiaWeight = 0, studentWeight = 0;
bool useServo = false;
inline double lookahead(const N &b) {
    auto &p = b.p;
    if (p.s < 82. || p.s > endS - 15 || abs(p.d) > 28.)
        return 0.;
    auto &here = get(round(p.s));
    auto const &t = b.r.env.v.state;
    auto const &rr = b.r.env.v.runtime;
    auto cost = [&](double span, double guidePull) {
        int ix = clamp((int)round(p.s + span), 0, endS);
        auto &there = get(ix);
        double targetD = guideData[ix].d * guidePull;
        double dx = there.x - here.x - targetD * there.fz;
        double dz = there.z - here.z + targetD * there.fx;
        double x = dx + here.fz * p.d, z = dz - here.fx * p.d;
        double len = hypot(x, z);
        double dev = len - hypot(dx, dz);
        double ang = (t.vx * z - t.vz * x) / (max(p.v, 1.) * max(1., len));
        double time = (ix - p.s) / max(40., p.v);
        double driftAngle = sin(p.slip + .16 * p.yaw);
        double power = rr.oneSubstepDrift ? 1.14 : rr.driftDecay > .0 ? .74 : 1.0;
        double bias = ang - driftAngle * power * min(.56, time * .425);
        return -clamp(dev, -7., 8.) - inertiaWeight * min(14., .32 * len * sq(bias));
    };
    double a = cost(34., .34), c = cost(72., .16);
    double risk = sqpos(1.8 - min(here.r - p.d, p.d - here.l));
    return railWeight * (a * .5 + c * .5 - .65 * min(8., risk)) * clamp((endS - p.s) / 60., 0., 1.);
}
