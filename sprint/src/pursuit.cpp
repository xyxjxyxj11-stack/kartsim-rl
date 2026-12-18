// Follow an independently replayed guide after a fixed, possibly different input prefix.
// Build like ordered.cpp. KART_SECTOR omits hybrid's entry point, KART_ORDERED enables
// the shared ordered throttle events. No search executable is embedded here.
#define KART_SECTOR
#define KART_ORDERED
#include "hybrid.cpp"
#include "pace.hpp"
#include "corner.hpp"
#undef KART_ORDERED
#undef KART_SECTOR

#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace {
constexpr int tickMs = 16;
constexpr double dt = .016;
constexpr int maxTicks = 8000;
constexpr int noFinish = 3;
constexpr double rejected = -1.e7;
using Actions = vector<int>;

struct Options {
    string guide, prefix, output;
    int cut, ahead, width, stride, seed, branches;
    double penalty, gain, lag, angle, conserve, spread;
    int stop, alpha, distance, block;
    bool energy;
};

int integer(string_view token, const char* name) {
    int value;
    const char* end = token.data() + token.size();
    auto parsed = from_chars(token.data(), end, value);
    if (parsed.ec != errc{} || parsed.ptr != end)
        throw invalid_argument(string("invalid integer for ") + name);
    return value;
}

Options options(int argc, char** argv) {
    // Keep all legacy positions intact. The launcher passes the complete
    // parameter list followed by one flag for the validated energy preset.
    const bool energy = argc == 21 && string_view(argv[20]) == "--energy";
    if (argc < 9 || (argc > 20 && !energy))
        throw invalid_argument("usage: pursuit guide prefix output cut ahead width stride seed "
                               "[branches penalty gain lag angle conserve spread stop alpha distance block [--energy]]");
    auto number = [&](int i, double fallback) {
        if (i >= argc) return fallback;
        char* end;
        errno = 0;
        double v = strtod(argv[i], &end);
        if (end == argv[i] || *end || errno == ERANGE || !isfinite(v) || v < 0)
            throw invalid_argument("invalid nonnegative weight at argument " + to_string(i));
        return v;
    };
    Options o{argv[1], argv[2], argv[3], integer(argv[4], "cut"), integer(argv[5], "ahead"),
              integer(argv[6], "width"), integer(argv[7], "stride"), integer(argv[8], "seed"),
              argc > 9 ? integer(argv[9], "branches") : 12,
              number(10, .29), number(11, 1.14), number(12, .044), number(13, .24),
              number(14, .73), number(15, .5),
              argc > 16 ? integer(argv[16], "stop") : 0,
              argc > 17 ? integer(argv[17], "alpha") : 0,
              argc > 18 ? integer(argv[18], "distance") : 100,
              argc > 19 ? integer(argv[19], "block") : 0, energy};
    if (o.guide.empty() || o.prefix.empty() || o.output.empty() || o.output == "-")
        throw invalid_argument("expected guide, prefix and output paths");
    if (o.cut < (energy ? -1 : 0) || o.cut >= maxTicks || (o.prefix == "-" && o.cut != 0) ||
        o.ahead < -maxTicks || o.ahead > maxTicks)
        throw invalid_argument("invalid cut or ahead (use '-' only with cut 0)");
    if (energy && (o.branches != 14 || o.stride != 8))
        throw invalid_argument("--energy requires 14 branches and stride 8");
    const int capacity = energy ? 15000 : 13000;
    if (o.width < 1 || o.branches < 2 || o.width > capacity / o.branches ||
        o.stride < 1 || o.stride > 30)
        throw invalid_argument("require width > 0, branches >= 2, width * branches <= " +
                               to_string(capacity) + ", stride 1..30");
    if (o.spread > 1 || (o.stop && (o.stop <= o.cut || o.stop > maxTicks)) ||
        o.alpha < 0 || o.alpha > maxTicks || o.distance < 1 || o.block < 0)
        throw invalid_argument("invalid spread, stop, alpha, distance or block");
    return o;
}

// Only consume the requested prefix. A full guide must end exactly on its finish.
Actions readActions(const string& path, int count = -1) {
    if (path == "-" && count == 0) return {};
    ifstream in(path);
    if (!in) throw invalid_argument("cannot open " + path);
    Actions keys;
    string token;
    while ((count < 0 || int(keys.size()) < count) && in >> setw(16) >> token) {
        int key = integer(token, "action");
        if (key < 0 || key >= N_ACTIONS || token.size() == 16 || keys.size() >= 16000)
            throw invalid_argument("invalid action or excessive length in " + path);
        keys.push_back(key);
    }
    if (in.bad() || (count < 0 ? keys.empty() : int(keys.size()) != count))
        throw invalid_argument("missing actions in " + path);
    return keys;
}

void initialize() {
    loadScene("sim/0.kns", sc);
    if (!sc.supported || sc.trackId != u"village_R01" || sc.kartItemId != 0 ||
        sc.tickMs != tickMs || sc.laps != 2 || sc.speedGrade != 7 || sc.booster ||
        sc.teamBooster || sc.teamBoosterDirect || !sc.obstacles.empty())
        throw invalid_argument("expected the stock village_R01 solo kart 0 scene, 2 laps at 16 ms");
    rep = 1;
    baseSlip = .8797;
    ifstream line("runs/line");
    G point;
    while (line >> point.x >> point.z >> point.fx >> point.fz >> point.l >> point.r >> point.k)
        course.push_back(point);
    if (!line.eof() || course.size() < 6001) throw invalid_argument("invalid runs/line");
    endS = int(course.size()) - 1;
    if (filesystem::file_size("runs/orig.bin") != sizeof(net))
        throw invalid_argument("invalid runs/orig.bin");
    net.load("runs/orig.bin");
}

void replayStep(N& b, int key) {
    if (b.r.outcome) throw invalid_argument("actions after race ended");
    int done = 0;
    simulateKey(b.r, key, &done);
    b.p.measure(b.r.env, b.p.s + dt * b.p.v);
    b.hits += b.r.obs[15];
}

bool complete(const N& b) {
    const auto& e = b.r.env;
    return b.r.outcome == Outcome::finished && e.done == Done::Finished &&
           e.lapTimes.size() == 2 && e.track.route.lap > sc.laps &&
           e.raceMs == b.r.raceMs && e.raceMs == b.r.steps * tickMs &&
           e.raceMs == e.now - e.startAt;
}

struct Sample {
    double x, z, forwardX, forwardZ, speed, slip, yaw;
    double fuel, mini, boost, decay;
    int key;
    double phase, exceedGauge, miniTimer, driftElapsed;
    bool exceedActive, oneSubstepDrift, activeDrift, driftTail;
};

Sample sample(const Env& e, int key) {
    const auto& s = e.v.state;
    const auto& r = e.v.runtime;
    const double speed = max(.001, hypot(s.vx, s.vz));
    return {s.x, s.z, s.vx / speed, s.vz / speed, speed, s.slipAngle, -s.yawRate,
            s.nitro + s.boostGauge, r.driftLifecycleB44 + clamp(2. * r.driftLifecycleB50, 0., .5),
            s.boostTime, r.driftDecay + max(0., r.triggerTimer), key,
            r.physicsState, r.instantGauge, r.driftLifecycleB44, r.driftGaugeElapsed,
            r.instantAccelerationActive, r.oneSubstepDrift, r.activeDrift, r.driftTailLatch};
}

struct Demand {
    double reserve = 1., boost = 0., mini = 0., exceed = 0.;
};

struct Reference {
    vector<Sample> frames;
    vector<double> clockMs;
    vector<Demand> demand;
    int last() const { return int(frames.size()) - 1; }
    const Sample& at(int tick) const { return frames[clamp(tick, 0, last())]; }
};

// Measure upcoming boost needs on the guide only. Each activation influences
// the preceding 288 ticks. No extra candidate rollouts or random draws.
void measureDemand(Reference& ref) {
    ref.demand.resize(ref.frames.size());
    for (int j = 1; j <= ref.last(); ++j) {
        const auto& a = ref.frames[j - 1];
        const auto& b = ref.frames[j];
        bool boost = a.phase < 3 && b.phase >= 3;
        bool mini = a.miniTimer < b.miniTimer - .12;
        bool exceed = !a.exceedActive && b.exceedActive;
        if (!boost && !mini && !exceed) continue;
        for (int t = max(0, j - 288); t < j; ++t) {
            auto& d = ref.demand[t];
            if (boost) {
                double weight = 1. / (1. + .0046 * (j - t));
                d.boost = max(d.boost, weight);
                d.reserve = min(d.reserve, b.fuel + (1. - weight) * .085);
            }
            if (mini) d.mini = max(d.mini, 1. / (1. + .035 * (j - t)));
            if (exceed) d.exceed = max(d.exceed, 1. / (1. + .012 * (j - t)));
        }
    }
}

// Match the legacy summary's interpolated guide clock at .dat precision. This
// diagnostic never enters the search or the official race time.
double loggedCoordinate(double value) {
    char text[48];
    snprintf(text, sizeof(text), "%.10g", value);
    return strtod(text, nullptr);
}

Reference buildReference(const Actions& keys, bool energy) {
    Reference ref;
    ref.frames.reserve(keys.size() + 1);
    ref.clockMs.assign(endS + 1, keys.size() * tickMs);
    N b;
    init(b);
    double previous = -1.;
    for (int key : keys) {
        const auto& e = b.r.env;
        ref.frames.push_back(sample(e, key));
        replayStep(b, key);
        const auto& g = get(int(round(b.p.s)));
        double s = clamp(int(round(b.p.s)), 0, endS) +
                   (loggedCoordinate(e.v.state.x) - g.x) * g.fx +
                   (loggedCoordinate(e.v.state.z) - g.z) * g.fz;
        for (int i = max(0, int(ceil(previous))); i <= min(double(endS), s); ++i) {
            double w = clamp((i - previous) / (s - previous + 1.e-7), 0., 1.);
            ref.clockMs[i] = (b.r.steps - 1) * tickMs + tickMs * w;
        }
        previous = s;
    }
    if (!complete(b)) throw invalid_argument("guide did not finish both laps");
    ref.frames.push_back(sample(b.r.env, 3));
    if (energy) measureDemand(ref);
    return ref;
}

struct Error {
    double along, lateral, heading, slip, yaw, speed, distanceSq;
};

Error difference(const State& s, const Sample& q) {
    double dx = s.x - q.x, dz = s.z - q.z;
    return {dx * q.forwardX + dz * q.forwardZ, dz * q.forwardX - dx * q.forwardZ,
            atan2(s.vz * q.forwardX - s.vx * q.forwardZ,
                  s.vx * q.forwardX + s.vz * q.forwardZ + .000001),
            s.slipAngle - q.slip, -s.yawRate - q.yaw, hypot(s.vx, s.vz) - q.speed,
            dx * dx + dz * dz};
}

struct Maneuver {
    int offset, first, duration, toggle, steer, mode, alternate;
};

Maneuver plan(int branch, int length, int offset) {
    // Preserve draw order even for branches that ignore some of these fields.
    auto draw = [](int n) { return int(gen() % n); };
    Maneuver m{offset, draw(length), 1 + draw(length), draw(length), draw(3), draw(4), draw(3)};
    if (branch == 1 || branch == 2) m.offset += (branch == 1 ? 1 : -1) * (1 + draw(2));
    if (branch >= 10) m.offset += draw(5) - 2;
    return m;
}

int steer(const N& b, const Sample& target, const Maneuver& m, int branch, int j) {
    const auto& e = b.r.env;
    const auto& r = e.v.runtime;
    const auto& s = e.v.state;
    int c[N_GATES];
    decodeAction(target.key, c);
    if (branch >= 3 && branch <= 5 && j < m.duration) c[0] = branch - 3;
    if (branch == 6 || branch == 7 || branch == 12) {
        if (j == m.first || (branch != 6 && j > m.first && j < m.first + m.duration))
            c[0] = m.steer;
        if (j == m.toggle && m.mode == 2) c[2] = !c[2];
    }
    if (branch == 8 || branch == 9 || branch == 11 || branch == 14) {
        const auto v = difference(s, target);
        double yawGain = branch == 9 ? .12 : branch == 8 ? .07 : .17;
        double bias = v.slip + yawGain * v.yaw + (branch == 8 ? .71 : 1.34) * v.heading +
                      (branch == 9 ? .04 : .016) * v.lateral;
        double threshold = branch == 9 ? .03 : branch == 8 ? .01 : .045;
        if (abs(bias) > threshold && (j < m.duration || branch != 11)) c[0] = bias > 0 ? 1 : 2;
        if (branch == 14) c[2] = 0;
    }
    if ((branch == 10 || branch == 13) && j < m.duration) {
        c[0] = branch == 10 ? 1 : 2;
        c[2] = m.mode == 1 || j == 0;
    }
    if (branch == 15) {
        c[0] = j < m.first ? m.steer : m.alternate;
        if (j == m.toggle) c[2] = !c[2];
    }
    if (branch == 0 || branch == 6 || (branch < 5 && m.mode < 2)) return encodeAction(c);

    bool fire = r.physicsState == 0 || (r.physicsState == 2 && r.driftLifecycleB44 < .018);
    if (c[1] == 0 && r.driftLifecycleB50 > 0 && r.physicsState >= 3 && branch != 8) fire = true;
    if (branch == 11 || branch == 12) fire = fire || r.physicsState >= 3;
    c[1] = r.driftLifecycleB50 > 0 && fire ? 0 : 1;
    if (r.physicsState == 0 && c[1] && s.nitro > 0 && !e.held.boost && branch != 3) c[3] = 1;
    if (r.physicsState >= 3 || c[1] == 0) c[3] = 0;
    int key = encodeAction(c);
    if (branch == 11 || branch == 12 || branch == 14)
        return directed(b, key, branch == 11 ? 10 : branch == 12 ? 8 : 6);
    return key;
}

// During expansion we only need stock physics. Observation generation runs
// again from the grid when the winning actions are verified for export.
StepResult drive(Env& e, int key) {
    int c[N_GATES];
    decodeAction(applyThrottlePulse(e, key), c);
    Keys keys;
    keys.left = c[0] == 1 || c[0] == 3;
    keys.right = c[0] == 2 || c[0] == 3;
    keys.up = c[1] == 1;
    keys.down = c[1] == 2;
    keys.drift = c[2];
    keys.boost = c[3];
    keys.exceed = c[4];
    return e.step(keys);
}

// Less than one score point, so this can only break ties on the same 16 ms tick.
double finishTie(const Env& e, int section) {
    const auto& exits = sc.sections.at(section).outgoing;
    if (exits.empty()) return 0;
    const auto& gate = exits.front().gate;
    const auto& s = e.v.state;
    const auto& u = gate.triangles[0][0];
    const auto& n = gate.normal;
    double dist = abs((s.x - u.x) * n.x + (s.y - u.y) * n.y + (s.z - u.z) * n.z);
    double speed = abs(s.vx * n.x + s.vz * n.z);
    return min(.99999, dist / (dt * max(20., speed)));
}

double trackingCost(const Error& x, double angle, double lag) {
    double trend = x.heading + .19 * x.slip + .05 * x.yaw;
    double track = .31 * sq(x.lateral) + .88 * sq(x.lateral + 28 * x.heading) +
                   .2 * sq(x.lateral + 48 * trend) + 120 * sq(x.heading) +
                   24 * sq(x.slip + .086 * x.yaw) + 3.14 * sq(x.slip) + .29 * sq(x.yaw);
    return angle * track + lag * sq(x.along + .18 * x.speed) + .34 * sq(x.speed);
}

double fuelDifference(const Sample& a, const Sample& b) {
    double x = a.fuel * 2.9 + a.boost, y = b.fuel * 2.9 + b.boost;
    return 1.5 * (min(1., a.boost) - min(1., b.boost)) + 3.8 * (a.mini - b.mini) +
           1.62 * (min(x + a.mini, 1.5) - min(y + b.mini, 1.5)) +
           .91 * (min(4., x) - min(4., y));
}

using Scores = array<double, 5>;
Scores allScores(double value) { return {value, value, value, value, value}; }

int offsetFor(double ticks, int alpha) {
    return int(clamp(round(ticks), -double(alpha), double(alpha)));
}

struct EnergyBalance {
    double power, deficit, mismatch;
};

EnergyBalance energyBalance(const Sample& current, const Sample& target, const Demand& need) {
    const double boost = current.boost - target.boost;
    const double gas = current.fuel - target.fuel;
    const double fuel = gas + boost / 2.9;
    const double mini = current.mini - target.mini;
    const double exceed = clamp((current.exceedGauge - target.exceedGauge) * .001, -.24, .24);
    const double available = current.fuel * 2.9 + current.boost;
    const double required = target.fuel * 2.9 + target.boost;
    const double power = 1.85 * (min(1., current.boost) - min(1., target.boost)) + 3.18 * mini +
                         1.57 * (min(1.5, available + current.mini) - min(1.5, required + target.mini)) +
                         .89 * (min(4., available) - min(4., required)) +
                         .92 * clamp(boost + 2.9 * gas, -.55, .55) + 1.2 * exceed;

    // A low tank matters more when the guide will soon start another boost.
    const double missing = max(0., -(gas + .28 * max(-.2, boost) + need.reserve + .018));
    const double lack = max(0., -(fuel + .02 + need.reserve));
    const double deficit = need.boost * (11. * sq(min(.38, missing)) + 3.8 * missing +
                                         9. * sq(min(.46, lack)) + 1.15 * lack) +
                           1.5 * need.mini * sq(min(0., mini)) +
                           .86 * sq(min(0., exceed)) * need.exceed;
    const double exceedLoss = .15 * (current.exceedActive != target.exceedActive) + 2.72 * sq(exceed) +
        1.2 * sq(min(0., target.exceedActive ? exceed : exceed + .015)) * need.exceed;
    const double drift = 3.7 * sq(mini) + .4 * (current.oneSubstepDrift != target.oneSubstepDrift) +
                         .29 * sq(current.miniTimer - target.miniTimer) +
                         .24 * (current.driftTail != target.driftTail);
    const double mismatch = .97 * sq(current.decay - target.decay) +
        .05 * (current.activeDrift != target.activeDrift) +
        .063 * sq(current.driftElapsed - target.driftElapsed) + .5 * drift +
        .19 * sq(gas) + .55 * sq(fuel) + .38 * sq(min(2., abs(boost))) +
        .28 * (current.phase != target.phase) + exceedLoss;
    return {power, deficit, mismatch};
}

Scores evaluateEnergy(N& b, const Options& o, const Reference& ref) {
    // Measure the lead against the original clock. Compare energy and posture
    // against the time-aligned guide so a faster car can enter a drift earlier.
    const int step = int(b.r.steps) + o.ahead;
    const auto& base = ref.at(step);
    const auto lead = difference(b.r.env.v.state, base);
    b.prev = lead.along / max(.58, dt * base.speed);
    const int at = clamp(step + offsetFor(b.prev, o.alpha), 0, ref.last());
    const auto& target = ref.frames[at];
    const auto e = difference(b.r.env.v.state, target);
    if (abs(e.heading) > 1.14 || lead.distanceSq > 2350) return allScores(rejected);

    const auto balance = energyBalance(sample(b.r.env, 0), target, ref.demand[at]);
    const double left = max(0, ref.last() - step);
    const double fade = clamp(left / o.distance, 0., 1.);
    const double remaining = clamp(left * dt, 0., 1.);
    const double power = o.conserve * balance.power * fade;
    const double penalty = 2.4 * balance.deficit;
    const double error = trackingCost(e, o.angle, o.lag) + balance.mismatch * 1.32 + penalty;
    if (error > 1.e5) return allScores(rejected);
    const double terminal = trackingCost(e, 1., .285) + 2.24 * balance.mismatch + 1.7 * penalty;
    const double slip = 2.84 * sq(e.slip + .115 * e.yaw) * fade +
                        5.3 * sq(e.heading + .205 * e.slip + .048 * e.yaw) * remaining +
                        .015 * sq(e.lateral) * remaining;
    const double speed = lead.along + o.gain * lead.speed * remaining;
    const double raw = speed + power - slip;

    // Pass order is significant: progress, tracking, stability, reserves, speed.
    return {raw - o.penalty * error * fade,
            interp(raw, .09 * raw - terminal, clamp(left / 17., 0., 1.)),
            interp(raw, speed + .32 * power - .88 * error, fade),
            interp(raw, .16 * speed + power - .4 * (error + .73 * terminal) - 1.4 * balance.deficit, fade),
            interp(raw, lead.along + lead.speed * (o.gain + .33) + 1.02 * power -
                        .096 * (error + 1.7 * penalty), remaining)};
}

Scores evaluate(N& b, const Options& o, const Reference& ref) {
    const int step = int(b.r.steps) + o.ahead;
    const auto& target = ref.at(step);
    const auto current = sample(b.r.env, 0);
    const auto delta = difference(b.r.env.v.state, target);
    if (delta.distanceSq > 3400 || abs(delta.heading) > 1.35) return allScores(rejected);
    b.prev = delta.along / max(.72, dt * target.speed);
    const auto adjusted = difference(b.r.env.v.state, ref.at(step + offsetFor(b.prev, o.alpha)));
    double left = max(0, ref.last() - step);
    double fade = clamp(left / max(5, o.distance), 0., 1.);
    double remaining = clamp(left * dt, 0., 1.);
    double gain = delta.along + o.gain * delta.speed * remaining +
                  o.conserve * fuelDifference(current, target) * fade;
    double error = trackingCost(adjusted, o.angle, o.lag) + .6 * sq(current.decay - target.decay) +
                   .10 * sq(current.fuel - target.fuel);
    double cost = trackingCost(delta, 1., .26) + .41 * sq(current.boost - target.boost) +
                  2. * sq(current.mini - target.mini);
    double raw = gain - 2.8 * sq(adjusted.slip + .12 * adjusted.yaw) * fade -
                 5.2 * sq(adjusted.heading + .21 * adjusted.slip + .047 * adjusted.yaw) * remaining -
                 .011 * sq(delta.lateral) * remaining;
    return {raw - o.penalty * error * fade,
            interp(raw, .07 * gain - cost, clamp(left / 16., 0., 1.)),
            interp(raw, gain - .94 * error, fade), gain - .09 * error * remaining};
}

// Siblings often hold identical keys for several ticks. Share only exact
// per-tick action prefixes from a single parent. A cut, clock, score, or
// position by itself is never sufficient to reuse a simulated state.
class BranchCache {
    struct Entry {
        N node;
        int key = -1, child = -1, sibling = -1;
        bool terminal = false;
        double value = rejected;
    };
    static constexpr int batch = 32;
    vector<Entry> states;
    int last = 0;

    int advanceKey(int parent, int key) {
        auto& from = states[parent];
        for (int i = from.child; i >= 0; i = states[i].sibling)
            if (states[i].key == key) return i;
        const int index = ++last;
        auto& step = states.at(index);
        step.key = key;
        step.sibling = from.child;
        from.child = index;
        step.child = -1;
        step.terminal = false;
        auto& b = step.node;
        b = from.node;
        auto& e = b.r.env;
        int section = e.track.route.section;
        auto result = drive(e, key);
        ++b.r.steps;
        b.keys[b.used++] = key;
        if (result.wall || e.rescues || result.done != Done::Running) {
            step.terminal = true;
            step.value = rejected;
            if (!result.wall && !e.rescues && result.done == Done::Finished) {
                b.r.outcome = Outcome::finished;
                b.r.raceMs = result.raceMs;
                step.value = 1.e6 - result.raceMs + finishTie(e, section);
            }
        }
        return index;
    }

public:
    explicit BranchCache(const Options& o)
        : states(1 + min(batch, o.branches) * o.stride) {}

    Scores expand(const N& root, N& output, const Options& o, const Reference& ref,
                  int branch, int length) {
        // Branches are visited in order. Bound storage even for unusually
        // large user-specified branch counts.
        if (branch % batch == 0) {
            last = 0;
            states[0].node = root;
            states[0].node.used = 0;
            states[0].child = -1;
        }
        int offset = o.ahead;
        const bool aligned = o.energy ? root.r.steps - o.cut >= 16 : root.r.steps - o.cut > 32;
        if (o.alpha && aligned) offset += offsetFor(root.prev, o.alpha);
        // Preserve random draws, tie order and the full scoring population.
        const auto m = plan(branch, length, offset);
        int index = 0;
        for (int j = 0; j < length; ++j) {
            const auto& b = states[index].node;
            int key = steer(b, ref.at(int(b.r.steps) + m.offset), m, branch, j);
            index = advanceKey(index, key);
            if (states[index].terminal) break;
        }
        output = states[index].node;
        if (states[index].terminal) return allScores(states[index].value);
        const auto result = o.energy ? evaluateEnergy(output, o, ref) : evaluate(output, o, ref);
        for (double score : result)
            if (!isfinite(score)) throw invalid_argument("non-finite search score");
        return result;
    }
};

uint64_t bucket(const Env& e, double scale, double shift, bool energy) {
    const auto& s = e.v.state;
    const auto& r = e.v.runtime;
    uint64_t code = energy ? 173 : 123;
    auto add = [&](double value, double size) {
        code = code * 1000003 + int64_t(floor(value / (scale * size) + shift)) + 8192;
    };
    const double position = energy ? .46 : .5, velocity = energy ? .64 : .63;
    add(s.x, position); add(s.z, position);
    add(s.slipAngle, energy ? .043 : .042); add(s.yawRate, energy ? .245 : .25);
    add(s.vx, velocity); add(s.vz, velocity);
    add(r.driftDecay + max(0., r.triggerTimer), .10);
    add(r.stateRemainingMs, energy ? 187 : 160);
    add(r.driftLifecycleB44, energy ? .098 : .093);
    add(r.driftLifecycleB50, energy ? .17 : .16);
    if (energy) add(s.nitro + s.boostGauge, .178);
    return code;
}

struct Trial {
    N node;
    Scores scores;
};

void selectBeam(vector<N>& beam, vector<Trial>& pool, int count, const Options& o, double shift) {
    beam.clear();
    vector<int> order(count);
    iota(order.begin(), order.end(), 0);
    unordered_set<uint64_t> seen;
    // Keep the sorted order between passes: tied scores affect subsequent draws.
    auto take = [&](int metric, int limit, double scale) {
        if (int(beam.size()) >= limit) return;
        sort(order.begin(), order.end(), [&](int a, int b) {
            return pool[a].scores[metric] > pool[b].scores[metric];
        });
        for (int i : order) {
            auto& trial = pool[i];
            auto& b = trial.node;
            if (trial.scores[0] < -1.e6) continue;
            if (!seen.insert(bucket(b.r.env, scale, shift, o.energy)).second) continue;
            hist.push_back({b.keys, b.used, b.h});
            b.h = int(hist.size()) - 1;
            b.score = trial.scores[0];
            beam.push_back(b);
            trial.scores = allScores(rejected);
            if (int(beam.size()) >= limit) break;
        }
    };
    if (o.energy) {
        take(0, max(1, int(o.width * (1. - o.spread))), .75);
        take(1, int(o.width * (1. - o.spread * .63)), .30);
        take(2, int(o.width * (1. - o.spread * .40)), .50);
        take(3, int(o.width * (1. - o.spread * .23)), .68);
        take(4, o.width, 1.28);
        return;
    }
    take(0, max(1, int(o.width * (1. - o.spread))), .76);
    take(1, int(o.width * (1. - o.spread * .55)), .31);
    take(2, int(o.width * (1. - o.spread * .25)), .47);
    take(3, o.width, 1.32);
}

bool search(N& winner, const Options& o, const Reference& ref) {
    vector<N> beam{winner};
    beam.reserve(o.width);
    vector<Trial> pool(o.width * o.branches);
    BranchCache cache(o);
    const int limit = o.stop ? o.stop : maxTicks;
    auto startTime = chrono::steady_clock::now();
    int lastPrint = -200;
    while (beam.front().r.steps < limit) {
        int length = min(o.stride, limit - int(beam.front().r.steps));
        int count = int(beam.size()) * o.branches;
        double shift = uniform();
        for (int i = 0; i < count; ++i) {
            auto& trial = pool[i];
            trial.scores = cache.expand(beam[i / o.branches], trial.node, o, ref,
                                        i % o.branches, length);
        }
        selectBeam(beam, pool, count, o, shift);
        if (beam.empty()) return false;
        const auto& best = beam.front();
        int tick = int(best.r.steps);
        if ((o.block && tick - lastPrint >= o.block) || best.r.outcome || tick >= limit) {
            lastPrint = tick;
            const auto q = difference(best.r.env.v.state, ref.at(tick + o.ahead));
            cerr << tick << " dx " << q.along << " d " << q.lateral << " dv " << q.speed
                 << " da " << q.heading << " sl " << q.slip << " yaw " << q.yaw
                 << " score " << best.score << " n " << beam.size() << " lap " << tick * tickMs
                 << " elapsed " << chrono::duration<double>(chrono::steady_clock::now() - startTime).count()
                 << '\n';
        }
        if (best.r.outcome) {
            winner = best;
            return complete(winner);
        }
    }
    return false;
}

Actions reconstruct(const N& winner, const Actions& prefix) {
    Actions keys(int(winner.r.steps));
    int pos = int(keys.size());
    for (int h = winner.h; h >= 0; h = hist.at(h).h) {
        const auto& segment = hist.at(h);
        pos -= segment.n;
        if (pos < int(prefix.size())) throw logic_error("invalid search history");
        copy_n(segment.keys.begin(), segment.n, keys.begin() + pos);
    }
    if (pos != int(prefix.size())) throw logic_error("incomplete search history");
    copy(prefix.begin(), prefix.end(), keys.begin());
    return keys;
}

// Exclusive create keeps a previous run intact even if a path aliases an input.
void writeNew(const string& path, const string& bytes) {
    FILE* file = fopen(path.c_str(), "wbx");
    if (!file) throw runtime_error("cannot create new file " + path);
    size_t n = fwrite(bytes.data(), 1, bytes.size(), file);
    if (fclose(file) != 0 || n != bytes.size()) {
        std::remove(path.c_str());
        throw runtime_error("write failed for " + path);
    }
}

void summary(const string& path, const N& b, const Reference& ref) {
    const auto& p = b.p;
    const auto& r = b.r.env.v.runtime;
    const auto& s = b.r.env.v.state;
    float input[OBS_DIM], critic;
    net.norm(input, b.r.obs);
    net.run(input, 1, &critic, true);
    double mini = (r.driftLifecycleB50 > 0 ? .48 : 0) + (r.physicsState == 2 ? r.driftLifecycleB44 : 0);
    double guideMs = ref.clockMs[clamp(int(round(p.s)), 0, endS)];
    // Keep the ordered planner's 20 columns. A finished run has no remaining
    // physical score and this planner does not use a learned pace estimate.
    cout << setprecision(12) << path << ' ' << b.r.raceMs * .001 << ' ' << p.s << ' ' << p.v
         << ' ' << p.d << ' ' << p.heading << ' ' << p.slip << ' ' << p.yaw
         << ' ' << s.nitro + s.boostGauge << ' ' << s.boostTime << ' ' << mini
         << ' ' << r.instantGauge << ' ' << b.hits << ' ' << b.r.progress + 301 * critic
         << " 0 " << guideMs * .001 << " 1 " << r.physicsState << ' ' << r.driftDecay + r.triggerTimer
         << " 0\n";
}

bool publishReplay(const string& path, const Actions& keys, const N& winner, const Reference& ref) {
    N b;
    init(b);
    ostringstream actions, trace, observations;
    for (int key : keys) {
        if (b.r.outcome) return false;
        observations.write(reinterpret_cast<const char*>(b.r.obs), sizeof(b.r.obs));
        replayStep(b, key);
        if (b.hits || b.r.env.rescues) return false;
        actions << key << '\n';
        row(trace, b.r.env, key);
    }
    if (!complete(b)) return false;
    const auto& actual = b.r.env;
    const auto& expected = winner.r.env;
    if (actual.raceMs != expected.raceMs || actual.now != expected.now ||
        actual.v.state.x != expected.v.state.x || actual.v.state.z != expected.v.state.z)
        throw logic_error("full replay disagrees with search result");
    if (!actions || !trace || !observations) throw runtime_error("replay serialization failed");

    // Publish the actions last. Roll back only files created by this run.
    string dat = path + ".dat", obs = path + ".obs";
    writeNew(dat, trace.str());
    bool wroteObs = false;
    try {
        writeNew(obs, observations.str());
        wroteObs = true;
        writeNew(path, actions.str());
    } catch (...) {
        if (wroteObs) std::remove(obs.c_str());
        std::remove(dat.c_str());
        throw;
    }
    summary(path, b, ref);
    return true;
}
} // namespace

int main(int argc, char** argv) {
    try {
        auto o = options(argc, argv);
        const auto guide = readActions(o.guide);
        const auto prefix = readActions(o.prefix, o.cut);
        // An experimental cut of -1 consumes the entire external prefix.
        // Alignment offsets must count from the actual number of replayed ticks.
        if (o.cut == -1) {
            o.cut = int(prefix.size());
            if (o.cut >= maxTicks || (o.stop && o.stop <= o.cut))
                throw invalid_argument("prefix leaves no search window");
        }
        initialize();
        gen.seed(o.seed);
        const auto ref = buildReference(guide, o.energy);
        N winner;
        init(winner);
        for (int key : prefix) replayStep(winner, key);
        if (winner.r.outcome || winner.hits || winner.r.env.rescues ||
            !search(winner, o, ref) ||
            !publishReplay(o.output, reconstruct(winner, prefix), winner, ref)) {
            cerr << "pursuit: no clean two-lap finish\n";
            return noFinish;
        }
        return 0;
    } catch (const invalid_argument& error) {
        cerr << "pursuit: " << error.what() << '\n';
        return 2;
    } catch (const exception& error) {
        cerr << "pursuit: " << error.what() << '\n';
        return 1;
    }
}
