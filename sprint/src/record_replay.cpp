// Read a locally generated KartSim scene and play only the submitted edges.
// The first column (policy action) is checked by tools/records.py, never driven here.
#include "engine.hpp"
#include "record_gates.hpp"
#include <array>
#include <stdexcept>
#include <vector>

static void need(bool ok, const string& reason) {
    if (!ok) throw runtime_error(reason);
}

// For client runs, settle the suspension at slot 0 with the race motion locked.
// The practice model was evaluated on the trainer grid and keeps that reset.
static void clientGrid(Env& env) {
    auto& v = env.v;
    auto& track = env.track;
    const auto anchor = v.body.position;
    const auto route = track.route;
    initializeVehicle(v, sc.tuning, sc.rawHalfWidth, sc.rawHalfLength, sc.scaleX,
                      sc.scaleY, sc.rawHeight, sc.teamBooster, sc.teamBoosterDirect);
    setVehicleDualBoostAuto(v, false, sc.kartItemId);
    resetVehicleFromRoute(v, sc.start.position, sc.start.forward);
    const auto p = v.body.position;
    const auto* ground = track.rayQuery(vec(p.x, f32(p.y + 10), p.z), vec(0, -100, 0), false);
    need(ground != nullptr, "slot 0 is missing its start surface");
    v.body.position = ground->point;
    track.resetRouteState(v.body.position);
    v.state.trackProgress = track.requireRouteState().distance;
    v.runtime.raceMotionLocked = true;
    for (int remaining = 7000; remaining > 0; remaining -= ms) {
        const auto prev = v.body.position;
        advanceVehicleFrame(v, env.startAt - remaining, env.acc.snapshot(), track);
        track.updateRoute(v, prev, v.body.position);
        v.state.trackProgress = track.requireRouteState().distance;
    }
    need(v.body.position.x == anchor.x && v.body.position.z == anchor.z &&
         track.route.section == route.section && track.route.lap == route.lap &&
         !v.runtime.collisionMotionHit, "unexpected grid motion");
    v.runtime.raceMotionLocked = false;
    synchronizeVehicleClock(v, env.startAt);
}

static int integer(const string& s) {
    need(!s.empty() && s.size() < 9 && s.find_first_not_of("0123456789") == string::npos,
         "expected a non-negative integer");
    return stoi(s);
}

int main(int argc, char** argv) try {
    need(argc == 6, "record_replay SCENE TRACK KART TICK_MS LAPS < input.txt");
    ms = integer(argv[4]);
    need(ms == 8 || ms == 16, "unsupported input period");
    loadScene(argv[1], sc);
    const string track(argv[2]);
    need(sc.trackId == u16string(track.begin(), track.end()) &&
         sc.kartItemId == integer(argv[3]) && sc.laps == integer(argv[5]),
         "scene track, kart or lap count differs");
    need(sc.supported && sc.speedGrade == 7 && !sc.booster && !sc.teamBooster &&
         !sc.teamBoosterDirect && sc.obstacles.empty(), "unexpected scene settings");
    sc.tickMs = ms;
    Env env;
    env.attach(sc, DualBoost::Keys);
    env.reset(0);
    if (sc.kartItemId != 0) clientGrid(env);
    need(!env.v.dualBoostAuto && env.startAt == env.now && !env.rescues && !env.raceMs,
         "unexpected state at GO");

    Keys held = env.held;
    double rescues = 0;
    int ticks = 0, events = 0;
    vector<int> crossings;
    string line;
    while (getline(cin, line)) {
        need(line.size() <= 200 && ++ticks * ms <= 600000, "oversized input");
        need(env.done == Done::Running, "input after finish");
        istringstream row(line);
        string token;
        need(bool(row >> token) && integer(token) < 96, "bad action");
        array<InputEvent, 64> edges{};
        int count = 0;
        while (row >> token) {
            const int code = integer(token);
            const int k = code / 2;
            need((k <= 5 || k == 8) && count < 64, "unknown key or oversized frame");
            edges[count++] = {k, bool(code % 2)};
        }
        const auto prev = env.v.body.position;
        const auto route = env.track.route;
        const auto step = env.stepEdges(edges.data(), count, held, rescues);
        events += count;
        need(env.now - env.startAt == ticks * ms && !env.rescues && !step.wall,
             "clock drift, rescue or wall hit on step " + to_string(ticks));
        const auto move = gates::delta(env.v.body.position, prev);
        const int n = gates::countGates(sc, route, env.track.route, prev, move);
        need(n >= 0, "unconfirmed gate on step " + to_string(ticks));
        crossings.insert(crossings.end(), n, ticks * ms);
    }
    need(cin.eof() && env.done == Done::Finished && env.raceMs == ticks * ms &&
         env.lapTimes.size() == size_t(sc.laps), "incomplete run or clock mismatch");
    cout << "{\"finish_ms\":" << env.raceMs << ",\"events\":" << events << ",\"laps_ms\":[";
    for (size_t i = 0; i < env.lapTimes.size(); ++i) cout << (i ? "," : "") << env.lapTimes[i];
    cout << "],\"gate_ms\":[";
    for (size_t i = 0; i < crossings.size(); ++i) cout << (i ? "," : "") << crossings[i];
    cout << "]}\n";
    return 0;
} catch (const exception& ex) {
    cerr << "record_replay: " << ex.what() << "\n";
    return 1;
}
