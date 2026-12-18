// Local evolutionary search using the same driving actions. A prefix is always a replay
// of the current candidate, never a combination of separate simulator states.
#define main ordered_main
#include "ordered.cpp"
#undef main
static StepResult drive(Env &e, int key) {
    int v[5];
    decodeAction(applyThrottlePulse(e, key), v);
    Keys k;
    k.left = v[0] == 1 || v[0] == 3;
    k.right = v[0] == 2 || v[0] == 3;
    k.up = v[1] == 1;
    k.down = v[1] == 2;
    k.drift = v[2];
    k.boost = v[3];
    k.exceed = v[4];
    return e.step(k);
}
// Use fractional position only to decide between two finishes on the same tick.
// The only published time is the engine's full-tick official-start measurement.
static double over(const Env &e, int preceding) {
    const auto &exits = sc.sections.at(preceding).outgoing;
    if (exits.empty())
        return 0;
    const auto &gate = exits.front().gate;
    auto &v = e.v.state;
    auto &u = gate.triangles[0][0];
    auto &m = gate.normal;
    double x = abs((v.x - u.x) * m.x + (v.y - u.y) * m.y + (v.z - u.z) * m.z);
    double inc = abs(v.vx * m.x + v.vz * m.z);
    return min(.99999, x / (.016 * max(20., inc)));
}
int randint(int n) { return gen() % n; }
static double simulate(vector<Env> &envs, int start, Seq &data, int limit, int change,
                       bool rebuild = false) {
    auto i = change;
    Env e = envs.at(change - start);
    for (; i < limit; i++) {
        if (i >= int(data.size()))
            data.push_back(3);
        int preceding = e.track.route.section;
        auto r = drive(e, data[i]);
        if (e.rescues || r.wall)
            return -1e6;
        if (rebuild)
            envs.at(i - start + 1) = e;
        if (r.done != Done::Running) {
            if (r.done != Done::Finished)
                return -1e6;
            data.resize(i + 1);
            return -(i + 1) + over(e, preceding);
        }
    }
    return -1e6;
}
static bool changeKey(Seq &act, int i, int dim, int val) {
    if (i < 0 || i >= (int)act.size())
        return false;
    int c[5];
    decodeAction(act[i], c);
    if (c[dim] == val)
        return false;
    c[dim] = val;
    act[i] = encodeAction(c);
    return true;
}
static int val(const Seq &act, int i, int dim) {
    int c[5];
    decodeAction(act.at(i), c);
    return c[dim];
}
static void writeout(Seq &act, string path) {
    N n;
    hist.clear();
    init(n);
    for (int x : act) {
        advance(n, x);
        n.keys[n.used++] = x;
        if (n.used == 32) {
            hist.push_back({n.keys, n.used, n.h});
            n.h = hist.size() - 1;
            n.used = 0;
        }
    }
    if (n.used) {
        hist.push_back({n.keys, n.used, n.h});
        n.h = hist.size() - 1;
        n.used = 0;
    }
    if (n.r.outcome != 1 || n.hits || n.r.env.rescues)
        abort();
    publish(path, n, 1);
}
int main(int argc, char **argv) {
    if (argc < 6) {
        cerr << "finish input output span trials seed [temperature]\n";
        return 1;
    }
    setup("sim/0.kns", 16);
    rep = 1;
    readCourse("runs/line");
    net.load("runs/orig.bin");
    string source = argv[1], out = argv[2];
    if (source == out)
        return 1;
    ifstream f(source);
    Seq best;
    int v;
    while (f >> v) {
        if (v < 0 || v >= 96)
            return 1;
        best.push_back(v);
    }
    if (!f.eof() || best.empty() || best.size() > 16000 || !filesystem::exists(source + ".dat"))
        return 1;
    loadref(source);
    int n = best.size(), span = min(n, atoi(argv[3])), iterations = atoi(argv[4]);
    gen.seed(atoi(argv[5]));
    double temperature = argc > 6 ? atof(argv[6]) : .007;
    if (span < 4 || span > 1500 || iterations < 1 || iterations > 1000000 ||
        !isfinite(temperature) || temperature < 0)
        return 1;
    int start = n - span;
    vector<Env> envs(span + 20);
    N b;
    loadPrefix(b, source, start);
    envs[0] = b.r.env;
    double high = simulate(envs, start, best, n, start, true);
    if (b.hits || high < -900000 || n != (int)best.size()) {
        cerr << "No clean baseline to refine. Keeping search output.\n";
        return 0;
    }
    int candidateN = n;
    double score = high;
    Seq current = best;
    auto begin = chrono::steady_clock::now();
    int accepted = 0, last = 0;
    cerr << setprecision(10) << "reference " << high << " " << n << " " << envs[span].v.state.z
         << " state bytes " << sizeof(Env) << "\n";
    for (int t = 1; t <= iterations; t++) {
        // With the exact same input prefix, replay only from the first affected tick.
        // Sweep all steering choices first, then try small combinations and key shifts.
        int length = candidateN - start;
        if (length < 1)
            break;
        Seq a = current;
        int r = randint(15);
        int i = start + randint(length);
        if (t <= span * 2) {
            i = start + (t - 1) / 2;
            if (i >= candidateN)
                continue;
            r = 0;
        }
        int from = i;
        int curr = val(a, i, 0), next = (curr + 1 + randint(2)) % 3;
        if (t <= span * 2)
            next = (curr + 1 + (t - 1) % 2) % 3;
        int width = min(candidateN - i, 1 + randint(1 + randint(10)));
        if (r <= 4) {
            if (t <= span * 2 || r == 0)
                width = 1;
            for (int j = i; j < i + width; j++)
                changeKey(a, j, 0, next);
        } else if (r <= 6) {
            int s = 1 + randint(2);
            int pulseLength = 1 + randint(3), gap = pulseLength + randint(9);
            for (int j = i; j < i + pulseLength; j++) {
                changeKey(a, j, 0, s);
                changeKey(a, j + gap, 0, 3 - s);
            }
        } else if (r == 7 || r == 8) {
            int k = min(candidateN - 1, i + randint(r == 7 ? 8 : 32));
            int dim = uniform() < .78 ? 0 : 2;
            int p = val(a, i, dim), q = val(a, k, dim);
            changeKey(a, i, dim, q);
            changeKey(a, k, dim, p);
        } else if (r == 9) {
            int j0 = val(a, i, 2);
            for (int j = i; j < i + width; j++)
                changeKey(a, j, 2, 1 - j0);
        } else if (r == 10 || r == 11) {
            int k = randint(3);
            int dim = k == 0 ? 3 : k == 1 ? 4 : 1;
            int normal = dim == 1;
            for (int j = 0; j < length; j++) {
                i = start + ((i - start + 1) % length);
                if (val(a, i, dim) != normal)
                    break;
            }
            int p = i + randint(17) - 8;
            if (p < start || p >= candidateN)
                continue;
            from = min(i, p);
            changeKey(a, i, dim, normal);
            changeKey(a, p, dim, !normal);
        } else if (r == 12) {
            int k = randint(3);
            int dim = k == 0 ? 3 : k == 1 ? 4 : 1;
            changeKey(a, i, dim, dim == 1 ? 0 : 1);
        } else {
            int end = min(candidateN - 1, i + 4 + randint(23));
            if (randint(2))
                for (int j = i; j < end; j++)
                    a[j] = a[j + 1];
            else
                for (int j = end; j > i; j--)
                    a[j] = a[j - 1];
        }
        if (r > 0 && uniform() < .2) {
            int i2 = min(candidateN - 1, i + randint(31));
            changeKey(a, i2, 0, randint(3));
        }
        while (from < candidateN && a[from] == current[from])
            from++;
        if (from >= candidateN)
            continue;
        double c = simulate(envs, start, a, best.size() + 1, from);
        double temp = temperature * (.03 + 1. - (t % 1500) / 1500.);
        if (c > score + 1e-6 || (c > high - .18 && c < score - 1e-6 &&
                                 uniform() < exp((c - score) / max(1.e-10, temp)))) {
            current = a;
            candidateN = a.size();
            if (abs(simulate(envs, start, current, candidateN, from, true) - c) > .00001)
                abort();
            score = c;
            accepted++;
            if (c > high + 1.e-6) {
                bool faster = a.size() < best.size();
                best = current;
                high = c;
                last = t;
                if (faster) {
                    cerr << "record " << t << " tick " << from << " full " << best.size() * 16
                         << " estimate " << high << "\n";
                    writeout(best, out);
                    cout << flush;
                }
            }
        }
        // Restart from the best complete run to bound random drift.
        if (t % 1500 == 0 && high > score + 1.e-6) {
            current = best;
            candidateN = best.size();
            score = simulate(envs, start, current, candidateN, start, true);
        }
        if (t % 10000 == 0 || t == iterations) {
            cerr << "round " << t << " accepted " << accepted << " high " << high << " last "
                 << last << " elapsed "
                 << chrono::duration<double>(chrono::steady_clock::now() - begin).count() << "\n";
        }
    }
    cerr << "final " << best.size() * 16 << " high " << high << " elapsed "
         << chrono::duration<double>(chrono::steady_clock::now() - begin).count() << "\n";
    writeout(best, out);
}
