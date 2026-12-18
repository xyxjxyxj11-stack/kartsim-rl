// Improve the ranking network using complete practice-kart runs and nearby alternatives.
// Each training example has 96 features, 8 diagnostics and 4 pairs of return / bootstrap value.
#define main included_search_main
#include "ordered.cpp"
#undef main

namespace {
constexpr int Batch = 48;
struct Sample {
    float x[NF];
    float meta[16];
};
static_assert(sizeof(Sample) == 112 * sizeof(float));

void describe(Sample& row, const N& b, float estimate) {
    descriptors(row.x, b);
    auto* m = row.meta;
    m[0] = b.p.s; m[1] = estimate;
    m[2] = b.p.v; m[3] = b.p.d; m[4] = b.p.heading; m[5] = b.p.slip;
    m[6] = b.r.env.v.state.nitro; m[7] = b.r.env.v.state.boostTime;
}

// Replay from tick zero and retain the pre-action states. No snapshots are written to the model.
void replay(const string& path, vector<N>& states, bool ordered) {
    ifstream keys(path);
    if (!keys) throw runtime_error("Cannot open run " + path);
    int a;
    N b; init(b);
    states.clear();
    while (keys >> a) {
        if (b.r.outcome || a < 0 || a >= 96) throw runtime_error("Invalid action sequence");
        states.push_back(b);
        if (ordered) advance(b, a);
        else {
            int done = 0;
            b.r.step(a, &done);
            b.p.measure(b.r.env, b.p.s + .016 * b.p.v);
            b.hits += b.r.obs[15];
        }
    }
    if (!keys.eof() || b.r.outcome != 1) throw runtime_error("Incomplete run " + path);
    states.push_back(b);
}

int recorded(ofstream& out, vector<N>& states) {
    int last = (int)states.size() - 1;
    vector<float> values(states.size());
    pace.predict(states.data(), (int)states.size(), values.data());
    int n = 0;
    for (int j = 0; j < last; ++j) {
        auto& b = states[j];
        if (b.p.s < 5 || b.p.s >= endS - 78) continue;
        Sample row{};
        describe(row, b, values[j]);
        int h = 0;
        for (int steps : {30, 62, 96, 138}) {
            int k = min(j + steps, last);
            auto& z = states[k];
            double end = clockAt(k == last ? endS : z.p.s);
            row.meta[8 + h] = end - clockAt(b.p.s) - (k-j)*1.168 - (z.hits-b.hits)*.75;
            row.meta[12 + h] = values[k] * clamp((endS - z.p.s)/100., 0., 1.);
            ++h;
        }
        out.write((char*)&row, sizeof(row));
        ++n;
    }
    return n;
}

// Draw small groups from the same on-policy state, then perturb the controls.
// A local search of each variant supplies four targets with different lookahead.
int alternatives(ofstream& out, const vector<N>& bank, int rounds, bool paired) {
    constexpr int W = 5, K = 7, T = 12, Cap = Batch * W * K;
    if (bank.empty()) throw runtime_error("No practice states");
    cfg.branches = K; cfg.steps = T;
    speedK = .9; bonusK = .7; alignK = .77;
    criticK = .56; expertK = .20; coarse = .415;
    vector<N> front(Batch * W), pool(Cap);
    vector<Plan> plans(Cap);
    vector<float> obs(Cap * 82), logits(Cap * 13), q(Cap), value(Cap);
    auto policies = [&](int n) {
        for (int i = 0; i < n; ++i) net.norm(&obs[i*82], pool[i].r.obs);
        net.run(obs.data(), n, logits.data());
    };
    auto start = chrono::steady_clock::now();
    for (int round = 0; round < rounds; ++round) {
        Sample rows[Batch]{};
        int initialTick[Batch]{};
        bool invalid[Batch]{};
        double position[Batch]{};
        double stamp[Batch]{};
        cfg.strategy = 1; cfg.temp = 2.2 + uniform()*2.8;
        int perturb = gen() % (round%2 ? 20 : 9);
        for (int i = 0; i < Batch; ++i)
            pool[i] = i%4 == 0 ? bank[gen()%bank.size()] : pool[i-i%4];
        for (int i = 0; i < Batch; ++i) initialTick[i] = int(pool[i].r.steps);
        for (int t = 0; t < perturb; ++t) {
            policies(Batch);
            for (int i = 0; i < Batch; ++i) {
                auto& b = pool[i];
                if (b.r.outcome) continue;
                int k = i%4 == 0 ? 0 : i%4 == 1 ? 1 : K-1-i%2;
                int a = curveKit(b, plans[i], k, t, &logits[i*13]);
                a = pickPulse(b, a, k, 1, .64);
                if (k > 1 && b.r.env.v.runtime.instantGauge >= 750 && uniform() < .72) {
                    int c[5]; decodeAction(a, c); c[4] = 0; a = encodeAction(c);
                }
                advance(b, a);
            }
        }
        for (int i = 0; i < Batch; ++i) {
            auto& b = pool[i];
            if (b.hits || b.r.outcome || abs(b.p.heading) > .6 || abs(b.p.d) > 26) {
                invalid[i] = true;
                b = bank[gen()%bank.size()];
            }
        }
        pace.predict(pool.data(), Batch, q.data());
        for (int i = 0; i < Batch; ++i) {
            front[i] = pool[i];
            position[i] = clockAt(pool[i].p.s);
            stamp[i] = pool[i].r.env.now;
            describe(rows[i], pool[i], q[i]);
            // Optional diagnostic columns. The training inputs never include the clock.
            if (paired) {
                rows[i].meta[6] = float(initialTick[i]);
                rows[i].meta[7] = invalid[i] ? -1.f : 1.f;
            }
        }
        cfg.strategy = round%4 == 0 ? 2 : 3;
        cfg.temp = 2.65 + uniform()*1.3;
        windows = round%4 < 2 ? EnergyWindows{945,2984,4265,6468} : EnergyWindows{};
        double mix = .56 + uniform()*.40;
        int w = 1;
        for (int depth = 0; depth < 10; ++depth) {
            int n = Batch * w * K;
            for (int i = 0; i < n; ++i) pool[i] = front[i/K];
            for (int t = 0; t < T; ++t) {
                policies(n);
                for (int i = 0; i < n; ++i) {
                    auto& b = pool[i];
                    if (b.r.outcome) continue;
                    int a = curveKit(b, plans[i], i%K, t, &logits[i*13]);
                    a = windows.select(b, pickPulse(b,a,i%K,1,.68),t);
                    int done = 0;
                    simulateKey(b.r, a, &done);
                    b.hits += b.r.obs[15];
                }
            }
            for (int i = 0; i < n; ++i) {
                auto& b = pool[i];
                b.p.measure(b.r.env, b.p.s + .016*T*b.p.v);
                net.norm(&obs[82*i], b.r.obs);
            }
            net.run(obs.data(), n, value.data(), true);
            pace.predict(pool.data(), n, q.data());
            for (int g = 0; g < Batch; ++g) {
                vector<int> idx(w*K);
                iota(idx.begin(), idx.end(), g*w*K);
                for (int i : idx) {
                    auto& b = pool[i];
                    double timeCost = (b.r.env.now - stamp[g]) * .073;
                    b.prev = clockAt(b.p.s) - position[g] - timeCost;
                    grade(b, value[i]);
                    if (b.r.outcome == 1) {
                        b.prev = clockAt(endS) - position[g] - timeCost;
                        q[i] = 0;
                    } else if (b.r.outcome || b.score < -1e7 || b.hits > 3) {
                        b.score = -1e8; b.prev = -42.; q[i] = 0;
                    } else {
                        b.score = interp(b.score, b.prev+q[i]-b.hits*.95, mix)
                            + 1.12 * straightBudget(b) + .65 * tight(b);
                    }
                }
                sort(idx.begin(),idx.end(),[&](int i,int j){return pool[i].score>pool[j].score;});
                int h = depth == 1 ? 0 : depth == 3 ? 1 : depth == 6 ? 2 : depth == 9 ? 3 : -1;
                if (h >= 0) {
                    auto& b = pool[idx[0]];
                    rows[g].meta[8+h] = clip(b.prev - b.hits*.65, 42.);
                    rows[g].meta[12+h] = clip(q[idx[0]], 30.);
                }
                unordered_set<uint64_t> seen;
                int count = 0;
                for (int i : idx) {
                    if (seen.insert(hashN(pool[i], .45)).second) front[g*W+count++] = pool[i];
                    if (count == W) break;
                }
                while (count < W) {
                    front[g*W+count] = pool[idx[count]];
                    ++count;
                }
            }
            w = W;
        }
        out.write((char*)rows, sizeof(rows));
        if (round%8 == 0 || round+1 == rounds) {
            out.flush();
            cerr << round+1 << "/" << rounds << "  "
                 << chrono::duration<double>(chrono::steady_clock::now()-start).count() << " s\n";
        }
    }
    return rounds * Batch;
}
} // namespace

int main(int argc, char** argv) {
    bool paired = argc == 8 && string(argv[7]) == "--paired";
    if (argc != 7 && !paired) {
        cerr << "follow output seed batches value-network ordered-actions regular-actions [--paired]\n";
        return 2;
    }
    int rounds = atoi(argv[3]);
    if (rounds < 1 || rounds > 5000) return 2;
    setup("sim/0.kns", 16);
    readCourse("runs/line");
    net.load("runs/orig.bin");
    rep = 1;
    loadref("runs/pace-reference");
    bench = guideData;
    gen.seed(atoi(argv[2]));
    pace.read(argv[4]);
    guide.read(argv[5]);
    ofstream out(argv[1], ios::binary);
    out.exceptions(ios::failbit | ios::badbit);
    vector<N> states, bank;
    int n = 0;
    for (int i : {5,6}) {
        replay(argv[i], states, i == 5);
        n += recorded(out, states);
        if (i == 5) {
            for (auto& b : states)
                if (b.p.s > 3 && b.p.s < endS-180 && gen()%6 == 0) bank.push_back(b);
        }
    }
    int m = alternatives(out, bank, rounds, paired);
    out.close();
    cout << n << " recorded samples and " << m << " simulated alternatives\n";
}
