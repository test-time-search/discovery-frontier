#include <bits/stdc++.h>
using namespace std;

static const int N = 10;
static const int L = 4;
static const int T = 500;
static const int ACTS = N * L;
static const int NOOP = ACTS;

struct Input {
    long long K;
    long long A[N];
    long long C[ACTS];
} inp;

static double A_d[N];
static double C_d[ACTS];

static inline double comb2(int R) {
    double x = (double)R;
    return x * (x - 1.0) * 0.5;
}
static inline double comb3(int R) {
    double x = (double)R;
    return x * (x - 1.0) * (x - 2.0) / 6.0;
}
static inline double comb4(int R) {
    double x = (double)R;
    return x * (x - 1.0) * (x - 2.0) * (x - 3.0) / 24.0;
}

struct FastState {
    double S;
    double P[ACTS];
    double B[3 * N];
};

static inline void init_state(FastState& st) {
    st.S = (double)inp.K;
    memset(st.P, 0, sizeof(st.P));
    for (int i = 0; i < 3 * N; ++i) st.B[i] = 1.0;
}

static inline void production(FastState& st) {
    double S = st.S;
    double* B0 = st.B;
    double* B1 = st.B + N;
    double* B2 = st.B + 2 * N;
    double* P0 = st.P;
    double* P1 = st.P + N;
    double* P2 = st.P + 2 * N;
    double* P3 = st.P + 3 * N;

    for (int j = 0; j < N; ++j) {
        double b0 = B0[j], b1 = B1[j], b2 = B2[j];
        double p0 = P0[j], p1 = P1[j], p2 = P2[j], p3 = P3[j];

        S += A_d[j] * b0 * p0;
        B0[j] = b0 + b1 * p1;
        B1[j] = b1 + b2 * p2;
        B2[j] = b2 + p3;
    }
    st.S = S;
}

static inline bool can_afford(const FastState& st, int a, double& cost) {
    if (a >= ACTS) return true;
    cost = C_d[a] * (st.P[a] + 1.0);
    return st.S + 1e-7 * max(1.0, cost) >= cost;
}

static inline double e0_value(const FastState& st, int j,
                              double r, double s1, double s2, double s3) {
    double b0 = st.B[j];
    double b1 = st.B[N + j];
    double b2 = st.B[2 * N + j];
    double p1 = st.P[N + j];
    double p2 = st.P[2 * N + j];
    double p3 = st.P[3 * N + j];
    return r * b0 + s1 * p1 * b1 + s2 * p1 * p2 * b2 + s3 * p1 * p2 * p3;
}
static inline double e1_value(const FastState& st, int j,
                              double s1, double s2, double s3) {
    double b1 = st.B[N + j];
    double b2 = st.B[2 * N + j];
    double p2 = st.P[2 * N + j];
    double p3 = st.P[3 * N + j];
    return s1 * b1 + s2 * p2 * b2 + s3 * p2 * p3;
}
static inline double e2_value(const FastState& st, int j,
                              double s2, double s3) {
    double b2 = st.B[2 * N + j];
    double p3 = st.P[3 * N + j];
    return s2 * b2 + s3 * p3;
}
static inline double e3_value(double s3) {
    return s3;
}

static inline double marginal_net(const FastState& st, int R, int a,
                                  double r, double s1, double s2, double s3) {
    int i = a / N, j = a % N;
    double p0 = st.P[j];
    double p1 = st.P[N + j];
    double p2 = st.P[2 * N + j];

    double gain = 0.0;
    if (i == 0) {
        gain = A_d[j] * e0_value(st, j, r, s1, s2, s3);
    } else if (i == 1) {
        gain = A_d[j] * p0 * e1_value(st, j, s1, s2, s3);
    } else if (i == 2) {
        gain = A_d[j] * p0 * p1 * e2_value(st, j, s2, s3);
    } else {
        gain = A_d[j] * p0 * p1 * p2 * e3_value(s3);
    }
    double cost = C_d[a] * (st.P[a] + 1.0);
    return gain - cost;
}

static inline int choose_myopic(const FastState& st, int R) {
    double r, s1, s2, s3;
    r = (double)R;
    s1 = comb2(R);
    s2 = comb3(R);
    s3 = comb4(R);

    int best = NOOP;
    double bestScore = 0.0;
    for (int a = 0; a < ACTS; ++a) {
        double cost;
        if (!can_afford(st, a, cost)) continue;
        double sc = marginal_net(st, R, a, r, s1, s2, s3);
        if (sc > bestScore) {
            bestScore = sc;
            best = a;
        }
    }
    return best;
}

static inline void apply_action(FastState& st, int a) {
    if (a < ACTS) {
        double cost;
        if (!can_afford(st, a, cost)) return;
        st.S -= cost;
        st.P[a] += 1.0;
    }
    production(st);
}

static double myopic_greedy(uint8_t* seq) {
    FastState st;
    init_state(st);
    for (int t = 0; t < T; ++t) {
        int R = T - t;
        int a = choose_myopic(st, R);
        seq[t] = (uint8_t)a;
        apply_action(st, a);
    }
    if (st.S <= 0.0) return -1e300;
    return log2(st.S);
}

static double target_greedy_fast(uint8_t* seq, const double* targetQ,
                                 const vector<int>& active, double alpha) {
    FastState st;
    init_state(st);

    for (int t = 0; t < T; ++t) {
        int R = T - t;
        double r = (double)R;
        double s1 = comb2(R);
        double s2 = comb3(R);
        double s3 = comb4(R);

        int best = NOOP;
        double bestScore = 0.0;

        for (int a : active) {
            double deficit = targetQ[a] - st.P[a];
            if (deficit < 1e-7) continue;

            double cost;
            if (!can_afford(st, a, cost)) continue;

            double marg = marginal_net(st, R, a, r, s1, s2, s3);

            int i = a / N, j = a % N;
            double q0 = max(st.P[j],         targetQ[j]);
            double q1 = max(st.P[N + j],     targetQ[N + j]);
            double q2 = max(st.P[2 * N + j], targetQ[2 * N + j]);
            double q3 = max(st.P[3 * N + j], targetQ[3 * N + j]);

            double b0 = st.B[j];
            double b1 = st.B[N + j];
            double b2 = st.B[2 * N + j];

            double gain = 0.0;
            if (i == 0) {
                double e0 = r * b0 + s1 * q1 * b1 + s2 * q1 * q2 * b2 + s3 * q1 * q2 * q3;
                gain = A_d[j] * e0;
            } else if (i == 1) {
                double e1 = s1 * b1 + s2 * q2 * b2 + s3 * q2 * q3;
                gain = A_d[j] * q0 * e1;
            } else if (i == 2) {
                double e2 = s2 * b2 + s3 * q3;
                gain = A_d[j] * q0 * q1 * e2;
            } else {
                gain = A_d[j] * q0 * q1 * q2 * s3;
            }

            double net = gain - cost;
            double sc = max(marg, alpha * net);
            sc *= 1.0 + 0.35 * deficit / max(1.0, targetQ[a]);

            if (sc > bestScore) {
                bestScore = sc;
                best = a;
            }
        }

        seq[t] = (uint8_t)best;
        apply_action(st, best);
    }

    if (st.S <= 0.0) return -1e300;
    return log2(st.S);
}

struct Policy {
    vector<int> active;
    double Q[ACTS];
    double alpha;
};

static bool exact_legal(const uint8_t* seq, __int128& finalS) {
    const __int128 INF = ((__int128)1 << 120);
    __int128 S = (__int128)inp.K;
    long long P[4][N] = {};
    __int128 B[4][N] = {};
    for (int j = 0; j < N; ++j) B[0][j] = B[1][j] = B[2][j] = B[3][j] = 1;

    auto cap = [&]() {
        if (S > INF) S = INF;
    };

    for (int t = 0; t < T; ++t) {
        int a = seq[t];
        if (a < ACTS) {
            int i = a / N, j = a % N;
            __int128 c = (__int128)inp.C[a] * (__int128)(P[i][j] + 1);
            if (S < c) return false;
            S -= c;
            P[i][j] += 1;
        }
        for (int j = 0; j < N; ++j) {
            S += (__int128)inp.A[j] * B[0][j] * P[0][j];
            cap();
            B[0][j] += B[1][j] * P[1][j];
            if (B[0][j] > INF) B[0][j] = INF;
            B[1][j] += B[2][j] * P[2][j];
            if (B[1][j] > INF) B[1][j] = INF;
            B[2][j] += B[3][j] * P[3][j];
            if (B[2][j] > INF) B[2][j] = INF;
        }
    }
    finalS = S;
    return true;
}

static void repair_exact(uint8_t* seq) {
    const __int128 INF = ((__int128)1 << 120);
    __int128 S = (__int128)inp.K;
    long long P[4][N] = {};
    __int128 B[4][N] = {};
    for (int j = 0; j < N; ++j) B[0][j] = B[1][j] = B[2][j] = B[3][j] = 1;

    auto cap = [&]() {
        if (S > INF) S = INF;
    };

    for (int t = 0; t < T; ++t) {
        int a = seq[t];
        if (a < ACTS) {
            int i = a / N, j = a % N;
            __int128 c = (__int128)inp.C[a] * (__int128)(P[i][j] + 1);
            if (S < c) {
                seq[t] = NOOP;
            } else {
                S -= c;
                P[i][j] += 1;
            }
        }
        for (int j = 0; j < N; ++j) {
            S += (__int128)inp.A[j] * B[0][j] * P[0][j];
            cap();
            B[0][j] += B[1][j] * P[1][j];
            if (B[0][j] > INF) B[0][j] = INF;
            B[1][j] += B[2][j] * P[2][j];
            if (B[1][j] > INF) B[1][j] = INF;
            B[2][j] += B[3][j] * P[3][j];
            if (B[2][j] > INF) B[2][j] = INF;
        }
    }
}

static double exact_log(uint8_t* seq) {
    const __int128 INF = ((__int128)1 << 120);
    __int128 S = (__int128)inp.K;
    long long P[4][N] = {};
    __int128 B[4][N] = {};
    for (int j = 0; j < N; ++j) B[0][j] = B[1][j] = B[2][j] = B[3][j] = 1;

    auto cap = [&]() {
        if (S > INF) S = INF;
    };

    for (int t = 0; t < T; ++t) {
        int a = seq[t];
        if (a < ACTS) {
            int i = a / N, j = a % N;
            __int128 c = (__int128)inp.C[a] * (__int128)(P[i][j] + 1);
            if (S < c) return -1e300;
            S -= c;
            P[i][j] += 1;
        }
        for (int j = 0; j < N; ++j) {
            S += (__int128)inp.A[j] * B[0][j] * P[0][j];
            cap();
            B[0][j] += B[1][j] * P[1][j];
            if (B[0][j] > INF) B[0][j] = INF;
            B[1][j] += B[2][j] * P[2][j];
            if (B[1][j] > INF) B[1][j] = INF;
            B[2][j] += B[3][j] * P[3][j];
            if (B[2][j] > INF) B[2][j] = INF;
        }
    }
    if (S <= 0) return -1e300;
    long double x = 0;
    if (S >= (__int128)1 << 120) {
        __int128 tmp = S;
        while (tmp >= (__int128)1 << 60) {
            x += (long double)60.0L;
            tmp >>= 60;
        }
        while (tmp) {
            ++x;
            tmp >>= 1;
        }
        return (double)log2((long double)ldexpl(1.0L, (long)x - 1.0L));
    }
    return (double)log2((long double)S);
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int N_in, L_in, T_in;
    long long K_in;
    cin >> N_in >> L_in >> T_in >> K_in;
    inp.K = K_in;
    for (int j = 0; j < N; ++j) cin >> inp.A[j];
    for (int i = 0; i < L; ++i)
        for (int j = 0; j < N; ++j) cin >> inp.C[i * N + j];

    for (int j = 0; j < N; ++j) A_d[j] = (double)inp.A[j];
    for (int a = 0; a < ACTS; ++a) C_d[a] = (double)inp.C[a];

    uint8_t bestSeq[T], tmpSeq[T];
    fill(bestSeq, bestSeq + T, NOOP);
    fill(tmpSeq, tmpSeq + T, NOOP);
    double bestFit = -1e300;

    auto consider = [&](uint8_t* seq, double f) {
        if (f > bestFit) {
            bestFit = f;
            memcpy(bestSeq, seq, T);
        }
    };

    auto start = chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        auto now = chrono::steady_clock::now();
        return chrono::duration<double>(now - start).count();
    };

    int maxA = 0;
    for (int j = 1; j < N; ++j) if (inp.A[j] > inp.A[maxA]) maxA = j;

    vector<int> factories = {0, maxA};
    for (int j = 0; j < N; ++j) {
        if (factories.size() < N) {
            bool found = false;
            for (int x : factories) if (x == j) { found = true; break; }
            if (!found) factories.push_back(j);
        }
    }

    vector<int> byCost;
    for (int j = 0; j < N; ++j) byCost.push_back(j);
    sort(byCost.begin(), byCost.end(), [&](int x, int y) {
        long double lx = 0, ly = 0;
        for (int i = 0; i < L; ++i) {
            long double rx = (long double)inp.C[i * N + x] / max(1.0L, (long double)inp.A[x]);
            long double ry = (long double)inp.C[i * N + y] / max(1.0L, (long double)inp.A[y]);
            lx += log10(max(1.0L, rx));
            ly += log10(max(1.0L, ry));
        }
        if (fabsl(lx - ly) > 1e-12L) return lx < ly;
        return inp.A[x] > inp.A[y];
    });
    for (int j : byCost) {
        if ((int)factories.size() >= 10) break;
        bool found = false;
        for (int x : factories) if (x == j) { found = true; break; }
        if (!found) factories.push_back(j);
    }

    vector<int> boots = {0};
    if (maxA != 0) boots.push_back(maxA);

    auto active_from_target = [&](const double* q) {
        vector<int> act;
        for (int a = 0; a < ACTS; ++a) if (q[a] > 1e-6) act.push_back(a);
        return act;
    };

    auto run_target = [&](const double* q, double alpha) {
        vector<int> act = active_from_target(q);
        if (act.empty()) return;
        uint8_t seq[T];
        double f = target_greedy_fast(seq, q, act, alpha);
        consider(seq, f);
    };

    vector<array<double, 4>> bootShapes = {
        {1.00, 0.00, 0.00, 0.00},
        {0.85, 0.15, 0.00, 0.00},
        {0.75, 0.25, 0.00, 0.00},
        {0.65, 0.35, 0.00, 0.00},
        {0.55, 0.35, 0.10, 0.00},
        {0.45, 0.35, 0.20, 0.00},
        {0.35, 0.40, 0.25, 0.00},
    };

    vector<array<double, 4>> facShapes = {
        {1.00, 1.00, 1.00, 1.00},
        {1.10, 1.00, 1.00, 0.90},
        {0.90, 1.15, 1.00, 1.00},
        {0.80, 1.05, 1.15, 1.00},
        {0.80, 0.95, 1.00, 1.25},
        {0.60, 1.10, 1.10, 1.10},
        {1.00, 1.00, 1.00, 0.55},
        {1.00, 1.00, 1.00, 0.00},
        {0.90, 0.90, 1.20, 0.00},
        {0.75, 1.00, 1.00, 0.30},
        {0.17, 0.17, 0.40, 0.26},
        {0.15, 0.18, 0.45, 0.22},
        {0.20, 0.15, 0.40, 0.25},
        {0.12, 0.20, 0.45, 0.23},
        {0.25, 0.15, 0.35, 0.25},
    };

    vector<int> bootTotals = {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 180, 200, 220};

    for (int fac : factories) {
        for (int boot : boots) {
            for (int bootTotal : bootTotals) {
                int facTotal = T - bootTotal;
                if (facTotal < 70) continue;

                for (auto& bs : bootShapes) {
                    for (auto& fs : facShapes) {
                        if (elapsed() > 0.24) break;

                        double targetQ[ACTS] = {};
                        double sumB = bs[0] + bs[1] + bs[2] + bs[3];
                        double sumF = fs[0] + fs[1] + fs[2] + fs[3];

                        if (boot == fac) {
                            for (int i = 0; i < L; ++i) {
                                double wB = bs[i] / max(1e-12, sumB);
                                double wF = fs[i] / max(1e-12, sumF);
                                double tot = bootTotal * wB + facTotal * wF;
                                targetQ[i * N + fac] += tot;
                            }
                        } else {
                            for (int i = 0; i < L; ++i) {
                                targetQ[i * N + boot] += bootTotal * (bs[i] / max(1e-12, sumB));
                                targetQ[i * N + fac]  += facTotal  * (fs[i] / max(1e-12, sumF));
                            }
                        }

                        for (double alpha : {0.70, 0.85, 1.00, 1.15, 1.35}) {
                            run_target(targetQ, alpha);
                        }
                    }
                }
            }
        }
    }

    {
        uint8_t seq[T];
        double f = myopic_greedy(seq);
        consider(seq, f);
    }

    {
        double q[ACTS] = {};
        for (int i = 0; i < L; ++i) q[i * N + maxA] = T / 4.0;
        run_target(q, 1.0);
        run_target(q, 0.8);
    }

    {
        double q[ACTS] = {};
        for (int i = 0; i < L; ++i) q[i * N + 0] = T / 4.0;
        run_target(q, 1.0);
        run_target(q, 0.8);
    }

    memcpy(tmpSeq, bestSeq, T);
    double curFit = bestFit;

    struct Pref {
        FastState st[T + 1];
        double finalLog;
    } pref;

    auto rebuild = [&](const uint8_t* seq) {
        FastState cur;
        init_state(cur);
        pref.st[0] = cur;
        for (int t = 0; t < T; ++t) {
            int a = seq[t];
            if (a < ACTS) {
                double cost;
                if (can_afford(cur, a, cost)) {
                    cur.S -= cost;
                    cur.P[a] += 1.0;
                }
            }
            production(cur);
            pref.st[t + 1] = cur;
        }
        pref.finalLog = (cur.S > 0.0 ? log2(cur.S) : -1e300);
    };

    rebuild(tmpSeq);
    curFit = pref.finalLog;

    auto eval_from = [&](const uint8_t* seq, int pos) -> double {
        FastState st = pref.st[pos];
        for (int t = pos; t < T; ++t) {
            int a = seq[t];
            if (a < ACTS) {
                double cost;
                if (!can_afford(st, a, cost)) return -1e300;
                st.S -= cost;
                st.P[a] += 1.0;
            }
            production(st);
        }
        if (st.S <= 0.0) return -1e300;
        return log2(st.S);
    };

    vector<Policy> policies;
    auto make_policy = [&](const double* q, double alpha) {
        Policy p;
        p.active = active_from_target(q);
        for (int a = 0; a < ACTS; ++a) p.Q[a] = q[a];
        p.alpha = alpha;
        policies.push_back(p);
    };

    for (int fac : factories) {
        for (int boot : boots) {
            for (int bootTotal : vector<int>{20, 40, 60, 80, 100, 120, 140, 160, 180}) {
                int facTotal = T - bootTotal;
                if (facTotal < 100) continue;
                for (auto& bs : bootShapes) {
                    for (auto& fs : facShapes) {
                        double q[ACTS] = {};
                        double sumB = bs[0] + bs[1] + bs[2] + bs[3];
                        double sumF = fs[0] + fs[1] + fs[2] + fs[3];
                        if (boot == fac) {
                            for (int i = 0; i < L; ++i) {
                                q[i * N + fac] += bootTotal * (bs[i] / max(1e-12, sumB)) + facTotal * (fs[i] / max(1e-12, sumF));
                            }
                        } else {
                            for (int i = 0; i < L; ++i) {
                                q[i * N + boot] += bootTotal * (bs[i] / max(1e-12, sumB));
                                q[i * N + fac]  += facTotal  * (fs[i] / max(1e-12, sumF));
                            }
                        }
                        make_policy(q, 1.0);
                        make_policy(q, 0.8);
                    }
                }
            }
        }
    }

    {
        double q[ACTS] = {};
        for (int i = 0; i < L; ++i) q[i * N + maxA] = T / 4.0;
        make_policy(q, 1.0);
        make_policy(q, 0.8);
    }
    {
        double q[ACTS] = {};
        for (int i = 0; i < L; ++i) q[i * N + 0] = T / 4.0;
        make_policy(q, 1.0);
        make_policy(q, 0.8);
    }

    auto greedy_suffix = [&](int cut, const Policy& pol) {
        FastState st = pref.st[cut];
        for (int t = cut; t < T; ++t) {
            int R = T - t;
            double r = (double)R;
            double s1 = comb2(R);
            double s2 = comb3(R);
            double s3 = comb4(R);

            int best = NOOP;
            double bestScore = 0.0;

            for (int a : pol.active) {
                double deficit = pol.Q[a] - st.P[a];
                if (deficit < 1e-7) continue;
                double cost;
                if (!can_afford(st, a, cost)) continue;

                double marg = marginal_net(st, R, a, r, s1, s2, s3);

                int i = a / N, j = a % N;
                double q0 = max(st.P[j],         pol.Q[j]);
                double q1 = max(st.P[N + j],     pol.Q[N + j]);
                double q2 = max(st.P[2 * N + j], pol.Q[2 * N + j]);
                double q3 = max(st.P[3 * N + j], pol.Q[3 * N + j]);

                double b0 = st.B[j];
                double b1 = st.B[N + j];
                double b2 = st.B[2 * N + j];

                double gain = 0.0;
                if (i == 0) {
                    double e0 = r * b0 + s1 * q1 * b1 + s2 * q1 * q2 * b2 + s3 * q1 * q2 * q3;
                    gain = A_d[j] * e0;
                } else if (i == 1) {
                    double e1 = s1 * b1 + s2 * q2 * b2 + s3 * q2 * q3;
                    gain = A_d[j] * q0 * e1;
                } else if (i == 2) {
                    double e2 = s2 * b2 + s3 * q3;
                    gain = A_d[j] * q0 * q1 * e2;
                } else {
                    gain = A_d[j] * q0 * q1 * q2 * s3;
                }

                double net = gain - cost;
                double sc = max(marg, pol.alpha * net);
                sc *= 1.0 + 0.35 * deficit / max(1.0, pol.Q[a]);

                if (sc > bestScore) {
                    bestScore = sc;
                    best = a;
                }
            }

            tmpSeq[t] = (uint8_t)best;
            apply_action(st, best);
        }
    };

    auto deterministic_hill = [&](double timeLimit) {
        int passes = 0;
        while (elapsed() < timeLimit) {
            bool improved = false;
            for (int pos = 0; pos < T; ++pos) {
                if (elapsed() >= timeLimit) break;
                uint8_t old = tmpSeq[pos];
                double curF = curFit;
                double bestF = curF;
                uint8_t bestA = old;

                for (int a = 0; a <= NOOP; ++a) {
                    if (a == old) continue;
                    tmpSeq[pos] = (uint8_t)a;
                    double f = eval_from(tmpSeq, pos);
                    if (f > bestF + 1e-12) {
                        bestF = f;
                        bestA = (uint8_t)a;
                    }
                }

                if (bestA != old) {
                    tmpSeq[pos] = bestA;
                    rebuild(tmpSeq);
                    curFit = pref.finalLog;
                    if (curFit > bestFit) {
                        bestFit = curFit;
                        memcpy(bestSeq, tmpSeq, T);
                    }
                    improved = true;
                } else {
                    tmpSeq[pos] = old;
                }
            }
            ++passes;
            if (!improved || passes > 10) break;
        }
    };

    mt19937_64 rng(20240521);
    auto rand_pos = [&]() { return (int)(rng() % T); };

    vector<int> allActs;
    for (int a = 0; a <= NOOP; ++a) allActs.push_back(a);

    double temperature = 0.18;
    const double tend = 1e-8;
    const double cooling = 0.99990;
    int stagnant = 0;

    auto anneal_accept = [&](double oldF, double newF) -> bool {
        if (newF >= oldF) return true;
        double delta = (oldF - newF) / max(temperature, 1e-12);
        if (delta > 60.0) return false;
        double p = exp(-delta);
        return ((double)(rng() & 1048575) / 1048576.0) < p;
    };

    auto sa_try_accept = [&](double f) -> bool {
        if (!anneal_accept(curFit, f)) return false;
        curFit = f;
        if (f > bestFit) {
            bestFit = f;
            memcpy(bestSeq, tmpSeq, T);
            stagnant = 0;
        } else {
            ++stagnant;
        }
        return true;
    };

    auto top_actions_at = [&](int pos, vector<int>& out, int limit) {
        out.clear();
        FastState st = pref.st[pos];
        int R = T - pos;
        double r = (double)R;
        double s1 = comb2(R);
        double s2 = comb3(R);
        double s3 = comb4(R);
        struct Item { double sc; int a; } items[ACTS + 1];
        int n = 0;
        double cost;
        items[n++] = {0.0, NOOP};
        for (int a = 0; a < ACTS; ++a) {
            if (!can_afford(st, a, cost)) continue;
            items[n++] = {marginal_net(st, R, a, r, s1, s2, s3), a};
        }
        sort(items, items + n, [](const Item& x, const Item& y) {
            return x.sc > y.sc;
        });
        for (int i = 0; i < n && (int)out.size() < limit; ++i) out.push_back(items[i].a);
        if (out.empty()) out.push_back(NOOP);
    };

    vector<int> candActs;

    while (elapsed() < 1.86) {
        int mt = (int)(rng() % 1000);

        if (mt < 260) {
            int pos = rand_pos();
            uint8_t old = tmpSeq[pos];

            top_actions_at(pos, candActs, 16);
            uint8_t nw;
            if (candActs.empty()) nw = NOOP;
            else nw = (uint8_t)candActs[(int)(rng() % candActs.size())];
            if ((int)(rng() % 5) == 0) {
                nw = (uint8_t)allActs[(int)(rng() % allActs.size())];
            }
            if (nw == old) continue;

            uint8_t oldSeq[T];
            memcpy(oldSeq, tmpSeq, T);
            tmpSeq[pos] = nw;

            double f = eval_from(tmpSeq, pos);
            if (sa_try_accept(f)) {
                rebuild(tmpSeq);
            } else {
                memcpy(tmpSeq, oldSeq, T);
            }
        } else if (mt < 520) {
            int i = rand_pos();
            int j = rand_pos();
            if (i == j || tmpSeq[i] == tmpSeq[j]) continue;

            uint8_t oldSeq[T];
            memcpy(oldSeq, tmpSeq, T);
            swap(tmpSeq[i], tmpSeq[j]);

            int pos = min(i, j);
            double f = eval_from(tmpSeq, pos);
            if (sa_try_accept(f)) {
                rebuild(tmpSeq);
            } else {
                memcpy(tmpSeq, oldSeq, T);
            }
        } else if (mt < 760) {
            int i = rand_pos();
            int k = rand_pos();
            if (i == k) continue;

            uint8_t oldSeq[T];
            memcpy(oldSeq, tmpSeq, T);
            uint8_t v = tmpSeq[i];

            if (i < k) {
                for (int p = i; p < k; ++p) tmpSeq[p] = tmpSeq[p + 1];
            } else {
                for (int p = i; p > k; --p) tmpSeq[p] = tmpSeq[p - 1];
            }
            tmpSeq[k] = v;

            int pos = min(i, k);
            double f = eval_from(tmpSeq, pos);
            if (sa_try_accept(f)) {
                rebuild(tmpSeq);
            } else {
                memcpy(tmpSeq, oldSeq, T);
            }
        } else if (mt < 920 && !policies.empty()) {
            const Policy& pol = policies[(int)(rng() % policies.size())];
            int cut = 20 + (int)(rng() % (T - 40));

            uint8_t oldSeq[T];
            memcpy(oldSeq, tmpSeq, T);
            greedy_suffix(cut, pol);
            double f = eval_from(tmpSeq, cut);

            if (sa_try_accept(f)) {
                rebuild(tmpSeq);
            } else {
                memcpy(tmpSeq, oldSeq, T);
            }
        } else if (!policies.empty()) {
            const Policy& pol = policies[(int)(rng() % policies.size())];
            int len = 30 + (int)(rng() % 120);
            int l = (int)(rng() % max(1, T - len));
            int cut = l;

            uint8_t oldSeq[T];
            memcpy(oldSeq, tmpSeq, T);
            greedy_suffix(cut, pol);
            for (int p = cut + len; p < T; ++p) tmpSeq[p] = oldSeq[p];

            double f = eval_from(tmpSeq, cut);
            if (sa_try_accept(f)) {
                rebuild(tmpSeq);
            } else {
                memcpy(tmpSeq, oldSeq, T);
            }
        }

        temperature = max(tend, temperature * cooling);

        if (stagnant > 4500 && elapsed() > 0.80) {
            memcpy(tmpSeq, bestSeq, T);
            rebuild(tmpSeq);
            curFit = pref.finalLog;
            if (curFit > bestFit) bestFit = curFit;
            stagnant = 0;
            temperature = max(0.05, temperature * 0.45);

            int perturb = 6 + (int)(rng() % 18);
            for (int z = 0; z < perturb; ++z) {
                int op = (int)(rng() % 3);
                if (op == 0) {
                    int i = rand_pos();
                    tmpSeq[i] = (uint8_t)allActs[(int)(rng() % allActs.size())];
                } else if (op == 1) {
                    int i = rand_pos(), j = rand_pos();
                    swap(tmpSeq[i], tmpSeq[j]);
                } else {
                    int i = rand_pos(), k = rand_pos();
                    if (i == k) continue;
                    uint8_t v = tmpSeq[i];
                    if (i < k) {
                        for (int p = i; p < k; ++p) tmpSeq[p] = tmpSeq[p + 1];
                    } else {
                        for (int p = i; p > k; --p) tmpSeq[p] = tmpSeq[p - 1];
                    }
                    tmpSeq[k] = v;
                }
            }
            rebuild(tmpSeq);
            curFit = pref.finalLog;
            if (curFit > bestFit) {
                bestFit = curFit;
                memcpy(bestSeq, tmpSeq, T);
            }
        }

        if (elapsed() > 1.78 && stagnant > 12000) break;
    }

    deterministic_hill(1.94);

    repair_exact(bestSeq);
    __int128 dummy;
    if (!exact_legal(bestSeq, dummy)) {
        repair_exact(bestSeq);
        if (!exact_legal(bestSeq, dummy)) {
            FastState st;
            init_state(st);
            for (int t = 0; t < T; ++t) {
                int best = NOOP;
                double bestM = 0.0;
                int R = T - t;
                double r = (double)R;
                double s1 = comb2(R);
                double s2 = comb3(R);
                double s3 = comb4(R);
                for (int a = 0; a < ACTS; ++a) {
                    double cost;
                    if (!can_afford(st, a, cost)) continue;
                    double m = marginal_net(st, R, a, r, s1, s2, s3);
                    if (m > bestM) {
                        bestM = m;
                        best = a;
                    }
                }
                bestSeq[t] = (uint8_t)best;
                apply_action(st, best);
            }
            repair_exact(bestSeq);
        }
    }

    for (int t = 0; t < T; ++t) {
        int a = bestSeq[t];
        if (a == NOOP) {
            cout << "-1\n";
        } else {
            cout << (a / N) << ' ' << (a % N) << '\n';
        }
    }

    return 0;
}