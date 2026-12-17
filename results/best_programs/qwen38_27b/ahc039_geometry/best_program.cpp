#include <bits/stdc++.h>
using namespace std;

static const int MAX_COORD = 100000;
static const int MAX_VERTICES = 1000;
static const long long MAX_PERIMETER = 400000LL;
static const int SCALE = 64;

struct RNG {
    uint64_t x;
    explicit RNG(uint64_t seed = 0x9e3779b97f4a7c15ULL) : x(seed) {}
    uint64_t next() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return x;
    }
    int next_int(int n) {
        if (n <= 0) return 0;
        return int(next() % uint64_t(n));
    }
    int next_int(int l, int r) {
        if (l > r) return l;
        return l + next_int(r - l + 1);
    }
    double next_double() {
        return (next() >> 11) * (1.0 / 9007199254740992.0);
    }
} rng;

struct Timer {
    chrono::steady_clock::time_point t0 = chrono::steady_clock::now();
    double elapsed() const {
        return chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    }
} timer;

struct Point {
    int x, y;
    bool operator==(const Point& o) const { return x == o.x && y == o.y; }
    bool operator!=(const Point& o) const { return !(*this == o); }
    bool operator<(const Point& o) const { return x < o.x || (x == o.x && y < o.y); }
};

struct Fish {
    int x, y, w;
};

vector<Fish> fish;
int NFISH = 0;

struct PointHash {
    size_t operator()(const Point& p) const {
        return (uint64_t)(uint32_t)p.x * 1000003ull ^ (uint64_t)(uint32_t)p.y;
    }
};

unordered_map<long long, int> point_weight_map;

int point_weight(int x, int y) {
    if (x < 0 || x > MAX_COORD || y < 0 || y > MAX_COORD) return 0;
    long long key = 1LL * x * (MAX_COORD + 1) + y;
    auto it = point_weight_map.find(key);
    return it == point_weight_map.end() ? 0 : it->second;
}

struct RangeTree {
    int n = 0, size = 1;
    vector<int> xs;
    vector<vector<int>> ys;
    vector<vector<int>> pref;
    vector<Fish> pts;

    void build(const vector<Fish>& f) {
        pts = f;
        n = (int)pts.size();
        sort(pts.begin(), pts.end(), [](const Fish& a, const Fish& b) {
            if (a.x != b.x) return a.x < b.x;
            return a.y < b.y;
        });
        xs.resize(n);
        for (int i = 0; i < n; ++i) xs[i] = pts[i].x;

        size = 1;
        while (size < n) size <<= 1;
        ys.assign(2 * size, {});
        pref.assign(2 * size, {});

        for (int i = 0; i < n; ++i) {
            ys[size + i].push_back(pts[i].y);
            pref[size + i] = {0, pts[i].w};
        }
        for (int i = size - 1; i >= 1; --i) merge_node(i);
    }

    void merge_node(int v) {
        const auto& L = ys[v << 1];
        const auto& R = ys[v << 1 | 1];
        ys[v].reserve(L.size() + R.size());

        int i = 0, j = 0;
        while (i < (int)L.size() && j < (int)R.size()) {
            if (L[i] < R[j]) {
                ys[v].push_back(L[i]);
                ++i;
            } else if (L[i] > R[j]) {
                ys[v].push_back(R[j]);
                ++j;
            } else {
                ys[v].push_back(L[i]);
                ++i; ++j;
            }
        }
        while (i < (int)L.size()) ys[v].push_back(L[i++]);
        while (j < (int)R.size()) ys[v].push_back(R[j++]);

        pref[v].assign(ys[v].size() + 1, 0);
        int a = 0, b = 0;
        for (int k = 0; k < (int)ys[v].size(); ++k) {
            int y = ys[v][k];
            int add = 0;
            while (a < (int)L.size() && L[a] < y) {
                add += pref[v << 1][a + 1] - pref[v << 1][a];
                ++a;
            }
            while (b < (int)R.size() && R[b] < y) {
                add += pref[v << 1 | 1][b + 1] - pref[v << 1 | 1][b];
                ++b;
            }
            if (a < (int)L.size() && L[a] == y) {
                add += pref[v << 1][a + 1] - pref[v << 1][a];
                ++a;
            }
            if (b < (int)R.size() && R[b] == y) {
                add += pref[v << 1 | 1][b + 1] - pref[v << 1 | 1][b];
                ++b;
            }
            pref[v][k + 1] = pref[v][k] + add;
        }
    }

    int node_query(int v, int l, int r, int ql, int qr, int y1, int y2) const {
        if (ql > r || qr < l) return 0;
        if (ql <= l && r <= qr) {
            const auto& Y = ys[v];
            int lo = int(lower_bound(Y.begin(), Y.end(), y1) - Y.begin());
            int hi = int(upper_bound(Y.begin(), Y.end(), y2) - Y.begin());
            return pref[v][hi] - pref[v][lo];
        }
        int m = (l + r) >> 1;
        return node_query(v << 1, l, m, ql, qr, y1, y2)
             + node_query(v << 1 | 1, m + 1, r, ql, qr, y1, y2);
    }

    int rect(int x1, int y1, int x2, int y2) const {
        if (n == 0 || x1 > x2 || y1 > y2) return 0;
        if (x1 < 0) x1 = 0;
        if (y1 < 0) y1 = 0;
        if (x2 > MAX_COORD) x2 = MAX_COORD;
        if (y2 > MAX_COORD) y2 = MAX_COORD;
        if (x1 > x2 || y1 > y2) return 0;
        int l = int(lower_bound(xs.begin(), xs.end(), x1) - xs.begin());
        int r = int(upper_bound(xs.begin(), xs.end(), x2) - xs.begin()) - 1;
        if (l > r) return 0;
        return node_query(1, 0, size - 1, l, r, y1, y2);
    }
};

RangeTree range_sum;

vector<int> fish_order_x_desc;
vector<int> unique_fish_y;
vector<int> fish_y_index;

void build_global_fish_structures() {
    NFISH = (int)fish.size();
    fish_order_x_desc.resize(NFISH);
    iota(fish_order_x_desc.begin(), fish_order_x_desc.end(), 0);
    sort(fish_order_x_desc.begin(), fish_order_x_desc.end(), [](int a, int b) {
        if (fish[a].x != fish[b].x) return fish[a].x > fish[b].x;
        return fish[a].y < fish[b].y;
    });

    unique_fish_y.clear();
    for (auto &f : fish) unique_fish_y.push_back(f.y);
    sort(unique_fish_y.begin(), unique_fish_y.end());
    unique_fish_y.erase(unique(unique_fish_y.begin(), unique_fish_y.end()), unique_fish_y.end());

    fish_y_index.resize(NFISH);
    for (int i = 0; i < NFISH; ++i) {
        fish_y_index[i] = int(lower_bound(unique_fish_y.begin(), unique_fish_y.end(), fish[i].y) - unique_fish_y.begin());
    }
}

long long cross2(const Point& a, const Point& b) {
    return 1LL * a.x * b.y - 1LL * b.x * a.y;
}

long long seg_len(const Point& a, const Point& b) {
    return abs(a.x - b.x) + abs(a.y - b.y);
}

long long polygon_perimeter(const vector<Point>& poly) {
    long long res = 0;
    int n = (int)poly.size();
    for (int i = 0; i < n; ++i) {
        res += seg_len(poly[i], poly[(i + 1) % n]);
    }
    return res;
}

long long signed_area2(const vector<Point>& poly) {
    long long res = 0;
    int n = (int)poly.size();
    for (int i = 0; i < n; ++i) {
        res += cross2(poly[i], poly[(i + 1) % n]);
    }
    return res;
}

void simplify_collinear(vector<Point>& poly) {
    bool changed = true;
    while (changed && poly.size() >= 4) {
        changed = false;
        int n = (int)poly.size();
        for (int i = 0; i < n && poly.size() >= 4; ++i) {
            int p = (i - 1 + (int)poly.size()) % (int)poly.size();
            int q = i;
            int r = (i + 1) % (int)poly.size();
            const Point& A = poly[p];
            const Point& B = poly[q];
            const Point& C = poly[r];
            bool ok = false;
            if (A.x == B.x && B.x == C.x) {
                if (min(A.y, C.y) < B.y && B.y < max(A.y, C.y)) ok = true;
            }
            if (A.y == B.y && B.y == C.y) {
                if (min(A.x, C.x) < B.x && B.x < max(A.x, C.x)) ok = true;
            }
            if (ok) {
                poly.erase(poly.begin() + q);
                changed = true;
                --i;
            }
        }
    }
}

bool basic_geom_ok(const vector<Point>& poly, long long perim, long long area2) {
    int n = (int)poly.size();
    if (n < 4 || n > MAX_VERTICES) return false;
    if (perim > MAX_PERIMETER) return false;
    if (area2 == 0) return false;
    for (int i = 0; i < n; ++i) {
        const Point& a = poly[i];
        const Point& b = poly[(i + 1) % n];
        const Point& c = poly[(i + 2) % n];
        if (a.x < 0 || a.x > MAX_COORD || a.y < 0 || a.y > MAX_COORD) return false;
        if (a.x == b.x && a.y == b.y) return false;
        if (a.x != b.x && a.y != b.y) return false;
        if (a.x == b.x && b.x == c.x) {
            if (1LL * (a.y - b.y) * (c.y - b.y) > 0) return false;
        }
        if (a.y == b.y && b.y == c.y) {
            if (1LL * (a.x - b.x) * (c.x - b.x) > 0) return false;
        }
    }
    return true;
}

inline bool segments_intersect(const Point& a1, const Point& a2, const Point& b1, const Point& b2) {
    Point A1 = a1, A2 = a2, B1 = b1, B2 = b2;
    if (A1.x == A2.x) {
        if (A1.y > A2.y) swap(A1.y, A2.y);
    } else {
        if (A1.x > A2.x) swap(A1.x, A2.x);
    }
    if (B1.x == B2.x) {
        if (B1.y > B2.y) swap(B1.y, B2.y);
    } else {
        if (B1.x > B2.x) swap(B1.x, B2.x);
    }

    bool aH = (A1.y == A2.y);
    bool bH = (B1.y == B2.y);

    if (aH == bH) {
        if (aH) {
            return A1.y == B1.y && max(A1.x, B1.x) <= min(A2.x, B2.x);
        } else {
            return A1.x == B1.x && max(A1.y, B1.y) <= min(A2.y, B2.y);
        }
    } else {
        Point H1 = aH ? A1 : B1;
        Point H2 = aH ? A2 : B2;
        Point V1 = aH ? B1 : A1;
        Point V2 = aH ? B2 : A2;
        return V1.x >= H1.x && V1.x <= H2.x &&
               H1.y >= V1.y && H1.y <= V2.y;
    }
}

inline bool candidate_valid_fast(const vector<Point>& poly, long long perim, long long area2,
                          bool old_ccw, const vector<int>& changed_edges,
                          const vector<int>& changed_verts) {
    if (!basic_geom_ok(poly, perim, area2)) return false;
    if ((area2 > 0) != old_ccw) return false;

    int n = (int)poly.size();

    vector<int> verts = changed_verts;
    for (int e : changed_edges) {
        e = ((e % n) + n) % n;
        verts.push_back(e);
        verts.push_back((e + 1) % n);
    }
    sort(verts.begin(), verts.end());
    verts.erase(unique(verts.begin(), verts.end()), verts.end());

    for (int v : verts) {
        if (v < 0 || v >= n) return false;
        const Point& p = poly[v];
        for (int i = 0; i < n; ++i) {
            if (i == v) continue;
            if (poly[i] == p) return false;
        }
    }

    vector<int> edges = changed_edges;
    for (int &e : edges) e = ((e % n) + n) % n;
    sort(edges.begin(), edges.end());
    edges.erase(unique(edges.begin(), edges.end()), edges.end());

    for (int e1 : edges) {
        const Point& a1 = poly[e1];
        const Point& a2 = poly[(e1 + 1) % n];
        int minx1 = min(a1.x, a2.x), maxx1 = max(a1.x, a2.x);
        int miny1 = min(a1.y, a2.y), maxy1 = max(a1.y, a2.y);
        for (int e2 = 0; e2 < n; ++e2) {
            if (e2 == e1) continue;
            if (e2 == (e1 + 1) % n) continue;
            if ((e2 + 1) % n == e1) continue;
            const Point& b1 = poly[e2];
            const Point& b2 = poly[(e2 + 1) % n];
            int minx2 = min(b1.x, b2.x), maxx2 = max(b1.x, b2.x);
            int miny2 = min(b1.y, b2.y), maxy2 = max(b1.y, b2.y);
            if (maxx1 < minx2 || maxx2 < minx1 || maxy1 < miny2 || maxy2 < miny1) continue;
            if (segments_intersect(a1, a2, b1, b2)) return false;
        }
    }
    return true;
}

bool full_self_intersection(const vector<Point>& poly) {
    int n = (int)poly.size();
    if (n < 4) return false;
    for (int i = 0; i < n; ++i) {
        const Point& a1 = poly[i];
        const Point& a2 = poly[(i + 1) % n];
        int minx1 = min(a1.x, a2.x), maxx1 = max(a1.x, a2.x);
        int miny1 = min(a1.y, a2.y), maxy1 = max(a1.y, a2.y);
        for (int j = i + 2; j < n; ++j) {
            if (i == 0 && j == n - 1) continue;
            const Point& b1 = poly[j];
            const Point& b2 = poly[(j + 1) % n];
            int minx2 = min(b1.x, b2.x), maxx2 = max(b1.x, b2.x);
            int miny2 = min(b1.y, b2.y), maxy2 = max(b1.y, b2.y);
            if (maxx1 < minx2 || maxx2 < minx1 || maxy1 < miny2 || maxy2 < miny1) continue;
            if (segments_intersect(a1, a2, b1, b2)) return true;
        }
    }
    return false;
}

bool is_valid_polygon(const vector<Point>& poly) {
    long long perim = polygon_perimeter(poly);
    long long area2 = signed_area2(poly);
    if (!basic_geom_ok(poly, perim, area2)) return false;
    unordered_set<Point, PointHash> s;
    s.reserve(poly.size() * 2 + 10);
    for (auto &p : poly) if (!s.insert(p).second) return false;
    return !full_self_intersection(poly);
}

int exact_polygon_weight(const vector<Point>& poly) {
    int n = (int)poly.size();
    if (n < 3) return 0;

    struct HEdge { int y, l, r; };
    struct VEdge { int x, l, r; };
    vector<HEdge> hedges;
    vector<VEdge> vedges;
    hedges.reserve(n);
    vedges.reserve(n);

    for (int i = 0; i < n; ++i) {
        const Point& a = poly[i];
        const Point& b = poly[(i + 1) % n];
        if (a.x == b.x) {
            int l = min(a.y, b.y), r = max(a.y, b.y);
            if (l < r) vedges.push_back({a.x, l, r});
        } else if (a.y == b.y) {
            int l = min(a.x, b.x), r = max(a.x, b.x);
            if (l < r) hedges.push_back({a.y, l, r});
        }
    }

    struct Group {
        int key;
        vector<pair<int,int>> intervals;
    };
    vector<Group> hg, vg;
    sort(hedges.begin(), hedges.end(), [](const HEdge& a, const HEdge& b) {
        if (a.y != b.y) return a.y < b.y;
        return a.l < b.l;
    });
    for (auto &e : hedges) {
        if (hg.empty() || hg.back().key != e.y) hg.push_back({e.y, {}});
        hg.back().intervals.push_back({e.l, e.r});
    }
    sort(vedges.begin(), vedges.end(), [](const VEdge& a, const VEdge& b) {
        if (a.x != b.x) return a.x < b.x;
        return a.l < b.l;
    });
    for (auto &e : vedges) {
        if (vg.empty() || vg.back().key != e.x) vg.push_back({e.x, {}});
        vg.back().intervals.push_back({e.l, e.r});
    }

    auto on_boundary = [&](const Fish& f) -> bool {
        auto it = lower_bound(hg.begin(), hg.end(), f.y, [](const Group& g, int val) { return g.key < val; });
        if (it != hg.end() && it->key == f.y) {
            for (auto [l, r] : it->intervals)
                if (f.x >= l && f.x <= r) return true;
        }
        auto it2 = lower_bound(vg.begin(), vg.end(), f.x, [](const Group& g, int val) { return g.key < val; });
        if (it2 != vg.end() && it2->key == f.x) {
            for (auto [l, r] : it2->intervals)
                if (f.y >= l && f.y <= r) return true;
        }
        return false;
    };

    vector<VEdge> ve = vedges;
    sort(ve.begin(), ve.end(), [](const VEdge& a, const VEdge& b) {
        if (a.x != b.x) return a.x > b.x;
        return a.l < b.l;
    });

    int M = (int)unique_fish_y.size();
    vector<int> bit(M + 3, 0);
    auto bit_add = [&](int idx, int val) {
        for (int i = idx; i <= M + 2; i += i & -i) bit[i] += val;
    };
    auto bit_query = [&](int idx) {
        int s = 0;
        for (int i = idx; i > 0; i -= i & -i) s += bit[i];
        return s;
    };

    int eptr = 0;
    int total = 0;

    for (int idx : fish_order_x_desc) {
        const Fish& f = fish[idx];
        while (eptr < (int)ve.size() && ve[eptr].x > f.x) {
            int y1 = ve[eptr].l;
            int y2 = ve[eptr].r;
            int l = int(lower_bound(unique_fish_y.begin(), unique_fish_y.end(), y1) - unique_fish_y.begin());
            int r = int(lower_bound(unique_fish_y.begin(), unique_fish_y.end(), y2) - unique_fish_y.begin());
            if (l < r) {
                bit_add(l + 1, 1);
                bit_add(r + 1, -1);
            }
            ++eptr;
        }

        if (on_boundary(f)) {
            total += f.w;
            continue;
        }

        int cnt = bit_query(fish_y_index[idx] + 1);
        if (cnt & 1) total += f.w;
    }

    return total;
}

int sign_for_base_move(const Point& A, const Point& B, int new_coord, bool ccw) {
    if (A.x == B.x) {
        if (new_coord == A.x) return 0;
        int interior;
        if (ccw) {
            interior = (B.y > A.y) ? A.x - 1 : A.x + 1;
        } else {
            interior = (B.y > A.y) ? A.x + 1 : A.x - 1;
        }
        bool moved_interior = ((new_coord - A.x) * (interior - A.x) > 0);
        return moved_interior ? -1 : +1;
    } else {
        if (new_coord == A.y) return 0;
        int interior;
        if (ccw) {
            interior = (B.x > A.x) ? A.y + 1 : A.y - 1;
        } else {
            interior = (B.x > A.x) ? A.y - 1 : A.y + 1;
        }
        bool moved_interior = ((new_coord - A.y) * (interior - A.y) > 0);
        return moved_interior ? -1 : +1;
    }
}

int slab_weight_changed(const Point& A, const Point& B, int new_coord, int sign) {
    if (sign == 0) return 0;
    if (A.x == B.x) {
        int old = A.x, nw = new_coord;
        if (nw == old) return 0;
        int lo, hi;
        if (nw > old) {
            if (sign > 0) { lo = old + 1; hi = nw; }
            else           { lo = old;     hi = nw - 1; }
        } else {
            if (sign > 0) { lo = nw;     hi = old - 1; }
            else           { lo = nw + 1; hi = old; }
        }
        if (lo > hi) return 0;
        int y1 = min(A.y, B.y), y2 = max(A.y, B.y);
        return range_sum.rect(lo, y1, hi, y2);
    } else {
        int old = A.y, nw = new_coord;
        if (nw == old) return 0;
        int lo, hi;
        if (nw > old) {
            if (sign > 0) { lo = old + 1; hi = nw; }
            else           { lo = old;     hi = nw - 1; }
        } else {
            if (sign > 0) { lo = nw;     hi = old - 1; }
            else           { lo = nw + 1; hi = old; }
        }
        if (lo > hi) return 0;
        int x1 = min(A.x, B.x), x2 = max(A.x, B.x);
        return range_sum.rect(x1, lo, x2, hi);
    }
}

int partial_slab_weight(bool vertical, int base_coord, int t1, int t2, int new_coord, int sign) {
    if (sign == 0) return 0;
    int lo_t = min(t1, t2), hi_t = max(t1, t2);
    if (lo_t == hi_t) return 0;

    if (vertical) {
        int old = base_coord, nw = new_coord;
        if (nw == old) return 0;
        int xlo, xhi;
        int ylo, yhi;
        if (sign > 0) {
            if (nw > old) { xlo = old + 1; xhi = nw; }
            else          { xlo = nw; xhi = old - 1; }
            ylo = lo_t; yhi = hi_t;
        } else {
            if (nw > old) { xlo = old; xhi = nw - 1; }
            else          { xlo = nw + 1; xhi = old; }
            ylo = lo_t + 1; yhi = hi_t - 1;
        }
        if (xlo > xhi || ylo > yhi) return 0;
        return range_sum.rect(xlo, ylo, xhi, yhi);
    } else {
        int old = base_coord, nw = new_coord;
        if (nw == old) return 0;
        int ylo, yhi;
        int xlo, xhi;
        if (sign > 0) {
            if (nw > old) { ylo = old + 1; yhi = nw; }
            else          { ylo = nw; yhi = old - 1; }
            xlo = lo_t; xhi = hi_t;
        } else {
            if (nw > old) { ylo = old; yhi = nw - 1; }
            else          { ylo = nw + 1; yhi = old; }
            xlo = lo_t + 1; xhi = hi_t - 1;
        }
        if (xlo > xhi || ylo > yhi) return 0;
        return range_sum.rect(xlo, ylo, xhi, yhi);
    }
}

struct State {
    vector<Point> poly;
    int weight = 0;
    long long perimeter = 0;
    long long area2 = 0;
    bool ccw = true;
    int score() const { return max(0, weight + 1); }
};

vector<Point> tiny_default() {
    return {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
}

vector<Point> full_default() {
    return {{0, 0}, {MAX_COORD, 0}, {MAX_COORD, MAX_COORD}, {0, MAX_COORD}};
}

State make_state(const vector<Point>& p) {
    State st;
    st.poly = p;
    st.weight = exact_polygon_weight(st.poly);
    st.perimeter = polygon_perimeter(st.poly);
    st.area2 = signed_area2(st.poly);
    st.ccw = (st.area2 > 0);
    return st;
}

void recompute_geom(State& st) {
    st.perimeter = polygon_perimeter(st.poly);
    st.area2 = signed_area2(st.poly);
    st.ccw = (st.area2 > 0);
}

struct Dinic {
    struct Edge {
        int to, rev, cap;
    };
    int n;
    vector<vector<Edge>> g;
    vector<int> level, it;

    Dinic(int n = 0) { init(n); }

    void init(int n_) {
        n = n_;
        g.assign(n, {});
        level.resize(n);
        it.resize(n);
    }

    void addEdge(int v, int to, int cap) {
        if (cap < 0) cap = 0;
        Edge a{to, int(g[to].size()), cap};
        Edge b{v, int(g[v].size()), 0};
        g[v].push_back(a);
        g[to].push_back(b);
    }

    void addUndirected(int v, int to, int cap) {
        addEdge(v, to, cap);
        addEdge(to, v, cap);
    }

    bool bfs(int s, int t) {
        fill(level.begin(), level.end(), -1);
        queue<int> q;
        level[s] = 0;
        q.push(s);
        while (!q.empty()) {
            int v = q.front(); q.pop();
            for (const auto& e : g[v]) {
                if (e.cap > 0 && level[e.to] < 0) {
                    level[e.to] = level[v] + 1;
                    q.push(e.to);
                }
            }
        }
        return level[t] >= 0;
    }

    int dfs(int v, int t, int f) {
        if (v == t) return f;
        for (int &i = it[v]; i < int(g[v].size()); ++i) {
            Edge &e = g[v][i];
            if (e.cap > 0 && level[v] + 1 == level[e.to]) {
                int d = dfs(e.to, t, min(f, e.cap));
                if (d > 0) {
                    e.cap -= d;
                    g[e.to][e.rev].cap += d;
                    return d;
                }
            }
        }
        return 0;
    }

    int maxflow(int s, int t) {
        int flow = 0;
        const int INF = 1e9;
        while (bfs(s, t)) {
            fill(it.begin(), it.end(), 0);
            int f;
            while ((f = dfs(s, t, INF)) > 0) flow += f;
        }
        return flow;
    }

    vector<char> reachable(int s) const {
        vector<char> vis(n, 0);
        queue<int> q;
        vis[s] = 1;
        q.push(s);
        while (!q.empty()) {
            int v = q.front(); q.pop();
            for (const auto& e : g[v]) {
                if (e.cap > 0 && !vis[e.to]) {
                    vis[e.to] = 1;
                    q.push(e.to);
                }
            }
        }
        return vis;
    }
};

void fill_holes(vector<vector<char>>& sel, int G) {
    vector<vector<char>> vis(G, vector<char>(G, 0));
    queue<pair<int, int>> q;
    for (int i = 0; i < G; ++i) {
        if (!sel[i][0]) { vis[i][0] = 1; q.push({i, 0}); }
        if (!sel[i][G - 1]) { vis[i][G - 1] = 1; q.push({i, G - 1}); }
    }
    for (int j = 0; j < G; ++j) {
        if (!sel[0][j]) { vis[0][j] = 1; q.push({0, j}); }
        if (!sel[G - 1][j]) { vis[G - 1][j] = 1; q.push({G - 1, j}); }
    }
    const int dx[4] = {1, -1, 0, 0};
    const int dy[4] = {0, 0, 1, -1};
    while (!q.empty()) {
        auto [x, y] = q.front(); q.pop();
        for (int k = 0; k < 4; ++k) {
            int nx = x + dx[k], ny = y + dy[k];
            if (nx < 0 || nx >= G || ny < 0 || ny >= G) continue;
            if (vis[nx][ny] || sel[nx][ny]) continue;
            vis[nx][ny] = 1;
            q.push({nx, ny});
        }
    }
    for (int i = 0; i < G; ++i)
        for (int j = 0; j < G; ++j)
            if (!sel[i][j] && !vis[i][j]) sel[i][j] = 1;
}

vector<Point> grid_boundary_polygon(const vector<vector<char>>& sel, int G,
                                    const vector<int>& cx, const vector<int>& cy) {
    vector<vector<int>> nxtx(G + 1, vector<int>(G + 1, -1));
    vector<vector<int>> nxty(G + 1, vector<int>(G + 1, -1));
    bool conflict = false;
    bool any = false;

    auto add = [&](int x1, int y1, int x2, int y2) {
        if (nxtx[x1][y1] != -1) {
            if (!(nxtx[x1][y1] == x2 && nxty[x1][y1] == y2)) conflict = true;
            return;
        }
        nxtx[x1][y1] = x2;
        nxty[x1][y1] = y2;
    };

    for (int x = 0; x < G; ++x) {
        for (int y = 0; y < G; ++y) {
            if (!sel[x][y]) continue;
            any = true;
            if (y == 0 || !sel[x][y - 1]) add(x, y, x + 1, y);
            if (x + 1 == G || !sel[x + 1][y]) add(x + 1, y, x + 1, y + 1);
            if (y + 1 == G || !sel[x][y + 1]) add(x + 1, y + 1, x, y + 1);
            if (x == 0 || !sel[x - 1][y]) add(x, y + 1, x, y);
        }
    }

    if (!any || conflict) return {};

    int sx = -1, sy = -1;
    for (int x = 0; x <= G; ++x) {
        for (int y = 0; y <= G; ++y) {
            if (nxtx[x][y] != -1) {
                sx = x; sy = y; break;
            }
        }
        if (sx != -1) break;
    }
    if (sx == -1) return {};

    vector<Point> poly;
    vector<char> used((G + 1) * (G + 1), 0);
    int curx = sx, cury = sy;
    int steps = 0;
    while (steps <= G * G * 4 + 10) {
        poly.push_back({cx[curx], cy[cury]});
        used[curx * (G + 1) + cury] = 1;
        int nx = nxtx[curx][cury], ny = nxty[curx][cury];
        if (nx == -1) break;
        curx = nx; cury = ny;
        ++steps;
        if (curx == sx && cury == sy) break;
    }

    if (poly.size() < 4) return {};
    if (poly.front() == poly.back()) poly.pop_back();
    simplify_collinear(poly);
    long long perim = polygon_perimeter(poly);
    long long area2 = signed_area2(poly);
    if (!basic_geom_ok(poly, perim, area2)) return {};
    return poly;
}

vector<Point> grid_boundary_polygon_uniform(const vector<vector<char>>& sel, int G) {
    vector<int> cx(G + 1), cy(G + 1);
    for (int i = 0; i <= G; ++i) {
        cx[i] = 1LL * i * MAX_COORD / G;
        cy[i] = 1LL * i * MAX_COORD / G;
    }
    return grid_boundary_polygon(sel, G, cx, cy);
}

vector<vector<char>> mincut_mask(int G, double mu, int seed_id, const vector<vector<int>>& w, int seed_bonus) {
    int V = G * G;
    int S = V, T = V + 1;
    Dinic din(V + 2);

    int cell = MAX_COORD / G;
    int edge_cap = (int)llround(mu * cell * SCALE);
    if (mu > 0 && edge_cap < 1) edge_cap = 1;

    for (int x = 0; x < G; ++x) {
        for (int y = 0; y < G; ++y) {
            int id = x * G + y;
            int bc = (x == 0) + (x == G - 1) + (y == 0) + (y == G - 1);
            long long d = -1LL * w[x][y] * SCALE + 1LL * edge_cap * bc;
            if (seed_id == id) d -= 1LL * seed_bonus * SCALE;
            if (d >= 0) din.addEdge(id, T, (int)d);
            else din.addEdge(S, id, (int)(-d));
        }
    }

    for (int x = 0; x < G; ++x) {
        for (int y = 0; y < G; ++y) {
            int id = x * G + y;
            if (x + 1 < G) din.addUndirected(id, (x + 1) * G + y, edge_cap);
            if (y + 1 < G) din.addUndirected(id, x * G + y + 1, edge_cap);
        }
    }

    din.maxflow(S, T);
    vector<char> reach = din.reachable(S);

    vector<vector<char>> sel(G, vector<char>(G, 0));
    for (int x = 0; x < G; ++x)
        for (int y = 0; y < G; ++y)
            sel[x][y] = reach[x * G + y];
    return sel;
}

struct MaskCandidate {
    vector<Point> poly;
    int approx;
};

vector<MaskCandidate> process_grid_mask(const vector<vector<char>>& sel, int G, const vector<vector<int>>& w) {
    vector<MaskCandidate> out;
    if (G <= 0) return out;

    vector<int> cx(G + 1), cy(G + 1);
    for (int i = 0; i <= G; ++i) {
        cx[i] = 1LL * i * MAX_COORD / G;
        cy[i] = 1LL * i * MAX_COORD / G;
    }

    vector<vector<int>> lab(G, vector<int>(G, -1));
    vector<int> comp_weight, comp_perim;
    const int dx[4] = {1, -1, 0, 0};
    const int dy[4] = {0, 0, 1, -1};
    int cid = 0;

    for (int x = 0; x < G; ++x) {
        for (int y = 0; y < G; ++y) {
            if (!sel[x][y] || lab[x][y] != -1) continue;
            queue<pair<int,int>> q;
            q.push({x, y});
            lab[x][y] = cid;
            int sw = 0, sp = 0;
            while (!q.empty()) {
                auto [a, b] = q.front(); q.pop();
                sw += w[a][b];
                for (int k = 0; k < 4; ++k) {
                    int na = a + dx[k], nb = b + dy[k];
                    bool inside = na >= 0 && na < G && nb >= 0 && nb < G;
                    if (!inside) { ++sp; continue; }
                    if (lab[na][nb] != -1) continue;
                    if (sel[na][nb]) {
                        lab[na][nb] = cid;
                        q.push({na, nb});
                    } else {
                        ++sp;
                    }
                }
            }
            comp_weight.push_back(sw);
            comp_perim.push_back(sp);
            ++cid;
        }
    }

    if (cid == 0) return out;

    vector<int> order(cid);
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) {
        int va = comp_weight[a] - max(0, comp_perim[a] - 12);
        int vb = comp_weight[b] - max(0, comp_perim[b] - 12);
        if (va != vb) return va > vb;
        return comp_weight[a] > comp_weight[b];
    });

    auto mask_weight = [&](const vector<vector<char>>& m) {
        int s = 0;
        for (int x = 0; x < G; ++x)
            for (int y = 0; y < G; ++y)
                if (m[x][y]) s += w[x][y];
        return s;
    };

    int take = min(cid, 12);
    for (int ti = 0; ti < take; ++ti) {
        int c = order[ti];
        vector<vector<char>> m(G, vector<char>(G, 0));
        for (int x = 0; x < G; ++x)
            for (int y = 0; y < G; ++y)
                if (lab[x][y] == c) m[x][y] = 1;
        fill_holes(m, G);
        int mw = mask_weight(m);
        vector<Point> poly = grid_boundary_polygon(m, G, cx, cy);
        if (!poly.empty()) {
            simplify_collinear(poly);
            long long perim = polygon_perimeter(poly);
            long long area2 = signed_area2(poly);
            if (basic_geom_ok(poly, perim, area2)) out.push_back({poly, mw});
        }
    }

    auto build_connected_mask = [&](int start_comp, int max_components, int connect_penalty) -> vector<vector<char>> {
        vector<vector<char>> m(G, vector<char>(G, 0));
        vector<char> used(cid, 0);
        auto add_comp = [&](int c) {
            for (int x = 0; x < G; ++x)
                for (int y = 0; y < G; ++y)
                    if (lab[x][y] == c) m[x][y] = 1;
        };
        add_comp(start_comp);
        used[start_comp] = 1;

        for (int step = 1; step < max_components && step < cid; ++step) {
            vector<int> dist(G * G, -1), parent(G * G, -1);
            queue<int> q;
            for (int x = 0; x < G; ++x) {
                for (int y = 0; y < G; ++y) {
                    if (m[x][y]) {
                        int id = x * G + y;
                        dist[id] = 0;
                        q.push(id);
                    }
                }
            }

            int best = -1, best_v = -1, best_score = -1000000000;
            while (!q.empty()) {
                int v = q.front(); q.pop();
                int x = v / G, y = v % G;
                int c = lab[x][y];
                if (c != -1 && !used[c]) {
                    int score = comp_weight[c] - connect_penalty * dist[v];
                    if (score > best_score) {
                        best_score = score;
                        best = c;
                        best_v = v;
                    }
                }
                int cxv = v / G, cyv = v % G;
                for (int k = 0; k < 4; ++k) {
                    int nx = cxv + dx[k], ny = cyv + dy[k];
                    if (nx < 0 || nx >= G || ny < 0 || ny >= G) continue;
                    int nv = nx * G + ny;
                    if (dist[nv] == -1) {
                        dist[nv] = dist[v] + 1;
                        parent[nv] = v;
                        q.push(nv);
                    }
                }
            }

            if (best == -1 || best_score <= 0 || best_v == -1) break;

            int v = best_v;
            while (v != -1 && dist[v] > 0) {
                int x = v / G, y = v % G;
                m[x][y] = 1;
                v = parent[v];
            }
            add_comp(best);
            used[best] = 1;
        }

        fill_holes(m, G);
        return m;
    };

    int max_conn = min(12, cid);
    for (int start = 0; start < min(6, cid); ++start) {
        for (int maxc : {3, 5, 8, max_conn}) {
            for (int pen : {1, 3}) {
                if (timer.elapsed() > 0.42) break;
                vector<vector<char>> m = build_connected_mask(order[start], maxc, pen);
                int mw = mask_weight(m);
                vector<Point> poly = grid_boundary_polygon(m, G, cx, cy);
                if (!poly.empty()) {
                    simplify_collinear(poly);
                    long long perim = polygon_perimeter(poly);
                    long long area2 = signed_area2(poly);
                    if (basic_geom_ok(poly, perim, area2)) out.push_back({poly, mw});
                }
            }
        }
    }

    if (cid >= 2) {
        for (int K = 2; K <= min(7, cid); ++K) {
            vector<vector<char>> m(G, vector<char>(G, 0));
            auto add_comp = [&](int c) {
                for (int x = 0; x < G; ++x)
                    for (int y = 0; y < G; ++y)
                        if (lab[x][y] == c) m[x][y] = 1;
            };
            add_comp(order[0]);

            for (int i = 1; i < K; ++i) {
                vector<int> dist(G * G, -1), parent(G * G, -1);
                queue<int> q;
                for (int x = 0; x < G; ++x)
                    for (int y = 0; y < G; ++y)
                        if (m[x][y]) {
                            int id = x * G + y;
                            dist[id] = 0;
                            q.push(id);
                        }

                int target_v = -1;
                while (!q.empty() && target_v == -1) {
                    int v = q.front(); q.pop();
                    int x = v / G, y = v % G;
                    if (lab[x][y] == order[i]) {
                        target_v = v;
                        break;
                    }
                    for (int k = 0; k < 4; ++k) {
                        int nx = x + dx[k], ny = y + dy[k];
                        if (nx < 0 || nx >= G || ny < 0 || ny >= G) continue;
                        int nv = nx * G + ny;
                        if (dist[nv] == -1) {
                            dist[nv] = dist[v] + 1;
                            parent[nv] = v;
                            q.push(nv);
                        }
                    }
                }

                if (target_v != -1) {
                    int v = target_v;
                    while (v != -1 && dist[v] > 0) {
                        int x = v / G, y = v % G;
                        m[x][y] = 1;
                        v = parent[v];
                    }
                    add_comp(order[i]);
                }
            }

            fill_holes(m, G);
            int mw = mask_weight(m);
            vector<Point> poly = grid_boundary_polygon(m, G, cx, cy);
            if (!poly.empty()) {
                simplify_collinear(poly);
                long long perim = polygon_perimeter(poly);
                long long area2 = signed_area2(poly);
                if (basic_geom_ok(poly, perim, area2)) out.push_back({poly, mw});
            }
        }
    }

    return out;
}

vector<vector<int>> build_cell_weights(int G) {
    vector<vector<int>> w(G, vector<int>(G, 0));
    for (auto &f : fish) {
        int x = min(G - 1, max(0, f.x * G / MAX_COORD));
        int y = min(G - 1, max(0, f.y * G / MAX_COORD));
        w[x][y] += f.w;
    }
    return w;
}

vector<Point> best_rectangle_initial() {
    int G = 260;
    vector<vector<int>> w(G, vector<int>(G, 0));
    for (auto &f : fish) {
        int x = min(G - 1, max(0, f.x * G / MAX_COORD));
        int y = min(G - 1, max(0, f.y * G / MAX_COORD));
        w[x][y] += f.w;
    }

    vector<int> cx(G + 1), cy(G + 1);
    for (int i = 0; i <= G; ++i) {
        cx[i] = 1LL * i * MAX_COORD / G;
        cy[i] = 1LL * i * MAX_COORD / G;
    }

    int bx1 = 0, by1 = 0, bx2 = 0, by2 = 0;
    int best = -1000000000;

    vector<int> col(G), pref(G + 1);
    deque<int> dq;
    for (int y1 = 0; y1 < G; ++y1) {
        fill(col.begin(), col.end(), 0);
        for (int y2 = y1; y2 < G; ++y2) {
            for (int x = 0; x < G; ++x) col[x] += w[x][y2];
            int height = cy[y2 + 1] - cy[y1];
            long long max_width = MAX_PERIMETER / 2 - height;
            if (max_width <= 0) continue;

            dq.clear();
            int left_min = 0;
            pref[0] = 0;
            for (int x = 0; x < G; ++x) pref[x + 1] = pref[x] + col[x];

            for (int x2 = 0; x2 < G; ++x2) {
                while (left_min <= x2 && cx[x2 + 1] - cx[left_min] > max_width) ++left_min;
                while (!dq.empty() && dq.front() < left_min) dq.pop_front();
                while (!dq.empty() && pref[dq.back()] >= pref[x2]) dq.pop_back();
                dq.push_back(x2);
                int val = pref[x2 + 1] - pref[dq.front()];
                if (val > best) {
                    best = val;
                    by1 = y1; by2 = y2; bx1 = dq.front(); bx2 = x2;
                }
            }
        }
    }

    if (best <= 0) return {};
    vector<Point> p = {
        {cx[bx1], cy[by1]},
        {cx[bx2 + 1], cy[by1]},
        {cx[bx2 + 1], cy[by2 + 1]},
        {cx[bx1], cy[by2 + 1]}
    };
    if (!is_valid_polygon(p)) return {};
    return p;
}

vector<Point> best_small_rectangles() {
    vector<Point> best_poly;
    int best_val = -1000000000;

    vector<Fish> mack;
    for (auto &f : fish) if (f.w > 0) mack.push_back(f);
    sort(mack.begin(), mack.end(), [](const Fish& a, const Fish& b) {
        if (a.w != b.w) return a.w > b.w;
        return a.x < b.x;
    });

    vector<int> base_sizes = {1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181, 6765, 10946, 17711, 28664, 46554, 75586, 121933, 197530, 319536, 517071, 836607, 100000};
    int tried = 0;
    for (auto &f : mack) {
        for (int dx : base_sizes) {
            for (int dy : base_sizes) {
                if (2LL * (dx + dy) > MAX_PERIMETER) continue;
                vector<pair<int,int>> corners = {
                    {0, 0}, {-dx, 0}, {0, -dy}, {-dx, -dy},
                    {-dx/2, -dy/2},
                    {-dx/3, -dy/3},
                    {-2*dx/3, -2*dy/3}
                };
                for (auto [ox, oy] : corners) {
                    int x1 = max(0, f.x + ox);
                    int x2 = min(MAX_COORD, f.x + ox + dx);
                    int y1 = max(0, f.y + oy);
                    int y2 = min(MAX_COORD, f.y + oy + dy);
                    if (x2 - x1 < 1 || y2 - y1 < 1) continue;
                    if (2LL * ((x2 - x1) + (y2 - y1)) > MAX_PERIMETER) continue;
                    int val = range_sum.rect(x1, y1, x2, y2);
                    if (val > best_val) {
                        best_val = val;
                        best_poly = {{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}};
                    }
                }
            }
        }
        if (++tried >= 2200 || timer.elapsed() > 0.12) break;
    }

    if (!best_poly.empty() && is_valid_polygon(best_poly)) return best_poly;
    return {};
}

struct InitCand {
    vector<Point> poly;
    int approx;
    int exact;
    bool has_exact;
};

void sa_main() {
    vector<InitCand> inits;

    auto add_init = [&](vector<Point> p, int approx, bool trusted) {
        if (p.empty()) return;
        simplify_collinear(p);
        long long perim = polygon_perimeter(p);
        long long area2 = signed_area2(p);
        if (!basic_geom_ok(p, perim, area2)) return;
        if (!trusted && full_self_intersection(p)) return;
        inits.push_back({p, approx, 0, false});
    };

    vector<Point> full = full_default();
    int total_w = 0;
    for (auto &f : fish) total_w += f.w;
    add_init(full, total_w, true);

    vector<Point> tiny = tiny_default();
    add_init(tiny, exact_polygon_weight(tiny), true);

    auto rrect = best_rectangle_initial();
    if (!rrect.empty()) {
        int x1 = min(rrect[0].x, rrect[1].x), x2 = max(rrect[0].x, rrect[1].x);
        int y1 = min(rrect[0].y, rrect[1].y), y2 = max(rrect[0].y, rrect[1].y);
        int val = range_sum.rect(x1, y1, x2, y2);
        add_init(rrect, val, true);
    }

    auto srect = best_small_rectangles();
    if (!srect.empty()) {
        int x1 = min(srect[0].x, srect[1].x), x2 = max(srect[0].x, srect[1].x);
        int y1 = min(srect[0].y, srect[1].y), y2 = max(srect[0].y, srect[1].y);
        int val = range_sum.rect(x1, y1, x2, y2);
        add_init(srect, val, true);
    }

    double grid_end = 0.42;

    vector<int> grids = {80, 100, 125};
    for (int G : grids) {
        if (timer.elapsed() > grid_end) break;
        auto w = build_cell_weights(G);

        vector<double> mus;
        if (G == 80) mus = {0.0, 0.0004, 0.0008, 0.0016, 0.0032, 0.0065, 0.013};
        else if (G == 100) mus = {0.0, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016};
        else mus = {0.0006, 0.0012, 0.0025, 0.005, 0.01, 0.02};

        for (double mu : mus) {
            if (timer.elapsed() > grid_end) break;
            auto sel = mincut_mask(G, mu, -1, w, 0);
            auto mc = process_grid_mask(sel, G, w);
            for (auto &x : mc) add_init(x.poly, x.approx, true);
        }

        vector<tuple<int,int,int>> seeds;
        for (int x = 0; x < G; ++x)
            for (int y = 0; y < G; ++y)
                seeds.push_back({w[x][y], x, y});
        sort(seeds.begin(), seeds.end(), greater<>());
        int nseeds = min(4, (int)seeds.size());
        for (int si = 0; si < nseeds; ++si) {
            if (timer.elapsed() > grid_end) break;
            int sv = get<0>(seeds[si]);
            if (sv <= 0) continue;
            int sx = get<1>(seeds[si]), sy = get<2>(seeds[si]);
            for (double mu : {0.0012, 0.0025, 0.005}) {
                if (timer.elapsed() > grid_end) break;
                auto sel = mincut_mask(G, mu, sx * G + sy, w, 35);
                auto mc = process_grid_mask(sel, G, w);
                for (auto &x : mc) add_init(x.poly, x.approx, true);
            }
        }
    }

    if (inits.empty()) {
        vector<Point> p = full_default();
        inits.push_back({p, 0, 0, false});
    }

    sort(inits.begin(), inits.end(), [&](const InitCand& a, const InitCand& b) {
        int av = a.has_exact ? a.exact : a.approx;
        int bv = b.has_exact ? b.exact : b.approx;
        if (av != bv) return av > bv;
        return polygon_perimeter(a.poly) < polygon_perimeter(b.poly);
    });

    int limit = min(220, (int)inits.size());
    for (int i = 0; i < limit; ++i) {
        if (!inits[i].has_exact) {
            inits[i].exact = exact_polygon_weight(inits[i].poly);
            inits[i].has_exact = true;
        }
    }

    sort(inits.begin(), inits.end(), [&](const InitCand& a, const InitCand& b) {
        int av = a.exact;
        int bv = b.exact;
        if (av != bv) return av > bv;
        return polygon_perimeter(a.poly) < polygon_perimeter(b.poly);
    });

    vector<State> states;
    auto add_state = [&](const vector<Point>& p) {
        long long perim = polygon_perimeter(p);
        long long area2 = signed_area2(p);
        if (!basic_geom_ok(p, perim, area2)) return;
        if (full_self_intersection(p)) return;
        State st = make_state(p);
        bool dup = false;
        for (auto &s : states) {
            if (s.poly.size() == st.poly.size() && s.poly == st.poly) { dup = true; break; }
        }
        if (!dup) states.push_back(st);
    };

    int take = min(72, (int)inits.size());
    for (int i = 0; i < take; ++i) add_state(inits[i].poly);
    if (states.empty()) add_state(full_default());

    State best = states[0];
    State safe_best = best;
    for (auto &st : states) if (st.score() > best.score()) best = st;
    int best_sid = 0;

    vector<int> static_x, static_y;
    {
        set<int> sx, sy;
        for (auto &f : fish) {
            sx.insert(f.x); sx.insert(max(0, f.x - 1)); sx.insert(min(MAX_COORD, f.x + 1));
            sy.insert(f.y); sy.insert(max(0, f.y - 1)); sy.insert(min(MAX_COORD, f.y + 1));
        }
        sx.insert(0); sx.insert(MAX_COORD);
        sy.insert(0); sy.insert(MAX_COORD);
        static_x.assign(sx.begin(), sx.end());
        static_y.assign(sy.begin(), sy.end());
    }

    double sa_deadline = 1.84;
    double start_t = 45.0, end_t = 0.02;
    vector<int> recompute(states.size(), 0);
    vector<int> stagnation(states.size(), 0);

    auto choose_coord = [&](bool vertical, int edge_x1, int edge_y1, int edge_x2, int edge_y2, int base_coord, double tr, const State& st) -> int {
        const vector<int>* vec = vertical ? &static_x : &static_y;
        double r = rng.next_double();
        int res;

        if (r < 0.22) {
            int choices[] = {1,2,3,5,8,13,21,34,55,89,144,233,377,610,987,1597,2584,4181,6765,10946,17711,28000};
            int c = choices[rng.next_int(22)];
            c = min(c, max(1, (int)(36000.0 * (1.0 - tr) + 5)));
            res = base_coord + (rng.next_double() < 0.5 ? -c : c);
        } else if (r < 0.58) {
            int pos = int(lower_bound(vec->begin(), vec->end(), base_coord) - vec->begin());
            int width = max(18, int(vec->size() * (0.007 + 0.026 * (1.0 - tr))));
            int lo = max(0, pos - width);
            int hi = min((int)vec->size(), pos + width + 1);
            if (lo < hi) res = (*vec)[rng.next_int(lo, hi - 1)];
            else res = (*vec)[rng.next_int((int)vec->size())];
        } else if (r < 0.80) {
            int fi = rng.next_int(NFISH);
            const Fish& f = fish[fi];
            if (vertical) {
                int ylo = min(edge_y1, edge_y2), yhi = max(edge_y1, edge_y2);
                if (f.y >= ylo && f.y <= yhi) {
                    res = f.x + (rng.next_int(3) - 1);
                } else {
                    res = (*vec)[rng.next_int((int)vec->size())];
                }
            } else {
                int xlo = min(edge_x1, edge_x2), xhi = max(edge_x1, edge_x2);
                if (f.x >= xlo && f.x <= xhi) {
                    res = f.y + (rng.next_int(3) - 1);
                } else {
                    res = (*vec)[rng.next_int((int)vec->size())];
                }
            }
        } else if (r < 0.92 && !states.empty()) {
            const auto &pp = states[rng.next_int(int(states.size()))].poly;
            int vi = rng.next_int(int(pp.size()));
            res = vertical ? pp[vi].x : pp[vi].y;
        } else {
            res = (*vec)[rng.next_int((int)vec->size())];
        }
        return max(0, min(MAX_COORD, res));
    };

    auto choose_partial_interval = [&](bool vertical, int A, int B) -> pair<int,int> {
        int lo = min(A, B), hi = max(A, B);
        if (hi - lo < 3) return {0, 0};
        const vector<int>& vec = vertical ? static_y : static_x;
        int l = int(upper_bound(vec.begin(), vec.end(), lo) - vec.begin());
        int r = int(lower_bound(vec.begin(), vec.end(), hi) - vec.begin());
        int cnt = r - l;
        int t1 = 0, t2 = 0;
        if (cnt >= 2) {
            int a = rng.next_int(l, r - 1);
            int b = rng.next_int(l, r - 1);
            if (a == b) b = (b + 1) % r;
            t1 = vec[a]; t2 = vec[b];
        } else if (hi - lo >= 3) {
            t1 = rng.next_int(lo + 1, hi - 2);
            t2 = rng.next_int(lo + 1, hi - 2);
            if (t1 == t2) t2 = (t2 + 1 == hi ? t2 - 1 : t2 + 1);
        } else {
            return {0, 0};
        }

        if (A < B) {
            if (t1 > t2) swap(t1, t2);
        } else {
            if (t1 < t2) swap(t1, t2);
        }

        if (t1 <= lo || t2 <= lo || t1 >= hi || t2 >= hi || t1 == t2) return {0, 0};
        return {t1, t2};
    };

    auto validate_safe = [&](State& st) -> bool {
        int exact = exact_polygon_weight(st.poly);
        st.weight = exact;
        recompute_geom(st);
        if (!basic_geom_ok(st.poly, st.perimeter, st.area2)) return false;
        if (full_self_intersection(st.poly)) return false;
        return true;
    };

    while (timer.elapsed() < sa_deadline) {
        double tr = min(1.0, timer.elapsed() / sa_deadline);
        double T = start_t * pow(end_t / start_t, tr);

        int sid;
        double pick = rng.next_double();
        if (pick < 0.45) sid = best_sid;
        else {
            int a = rng.next_int(int(states.size()));
            int b = rng.next_int(int(states.size()));
            int c = rng.next_int(int(states.size()));
            sid = a;
            if (states[b].score() > states[sid].score()) sid = b;
            if (states[c].score() > states[sid].score()) sid = c;
        }

        State &cur = states[sid];
        int n = (int)cur.poly.size();
        if (n < 4) {
            cur = make_state(best.poly.empty() ? full_default() : best.poly);
            continue;
        }

        if (++stagnation[sid] > 3000 && cur.score() < best.score() - 3) {
            if (rng.next_double() < 0.30) {
                cur = best;
                stagnation[sid] = 0;
                continue;
            }
        }

        State cand = cur;
        vector<int> critical_edges;
        vector<int> critical_verts;
        bool made = false;
        int weight_delta = 0;

        int p_edge = 46, p_bulge = 13, p_partial = 12, p_debulge = 18, p_simpl = 8, p_jitter = 3;
        if (n + 2 > MAX_VERTICES) p_bulge = 0;
        if (n + 4 > MAX_VERTICES) p_partial = 0;
        if (n > 750) { p_bulge = 4; p_partial = 4; p_debulge = 34; p_simpl = 30; p_edge = 28; }
        if (cand.perimeter > MAX_PERIMETER * 0.94) {
            p_bulge = min(p_bulge, 3);
            p_partial = min(p_partial, 2);
            p_simpl = max(p_simpl, 30);
            p_debulge = max(p_debulge, 30);
        }

        int roll = rng.next_int(100);
        if (roll < p_edge) {
            int e = rng.next_int(n);
            Point A = cur.poly[e];
            Point B = cur.poly[(e + 1) % n];
            bool vert = (A.x == B.x);
            int coord = choose_coord(vert, A.x, A.y, B.x, B.y, vert ? A.x : A.y, tr, cur);
            if (vert) {
                if (coord == A.x) made = false;
                else {
                    int prev = (e - 1 + n) % n;
                    int next = (e + 2) % n;
                    Point A2 = A, B2 = B;
                    A2.x = B2.x = coord;
                    long long new_perim = cand.perimeter + seg_len(cand.poly[prev], A2) + seg_len(B2, cand.poly[next])
                                           - seg_len(cand.poly[prev], A) - seg_len(B, cand.poly[next]);
                    long long old_area = cross2(cand.poly[prev], A) + cross2(A, B) + cross2(B, cand.poly[next]);
                    long long new_area = cross2(cand.poly[prev], A2) + cross2(A2, B2) + cross2(B2, cand.poly[next]);
                    long long new_area2 = cand.area2 + new_area - old_area;

                    int sgn = sign_for_base_move(A, B, coord, cur.ccw);
                    int dw = slab_weight_changed(A, B, coord, sgn);
                    cand.poly[e].x = coord;
                    cand.poly[(e + 1) % n].x = coord;
                    cand.perimeter = new_perim;
                    cand.area2 = new_area2;
                    cand.ccw = (new_area2 > 0);
                    weight_delta = sgn * dw;
                    critical_edges = {prev, e, (e + 1) % n};
                    critical_verts = {e, (e + 1) % n};
                    made = true;
                }
            } else {
                if (coord == A.y) made = false;
                else {
                    int prev = (e - 1 + n) % n;
                    int next = (e + 2) % n;
                    Point A2 = A, B2 = B;
                    A2.y = B2.y = coord;
                    long long new_perim = cand.perimeter + seg_len(cand.poly[prev], A2) + seg_len(B2, cand.poly[next])
                                           - seg_len(cand.poly[prev], A) - seg_len(B, cand.poly[next]);
                    long long old_area = cross2(cand.poly[prev], A) + cross2(A, B) + cross2(B, cand.poly[next]);
                    long long new_area = cross2(cand.poly[prev], A2) + cross2(A2, B2) + cross2(B2, cand.poly[next]);
                    long long new_area2 = cand.area2 + new_area - old_area;

                    int sgn = sign_for_base_move(A, B, coord, cur.ccw);
                    int dw = slab_weight_changed(A, B, coord, sgn);
                    cand.poly[e].y = coord;
                    cand.poly[(e + 1) % n].y = coord;
                    cand.perimeter = new_perim;
                    cand.area2 = new_area2;
                    cand.ccw = (new_area2 > 0);
                    weight_delta = sgn * dw;
                    critical_edges = {prev, e, (e + 1) % n};
                    critical_verts = {e, (e + 1) % n};
                    made = true;
                }
            }
        } else if (roll < p_edge + p_bulge && n + 2 <= MAX_VERTICES) {
            int e = rng.next_int(n);
            Point A = cur.poly[e];
            Point B = cur.poly[(e + 1) % n];
            bool vert = (A.x == B.x);
            int coord = choose_coord(vert, A.x, A.y, B.x, B.y, vert ? A.x : A.y, tr, cur);
            if (vert) {
                if (coord == A.x) made = false;
                else {
                    long long add_perim = 2LL * llabs(coord - A.x);
                    if (cur.perimeter + add_perim > MAX_PERIMETER) made = false;
                    else {
                        int sgn = sign_for_base_move(A, B, coord, cur.ccw);
                        int dw = slab_weight_changed(A, B, coord, sgn);
                        Point v1 = {coord, A.y};
                        Point v2 = {coord, B.y};
                        if (v1 == v2) made = false;
                        else {
                            long long old_area = cross2(A, B);
                            long long new_area = cross2(A, v1) + cross2(v1, v2) + cross2(v2, B);
                            long long new_area2 = cand.area2 + new_area - old_area;

                            auto it = cand.poly.begin() + e + 1;
                            it = cand.poly.insert(it, v1);
                            cand.poly.insert(it + 1, v2);
                            cand.perimeter = cur.perimeter + add_perim;
                            cand.area2 = new_area2;
                            cand.ccw = (new_area2 > 0);
                            weight_delta = sgn * dw;
                            critical_edges = {e, e + 1, e + 2};
                            critical_verts = {e + 1, e + 2};
                            made = true;
                        }
                    }
                }
            } else {
                if (coord == A.y) made = false;
                else {
                    long long add_perim = 2LL * llabs(coord - A.y);
                    if (cur.perimeter + add_perim > MAX_PERIMETER) made = false;
                    else {
                        int sgn = sign_for_base_move(A, B, coord, cur.ccw);
                        int dw = slab_weight_changed(A, B, coord, sgn);
                        Point v1 = {A.x, coord};
                        Point v2 = {B.x, coord};
                        if (v1 == v2) made = false;
                        else {
                            long long old_area = cross2(A, B);
                            long long new_area = cross2(A, v1) + cross2(v1, v2) + cross2(v2, B);
                            long long new_area2 = cand.area2 + new_area - old_area;

                            auto it = cand.poly.begin() + e + 1;
                            it = cand.poly.insert(it, v1);
                            cand.poly.insert(it + 1, v2);
                            cand.perimeter = cur.perimeter + add_perim;
                            cand.area2 = new_area2;
                            cand.ccw = (new_area2 > 0);
                            weight_delta = sgn * dw;
                            critical_edges = {e, e + 1, e + 2};
                            critical_verts = {e + 1, e + 2};
                            made = true;
                        }
                    }
                }
            }
        } else if (roll < p_edge + p_bulge + p_partial && n + 4 <= MAX_VERTICES) {
            int e = rng.next_int(n);
            Point A = cur.poly[e];
            Point B = cur.poly[(e + 1) % n];
            bool vert = (A.x == B.x);
            int base = vert ? A.x : A.y;
            int coord = choose_coord(vert, A.x, A.y, B.x, B.y, base, tr, cur);
            if (coord == base) made = false;
            else {
                long long add_perim = 2LL * llabs(coord - base);
                if (cur.perimeter + add_perim > MAX_PERIMETER) made = false;
                else {
                    int t1, t2;
                    if (vert) tie(t1, t2) = choose_partial_interval(true, A.y, B.y);
                    else tie(t1, t2) = choose_partial_interval(false, A.x, B.x);
                    if (t1 == 0 && t2 == 0) made = false;
                    else {
                        int sgn = sign_for_base_move(A, B, coord, cur.ccw);
                        int dw = partial_slab_weight(vert, base, t1, t2, coord, sgn);
                        vector<Point> addpts;
                        if (vert) {
                            addpts = {{base, t1}, {coord, t1}, {coord, t2}, {base, t2}};
                        } else {
                            addpts = {{t1, base}, {t1, coord}, {t2, coord}, {t2, base}};
                        }
                        bool bad = false;
                        for (auto &p : addpts) if (p.x < 0 || p.x > MAX_COORD || p.y < 0 || p.y > MAX_COORD) bad = true;
                        if (bad) made = false;
                        else {
                            long long old_area = cross2(A, B);
                            long long new_area = cross2(A, addpts[0]) + cross2(addpts[0], addpts[1])
                                              + cross2(addpts[1], addpts[2]) + cross2(addpts[2], addpts[3])
                                              + cross2(addpts[3], B);
                            long long new_area2 = cand.area2 + new_area - old_area;

                            auto it = cand.poly.begin() + e + 1;
                            for (auto &p : addpts) {
                                it = cand.poly.insert(it, p);
                                ++it;
                            }
                            cand.perimeter = cur.perimeter + add_perim;
                            cand.area2 = new_area2;
                            cand.ccw = (new_area2 > 0);
                            weight_delta = sgn * dw;
                            critical_edges = {e - 1, e, e + 1, e + 2, e + 3, e + 4, e + 5};
                            critical_verts = {e + 1, e + 2, e + 3, e + 4};
                            made = true;
                        }
                    }
                }
            }
        } else if (roll < p_edge + p_bulge + p_partial + p_debulge && n >= 6) {
            int tries = min(n, 12);
            for (int t = 0; t < tries; ++t) {
                int e = rng.next_int(n);
                Point P0 = cand.poly[(e - 1 + n) % n];
                Point P1 = cand.poly[e];
                Point P2 = cand.poly[(e + 1) % n];
                Point P3 = cand.poly[(e + 2) % n];
                Point P4 = cand.poly[(e + 3) % n];
                Point P5 = cand.poly[(e + 4) % n];
                bool removed = false;

                if (P0.x == P1.x && P1.x == P4.x && P4.x == P5.x &&
                    P1.y == P2.y && P3.y == P4.y && P2.x == P3.x &&
                    P0.x != P2.x && P1.y != P4.y) {
                    int x = P0.x;
                    int y0 = P0.y, y5 = P5.y;
                    if (min(y0, y5) < P1.y && P1.y < max(y0, y5) &&
                        min(y0, y5) < P4.y && P4.y < max(y0, y5)) {
                        int off = P2.x;
                        Point A = P0, B = P5;
                        int sgn = sign_for_base_move(A, B, off, cur.ccw);
                        int dw = partial_slab_weight(true, x, P1.y, P4.y, off, sgn);

                        long long old_perim = seg_len(P0, P1) + seg_len(P1, P2) + seg_len(P2, P3) + seg_len(P3, P4) + seg_len(P4, P5);
                        long long new_perim = seg_len(P0, P5);
                        long long old_area = cross2(P0, P1) + cross2(P1, P2) + cross2(P2, P3) + cross2(P3, P4) + cross2(P4, P5);
                        long long new_area = cross2(P0, P5);
                        long long new_area2 = cand.area2 + new_area - old_area;
                        long long new_perim_total = cand.perimeter + new_perim - old_perim;

                        if (new_perim_total <= MAX_PERIMETER && new_area2 != 0) {
                            cand.poly.erase(cand.poly.begin() + e + 3);
                            cand.poly.erase(cand.poly.begin() + e + 2);
                            cand.poly.erase(cand.poly.begin() + e + 1);
                            cand.poly.erase(cand.poly.begin() + e);
                            cand.perimeter = new_perim_total;
                            cand.area2 = new_area2;
                            cand.ccw = (new_area2 > 0);
                            weight_delta = -sgn * dw;
                            int m = (int)cand.poly.size();
                            int new_edge = (e - 1 + m) % m;
                            critical_edges = {(new_edge - 1 + m) % m, new_edge, (new_edge + 1) % m};
                            critical_verts = {(e - 1 + m) % m, e % m};
                            removed = true;
                        }
                    }
                } else if (P0.y == P1.y && P1.y == P4.y && P4.y == P5.y &&
                           P1.x == P2.x && P3.x == P4.x && P2.y == P3.y &&
                           P0.y != P2.y && P1.x != P4.x) {
                    int y = P0.y;
                    int x0 = P0.x, x5 = P5.x;
                    if (min(x0, x5) < P1.x && P1.x < max(x0, x5) &&
                        min(x0, x5) < P4.x && P4.x < max(x0, x5)) {
                        int off = P2.y;
                        Point A = P0, B = P5;
                        int sgn = sign_for_base_move(A, B, off, cur.ccw);
                        int dw = partial_slab_weight(false, y, P1.x, P4.x, off, sgn);

                        long long old_perim = seg_len(P0, P1) + seg_len(P1, P2) + seg_len(P2, P3) + seg_len(P3, P4) + seg_len(P4, P5);
                        long long new_perim = seg_len(P0, P5);
                        long long old_area = cross2(P0, P1) + cross2(P1, P2) + cross2(P2, P3) + cross2(P3, P4) + cross2(P4, P5);
                        long long new_area = cross2(P0, P5);
                        long long new_area2 = cand.area2 + new_area - old_area;
                        long long new_perim_total = cand.perimeter + new_perim - old_perim;

                        if (new_perim_total <= MAX_PERIMETER && new_area2 != 0) {
                            cand.poly.erase(cand.poly.begin() + e + 3);
                            cand.poly.erase(cand.poly.begin() + e + 2);
                            cand.poly.erase(cand.poly.begin() + e + 1);
                            cand.poly.erase(cand.poly.begin() + e);
                            cand.perimeter = new_perim_total;
                            cand.area2 = new_area2;
                            cand.ccw = (new_area2 > 0);
                            weight_delta = -sgn * dw;
                            int m = (int)cand.poly.size();
                            int new_edge = (e - 1 + m) % m;
                            critical_edges = {(new_edge - 1 + m) % m, new_edge, (new_edge + 1) % m};
                            critical_verts = {(e - 1 + m) % m, e % m};
                            removed = true;
                        }
                    }
                }

                if (!removed) {
                    Point P1f = cand.poly[e];
                    Point P2f = cand.poly[(e + 1) % n];
                    Point P0f = cand.poly[(e - 1 + n) % n];
                    Point P3f = cand.poly[(e + 2) % n];
                    bool removed2 = false;
                    if (P1f.x == P2f.x && P0f.y == P1f.y && P2f.y == P3f.y && P0f.x == P3f.x && P0f.x != P1f.x) {
                        int base_new = P1f.x;
                        Point A = P0f, B = P3f;
                        int sgn_add = sign_for_base_move(A, B, base_new, cur.ccw);
                        int dw = slab_weight_changed(A, B, base_new, sgn_add);

                        long long old_perim = seg_len(P0f, P1f) + seg_len(P1f, P2f) + seg_len(P2f, P3f);
                        long long new_perim = seg_len(P0f, P3f);
                        long long old_area = cross2(P0f, P1f) + cross2(P1f, P2f) + cross2(P2f, P3f);
                        long long new_area = cross2(P0f, P3f);
                        long long new_area2 = cand.area2 + new_area - old_area;
                        long long new_perim_total = cand.perimeter + new_perim - old_perim;

                        if (new_perim_total <= MAX_PERIMETER && new_area2 != 0) {
                            cand.poly.erase(cand.poly.begin() + e + 1);
                            cand.poly.erase(cand.poly.begin() + e);
                            cand.perimeter = new_perim_total;
                            cand.area2 = new_area2;
                            cand.ccw = (new_area2 > 0);
                            weight_delta = -sgn_add * dw;
                            int m = (int)cand.poly.size();
                            critical_edges = {(e - 1 + m) % m, e % m, (e + 1) % m};
                            critical_verts = {e % m, (e + 1) % m};
                            removed2 = true;
                        }
                    } else if (P1f.y == P2f.y && P0f.x == P1f.x && P2f.x == P3f.x && P0f.y == P3f.y && P0f.y != P1f.y) {
                        int base_new = P1f.y;
                        Point A = P0f, B = P3f;
                        int sgn_add = sign_for_base_move(A, B, base_new, cur.ccw);
                        int dw = slab_weight_changed(A, B, base_new, sgn_add);

                        long long old_perim = seg_len(P0f, P1f) + seg_len(P1f, P2f) + seg_len(P2f, P3f);
                        long long new_perim = seg_len(P0f, P3f);
                        long long old_area = cross2(P0f, P1f) + cross2(P1f, P2f) + cross2(P2f, P3f);
                        long long new_area = cross2(P0f, P3f);
                        long long new_area2 = cand.area2 + new_area - old_area;
                        long long new_perim_total = cand.perimeter + new_perim - old_perim;

                        if (new_perim_total <= MAX_PERIMETER && new_area2 != 0) {
                            cand.poly.erase(cand.poly.begin() + e + 1);
                            cand.poly.erase(cand.poly.begin() + e);
                            cand.perimeter = new_perim_total;
                            cand.area2 = new_area2;
                            cand.ccw = (new_area2 > 0);
                            weight_delta = -sgn_add * dw;
                            int m = (int)cand.poly.size();
                            critical_edges = {(e - 1 + m) % m, e % m, (e + 1) % m};
                            critical_verts = {e % m, (e + 1) % m};
                            removed2 = true;
                        }
                    }
                    if (removed2) { made = true; break; }
                } else {
                    made = true;
                    break;
                }
            }
        } else if (roll < p_edge + p_bulge + p_partial + p_debulge + p_simpl) {
            for (int k = 0; k < n; ++k) {
                int e = (rng.next_int(n) + k) % n;
                Point P0 = cand.poly[(e - 1 + n) % n];
                Point P1 = cand.poly[e];
                Point P2 = cand.poly[(e + 1) % n];
                bool ok = false;
                if (P0.x == P1.x && P1.x == P2.x) {
                    if (min(P0.y, P2.y) < P1.y && P1.y < max(P0.y, P2.y)) ok = true;
                }
                if (P0.y == P1.y && P1.y == P2.y) {
                    if (min(P0.x, P2.x) < P1.x && P1.x < max(P0.x, P2.x)) ok = true;
                }
                if (ok) {
                    long long old_perim = seg_len(P0, P1) + seg_len(P1, P2);
                    long long new_perim = seg_len(P0, P2);
                    long long old_area = cross2(P0, P1) + cross2(P1, P2);
                    long long new_area = cross2(P0, P2);
                    long long new_area2 = cand.area2 + new_area - old_area;
                    long long new_perim_total = cand.perimeter + new_perim - old_perim;

                    cand.poly.erase(cand.poly.begin() + e);
                    cand.perimeter = new_perim_total;
                    cand.area2 = new_area2;
                    cand.ccw = (new_area2 > 0);
                    weight_delta = 0;
                    int m = (int)cand.poly.size();
                    critical_edges = {(e - 1 + m) % m, e % m};
                    critical_verts = {};
                    made = true;
                    break;
                }
            }
        } else {
            int e = rng.next_int(n);
            Point A = cur.poly[e];
            Point B = cur.poly[(e + 1) % n];
            bool vert = (A.x == B.x);
            int coord = choose_coord(vert, A.x, A.y, B.x, B.y, vert ? A.x : A.y, 1.0, cur);
            if (vert) {
                if (coord != A.x) {
                    int prev = (e - 1 + n) % n;
                    int next = (e + 2) % n;
                    Point A2 = A, B2 = B;
                    A2.x = B2.x = coord;
                    long long new_perim = cand.perimeter + seg_len(cand.poly[prev], A2) + seg_len(B2, cand.poly[next])
                                           - seg_len(cand.poly[prev], A) - seg_len(B, cand.poly[next]);
                    long long old_area = cross2(cand.poly[prev], A) + cross2(A, B) + cross2(B, cand.poly[next]);
                    long long new_area = cross2(cand.poly[prev], A2) + cross2(A2, B2) + cross2(B2, cand.poly[next]);
                    long long new_area2 = cand.area2 + new_area - old_area;

                    int sgn = sign_for_base_move(A, B, coord, cur.ccw);
                    int dw = slab_weight_changed(A, B, coord, sgn);
                    cand.poly[e].x = coord;
                    cand.poly[(e + 1) % n].x = coord;
                    cand.perimeter = new_perim;
                    cand.area2 = new_area2;
                    cand.ccw = (new_area2 > 0);
                    weight_delta = sgn * dw;
                    critical_edges = {prev, e, (e + 1) % n};
                    critical_verts = {e, (e + 1) % n};
                    made = true;
                }
            } else {
                if (coord != A.y) {
                    int prev = (e - 1 + n) % n;
                    int next = (e + 2) % n;
                    Point A2 = A, B2 = B;
                    A2.y = B2.y = coord;
                    long long new_perim = cand.perimeter + seg_len(cand.poly[prev], A2) + seg_len(B2, cand.poly[next])
                                           - seg_len(cand.poly[prev], A) - seg_len(B, cand.poly[next]);
                    long long old_area = cross2(cand.poly[prev], A) + cross2(A, B) + cross2(B, cand.poly[next]);
                    long long new_area = cross2(cand.poly[prev], A2) + cross2(A2, B2) + cross2(B2, cand.poly[next]);
                    long long new_area2 = cand.area2 + new_area - old_area;

                    int sgn = sign_for_base_move(A, B, coord, cur.ccw);
                    int dw = slab_weight_changed(A, B, coord, sgn);
                    cand.poly[e].y = coord;
                    cand.poly[(e + 1) % n].y = coord;
                    cand.perimeter = new_perim;
                    cand.area2 = new_area2;
                    cand.ccw = (new_area2 > 0);
                    weight_delta = sgn * dw;
                    critical_edges = {prev, e, (e + 1) % n};
                    critical_verts = {e, (e + 1) % n};
                    made = true;
                }
            }
        }

        if (!made) continue;

        if (cand.ccw != cur.ccw) continue;
        if (!candidate_valid_fast(cand.poly, cand.perimeter, cand.area2, cur.ccw, critical_edges, critical_verts)) {
            continue;
        }

        int diff = (cand.weight + weight_delta) - cur.weight;
        long long perim_delta = cand.perimeter - cur.perimeter;
        double lambda = 0.000035;
        if (cur.perimeter > 350000) lambda += 0.00035 * (double)(cur.perimeter - 350000) / 50000.0;
        if (cur.perimeter > 380000) lambda += 0.0020 * (double)(cur.perimeter - 380000) / 20000.0;
        double effective = (double)diff - lambda * (double)perim_delta;
        bool accept = (effective >= 0) || (T > 1e-9 && rng.next_double() < exp(effective / T));
        if (accept) {
            cur.poly = cand.poly;
            cur.weight += weight_delta;
            cur.perimeter = cand.perimeter;
            cur.area2 = cand.area2;
            cur.ccw = cand.ccw;
            stagnation[sid] = 0;
            if (++recompute[sid] >= 700) {
                int exact = exact_polygon_weight(cur.poly);
                cur.weight = exact;
                recompute_geom(cur);
                recompute[sid] = 0;
            }
            if (cur.score() > best.score()) {
                best = cur;
                best_sid = sid;
                if (cur.score() > safe_best.score() + 2 && timer.elapsed() < sa_deadline - 0.18) {
                    State tmp = cur;
                    if (validate_safe(tmp)) safe_best = tmp;
                }
            }
        }
    }

    State final_candidate = best;
    if (!validate_safe(final_candidate)) {
        final_candidate = safe_best;
    }

    State def = make_state(full_default());
    if (def.score() > final_candidate.score()) final_candidate = def;

    double local_end = 1.97;
    State cur = final_candidate;
    recompute_geom(cur);

    int local_pass = 0;
    while (timer.elapsed() < local_end && local_pass < 16) {
        ++local_pass;
        bool improved_any = false;
        int n = (int)cur.poly.size();
        for (int e = 0; e < n && timer.elapsed() < local_end; ++e) {
            Point A = cur.poly[e];
            Point B = cur.poly[(e + 1) % n];
            bool vert = (A.x == B.x);
            int base = vert ? A.x : A.y;

            vector<int> coords;
            coords.push_back(base);
            int steps[] = {1,2,3,4,5,6,8,10,13,17,21,27,34,43,55,69,89,113,144,181,233,297,377,479,610,771,987,1249,1597,2027,2584,3276,4181,5346,6765,8582,10946,13933,17711,22535,28664,36516,46673,59570,75977,97113,124032,158398,202070,258500,330000};
            for (int s : steps) {
                coords.push_back(base + s);
                coords.push_back(base - s);
            }
            const vector<int>& vec = vert ? static_x : static_y;
            int pos = int(lower_bound(vec.begin(), vec.end(), base) - vec.begin());
            int win = 36;
            for (int i = max(0, pos - win); i < min((int)vec.size(), pos + win + 1); ++i) coords.push_back(vec[i]);

            sort(coords.begin(), coords.end());
            coords.erase(unique(coords.begin(), coords.end()), coords.end());

            int best_delta = 0;
            vector<Point> best_poly;

            for (int coord : coords) {
                coord = max(0, min(MAX_COORD, coord));
                if (coord == base) continue;
                State cand = cur;
                int prev = (e - 1 + n) % n;
                int next = (e + 2) % n;
                Point A2 = A, B2 = B;
                if (vert) {
                    A2.x = B2.x = coord;
                    cand.poly[e].x = cand.poly[(e + 1) % n].x = coord;
                } else {
                    A2.y = B2.y = coord;
                    cand.poly[e].y = cand.poly[(e + 1) % n].y = coord;
                }

                long long new_perim = cand.perimeter + seg_len(cand.poly[prev], A2) + seg_len(B2, cand.poly[next])
                                       - seg_len(cand.poly[prev], A) - seg_len(B, cand.poly[next]);
                long long old_area = cross2(cand.poly[prev], A) + cross2(A, B) + cross2(B, cand.poly[next]);
                long long new_area = cross2(cand.poly[prev], A2) + cross2(A2, B2) + cross2(B2, cand.poly[next]);
                long long new_area2 = cand.area2 + new_area - old_area;

                int sgn = sign_for_base_move(A, B, coord, cur.ccw);
                int dw = slab_weight_changed(A, B, coord, sgn);
                int delta = sgn * dw;
                if (delta <= best_delta) continue;

                cand.perimeter = new_perim;
                cand.area2 = new_area2;
                cand.ccw = (new_area2 > 0);
                if (cand.ccw != cur.ccw) continue;
                if (!candidate_valid_fast(cand.poly, cand.perimeter, cand.area2, cur.ccw, {prev, e, (e + 1) % n}, {e, (e + 1) % n})) continue;

                best_delta = delta;
                best_poly = cand.poly;
            }

            if (best_delta > 0 && !best_poly.empty()) {
                cur.poly = best_poly;
                cur.weight += best_delta;
                recompute_geom(cur);
                improved_any = true;
                if (cur.score() > final_candidate.score()) {
                    final_candidate = cur;
                }
            }
        }
        if (!improved_any) break;
    }

    if (!validate_safe(final_candidate)) {
        if (!validate_safe(safe_best)) safe_best = def;
        final_candidate = safe_best;
    }

    if (!is_valid_polygon(final_candidate.poly)) final_candidate = def;

    cout << final_candidate.poly.size() << "\n";
    for (auto &p : final_candidate.poly) cout << p.x << " " << p.y << "\n";
}

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int N;
    cin >> N;
    fish.resize(2 * N);
    point_weight_map.reserve(4 * N + 10);
    for (int i = 0; i < N; ++i) {
        cin >> fish[i].x >> fish[i].y;
        fish[i].w = 1;
        long long key = 1LL * fish[i].x * (MAX_COORD + 1) + fish[i].y;
        point_weight_map[key] += 1;
    }
    for (int i = 0; i < N; ++i) {
        cin >> fish[N + i].x >> fish[N + i].y;
        fish[N + i].w = -1;
        long long key = 1LL * fish[N + i].x * (MAX_COORD + 1) + fish[N + i].y;
        point_weight_map[key] += -1;
    }

    range_sum.build(fish);
    build_global_fish_structures();
    sa_main();
    return 0;
}