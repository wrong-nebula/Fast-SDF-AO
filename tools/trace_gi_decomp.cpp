// trace_gi_decomp: research companion to tools/trace_gi.cpp for bias/variance decomposition.
//
// Uses the SAME estimator as trace_gi (cosine-weighted stratified SU x SV rays, GI_R = 8.5 m,
// AO_R = 1.12 m, exact triangle hits, hard sun shadow, sky term) but exposes the seed and the
// stratum counts so that
//   * K independent seeds give an (SU*SV*K)-ray reference whose Monte Carlo error is known, and
//   * the per-pixel variance of ONE 512-ray reference (the benchmark's reference) is measured
//     instead of assumed. That variance is the hard floor for any estimator scored against it.
//
//   trace_gi_decomp gi_tris.f32 samples.f32 out.f32 sx sy sz seed SU SV [nSamplesFloats=9]
//
// samples.f32: nSamplesFloats per pixel, first 6 are (pos, nor); the rest are ignored.
// out.f32: 8 floats per pixel:
//   ao, giR, giG, giB,            (stratified mean, identical to trace_gi when seed == 0, SU=16, SV=32)
//   m2R, m2G, m2B,                (per-ray second moment E[L^2]; gives single-ray variance)
//   missFrac                      (fraction of rays with no hit inside GI_R)
// Build: c++ -O3 -std=c++17 -pthread tools/trace_gi_decomp.cpp -o trace_gi_decomp
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct V { float x, y, z; };
static inline V add(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V sub(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V mul(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline V mul3(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
static inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V norm(V a) { float l = std::sqrt(dot(a, a)); return l > 1e-8f ? mul(a, 1.f / l) : V{0, 0, 1}; }

struct GiTri { V a, b, c, n, alb; };
struct Node { float lo[3], hi[3]; int left = -1, right = -1, start = 0, count = 0; };

template <class T> static std::vector<T> load(const std::string& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot read " + p);
    size_t n = size_t(in.tellg()); in.seekg(0);
    std::vector<T> v(n / sizeof(T));
    in.read((char*)v.data(), n);
    return v;
}

// Identical BVH to tools/trace_gi.cpp (median split, <= 4 tris per leaf).
struct BVH {
    const std::vector<GiTri>& t;
    std::vector<uint32_t> order;
    std::vector<Node> nodes;
    explicit BVH(const std::vector<GiTri>& tris) : t(tris) {
        order.resize(t.size());
        std::iota(order.begin(), order.end(), 0);
        build(0, int(t.size()));
    }
    float cen(uint32_t i, int ax) const {
        const GiTri& x = t[i];
        const float* a = &x.a.x; const float* b = &x.b.x; const float* c = &x.c.x;
        return (a[ax] + b[ax] + c[ax]) / 3.f;
    }
    int build(int s, int e) {
        Node n;
        for (int k = 0; k < 3; ++k) { n.lo[k] = INFINITY; n.hi[k] = -INFINITY; }
        for (int i = s; i < e; ++i)
            for (const V* p : {&t[order[i]].a, &t[order[i]].b, &t[order[i]].c}) {
                const float* q = &p->x;
                for (int k = 0; k < 3; ++k) { n.lo[k] = std::min(n.lo[k], q[k]); n.hi[k] = std::max(n.hi[k], q[k]); }
            }
        const int id = int(nodes.size()); nodes.push_back(n);
        if (e - s <= 4) { nodes[id].start = s; nodes[id].count = e - s; return id; }
        int ax = 0; float ext = -1.f;
        for (int k = 0; k < 3; ++k) if (n.hi[k] - n.lo[k] > ext) { ext = n.hi[k] - n.lo[k]; ax = k; }
        const int m = (s + e) / 2;
        std::nth_element(order.begin() + s, order.begin() + m, order.begin() + e,
            [&](uint32_t a, uint32_t b) { return cen(a, ax) < cen(b, ax); });
        const int l = build(s, m), r = build(m, e);
        nodes[id].left = l; nodes[id].right = r;
        return id;
    }
    static inline bool box(const Node& n, V o, V inv, float tmax) {
        float t0 = 0.f, t1 = tmax;
        const float* oo = &o.x; const float* ii = &inv.x;
        for (int k = 0; k < 3; ++k) {
            float a = (n.lo[k] - oo[k]) * ii[k], b = (n.hi[k] - oo[k]) * ii[k];
            if (a > b) std::swap(a, b);
            t0 = std::max(t0, a); t1 = std::min(t1, b);
        }
        return t0 <= t1;
    }
    bool any(V o, V d, float tmax) const {
        V inv{1.f / (std::fabs(d.x) < 1e-12f ? 1e-12f : d.x),
              1.f / (std::fabs(d.y) < 1e-12f ? 1e-12f : d.y),
              1.f / (std::fabs(d.z) < 1e-12f ? 1e-12f : d.z)};
        int stack[128], sp = 0; stack[sp++] = 0;
        while (sp) {
            const Node& n = nodes[stack[--sp]];
            if (!box(n, o, inv, tmax)) continue;
            if (n.count) {
                for (int i = 0; i < n.count; ++i) {
                    const GiTri& x = t[order[n.start + i]];
                    V e1 = sub(x.b, x.a), e2 = sub(x.c, x.a), p = cross(d, e2);
                    float det = dot(e1, p);
                    if (std::fabs(det) < 1e-12f) continue;
                    float id = 1.f / det; V s = sub(o, x.a);
                    float u = dot(s, p) * id; if (u < 0.f || u > 1.f) continue;
                    V q = cross(s, e1);
                    float v = dot(d, q) * id; if (v < 0.f || u + v > 1.f) continue;
                    float tt = dot(e2, q) * id;
                    if (tt > 0.f && tt <= tmax) return true;
                }
                continue;
            }
            stack[sp++] = n.left; stack[sp++] = n.right;
        }
        return false;
    }
    int closest(V o, V d, float tmax, float& outT) const {
        V inv{1.f / (std::fabs(d.x) < 1e-12f ? 1e-12f : d.x),
              1.f / (std::fabs(d.y) < 1e-12f ? 1e-12f : d.y),
              1.f / (std::fabs(d.z) < 1e-12f ? 1e-12f : d.z)};
        int stack[128], sp = 0; stack[sp++] = 0;
        float bestT = tmax;
        int bestTri = -1;
        while (sp) {
            const Node& n = nodes[stack[--sp]];
            if (!box(n, o, inv, bestT)) continue;
            if (n.count) {
                for (int i = 0; i < n.count; ++i) {
                    uint32_t ti = order[n.start + i];
                    const GiTri& x = t[ti];
                    V e1 = sub(x.b, x.a), e2 = sub(x.c, x.a), p = cross(d, e2);
                    float det = dot(e1, p);
                    if (std::fabs(det) < 1e-12f) continue;
                    float id = 1.f / det; V s = sub(o, x.a);
                    float u = dot(s, p) * id; if (u < 0.f || u > 1.f) continue;
                    V q = cross(s, e1);
                    float v = dot(d, q) * id; if (v < 0.f || u + v > 1.f) continue;
                    float tt = dot(e2, q) * id;
                    if (tt > 0.f && tt < bestT) { bestT = tt; bestTri = int(ti); }
                }
                continue;
            }
            stack[sp++] = n.left; stack[sp++] = n.right;
        }
        outT = bestT;
        return bestTri;
    }
};

static inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
static inline float rand01(uint32_t& s) { s = hash32(s + 1u); return (s & 0xFFFFFFu) / 16777216.f; }

int main(int argc, char** argv) {
    if (argc != 10 && argc != 11) {
        std::fprintf(stderr, "usage: trace_gi_decomp gi_tris.f32 samples.f32 out.f32 sx sy sz seed SU SV [floatsPerSample=9]\n");
        return 2;
    }
    auto tris = load<GiTri>(argv[1]);
    auto samples = load<float>(argv[2]);
    const uint32_t seed = uint32_t(std::stoul(argv[7]));
    const int SU = std::stoi(argv[8]), SV = std::stoi(argv[9]), RAYS = SU * SV;
    const int stride = argc == 11 ? std::stoi(argv[10]) : 9;
    const size_t n = samples.size() / size_t(stride);
    V sunDir = norm({std::stof(argv[4]), std::stof(argv[5]), std::stof(argv[6])});
    const V bounceSunCol{3.10f, 2.90f, 2.55f};
    const V bounceSkyCol{0.56f, 0.64f, 0.76f};
    const float AO_R = 1.12f;
    const float GI_R = 8.5f;

    BVH bvh(tris);
    std::vector<float> out(n * 8, 0.f);
    std::atomic<size_t> next{0};

    auto work = [&] {
        for (size_t b; (b = next.fetch_add(256)) < n;) {
            for (size_t i = b; i < std::min(n, b + 256); ++i) {
                const float* sp = &samples[i * size_t(stride)];
                V p{sp[0], sp[1], sp[2]};
                V nraw{sp[3], sp[4], sp[5]};
                if (dot(nraw, nraw) < 1e-6f) continue; // background pixel
                V nor = norm(nraw);
                V a = std::fabs(nor.x) < 0.9f ? V{1, 0, 0} : V{0, 1, 0};
                V t = norm(cross(nor, a));
                V bv = cross(nor, t);
                V orig = add(p, mul(nor, 0.001f));

                // seed == 0 reproduces tools/trace_gi.cpp bit-for-bit.
                uint32_t rng = hash32(uint32_t(i) * 747796405u + 2891336453u);
                if (seed) rng = hash32(rng ^ (seed * 0x9E3779B9u));
                int aoHits = 0, miss = 0;
                double gs[3] = {0, 0, 0}, m2[3] = {0, 0, 0};
                for (int iu = 0; iu < SU; ++iu) {
                    for (int iv = 0; iv < SV; ++iv) {
                        float u = (iu + rand01(rng)) / float(SU);
                        float v = (iv + rand01(rng)) / float(SV);
                        float r = std::sqrt(std::max(0.f, std::min(1.f, u)));
                        float phi = 6.283185307f * v;
                        float lx = r * std::cos(phi), ly = r * std::sin(phi);
                        float lz = std::sqrt(std::max(0.f, 1.f - u));
                        V w = add(add(mul(t, lx), mul(bv, ly)), mul(nor, lz));
                        float hitT = GI_R;
                        int ti = bvh.closest(orig, w, GI_R, hitT);
                        if (ti < 0) { miss++; continue; }
                        if (hitT <= AO_R) aoHits++;
                        const GiTri& ht = tris[ti];
                        V hitP = add(orig, mul(w, hitT));
                        V hn = ht.n;
                        if (dot(hn, w) > 0.f) hn = mul(hn, -1.f);
                        float ndl = std::max(0.f, dot(hn, sunDir));
                        float sh = 0.f;
                        if (ndl > 0.001f) {
                            V shO = add(hitP, mul(hn, 0.004f));
                            sh = bvh.any(shO, sunDir, 12.f) ? 0.f : 1.f;
                        }
                        float skyF = 0.42f + 0.32f * std::max(0.f, hn.z);
                        V irr = add(mul(bounceSunCol, ndl * sh), mul(bounceSkyCol, skyF));
                        V L = mul3(ht.alb, irr);
                        gs[0] += L.x; gs[1] += L.y; gs[2] += L.z;
                        m2[0] += double(L.x) * L.x; m2[1] += double(L.y) * L.y; m2[2] += double(L.z) * L.z;
                    }
                }
                float* o = &out[i * 8];
                o[0] = 1.f - float(aoHits) / float(RAYS);
                for (int k = 0; k < 3; ++k) { o[1 + k] = float(gs[k] / RAYS); o[4 + k] = float(m2[k] / RAYS); }
                o[7] = float(miss) / float(RAYS);
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned k = 0; k < std::max(1u, std::thread::hardware_concurrency()); ++k) pool.emplace_back(work);
    for (auto& th : pool) th.join();

    std::ofstream(argv[3], std::ios::binary).write((const char*)out.data(), out.size() * sizeof(float));
    std::printf("trace_gi_decomp: %zu tris, %zu pixels x %d rays (seed %u)\n", tris.size(), n, RAYS, seed);
}
