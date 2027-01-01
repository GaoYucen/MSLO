#include <sys/resource.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <span>
extern "C" unsigned encode(const unsigned*,unsigned char*,unsigned);
extern "C" void* allocate(unsigned);
extern "C" void query(void*,const unsigned char*,const unsigned*,int,unsigned*);
#include <routingkit/contraction_hierarchy.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace std;
using U = uint32_t;
using B = uint8_t;

struct Pair {
    U id, dist;
};

static inline U get_u(const B* p, int w) {
    U x = 0;
    memcpy(&x, p, w);
    return x;
}

struct PackedHLC {
    U n = 0;
    U dirs = 0;
    vector<U> anchor; // size = dirs * n
    vector<B> stream;

    uint64_t serialized_bytes() const {
        return 16ULL + 4ULL * anchor.size() + stream.size();
    }

    inline int expand(U dir, U u, Pair* q, int cap) const {
        q[0] = {anchor[size_t(dir) * n + u], 0};
        const B* base = stream.data();
        int t = 1;
        for (int i = 0; i < t; i++) {
            U id = q[i].id;
            U d = q[i].dist;
            if (id < n) continue;
            const B* p = base + (id - n);
            U h = get_u(p, 4);
            p += 4;
            U r = h & 0xFFFFFFu;
            U k = (h >> 24) & 31u;
            if (k == 0) {
                uint16_t k16 = 0;
                memcpy(&k16, p, 2);
                p += 2;
                k = k16;
            }
            int wi = 3 + int((h >> 29) & 1u);
            int wd = 1 + int(h >> 30);
            q[i].id = r;
            assert(t + int(k) <= cap);
            for (U j = 0; j < k; j++) {
                U x = (wi == 3) ? get_u(p, 3) : get_u(p, 4);
                p += wi;
                U y = (wd == 1) ? *p : (wd == 2) ? get_u(p, 2) : (wd == 3) ? get_u(p, 3) : get_u(p, 4);
                p += wd;
                q[t++] = {x, y + d};
            }
        }
        return t;
    }

    void query_batch(const U* pairs, int len, U* out) const {
        constexpr int CAP = 1024;
        constexpr int HT = 2048; // power of 2, > 4x max label size
        constexpr int MASK = HT - 1;
        Pair a[CAP], b[CAP];
        U ids[HT], dists[HT];
        U d_b = (dirs == 2) ? 1u : 0u;
        for (int r = 0; r < len; r++) {
            int m = expand(0, pairs[2 * r], a, CAP);
            int k = expand(d_b, pairs[2 * r + 1], b, CAP);
            memset(ids, 255, sizeof(ids));
            for (int i = 0; i < m; i++) {
                U v = a[i].id;
                U p = v & MASK;
                while (ids[p] != ~0u) p = (p + 1) & MASK;
                ids[p] = v;
                dists[p] = a[i].dist;
            }
            U best = ~0u;
            for (int i = 0; i < k; i++) {
                U v = b[i].id;
                U p = v & MASK;
                while (ids[p] != ~0u && ids[p] != v) p = (p + 1) & MASK;
                if (ids[p] == v) {
                    U cand = dists[p] + b[i].dist;
                    if (cand < best) best = cand;
                }
            }
            out[r] = best;
        }
    }
};

// Standard 2-pointer HHL intersection on descending-sorted 2HBL labels
static void hhl_query_batch(const vector<U>& off0, const vector<U>& off1,
                            span<const Pair> entries, const U* pairs, int len, U* out) {
    for (int r = 0; r < len; r++) {
        U s = pairs[2 * r], t = pairs[2 * r + 1];
        U i = off0[s], ie = off0[s + 1];
        U j = off1[t], je = off1[t + 1];
        U best = ~0u;
        while (i < ie && j < je) {
            U id1 = entries[i].id, id2 = entries[j].id;
            if (id1 == id2) {
                U cand = entries[i].dist + entries[j].dist;
                if (cand < best) best = cand;
                i++;
                j++;
            } else if (id1 > id2) {
                i++;
            } else {
                j++;
            }
        }
        out[r] = best;
    }
}

extern "C" void upper17(const B*,const U*,int,float*,int*,double*);
#ifdef NDEBUG
#error assertions required
#endif
int main(int argc, char** argv) {
    if (argc != 7 && argc != 8) {
        cerr << "Usage: " << argv[0] << " <name> <CH.bin> <hubs.bin> <pairs.bin> <index.bin> <truth.bin> [labels.bin]\n";
        return 1;
    }
    string gname = argv[1];
    string ch_path = argv[2];
    string hubs_path = argv[3];
    string pairs_path = argv[4];

    auto t_start = chrono::steady_clock::now();
    auto ch = RoutingKit::ContractionHierarchy::load_file(ch_path);
    U n = ch.rank.size();
    assert(n < (1u << 24));
    vector<U> node(n);
    for (U i = 0; i < n; i++) node[ch.rank[i]] = i;

    // Load 2HBL hubs.bin
    ifstream hf(hubs_path, ios::binary);
    assert(hf.good());
    U hdr[4];
    hf.read(reinterpret_cast<char*>(hdr), 16);
    assert(hdr[0] == 0x4c424832u);
    assert(hdr[1] == n);
    U dirs = hdr[2];
    assert(dirs == 1 || dirs == 2);
    U total_entries = hdr[3];

    vector<vector<U>> off(dirs, vector<U>(n + 1));
    for (U d = 0; d < dirs; d++) {
        hf.read(reinterpret_cast<char*>(off[d].data()), 4ull * (n + 1));
    }

    size_t len=16+4ull*dirs*(n+1)+8ull*total_entries;
    int fd=open(argv[3],O_RDONLY);assert(fd>=0);
    void* ptr=mmap(nullptr,len,PROT_READ,MAP_PRIVATE,fd,0);assert(ptr!=MAP_FAILED);
    span<const Pair> raw_hubs((Pair*)((char*)ptr+len-8ull*total_entries),total_entries);
    U pref=0;for(size_t i=0;i<total_entries;i+=512)pref^=raw_hubs[i].dist;
    printf("pref %u\n",pref);
    auto t_build0 = chrono::steady_clock::now();

    // Shared token dictionary across directions
    vector<Pair> tok_a;
    tok_a.reserve(total_entries / 4);
    vector<U> begin_idx;
    begin_idx.reserve(total_entries / 10);
    vector<U> link_next;
    link_next.reserve(total_entries / 10);
    vector<U> indegree;
    indegree.reserve(total_entries / 10);
    const size_t BUCKET_SZ = (n > 2000000) ? (1u << 24) : (1u << 22);
    vector<U> buckets(BUCKET_SZ, ~0u);

    vector<U> raw_anchor(size_t(dirs) * n);
    long long total_skips = 0;
    long long fallback_roots = 0;

    // Reusable per-direction buffers
    vector<U> pos(n, ~0u);
    vector<U> start_rank(n), num_rank(n);

    for (U d = 0; d < dirs; d++) {
        // Compute entries in this direction and use an ascending-rank view
        U dir_entries = off[d][n] - off[d][0];
        auto ascending = [&](U r) { return std::make_reverse_iterator(raw_hubs.data()+off[d][node[r]+1]); };
        U cur = 0;
        U max_k = 0;
        for (U r = 0; r < n; r++) {
            U v = node[r];
            U s0 = off[d][v], s1 = off[d][v + 1];
            U k = s1 - s0;
            start_rank[r] = cur;
            num_rank[r] = k;
            if (k > max_k) max_k = k;
            assert(k >= 1 && ascending(r)[0].id == r && ascending(r)[0].dist == 0);
            cur += k;
        }
        assert(cur == dir_entries);

        vector<uint16_t> parent(dir_entries, 0xFFFFu);
        vector<int> first_c(max_k + 1), next_c(max_k + 1);
        vector<U> token_c(max_k + 1);
        vector<Pair> chd(max_k + 1);

        for (U v = n; v-- > 0;) {
            int k = int(num_rank[v]);
            auto row = ascending(v);
            uint16_t* pa = &parent[start_rank[v]];
            for (int j = 0; j < k; j++) {
                pos[row[j].id] = U(j);
                pa[j] = 0xFFFFu;
            }
            pa[0] = 0;

            auto scan_graph = [&](const RoutingKit::ContractionHierarchy::Side& g) {
                for (U i = g.first_out[v]; i < g.first_out[v + 1]; i++) {
                    U x = g.head[i], w = g.weight[i];
                    auto src = ascending(x);
                    const uint16_t* p = &parent[start_rank[x]];
                    U nx = num_rank[x];
                    for (U j = 0; j < nx; j++) {
                        U b = pos[src[j].id];
                        if (b == ~0u || pa[b] != 0xFFFFu || row[b].dist != w + src[j].dist) continue;
                        if (j == 0) {
                            pa[b] = 0;
                            continue;
                        }
                        U z = p[j];
                        while (z && (pos[src[z].id] == ~0u || row[pos[src[z].id]].dist != w + src[z].dist)) {
                            z = p[z];
                            total_skips++;
                        }
                        U u = pos[src[z].id];
                        if (u == ~0u || row[u].dist != w + src[z].dist) {
                            u = 0;
                            total_skips++;
                        }
                        assert(u < b);
                        pa[b] = uint16_t(u);
                    }
                }
            };

            if (dirs == 1) {
                scan_graph(ch.forward);
                scan_graph(ch.backward);
            } else if (d == 0) {
                scan_graph(ch.forward);
            } else {
                scan_graph(ch.backward);
            }

            for (int j = 1; j < k; j++) {
                if (pa[j] == 0xFFFFu) {
                    pa[j] = 0;
                    fallback_roots++;
                }
            }

            fill_n(first_c.data(), k, -1);
            for (int j = k - 1; j >= 0; j--) {
                U r = row[j].id;
                pos[r] = ~0u;
                if (first_c[j] == -1) {
                    token_c[j] = r;
                } else {
                    int count = 0;
                    uint64_t hash = r;
                    for (int x = first_c[j]; x != -1; x = next_c[x]) {
                        assert(row[x].dist >= row[j].dist);
                        chd[count++] = {token_c[x], row[x].dist - row[j].dist};
                        hash = (hash * 0x9e3779b97f4a7c15ull + token_c[x]);
                    }
                    U& head = buckets[(hash ^ (hash >> 32)) & (BUCKET_SZ - 1)];
                    U id = head;
                    for (; id != ~0u; id = link_next[id]) {
                        const Pair* ptr = &tok_a[begin_idx[id]];
                        if (ptr->id == r && ptr->dist == U(count) && !memcmp(ptr + 1, chd.data(), size_t(count) * 8)) break;
                    }
                    if (id == ~0u) {
                        id = U(begin_idx.size());
                        begin_idx.push_back(U(tok_a.size()));
                        link_next.push_back(head);
                        head = id;
                        indegree.push_back(0);
                        tok_a.push_back({r, U(count)});
                        tok_a.insert(tok_a.end(), chd.data(), chd.data() + count);
                        for (int i = 0; i < count; i++) {
                            if (chd[i].id >= n) indegree[chd[i].id - n]++;
                        }
                    }
                    token_c[j] = id + n;
                }
                if (j > 0) {
                    assert(pa[j] < j);
                    next_c[j] = first_c[pa[j]];
                    first_c[pa[j]] = j;
                }
            }
            raw_anchor[size_t(d) * n + node[v]] = token_c[0];
        }
    }

    // Release hash buckets early to save RAM on FL
    {
        vector<U>().swap(buckets);
        vector<U>().swap(link_next);
    }

    // Pruning pass
    U num_toks = U(begin_idx.size());
    vector<uint8_t> pin(num_toks, 0);
    for (U a : raw_anchor) {
        if (a >= n) pin[a - n] = 1;
    }

    vector<uint8_t> drop(num_toks, 0);
    vector<U> pruned_map(num_toks, 0);
    vector<Pair> pruned_a;
    pruned_a.reserve(tok_a.size());
    long long discarded = 0;

    for (U i = 0; i < num_toks; i++) {
        const Pair* p = &tok_a[begin_idx[i]];
        if (!pin[i] && (indegree[i] == 1 || (indegree[i] == 2 && p->dist == 1 && p[1].id >= n && !drop[p[1].id - n]))) {
            drop[i] = 1;
            discarded++;
            continue;
        }
        pruned_map[i] = n + U(pruned_a.size());
        U ix = U(pruned_a.size());
        pruned_a.push_back({p->id, 0});
        auto append = [&](auto&& self, U id, U d) -> void {
            if (id < n) {
                pruned_a.push_back({id, d});
                return;
            }
            U j = id - n;
            assert(j < i);
            if (!drop[j]) {
                pruned_a.push_back({pruned_map[j], d});
                return;
            }
            const Pair* q = &tok_a[begin_idx[j]];
            pruned_a.push_back({q->id, d});
            for (U r = 1; r <= q->dist; r++) self(self, q[r].id, d + q[r].dist);
        };
        for (U r = 1; r <= p->dist; r++) append(append, p[r].id, p[r].dist);
        pruned_a[ix].dist = U(pruned_a.size()) - ix - 1;
    }

    vector<U> pruned_anchor(raw_anchor.size());
    for (size_t i = 0; i < raw_anchor.size(); i++) {
        U a = raw_anchor[i];
        pruned_anchor[i] = (a < n) ? a : pruned_map[a - n];
    }

    // Free unpruned structures
    {
        vector<Pair>().swap(tok_a);
        vector<U>().swap(begin_idx);
        vector<U>().swap(indegree);
        vector<uint8_t>().swap(pin);
        vector<uint8_t>().swap(drop);
        vector<U>().swap(pruned_map);
        vector<U>().swap(raw_anchor);
    }

    // Compact variable-width packing (24-bit root, 5-bit k + 16-bit escape, 1-bit wi, 2-bit wd)
    PackedHLC hlc;
    hlc.n = n;
    hlc.dirs = dirs;
    hlc.anchor.resize(pruned_anchor.size());
    size_t plen = pruned_a.size();
    vector<U> remap(plen, 0);
    hlc.stream.reserve(plen * 4);

    auto lookup = [&](U id) -> U {
        if (id < n) return id;
        U x = remap[id - n];
        assert(x != 0);
        return x;
    };

    for (size_t i = 0; i < plen;) {
        U r = pruned_a[i].id;
        U k = pruned_a[i].dist;
        assert(k > 0 && k <= 65535 && r < (1u << 24));
        U max_id = 0, max_d = 0;
        for (U j = 1; j <= k; j++) {
            max_id = max(max_id, lookup(pruned_a[i + j].id));
            max_d = max(max_d, pruned_a[i + j].dist);
        }
        int wi = 3 + (max_id >= (1u << 24));
        int wd = 1 + (max_d >= 256u) + (max_d >= 65536u) + (max_d >= (1u << 24));
        uint64_t off_bytes = hlc.stream.size();
        assert(uint64_t(n) + off_bytes < (1ULL << 32));
        remap[i] = n + U(off_bytes);

        U k_field = (k <= 31u) ? k : 0u;
        U h = r | (k_field << 24) | (U(wi - 3) << 29) | (U(wd - 1) << 30);
        size_t pos_b = hlc.stream.size();
        hlc.stream.resize(pos_b + 4 + (k > 31u ? 2 : 0) + size_t(k) * (wi + wd));
        B* p = hlc.stream.data() + pos_b;
        memcpy(p, &h, 4);
        p += 4;
        if (k > 31u) {
            uint16_t k16 = uint16_t(k);
            memcpy(p, &k16, 2);
            p += 2;
        }
        for (U j = 1; j <= k; j++) {
            U x = lookup(pruned_a[i + j].id);
            U v = pruned_a[i + j].dist;
            memcpy(p, &x, wi);
            p += wi;
            memcpy(p, &v, wd);
            p += wd;
        }
        i += k + 1;
    }

    for (size_t i = 0; i < pruned_anchor.size(); i++) {
        hlc.anchor[i] = lookup(pruned_anchor[i]);
    }

    double build_sec = chrono::duration<double>(chrono::steady_clock::now() - t_build0).count();

    struct rusage ru;getrusage(RUSAGE_SELF,&ru);printf("BUILD %.10f %ld %llu\n",build_sec,ru.ru_maxrss,(unsigned long long)hlc.serialized_bytes());fflush(stdout); // Free pruned_a before verification/timing
    {
        vector<Pair>().swap(pruned_a);
        vector<U>().swap(remap);
        vector<U>().swap(pruned_anchor);
    }

    // 100% Full-graph label verification against hubs.bin
    Pair buf[1024];
    long long verified_entries = 0;
    for (U d = 0; d < dirs; d++) {
        for (U v = 0; v < n; v++) {
            int k = hlc.expand(d, v, buf, 1024);
            sort(buf, buf + k, [](const Pair& a, const Pair& b) { return a.id > b.id; });
            U s0 = off[d][v], s1 = off[d][v + 1];
            assert(U(k) == s1 - s0);
            assert(memcmp(&raw_hubs[s0], buf, size_t(k) * sizeof(Pair)) == 0);
            verified_entries += k;
        }
    }
    assert(verified_entries == total_entries);

    // Load 100,000 test pairs
    ifstream pf(pairs_path, ios::binary);
    assert(pf.good());
    pf.seekg(0, ios::end);
    size_t pbytes = pf.tellg();
    pf.seekg(0, ios::beg);
    assert(pbytes == 100000 * 8);
    int num_q = int(pbytes / 8);
    vector<U> pairs(size_t(num_q) * 2);
    pf.read(reinterpret_cast<char*>(pairs.data()), pbytes);
    assert(pf.good());
    pf.close();

    for (auto v : pairs) assert(v < n);

    // Ground truth from HHL
    vector<U> gt(num_q), out_hlc(num_q), out_hhl(num_q);
    const auto& off1 = (dirs == 2) ? off[1] : off[0];
    hhl_query_batch(off[0], off1, raw_hubs, pairs.data(), num_q, gt.data());

    // Verify HLC matches HHL on all 100,000 pairs
    hlc.query_batch(pairs.data(), num_q, out_hlc.data());
    for (int i = 0; i < num_q; i++) {
        assert(out_hlc[i] == gt[i]);
    }


    vector<U> chbuf={n,U(ch.forward.head.size()),U(ch.backward.head.size())};
    auto append=[&](auto& a){chbuf.insert(chbuf.end(),a.begin(),a.end());};
    append(ch.rank);
    for(auto a:{&ch.forward,&ch.backward}){append(a->first_out);append(a->head);append(a->weight);}
    vector<B> z(chbuf.size()*8);z.resize(encode(chbuf.data(),z.data(),z.size()));vector<U>().swap(chbuf);
    printf("CHBYTES %zu\n",z.size());void* sc=allocate(n);
    vector<U> c(num_q);query(sc,z.data(),pairs.data(),num_q,c.data());assert(c==gt);
    auto check=[](auto& vec,string f){ifstream in(f,ios::binary);auto v=vec;in.read((char*)v.data(),v.size()*sizeof(v[0]));assert(in.good() && in.peek()==EOF && v==vec);};
    check(gt,argv[6]);
    assert(num_q==100000);
    ifstream mi(argv[5],ios::binary|ios::ate);assert(mi.good());
    vector<B> ms(size_t(mi.tellg()));mi.seekg(0);mi.read((char*)ms.data(),ms.size());assert(mi.good());
    vector<double> y(num_q),ref(num_q);
    upper17(ms.data(),pairs.data(),num_q,nullptr,nullptr,ref.data());
    check(ref,string(argv[6])+".mslo");vector<int> order={0,1,2,3};mt19937_64 rng(81700);
    vector<double> rounds[4];
    auto run=[&](int method){
        auto start=chrono::steady_clock::now();
        if(method==0)hlc.query_batch(pairs.data(),num_q,out_hlc.data());
        if(method==1)upper17(ms.data(),pairs.data(),num_q,nullptr,nullptr,y.data());
        if(method==2)hhl_query_batch(off[0],off1,raw_hubs,pairs.data(),num_q,out_hhl.data());
        if(method==3)query(sc,z.data(),pairs.data(),num_q,c.data());
        double dt=chrono::duration<double>(chrono::steady_clock::now()-start).count()*1e6/num_q;
        if(method==3)assert(c==gt);if(method==0)assert(out_hlc==gt);
        if(method==1)assert(y==ref);
        if(method==2)assert(out_hhl==gt);
        return dt;
    };
    for(int r=0;r<6;++r){
        shuffle(order.begin(),order.end(),rng);
        for(int m:order){
            double v=run(m);
            printf("ROUND %d %d %.10f\n",r,m,v);
            if (r) rounds[m].push_back(v);
        }
    }

    const char* names[] = {"HLC", "MSLO", "HHL", "CH"};
    for (int m = 0; m < 4; ++m) {
        sort(rounds[m].begin(), rounds[m].end());
        printf("MEDIAN_US %s %.10f\n", names[m], rounds[m][2]);
    }
    if(argc>7){
      vector<U> t(230000*3),a(460000),b(230000);
      ifstream in(argv[7],ios::binary);in.read((char*)t.data(),t.size()*4);assert(in.good());
      for(int i=0;i<230000;i++){a[2*i]=t[3*i];a[2*i+1]=t[3*i+1];}
      for(int r=0;r<2;r++){
        auto start=chrono::steady_clock::now();
        if(!r)query(sc,z.data(),a.data(),230000,b.data());
        else hhl_query_batch(off[0],off1,raw_hubs,a.data(),230000,b.data());
        printf("LABEL %d %.10f\n",r,chrono::duration<double>(chrono::steady_clock::now()-start).count());
        for(int i=0;i<230000;i++)assert(t[3*i+2]==b[i]);
      }
    }
    printf("VERIFIED_PAIRS %d\n", num_q);
}
