// One step of HyperBall. Counters have a byte a register, handled eight at a time as 64-bit
// words. A warp works on one node: its lanes share out the counter's words, and it takes the
// next node from a shared list when it's done, so that long and short jobs even out.
//
// PER_LANE is how many words that is for each lane: 1 up to precision 8, 2 at 9, 4 at 10 and so
// on. It's fixed when compiling, so that they stay in the GPU's registers.

typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned char u8;

#define LANES 32
#define HIGH_BITS 0x8080808080808080ULL
#define ONE (1ULL << 40)          // fixed point, as in hll.rs
#define NODES_AT_A_TIME 8

struct Graph {
    const u64* offsets;
    const u32* targets;
    u32 nodes;
};

struct Totals {
    double first, last, distances, inverses, square_distances, square_inverses, cube_distances, cube_inverses;
};

struct Estimator {
    const double* raw_estimates;
    const double* biases;
    u32 entries;
    u32 precision;
    double alpha;
    double linear_up_to;
};

__device__ __forceinline__ u64 larger(u64 a, u64 b) {
    u64 a_wins = ((a | HIGH_BITS) - b) & HIGH_BITS;
    u64 mask = (a_wins << 1) - (a_wins >> 7);  // 0xFF in each byte where a wins
    return (a & mask) | (b & ~mask);
}

__device__ __forceinline__ bool is_set(const u32* bits, u32 i) { return (bits[i >> 5] >> (i & 31)) & 1; }

__device__ u64 hash_of(u32 node, u64 seed) {
    u64 x = (u64)node + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    if (seed) {
        x ^= seed;
        x = (x ^ (x >> 31)) * 0x94d049bb133111ebULL;
        x ^= x >> 29;
    }
    return x;
}

// Every node starts having counted itself, unless `counted` is given and leaves it out.
extern "C" __global__ void start(u64* counters, u64* next, Totals* totals, u32 nodes, u32 precision, u64 seed,
                                 const u8* counted) {
    u32 node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodes) return;
    u32 words = (1u << precision) / 8;
    u64 base = (u64)node * words;
    for (u32 i = 0; i < words; i++) counters[base + i] = next[base + i] = 0;
    if (counted && !counted[node]) {
        Totals nothing = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        totals[node] = nothing;
        return;
    }
    u64 hash = hash_of(node, seed);
    u32 place = hash & ((1u << precision) - 1);
    u64 rest = (hash >> precision) | (1ULL << (63 - precision));
    u64 rank = __ffsll(rest);
    counters[base + place / 8] = next[base + place / 8] = rank << (8 * (place % 8));
    Totals empty = {1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    totals[node] = empty;
}

template <u32 PER_LANE> __device__ __forceinline__ void join_row(u64* mine, u32 words, const u64* row) {
    u32 lane = threadIdx.x & (LANES - 1);
#pragma unroll
    for (u32 k = 0; k < PER_LANE; k++) {
        u32 word = lane + k * LANES;
        if (word < words) mine[k] = larger(mine[k], row[word]);
    }
}

// Join the rows of `counters` listed in ids[begin, end) into `mine`, leaving out nodes that
// `changed` (if given) says are the same as a step ago.
template <u32 PER_LANE>
__device__ __forceinline__ void join_rows(u64* mine, u32 words, const u64* counters, const u32* ids, u64 begin,
                                          u64 end, const u32* changed) {
    u32 lane = threadIdx.x & (LANES - 1);
    for (u64 at = begin; at < end; at += LANES) {
        bool have = at + lane < end;
        u32 id = have ? ids[at + lane] : 0;
        u32 wanted = __ballot_sync(~0u, have && (!changed || is_set(changed, id)));
        while (wanted) {
            u32 from = __ffs(wanted) - 1;
            wanted &= wanted - 1;
            u64 row = (u64)__shfl_sync(~0u, id, from) * words;
            join_row<PER_LANE>(mine, words, counters + row);
        }
    }
}

// Hubs are joined in chunks first, so that many warps can share one.
template <u32 PER_LANE>
__device__ __forceinline__ void do_join_chunks(Graph graph, const u64* counters, u64* partial, const u64* chunk_starts,
                                       const u64* chunk_ends, u32 chunks, const u32* changed, u32* taken, u32 words) {
    u32 lane = threadIdx.x & (LANES - 1);
    while (true) {
        u32 chunk = 0;
        if (lane == 0) chunk = atomicAdd(taken, 1);
        chunk = __shfl_sync(~0u, chunk, 0);
        if (chunk >= chunks) return;
        u64 mine[PER_LANE] = {0};
        join_rows<PER_LANE>(mine, words, counters, graph.targets, chunk_starts[chunk], chunk_ends[chunk], changed);
#pragma unroll
        for (u32 k = 0; k < PER_LANE; k++) {
            u32 word = lane + k * LANES;
            if (word < words) partial[(u64)chunk * words + word] = mine[k];
        }
    }
}

__device__ double bias_at(const Estimator& e, double raw) {
    u32 last = e.entries - 1;
    if (raw <= e.raw_estimates[0]) return e.biases[0];
    if (raw >= e.raw_estimates[last]) return e.biases[last];
    u32 low = 0, high = last;
    while (high - low > 1) {
        u32 middle = (low + high) / 2;
        if (e.raw_estimates[middle] <= raw) low = middle; else high = middle;
    }
    double share = (raw - e.raw_estimates[low]) / (e.raw_estimates[high] - e.raw_estimates[low]);
    return e.biases[low] + share * (e.biases[high] - e.biases[low]);
}

__device__ double estimate(const Estimator& e, u64 sum, u32 zeros) {
    double registers = (double)(1u << e.precision);
    if (zeros) {
        double linear = registers * log(registers / zeros);
        if (linear <= e.linear_up_to) return linear;
    }
    double raw = e.alpha * registers * registers / ((double)sum / (double)ONE);
    return raw <= 5.0 * registers ? raw - bias_at(e, raw) : raw;
}

__device__ void add(Totals* totals, u32 step, double now) {
    double before = totals->last;
    if (step == 1) {
        totals->first = now;
    } else {
        double t = step, added = now - before, squares = now * now - before * before;
        double cubes = now * now * now - before * before * before;
        totals->distances += t * added;
        totals->inverses += added / t;
        totals->square_distances += t * squares;
        totals->square_inverses += squares / t;
        totals->cube_distances += t * cubes;
        totals->cube_inverses += cubes / t;
    }
    totals->last = now;
}

template <class T> __device__ __forceinline__ T warp_sum(T x) {
    for (int gap = 16; gap; gap >>= 1) x += __shfl_xor_sync(~0u, x, gap);
    return x;
}

// Join each listed node's neighbours to it (every node, if there's no list), and add up what's
// new. `hub_of` gives a hub's place in `hub_chunks`, which says where its joined chunks are.
template <u32 PER_LANE>
__device__ __forceinline__ void do_join_nodes(Graph graph, const u64* counters, u64* next, Totals* totals, Estimator estimator,
                                      const u32* list, u32 listed, const u32* changed, u32* now_changed,
                                      const u32* hub_bits, const u32* hub_ids, const u32* hub_chunks, u32 hubs,
                                      const u64* partial, u32* taken, u32* changes, u64* changed_arcs, u32 step) {
    u32 words = (1u << estimator.precision) / 8;
    u32 lane = threadIdx.x & (LANES - 1);
    u32 found = 0;
    u64 found_arcs = 0;
    while (true) {
        u32 first = 0;
        if (lane == 0) first = atomicAdd(taken, NODES_AT_A_TIME);
        first = __shfl_sync(~0u, first, 0);
        if (first >= listed) break;
        for (u32 i = first; i < listed && i < first + NODES_AT_A_TIME; i++) {
            u32 node = list ? list[i] : i;
            u64 row = (u64)node * words;
            u64 mine[PER_LANE], old[PER_LANE];
#pragma unroll
            for (u32 k = 0; k < PER_LANE; k++) {
                u32 word = lane + k * LANES;
                mine[k] = old[k] = word < words ? counters[row + word] : 0;
            }
            u64 begin = graph.offsets[node], end = graph.offsets[node + 1];
            if (hubs && is_set(hub_bits, node)) {
                u32 low = 0, high = hubs - 1;
                while (low < high) {
                    u32 middle = (low + high) / 2;
                    if (hub_ids[middle] < node) low = middle + 1; else high = middle;
                }
                for (u32 chunk = hub_chunks[low]; chunk < hub_chunks[low + 1]; chunk++)
                    join_row<PER_LANE>(mine, words, partial + (u64)chunk * words);
            } else {
                join_rows<PER_LANE>(mine, words, counters, graph.targets, begin, end, changed);
            }
            u64 difference = 0;
#pragma unroll
            for (u32 k = 0; k < PER_LANE; k++) {
                u32 word = lane + k * LANES;
                if (word < words) {
                    next[row + word] = mine[k];
                    difference |= mine[k] ^ old[k];
                }
            }
            if (!__any_sync(~0u, difference != 0)) continue;
            u64 sum = 0;
            u32 zeros = 0;
#pragma unroll
            for (u32 k = 0; k < PER_LANE; k++) {
                if (lane + k * LANES >= words) continue;
                for (u32 shift = 0; shift < 64; shift += 8) {
                    u32 rank = (mine[k] >> shift) & 0xFF;
                    sum += ONE >> rank;
                    zeros += rank == 0;
                }
            }
            sum = warp_sum(sum);
            zeros = warp_sum(zeros);
            if (lane == 0) {
                add(&totals[node], step, estimate(estimator, sum, zeros));
                atomicOr(&now_changed[node >> 5], 1u << (node & 31));
                found++;
                found_arcs += end - begin;
            }
        }
    }
    if (found) {
        atomicAdd(changes, found);
        atomicAdd(changed_arcs, found_arcs);
    }
}

// Mark the nodes that the next step has to look at: those that changed, and their neighbours.
extern "C" __global__ void mark(Graph graph, const u32* changed, u32* marked, u32* taken) {
    u32 words = (graph.nodes + 31) / 32, lane = threadIdx.x & (LANES - 1);
    while (true) {
        u32 word = 0;
        if (lane == 0) word = atomicAdd(taken, 1);
        word = __shfl_sync(~0u, word, 0);
        if (word >= words) return;
        u32 bits = changed[word];
        if (!bits) continue;
        if (lane == 0) atomicOr(&marked[word], bits);
        while (bits) {
            u32 node = word * 32 + __ffs(bits) - 1;
            bits &= bits - 1;
            for (u64 at = graph.offsets[node] + lane; at < graph.offsets[node + 1]; at += LANES) {
                u32 to = graph.targets[at], bit = 1u << (to & 31);
                if (!(marked[to >> 5] & bit)) atomicOr(&marked[to >> 5], bit);
            }
        }
    }
}

// List the marked nodes. A thread puts its word's nodes together, so the list is nearly in order.
extern "C" __global__ void list_marked(const u32* marked, u32 nodes, u32* list, u32* listed) {
    u32 word = blockIdx.x * blockDim.x + threadIdx.x;
    if (word >= (nodes + 31) / 32) return;
    u32 bits = marked[word];
    if (!bits) return;
    u32 at = atomicAdd(listed, __popc(bits));
    for (; bits; bits &= bits - 1) list[at++] = word * 32 + __ffs(bits) - 1;
}

// A kernel for each number of words a lane.
#define VERSION(PER_LANE)                                                                                             \
    extern "C" __global__ void join_chunks_##PER_LANE(Graph graph, const u64* counters, u64* partial,                 \
        const u64* starts, const u64* ends, u32 chunks, const u32* changed, u32* taken, u32 words) {                  \
        do_join_chunks<PER_LANE>(graph, counters, partial, starts, ends, chunks, changed, taken, words);              \
    }                                                                                                                 \
    extern "C" __global__ void join_nodes_##PER_LANE(Graph graph, const u64* counters, u64* next, Totals* totals,     \
        Estimator estimator, const u32* list, u32 listed, const u32* changed, u32* now_changed, const u32* hub_bits,  \
        const u32* hub_ids, const u32* hub_chunks, u32 hubs, const u64* partial, u32* taken, u32* changes,            \
        u64* changed_arcs, u32 step) {                                                                                \
        do_join_nodes<PER_LANE>(graph, counters, next, totals, estimator, list, listed, changed, now_changed,         \
                                hub_bits, hub_ids, hub_chunks, hubs, partial, taken, changes, changed_arcs, step);    \
    }
VERSION(1)
VERSION(2)
VERSION(4)
VERSION(8)
VERSION(16)
