// K/V cache in tiles of 16 positions x 128 dimensions: K is A with positions as rows, V transposed is A with dimensions
// as rows. Global layers keep them in pages of 256 positions found through a table; local ones, in a ring.
//
// f16: 64 lanes x 32 values. k6v4: K in 6 bits, because a few of its channels are far larger than the rest, and V in 4,
// in groups of 32 dimensions with an f16 step and minimum (kvw.comp).
//
// A k6v4 tile: 64 lanes x 32 nibbles; for K, 64 lanes x 32 low pairs of bits; then the groups. K: four (d, m) per
// position. V: per quarter lh of the lanes (four positions) and group, (d0 d1 d2 d3 m0 m1 m2 m3).
#if defined(KV_F16)
#define KTB 4096u
#define VTB 4096u
#elif defined(KV_K6V4)
#define KTB 1792u
#define VTB 1280u
#endif
#define TKV (KTB + VTB)

// The parameters of a pass: position of its first token, and tokens in it. From word 2, for each of the first 16, the
// tokens of the pass it sees (low half) and how many it goes after (high half).
//
// Byte 128: the page table. Byte 8192: (cos, sin) of the 64 rotary pairs of each token.
#define PAR_SEEN 2u
#define PAR_PAGES 128ul
#define PAR_ROPE 8192ul

// paged: page_bytes per page and `off` the layer's place in it; ring (tiles) > 0: `base` is the layer's ring.
// head_tiles: tiles between kv heads.
uint64_t tileAt(uint64_t base, uint64_t par, uint page_bytes, uint off, uint ring, uint head_tiles, uint kvh, uint tile) {
    if (ring > 0u) return base + uint64_t(kvh * head_tiles + tile % ring) * TKV;
    uint page = U32(par + PAR_PAGES).v[tile >> 4];
    return base + uint64_t(page) * page_bytes + uint64_t(off + (kvh * head_tiles + (tile & 15u)) * TKV);
}
