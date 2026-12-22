// Weights in tiles of 16 rows x 256 columns (engine/weights.zig). Each lane reads the 64 values it holds of a tile and the
// scales of its row, and `deq` gives its four elements of the A matrix of step s (columns 16s..16s+15).
#if defined(FMT_Q4_K)
#define TB 2304u
struct Raw { uint q[8]; uvec4 h; };
#elif defined(FMT_Q5_K)
#define TB 2816u
struct Raw { uint q[8]; uvec2 b; uvec4 h; };
#elif defined(FMT_IQ3_S)
#define TB 1760u
struct Raw { uvec4 q; uvec2 sg; uint hi, nib; float d; };
#elif defined(FMT_IQ3_XXS)
#define TB 1568u
struct Raw { uvec4 q; uint aux[8]; float d; };
#elif defined(FMT_IQ2_S)
#define TB 1312u
struct Raw { uvec4 q; uvec2 sg; uint hi; uvec2 nib; float d; };
#elif defined(FMT_F16)
#define TB 8192u
struct Raw { uint q[32]; };
#endif

#if defined(FMT_IQ3_S) || defined(FMT_IQ3_XXS) || defined(FMT_IQ2_S)
#define IQ
#endif

U2 grid; // engine/weights.zig: iq3_xxs at 0, iq3_s at 256, iq2_s at 768 (two halves per entry); f16 magnitudes

float h2f(uint16_t v) { return unpackHalf2x16(uint(v)).x; }

Raw load(uint64_t t, uint lane) {
    Raw r;
    uint row = lane & 15u;
#if defined(FMT_Q4_K) || defined(FMT_Q5_K)
    uvec4 a = U4(t).v[2u * lane], b = U4(t).v[2u * lane + 1u];
    r.q[0] = a.x; r.q[1] = a.y; r.q[2] = a.z; r.q[3] = a.w;
    r.q[4] = b.x; r.q[5] = b.y; r.q[6] = b.z; r.q[7] = b.w;
    r.h = U4(t).v[128u + row];
#if defined(FMT_Q5_K)
    r.b = U2(t).v[288u + lane];
#endif
#elif defined(FMT_IQ3_S)
    r.q = U4(t).v[lane];
    r.sg = U2(t).v[128u + lane];
    r.hi = uint(U16(t).v[768u + lane]);
    r.nib = U32(t).v[416u + row];
    r.d = h2f(U16(t).v[864u + row]);
#elif defined(FMT_IQ3_XXS)
    r.q = U4(t).v[lane];
    uvec4 a = U4(t).v[64u + 2u * row], b = U4(t).v[65u + 2u * row];
    r.aux[0] = a.x; r.aux[1] = a.y; r.aux[2] = a.z; r.aux[3] = a.w;
    r.aux[4] = b.x; r.aux[5] = b.y; r.aux[6] = b.z; r.aux[7] = b.w;
    r.d = h2f(U16(t).v[768u + row]);
#elif defined(FMT_IQ2_S)
    r.q = U4(t).v[lane & 31u];
    r.sg = U2(t).v[64u + lane];
    r.hi = U32(t).v[256u + (lane & 31u)];
    r.nib = U2(t).v[144u + row];
    r.d = h2f(U16(t).v[640u + row]);
#elif defined(FMT_F16)
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        uvec4 a = U4(t).v[8u * lane + i];
        r.q[4u * i] = a.x; r.q[4u * i + 1u] = a.y; r.q[4u * i + 2u] = a.z; r.q[4u * i + 3u] = a.w;
    }
#endif
    return r;
}

// two f16 sign bits from the pairs of a 32-bit sign word (bit pp: low element, bit 16 + pp: high element)
uint signs(uint w, uint pp) { return (w << (15u - pp)) & 0x80008000u; }

// the scale of step s, times one
f16vec2 dup(float d) { return f16vec2(float16_t(d)); }

// The table entry of step s: four magnitudes in f16.
uvec2 entry(Raw r, uint s, uint lh) {
#ifdef IQ
    uint i = (r.q[s >> 2] >> (8u * (s & 3u))) & 255u;
#if defined(FMT_IQ3_S)
    return grid.v[256u + (i | (((r.hi >> s) & 1u) << 8))];
#elif defined(FMT_IQ3_XXS)
    return grid.v[i];
#else
    return grid.v[768u + 2u * (i | (((r.hi >> (2u * s)) & 3u) << 8)) + (lh >> 1)];
#endif
#else
    return uvec2(0u);
#endif
}

f16vec4 deq(Raw r, uvec2 g, uint s, uint lh) {
#if defined(FMT_Q4_K) || defined(FMT_Q5_K)
    // header: d | min << 16, then eight 12-bit fields (6-bit scale, 6-bit min), one per 32 columns
    uint bit = 12u * (s >> 1), wi = 1u + (bit >> 5), sh = bit & 31u;
    uint f = r.h[wi] >> sh;
    if (sh > 20u) f |= r.h[wi + 1u] << (32u - sh);
    vec2 dm = unpackHalf2x16(r.h.x);
    float d = dm.x * float(f & 63u), m = dm.y * float((f >> 6) & 63u);
    uint w = r.q[s >> 1], p = 8u * (s & 1u); // pairs at 4-bit steps: low half, elements 0 and 2; high half, 1 and 3
#if defined(FMT_Q4_K)
    // 1 + q/16 in f16 has q in its upper mantissa bits; taking the 1 away is exact
    uint a = p == 0u ? w << 6 : w >> 2, b = p == 0u ? w << 2 : w >> 6;
    f16vec2 x = unpackFloat2x16((a & 0x03c003c0u) | 0x3c003c00u) - f16vec2(1.0hf);
    f16vec2 y = unpackFloat2x16((b & 0x03c003c0u) | 0x3c003c00u) - f16vec2(1.0hf);
    f16vec2 c = dup(16.0 * d), n = dup(-m);
#else
    uint hw = r.b[s >> 3], pp = 2u * (s & 7u);
    uint a = p == 0u ? w << 5 : w >> 3, b = p == 0u ? w << 1 : w >> 7;
    a = (a & 0x01e001e0u) | (((hw >> pp) << 9) & 0x02000200u);
    b = (b & 0x01e001e0u) | (((hw >> (pp + 1u)) << 9) & 0x02000200u);
    f16vec2 x = unpackFloat2x16(a | 0x3c003c00u) - f16vec2(1.0hf);
    f16vec2 y = unpackFloat2x16(b | 0x3c003c00u) - f16vec2(1.0hf);
    f16vec2 c = dup(32.0 * d), n = dup(-m);
#endif
    return f16vec4(fma(x, c, n), fma(y, c, n));
#elif defined(FMT_IQ3_S)
    uint w = r.sg[s >> 3], pp = 2u * (s & 7u);
    f16vec2 c = dup(r.d * float(2u * ((r.nib >> (4u * (s >> 1))) & 15u) + 1u));
    return f16vec4(unpackFloat2x16(g.x ^ signs(w, pp)) * c, unpackFloat2x16(g.y ^ signs(w, pp + 1u)) * c);
#elif defined(FMT_IQ3_XXS)
    uint aux = r.aux[s >> 1];
    uint s7 = (aux >> (7u * (2u * (s & 1u) + (lh & 1u)))) & 127u; // seven signs; the eighth makes their count even
    uint n4 = (lh >> 1) == 0u ? s7 & 15u : (s7 >> 4) | ((uint(bitCount(s7)) & 1u) << 3);
    f16vec2 c = dup(r.d * (0.5 + float(aux >> 28)) * 0.5);
    uint a = ((n4 & 1u) << 15) | ((n4 & 2u) << 30), b = ((n4 & 4u) << 13) | ((n4 & 8u) << 28);
    return f16vec4(unpackFloat2x16(g.x ^ a) * c, unpackFloat2x16(g.y ^ b) * c);
#elif defined(FMT_IQ2_S)
    uint w = r.sg[s >> 3], pp = 2u * (s & 7u);
    f16vec2 c = dup(r.d * (0.5 + float((r.nib[s >> 3] >> (4u * (s & 7u))) & 15u)) * 0.25);
    return f16vec4(unpackFloat2x16(g.x ^ signs(w, pp)) * c, unpackFloat2x16(g.y ^ signs(w, pp + 1u)) * c);
#elif defined(FMT_F16)
    return f16vec4(unpackFloat2x16(r.q[2u * s]), unpackFloat2x16(r.q[2u * s + 1u]));
#endif
}
