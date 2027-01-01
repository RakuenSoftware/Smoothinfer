// Shared GGML/FP4/FP8/KV/activation/FP16 helpers for Smoothinfer Vulkan compute shaders.
#ifndef SI_VK_QUANT_COMMON_GLSL
#define SI_VK_QUANT_COMMON_GLSL

const float kFp4Lut[16] = float[16](
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
   -0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
);

float fp4_e2m1_to_f32(uint nib) {
    return kFp4Lut[nib & 15u];
}

uint f32_to_fp4_e2m1(float x) {
    uint sign = (x < 0.0) ? 8u : 0u;
    float a = abs(x);
    uint mag;
    if      (a <= 0.25) mag = 0u;
    else if (a <  0.75) mag = 1u;
    else if (a <= 1.25) mag = 2u;
    else if (a <  1.75) mag = 3u;
    else if (a <= 2.50) mag = 4u;
    else if (a <  3.50) mag = 5u;
    else if (a <= 5.00) mag = 6u;
    else                mag = 7u;
    return sign | mag;
}

float fp8_e4m3_pos_to_f32(uint u) {
    return unpackHalf2x16((u & 0x7Fu) << 7u).x * 256.0;
}

uint f32_to_fp8_e4m3_pos(float x) {
    if (x <= 0.0) return 0u;
    if (x >= 448.0) return 0x7Eu;
    if (x < 0.015625) {
        float sc = x * 512.0;
        int fl = int(sc);
        float fr = sc - float(fl);
        int q = fl + ((fr > 0.5 || (fr == 0.5 && (fl & 1) != 0)) ? 1 : 0);
        return uint(clamp(q, 0, 8));
    }
    uint bits = floatBitsToUint(x);
    uint rbits = bits + 0x0007FFFFu + ((bits >> 20u) & 1u);
    uint exp = ((rbits >> 23u) & 0xFFu) - 120u;
    uint man = (rbits >> 20u) & 7u;
    uint code = (exp << 3u) | man;
    return min(code, 0x7Eu);
}

float fp8_e4m3_to_f32(uint v) {
    uint u = v & 0xFFu;
    return unpackHalf2x16((u + (u & 0x80u)) << 7u).x * 256.0;
}

uint kv_k_dt(uint dt) {
    if (dt == 10u || dt == 12u || dt == 14u || dt == 16u || dt == 20u) return 1u;
    if (dt == 11u || dt == 13u || dt == 15u || dt == 17u || dt == 18u || dt == 19u) return 9u;
    return dt;
}

uint kv_v_dt(uint dt) {
    if (dt == 9u || dt == 10u) return 5u;
    if (dt == 11u || dt == 12u) return 11u;
    if (dt == 13u || dt == 14u) return 13u;
    if (dt == 15u || dt == 16u) return 15u;
    if (dt == 17u) return 17u;
    if (dt == 18u) return 18u;
    if (dt == 19u || dt == 20u) return 9u;
    return dt;
}

uint kv_head_words(uint dt, uint hd) {
    if (dt == 0u) return hd;
    if (dt == 1u || dt == 10u) return hd >> 1u;
    if (dt == 2u || dt == 6u) return 1u + ((hd + 3u) >> 2u);
    uint lo_w = (((hd + 1u) >> 1u) + 3u) >> 2u;
    if (dt == 3u) return 1u + lo_w;
    if (dt == 5u) {
        uint sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        return 1u + sc_w + lo_w;
    }
    if (dt == 7u) {
        uint sc_w = (((hd + 31u) >> 5u) + 3u) >> 2u;
        return sc_w + ((hd + 3u) >> 2u);
    }
    if (dt == 8u) {
        uint sc_w = (((hd + 31u) >> 5u) + 3u) >> 2u;
        return sc_w + lo_w;
    }
    if (dt == 9u) {
        uint sc_w = ((((hd + 31u) >> 5u) * 2u) + 3u) >> 2u;
        return sc_w + ((hd + 3u) >> 2u);
    }
    if (dt == 11u || dt == 12u) {
        uint sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        return 1u + sc_w + 2u * lo_w;
    }
    if (dt == 13u || dt == 14u) {
        uint sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        return 1u + 2u * sc_w + 2u * lo_w;
    }
    if (dt == 15u || dt == 16u) {
        uint sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        return 1u + 2u * sc_w + lo_w;
    }
    if (dt == 17u) {
        uint sc_w  = (((hd + 15u) >> 4u) + 3u) >> 2u;
        uint hi1_w = (((hd + 7u) >> 3u) + 3u) >> 2u;
        return 1u + 2u * sc_w + lo_w + hi1_w;
    }
    if (dt == 18u) {
        uint sc_w  = (((hd + 15u) >> 4u) + 3u) >> 2u;
        uint hi2_w = (((hd + 3u) >> 2u) + 3u) >> 2u;
        return 1u + 2u * sc_w + lo_w + hi2_w;
    }
    if (dt == 19u) {
        uint sc_w = ((((hd + 31u) >> 5u) * 2u) + 3u) >> 2u;
        return sc_w + ((hd + 3u) >> 2u);
    }
    if (dt == 20u) return hd >> 1u;
    if (dt == 21u || dt == 22u || dt == 23u) {
        uint sc_w = ((((hd + 31u) >> 5u) * 2u) + 3u) >> 2u;
        if (dt == 21u) return sc_w + lo_w;
        if (dt == 22u) {
            uint hi1_w = (((hd + 7u) >> 3u) + 3u) >> 2u;
            return sc_w + lo_w + hi1_w;
        }
        uint hi2_w = (((hd + 3u) >> 2u) + 3u) >> 2u;
        return sc_w + lo_w + hi2_w;
    }
    uint hi_w = (((hd + 3u) >> 2u) + 3u) >> 2u;
    return 1u + lo_w + hi_w;
}

float dot_u32_i8(uint w, float a0, float a1, float a2, float a3) {
    int iw = int(w);
    return fma(a0, float(bitfieldExtract(iw,  0, 8)),
           fma(a1, float(bitfieldExtract(iw,  8, 8)),
           fma(a2, float(bitfieldExtract(iw, 16, 8)),
               a3 * float(bitfieldExtract(iw, 24, 8)))));
}

float dot_u32_i8_v4(uint w, vec4 v) {
    int iw = int(w);
    return fma(v.x, float(bitfieldExtract(iw,  0, 8)),
           fma(v.y, float(bitfieldExtract(iw,  8, 8)),
           fma(v.z, float(bitfieldExtract(iw, 16, 8)),
               v.w * float(bitfieldExtract(iw, 24, 8)))));
}

// Aligned 17-word (68B = 2 Q8_0 blocks = 64 elements) dual-row dot step shared by
// gemm_quant_q8_0, gemm_quant_gate_up_silu_q8_0, and hc_fused_q8_0.
#define SI_Q8_0_PAIR_STEP(BUF0, BUF1, WP0, WP1, AB4, ACC0, ACC1) do { \
    uint _x0 = BUF0[(WP0) + 0u]; \
    uint _y0 = BUF1[(WP1) + 0u]; \
    float _d0a = unpackHalf2x16(_x0).x; \
    float _d1a = unpackHalf2x16(_y0).x; \
    vec4 _v0 = A4[(AB4) + 0u]; \
    float _s0 = fma(_v0.x, float(bitfieldExtract(int(_x0), 16, 8)), _v0.y * float(bitfieldExtract(int(_x0), 24, 8))); \
    float _s1 = fma(_v0.x, float(bitfieldExtract(int(_y0), 16, 8)), _v0.y * float(bitfieldExtract(int(_y0), 24, 8))); \
    vec4 _prev = _v0; \
    for (uint _g = 1u; _g <= 7u; ++_g) { \
        vec4 _cur = A4[(AB4) + _g]; \
        _s0 += dot_u32_i8(BUF0[(WP0) + _g], _prev.z, _prev.w, _cur.x, _cur.y); \
        _s1 += dot_u32_i8(BUF1[(WP1) + _g], _prev.z, _prev.w, _cur.x, _cur.y); \
        _prev = _cur; \
    } \
    uint _x8 = BUF0[(WP0) + 8u]; \
    uint _y8 = BUF1[(WP1) + 8u]; \
    _s0 = fma(_prev.z, float(bitfieldExtract(int(_x8), 0, 8)), fma(_prev.w, float(bitfieldExtract(int(_x8), 8, 8)), _s0)); \
    _s1 = fma(_prev.z, float(bitfieldExtract(int(_y8), 0, 8)), fma(_prev.w, float(bitfieldExtract(int(_y8), 8, 8)), _s1)); \
    (ACC0) = fma(_s0, _d0a, (ACC0)); \
    (ACC1) = fma(_s1, _d1a, (ACC1)); \
    float _d0b = unpackHalf2x16(_x8).y; \
    float _d1b = unpackHalf2x16(_y8).y; \
    float _t0 = 0.0, _t1 = 0.0; \
    for (uint _g = 0u; _g < 8u; ++_g) { \
        vec4 _v = A4[(AB4) + 8u + _g]; \
        _t0 += dot_u32_i8_v4(BUF0[(WP0) + 9u + _g], _v); \
        _t1 += dot_u32_i8_v4(BUF1[(WP1) + 9u + _g], _v); \
    } \
    (ACC0) = fma(_t0, _d0b, (ACC0)); \
    (ACC1) = fma(_t1, _d1b, (ACC1)); \
} while (false)

void get_scale_min_k4_words(uint u, uint w0, uint w1, uint w2, out uint sc, out uint mn) {
    if (u < 4u) {
        sc = (w0 >> (u * 8u)) & 63u;
        mn = (w1 >> (u * 8u)) & 63u;
    } else {
        uint j = u - 4u;
        uint b8 = (w2 >> (j * 8u)) & 0xFFu;
        uint b0 = (w0 >> (j * 8u)) & 0xFFu;
        uint b4 = (w1 >> (j * 8u)) & 0xFFu;
        sc = (b8 & 0x0Fu) | ((b0 >> 6u) << 4u);
        mn = (b8 >> 4u)   | ((b4 >> 6u) << 4u);
    }
}

float dot4_nib(vec4 xv, uint pk) {
    return fma(xv.x, float(pk & 0x0Fu),
           fma(xv.y, float((pk >>  8u) & 0x0Fu),
           fma(xv.z, float((pk >> 16u) & 0x0Fu),
               xv.w * float((pk >> 24u) & 0x0Fu))));
}

float dot4_q5(vec4 xv, uint pk, uint qh4, uint u) {
    uint q5 = (pk & 0x0F0F0F0Fu) | (((qh4 >> u) & 0x01010101u) << 4u);
    return fma(xv.x, float(q5 & 0xFFu),
           fma(xv.y, float((q5 >>  8u) & 0xFFu),
           fma(xv.z, float((q5 >> 16u) & 0xFFu),
               xv.w * float(q5 >> 24u))));
}

const float kIq4Nl[16] = float[16](
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
       1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0
);

float dot4_grid(vec4 x, uint g, uint s4) {
    vec4 v = vec4(
        float(g & 0xFFu),
        float((g >> 8u) & 0xFFu),
        float((g >> 16u) & 0xFFu),
        float(g >> 24u));
    uvec4 sb = uvec4(s4 & 1u, (s4 >> 1u) & 1u, (s4 >> 2u) & 1u, (s4 >> 3u) & 1u) << 31u;
    return dot(x, uintBitsToFloat(floatBitsToUint(v) ^ sb));
}

float dot_q6_4(vec4 xv, uint ql4, uint qh4, uint lo_sh, uint qh_sh) {
    uint lo4 = (ql4 >> lo_sh) & 0x0F0F0F0Fu;
    uint hi4 = ((qh4 >> qh_sh) & 0x03030303u) << 4u;
    uint q6  = lo4 | hi4;
    return fma(xv.x, float(int(q6 & 0xFFu) - 32),
           fma(xv.y, float(int((q6 >>  8u) & 0xFFu) - 32),
           fma(xv.z, float(int((q6 >> 16u) & 0xFFu) - 32),
               xv.w * float(int((q6 >> 24u) & 0xFFu) - 32))));
}

float act_gate_mul(float g, float u, uint use_gelu) {
    float act_g;
    if (use_gelu != 0u) {
        float inner = 0.7978845608028654 * (g + 0.044715 * g * g * g);
        act_g = 0.5 * g * (1.0 + tanh(inner));
    } else {
        act_g = g / (1.0 + exp(-g));
    }
    return act_g * u;
}

uint f32_to_f16_rne(float x) {
    uint bits = floatBitsToUint(x);
    uint sign = (bits >> 16u) & 0x8000u;
    uint exp  = (bits >> 23u) & 0xFFu;
    uint mant = bits & 0x007FFFFFu;
    if (exp == 0xFFu) return sign | 0x7C00u | ((mant != 0u) ? 0x0200u : 0u);
    int e = int(exp) - 112;
    if (e <= 0) {
        if (e < -10) return sign;
        uint m = mant | 0x00800000u;
        uint sh = uint(14 - e);
        uint half_bit = 1u << (sh - 1u);
        uint rem = m & ((1u << sh) - 1u);
        uint res = m >> sh;
        if (rem > half_bit || (rem == half_bit && (res & 1u) != 0u)) res += 1u;
        return sign | res;
    }
    if (e >= 31) return sign | 0x7C00u;
    uint res = (uint(e) << 10u) | (mant >> 13u);
    uint rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) res += 1u;
    return sign | res;
}

uint pack_f16_rne(vec2 v) {
    return f32_to_f16_rne(v.x) | (f32_to_f16_rne(v.y) << 16u);
}

#ifdef SI_VK_FP16_HELPERS
uint pack_h2(f16vec2 h) {
    return uint(float16BitsToUint16(h.x)) | (uint(float16BitsToUint16(h.y)) << 16u);
}

uint pack_f16_rte(vec2 v) {
    return pack_h2(f16vec2(v));
}

f16vec2 bits_to_f16x2(uint u) {
    return uint16BitsToFloat16(u16vec2(uint16_t(u & 0xFFFFu), uint16_t(u >> 16u)));
}

uint nvfp4_nib_to_f16bits(uint nib) {
    uint m = nib & 7u;
    uint h = (m == 0u) ? 0u : ((m == 1u) ? 0x3800u : ((m == 2u) ? 0x3C00u : ((m == 3u) ? 0x3E00u : (0x4000u + ((m - 4u) << 9u)))));
    return h | ((nib & 8u) << 12u);
}

void unpack_i8_h2(uint w, f16vec2 hd, out f16vec2 w01, out f16vec2 w23) {
    const f16vec2 k1152 = f16vec2(float16_t(1152.0));
    uint u = w ^ 0x80808080u;
    w01 = (bits_to_f16x2(((u & 0xFFu) | ((u & 0xFF00u) << 8u)) | 0x64006400u) - k1152) * hd;
    w23 = (bits_to_f16x2((((u >> 16u) & 0xFFu) | ((u >> 8u) & 0x00FF0000u)) | 0x64006400u) - k1152) * hd;
}

void unpack_nib_h2(uint pk, f16vec2 hds, f16vec2 hdm, out f16vec2 w01, out f16vec2 w23) {
    const f16vec2 k1024 = f16vec2(float16_t(1024.0));
    w01 = fma(bits_to_f16x2(((pk & 0x0Fu) | ((pk & 0x0F00u) << 8u)) | 0x64006400u) - k1024, hds, hdm);
    w23 = fma(bits_to_f16x2((((pk >> 16u) & 0x0Fu) | ((pk >> 8u) & 0x000F0000u)) | 0x64006400u) - k1024, hds, hdm);
}

void unpack_q5_h2(uint pk, uint qh4, uint u, f16vec2 hds, f16vec2 hdm, out f16vec2 w01, out f16vec2 w23) {
    const f16vec2 k1024 = f16vec2(float16_t(1024.0));
    uint q5 = (pk & 0x0F0F0F0Fu) | (((qh4 >> u) & 0x01010101u) << 4u);
    w01 = fma(bits_to_f16x2(((q5 & 0x1Fu) | ((q5 & 0x1F00u) << 8u)) | 0x64006400u) - k1024, hds, hdm);
    w23 = fma(bits_to_f16x2((((q5 >> 16u) & 0x1Fu) | ((q5 >> 8u) & 0x001F0000u)) | 0x64006400u) - k1024, hds, hdm);
}

void unpack_q6_h2(uint ql4, uint qh4, uint lo_sh, uint qh_sh, f16vec2 hsc, out f16vec2 w01, out f16vec2 w23) {
    const f16vec2 k1056 = f16vec2(float16_t(1056.0));
    uint q6 = ((ql4 >> lo_sh) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh) & 0x03030303u) << 4u);
    w01 = (bits_to_f16x2(((q6 & 0x3Fu) | ((q6 & 0x3F00u) << 8u)) | 0x64006400u) - k1056) * hsc;
    w23 = (bits_to_f16x2((((q6 >> 16u) & 0x3Fu) | ((q6 >> 8u) & 0x003F0000u)) | 0x64006400u) - k1056) * hsc;
}

#define SI_MROW_DOT16_F32(AB_IDX, M_IDX) do { \
    uvec4 _xv0 = A16[(AB_IDX) + 0u]; uvec4 _xv1 = A16[(AB_IDX) + 1u]; \
    f16vec2 _x0 = bits_to_f16x2(_xv0.x), _x1 = bits_to_f16x2(_xv0.y); \
    f16vec2 _x2 = bits_to_f16x2(_xv0.z), _x3 = bits_to_f16x2(_xv0.w); \
    f16vec2 _x4 = bits_to_f16x2(_xv1.x), _x5 = bits_to_f16x2(_xv1.y); \
    f16vec2 _x6 = bits_to_f16x2(_xv1.z), _x7 = bits_to_f16x2(_xv1.w); \
    vec2 _s0 = vec2(_x0) * vec2(a0); \
    _s0 = fma(vec2(_x1), vec2(a1), _s0); _s0 = fma(vec2(_x2), vec2(a2), _s0); _s0 = fma(vec2(_x3), vec2(a3), _s0); \
    _s0 = fma(vec2(_x4), vec2(a4), _s0); _s0 = fma(vec2(_x5), vec2(a5), _s0); _s0 = fma(vec2(_x6), vec2(a6), _s0); _s0 = fma(vec2(_x7), vec2(a7), _s0); \
    acc0[(M_IDX)] += _s0.x + _s0.y; \
    vec2 _s1 = vec2(_x0) * vec2(c0); \
    _s1 = fma(vec2(_x1), vec2(c1), _s1); _s1 = fma(vec2(_x2), vec2(c2), _s1); _s1 = fma(vec2(_x3), vec2(c3), _s1); \
    _s1 = fma(vec2(_x4), vec2(c4), _s1); _s1 = fma(vec2(_x5), vec2(c5), _s1); _s1 = fma(vec2(_x6), vec2(c6), _s1); _s1 = fma(vec2(_x7), vec2(c7), _s1); \
    acc1[(M_IDX)] += _s1.x + _s1.y; \
} while (false)
#endif

#ifdef SI_VK_FWHT_HELPERS
const uint kSigns[16] = uint[16](
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu,
    0x9d1c3a5bu, 0x2f48e163u, 0xc7a904d2u, 0x518b6e0fu,
    0xe432d987u, 0x7b6510acu, 0x0c9fa374u, 0xd8534be1u
);

bool sign_bit(uint d) { return ((kSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u; }
bool is_pow2(uint n) { return n >= 2u && (n & (n - 1u)) == 0u; }

#ifdef SI_VK_FWHT_SHARED
void fwht_shared(uint tid, uint n) {
    for (uint stride = 1u; stride < n; stride <<= 1u) {
        barrier();
        uint pairs = n >> 1u;
        for (uint p = tid; p < pairs; p += gl_WorkGroupSize.x) {
            uint block = p / stride;
            uint j = p % stride;
            uint i0 = block * (stride << 1u) + j;
            uint i1 = i0 + stride;
            float a = s_vec[i0], b = s_vec[i1];
            s_vec[i0] = a + b;
            s_vec[i1] = a - b;
        }
    }
    barrier();
}

uint kv_k_rht_block(uint kv_dt) {
    return (kv_dt == 15u || kv_dt == 17u || kv_dt == 18u || kv_dt == 19u) ? 32u : 0u;
}
uint kv_v_rht_block(uint kv_dt) {
    if (kv_dt == 15u || kv_dt == 16u || kv_dt == 17u || kv_dt == 18u) return 16u;
    if (kv_dt == 19u || kv_dt == 20u || kv_dt == 21u || kv_dt == 22u || kv_dt == 23u) return 32u;
    return 0u;
}

void rht_block_shared(uint tid, uint n, uint blk) {
    for (uint d = tid; d < n; d += gl_WorkGroupSize.x) {
        if (sign_bit(d)) s_vec[d] = -s_vec[d];
    }
    uint half_blk = blk >> 1u;
    uint pairs = n >> 1u;
    for (uint stride = 1u; stride < blk; stride <<= 1u) {
        barrier();
        for (uint p = tid; p < pairs; p += gl_WorkGroupSize.x) {
            uint b_id = p / half_blk;
            uint lp   = p % half_blk;
            uint g    = lp / stride;
            uint j    = lp % stride;
            uint i0   = b_id * blk + g * (stride << 1u) + j;
            uint i1   = i0 + stride;
            float a = s_vec[i0], b = s_vec[i1];
            s_vec[i0] = a + b;
            s_vec[i1] = a - b;
        }
    }
    barrier();
    float inv_sq = (blk == 16u) ? 0.25 : 0.17677669529663688;
    for (uint d = tid; d < n; d += gl_WorkGroupSize.x) s_vec[d] *= inv_sq;
    barrier();
}
#endif
#endif

uint f32_to_fp8_e4m3_signed(float x) {
    uint sign = (x < 0.0) ? 0x80u : 0x00u;
    return sign | f32_to_fp8_e4m3_pos(abs(x));
}

float fp8_e4m3_signed_to_f32(uint u) {
    float mag = fp8_e4m3_pos_to_f32(u & 0x7Fu);
    return ((u & 0x80u) != 0u) ? -mag : mag;
}

uint kv_ue8m0_from_amax(float amax, float fmt_max) {
    if (amax <= 0.0) return 0u;
    uint bits = floatBitsToUint(amax / fmt_max);
    uint e = (bits >> 23u) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u) ++e;
    return clamp(e, 1u, 253u);
}

float kv_ue8m0_to_f32(uint e) {
    return (e == 0u) ? 0.0 : uintBitsToFloat(e << 23u);
}

float kv_ue8m0_inv_f32(uint e) {
    return (e == 0u) ? 0.0 : uintBitsToFloat((254u - e) << 23u);
}

// Pure-integer register-only E2M1 -> exact 2x-scaled signed int8 in [-12, 12] (ZERO FP16/FP32, ZERO array LUT!)
// All 8 magnitudes {0,1,2,3,4,6,8,12} pack into 1 32-bit constant 0xC8643210u -> single bitfieldExtract per nibble!
uint kv_e2m1_nib_to_i8u(uint n) {
    uint mag = bitfieldExtract(0xC8643210u, int((n & 7u) << 2u), 4);
    uint sv  = ((n & 8u) != 0u) ? (0u - mag) : mag;
    return sv & 0xFFu;
}

void kv_e2m1x8_to_i8x8(uint pk, out uint lo4, out uint hi4) {
    lo4 =  kv_e2m1_nib_to_i8u(pk)
        | (kv_e2m1_nib_to_i8u(pk >> 4u) << 8u)
        | (kv_e2m1_nib_to_i8u(pk >> 8u) << 16u)
        | (kv_e2m1_nib_to_i8u(pk >> 12u) << 24u);
    hi4 =  kv_e2m1_nib_to_i8u(pk >> 16u)
        | (kv_e2m1_nib_to_i8u(pk >> 20u) << 8u)
        | (kv_e2m1_nib_to_i8u(pk >> 24u) << 16u)
        | (kv_e2m1_nib_to_i8u(pk >> 28u) << 24u);
}

// Canonical signed-magnitude INT4 nibble ({-7..+7}, -0->0) helpers (zero FP16/FP32!)
int kv_int4_sm_to_i32(uint n) {
    int m = int(n & 7u);
    return ((n & 8u) != 0u) ? -m : m;
}

uint kv_int4_sm_nib_to_i8u(uint n) {
    uint mag = n & 7u;
    uint sv  = ((n & 8u) != 0u) ? (0u - mag) : mag;
    return sv & 0xFFu;
}

void kv_int4_smx8_to_i8x8(uint pk, out uint lo4, out uint hi4) {
    lo4 =  kv_int4_sm_nib_to_i8u(pk)
        | (kv_int4_sm_nib_to_i8u(pk >> 4u) << 8u)
        | (kv_int4_sm_nib_to_i8u(pk >> 8u) << 16u)
        | (kv_int4_sm_nib_to_i8u(pk >> 12u) << 24u);
    hi4 =  kv_int4_sm_nib_to_i8u(pk >> 16u)
        | (kv_int4_sm_nib_to_i8u(pk >> 20u) << 8u)
        | (kv_int4_sm_nib_to_i8u(pk >> 24u) << 16u)
        | (kv_int4_sm_nib_to_i8u(pk >> 28u) << 24u);
}

uint kv_int4_2p_comb4_to_i8x4(uint p0, uint p1) {
    uint c0 = uint(kv_int4_sm_to_i32(p0) * 15 + kv_int4_sm_to_i32(p1)) & 0xFFu;
    uint c1 = uint(kv_int4_sm_to_i32(p0 >> 4u) * 15 + kv_int4_sm_to_i32(p1 >> 4u)) & 0xFFu;
    uint c2 = uint(kv_int4_sm_to_i32(p0 >> 8u) * 15 + kv_int4_sm_to_i32(p1 >> 8u)) & 0xFFu;
    uint c3 = uint(kv_int4_sm_to_i32(p0 >> 12u) * 15 + kv_int4_sm_to_i32(p1 >> 12u)) & 0xFFu;
    return c0 | (c1 << 8u) | (c2 << 16u) | (c3 << 24u);
}

void kv_int4_2px8_comb_to_i8x8(uint pk0, uint pk1, out uint lo4, out uint hi4) {
    lo4 = kv_int4_2p_comb4_to_i8x4(pk0, pk1);
    hi4 = kv_int4_2p_comb4_to_i8x4(pk0 >> 16u, pk1 >> 16u);
}

// Branchless SWAR 4-element INT5/INT6 unpack (matches CUDA/HIP kv_int56_unpack4_swar bit-for-bit!)
uint kv_int56_unpack4_swar(uint lo16, uint hi_bits, bool is5) {
    uint t = (lo16 & 0x00FFu) | ((lo16 & 0xFF00u) << 8u);
    uint lo_b = (t & 0x000F000Fu) | ((t & 0x00F000F0u) << 4u);
    if (is5) {
        uint hi_b = ((hi_bits & 0x0Fu) * 0x00204081u) & 0x01010101u;
        return lo_b | ((hi_b ^ 0x01010101u) * 0xF0u);
    } else {
        uint th = (hi_bits & 0x0Fu) | ((hi_bits & 0xF0u) << 12u);
        uint hi_b = (th & 0x00030003u) | ((th & 0x000C000Cu) << 6u);
        uint b4 = (hi_b & 0x01010101u) << 4u;
        uint neg = ((hi_b & 0x02020202u) ^ 0x02020202u) * 0x70u;
        return lo_b | b4 | neg;
    }
}

uint kv_fp8x4_max_exp(uint pk) {
    uint e0 = (pk >> 3u) & 15u;
    uint e1 = (pk >> 11u) & 15u;
    uint e2 = (pk >> 19u) & 15u;
    uint e3 = (pk >> 27u) & 15u;
    return max(max(e0, e1), max(e2, e3));
}

uint kv_fp8_byte_to_i8(uint b, uint e_eff) {
    uint e = (b >> 3u) & 15u;
    uint m = b & 7u;
    uint e_nz = (e > 0u) ? e : 1u;
    uint sig  = (e > 0u) ? (8u | m) : m;
    uint sh   = e_eff - e_nz;
    uint mag  = ((sig << 3u) + ((1u << sh) >> 1u)) >> sh;
    int sv = ((b & 0x80u) != 0u) ? -int(mag) : int(mag);
    return uint(sv) & 0xFFu;
}

uint kv_fp8x4_to_i8x4(uint pk, uint e_eff) {
    return  kv_fp8_byte_to_i8(pk & 0xFFu, e_eff)
         | (kv_fp8_byte_to_i8((pk >> 8u) & 0xFFu, e_eff) << 8u)
         | (kv_fp8_byte_to_i8((pk >> 16u) & 0xFFu, e_eff) << 16u)
         | (kv_fp8_byte_to_i8((pk >> 24u) & 0xFFu, e_eff) << 24u);
}

float kv_exp_eff_to_scale(uint e_eff) {
    return uintBitsToFloat((e_eff + 114u) << 23u);
}

void kv_transpose_4x4_u8(uint r0, uint r1, uint r2, uint r3,
                         out uint c0, out uint c1, out uint c2, out uint c3) {
    c0 = (r0 & 0xFFu) | ((r1 & 0xFFu) << 8u) | ((r2 & 0xFFu) << 16u) | ((r3 & 0xFFu) << 24u);
    c1 = ((r0 >> 8u) & 0xFFu) | (((r1 >> 8u) & 0xFFu) << 8u) | (((r2 >> 8u) & 0xFFu) << 16u) | (((r3 >> 8u) & 0xFFu) << 24u);
    c2 = ((r0 >> 16u) & 0xFFu) | (((r1 >> 16u) & 0xFFu) << 8u) | (((r2 >> 16u) & 0xFFu) << 16u) | (((r3 >> 16u) & 0xFFu) << 24u);
    c3 = (r0 >> 24u) | ((r1 >> 24u) << 8u) | ((r2 >> 24u) << 16u) | ((r3 >> 24u) << 24u);
}

#ifdef SI_VK_KV_ELEM_LOADERS
float load_k_elem(uint base_w, uint d, float sc) {
    uint kdt = kv_k_dt(pc.kv_dtype);
    if (kdt == 0u) return uintBitsToFloat(K[base_w + d]);
    if (kdt == 1u) {
        vec2 h2 = unpackHalf2x16(K[base_w + (d >> 1u)]);
        return ((d & 1u) == 0u) ? h2.x : h2.y;
    }
    if (kdt == 2u) {
        int q = bitfieldExtract(int(K[base_w + 1u + (d >> 2u)]), int((d & 3u) * 8u), 8);
        return float(q) * sc;
    }
    if (kdt == 9u) {
        uint blk  = d >> 5u;
        uint sc_w = ((((pc.head_dim + 31u) >> 5u) * 2u) + 3u) >> 2u;
        vec2 h2   = unpackHalf2x16(K[base_w + (blk >> 1u)]);
        float bsc = ((blk & 1u) == 0u) ? h2.x : h2.y;
        int q     = bitfieldExtract(int(K[base_w + sc_w + (d >> 2u)]), int((d & 3u) * 8u), 8);
        return float(q) * bsc;
    }
    if (kdt == 5u) {
        uint blk  = d >> 4u;
        uint sc_w = (((pc.head_dim + 15u) >> 4u) + 3u) >> 2u;
        uint fp8  = (K[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint nib  = (K[base_w + 1u + sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        return fp4_e2m1_to_f32(nib) * (sc * fp8_e4m3_pos_to_f32(fp8));
    }
    if (kdt == 6u) {
        uint b = (K[base_w + 1u + (d >> 2u)] >> ((d & 3u) * 8u)) & 0xFFu;
        return fp8_e4m3_signed_to_f32(b) * sc;
    }
    if (kdt == 7u) {
        uint blk  = d >> 5u;
        uint sc_w = (((pc.head_dim + 31u) >> 5u) + 3u) >> 2u;
        uint ue   = (K[base_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint b    = (K[base_w + sc_w + (d >> 2u)] >> ((d & 3u) * 8u)) & 0xFFu;
        return fp8_e4m3_signed_to_f32(b) * kv_ue8m0_to_f32(ue);
    }
    if (kdt == 8u) {
        uint blk  = d >> 5u;
        uint sc_w = (((pc.head_dim + 31u) >> 5u) + 3u) >> 2u;
        uint ue   = (K[base_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint nib  = (K[base_w + sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        return fp4_e2m1_to_f32(nib) * kv_ue8m0_to_f32(ue);
    }
    uint nib = (K[base_w + 1u + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
    if (kdt == 3u) return (float(nib) - 7.5) * sc;
    uint lo_w = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
    uint hi2 = (K[base_w + 1u + lo_w + (d >> 4u)] >> ((d & 15u) * 2u)) & 0x03u;
    return (float(nib | (hi2 << 4u)) - 31.5) * sc;
}

float load_v_elem(uint base_w, uint d, float sc) {
    uint vdt = kv_v_dt(pc.kv_dtype);
    if (vdt == 0u) return uintBitsToFloat(V[base_w + d]);
    if (vdt == 1u) {
        vec2 h2 = unpackHalf2x16(V[base_w + (d >> 1u)]);
        return ((d & 1u) == 0u) ? h2.x : h2.y;
    }
    if (vdt == 2u) {
        int q = bitfieldExtract(int(V[base_w + 1u + (d >> 2u)]), int((d & 3u) * 8u), 8);
        return float(q) * sc;
    }
    if (vdt == 5u) {
        uint blk  = d >> 4u;
        uint sc_w = (((pc.head_dim + 15u) >> 4u) + 3u) >> 2u;
        uint fp8  = (V[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint nib  = (V[base_w + 1u + sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        return fp4_e2m1_to_f32(nib) * (sc * fp8_e4m3_pos_to_f32(fp8));
    }
    if (vdt == 11u) {
        uint blk  = d >> 4u;
        uint sc_w = (((pc.head_dim + 15u) >> 4u) + 3u) >> 2u;
        uint lo_w = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
        uint fp8  = (V[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint sh   = (d & 7u) * 4u;
        uint n0   = (V[base_w + 1u + sc_w + (d >> 3u)] >> sh) & 0x0Fu;
        uint n1   = (V[base_w + 1u + sc_w + lo_w + (d >> 3u)] >> sh) & 0x0Fu;
        int q0    = ((n0 & 8u) != 0u) ? -int(n0 & 7u) : int(n0 & 7u);
        int q1    = ((n1 & 8u) != 0u) ? -int(n1 & 7u) : int(n1 & 7u);
        return float(q0 * 15 + q1) * (sc * fp8_e4m3_pos_to_f32(fp8) * (1.0 / 15.0));
    }
    if (vdt == 13u) {
        uint blk  = d >> 4u;
        uint sc_w = (((pc.head_dim + 15u) >> 4u) + 3u) >> 2u;
        uint lo_w = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
        uint f0   = (V[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint f1   = (V[base_w + 1u + sc_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint sh   = (d & 7u) * 4u;
        uint n0   = (V[base_w + 1u + 2u * sc_w + (d >> 3u)] >> sh) & 0x0Fu;
        uint n1   = (V[base_w + 1u + 2u * sc_w + lo_w + (d >> 3u)] >> sh) & 0x0Fu;
        int q0    = ((n0 & 8u) != 0u) ? -int(n0 & 7u) : int(n0 & 7u);
        int q1    = ((n1 & 8u) != 0u) ? -int(n1 & 7u) : int(n1 & 7u);
        return sc * (fp8_e4m3_pos_to_f32(f0) * float(q0) + 0.0625 * fp8_e4m3_pos_to_f32(f1) * float(q1));
    }
    if (vdt == 9u) {
        uint blk  = d >> 5u;
        uint sc_w = ((((pc.head_dim + 31u) >> 5u) * 2u) + 3u) >> 2u;
        vec2 h2   = unpackHalf2x16(V[base_w + (blk >> 1u)]);
        float bsc = ((blk & 1u) == 0u) ? h2.x : h2.y;
        int q     = bitfieldExtract(int(V[base_w + sc_w + (d >> 2u)]), int((d & 3u) * 8u), 8);
        return float(q) * bsc;
    }
    if (vdt == 15u) {
        uint blk  = d >> 4u;
        uint sc_w = (((pc.head_dim + 15u) >> 4u) + 3u) >> 2u;
        uint f0   = (V[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint fz   = (V[base_w + 1u + sc_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint sh   = (d & 7u) * 4u;
        uint n0   = (V[base_w + 1u + 2u * sc_w + (d >> 3u)] >> sh) & 0x0Fu;
        int q0    = ((n0 & 8u) != 0u) ? -int(n0 & 7u) : int(n0 & 7u);
        return sc * (fp8_e4m3_pos_to_f32(f0) * float(q0) + 7.0 * fp8_e4m3_signed_to_f32(fz));
    }
    if (vdt == 17u || vdt == 18u) {
        uint blk  = d >> 4u;
        uint sc_w = (((pc.head_dim + 15u) >> 4u) + 3u) >> 2u;
        uint lo_w = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
        vec2 g2   = unpackHalf2x16(V[base_w]);
        float inv_lvl = (vdt == 17u) ? (1.0 / 32.0) : (1.0 / 64.0);
        float gs_step = g2.x * (inv_lvl * (1.0 / 255.0));
        float gz_step = g2.y * (1.0 / 127.0);
        uint su   = (V[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        int  zi   = bitfieldExtract(int(V[base_w + 1u + sc_w + (blk >> 2u)]), int((blk & 3u) * 8u), 8);
        float sc_b  = gs_step * float(su);
        float z_eff = gz_step * float(zi) + 0.5 * sc_b;
        uint lo4  = (V[base_w + 1u + 2u * sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        uint hi   = (vdt == 17u)
            ? ((V[base_w + 1u + 2u * sc_w + lo_w + (d >> 5u)] >> (d & 31u)) & 0x01u)
            : ((V[base_w + 1u + 2u * sc_w + lo_w + (d >> 4u)] >> ((d & 15u) * 2u)) & 0x03u);
        int half_q = (vdt == 17u) ? 16 : 32;
        int qi     = int(lo4 | (hi << 4u)) - half_q;
        return z_eff + float(qi) * sc_b;
    }
    if (vdt == 6u) {
        uint b = (V[base_w + 1u + (d >> 2u)] >> ((d & 3u) * 8u)) & 0xFFu;
        return fp8_e4m3_signed_to_f32(b) * sc;
    }
    if (vdt == 7u) {
        uint blk  = d >> 5u;
        uint sc_w = (((pc.head_dim + 31u) >> 5u) + 3u) >> 2u;
        uint ue   = (V[base_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint b    = (V[base_w + sc_w + (d >> 2u)] >> ((d & 3u) * 8u)) & 0xFFu;
        return fp8_e4m3_signed_to_f32(b) * kv_ue8m0_to_f32(ue);
    }
    if (vdt == 8u) {
        uint blk  = d >> 5u;
        uint sc_w = (((pc.head_dim + 31u) >> 5u) + 3u) >> 2u;
        uint ue   = (V[base_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint nib  = (V[base_w + sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        return fp4_e2m1_to_f32(nib) * kv_ue8m0_to_f32(ue);
    }
    uint nib = (V[base_w + 1u + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
    if (vdt == 3u) return (float(nib) - 7.5) * sc;
    uint lo_w = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
    uint hi2 = (V[base_w + 1u + lo_w + (d >> 4u)] >> ((d & 15u) * 2u)) & 0x03u;
    return (float(nib | (hi2 << 4u)) - 31.5) * sc;
}
#endif

#ifdef SI_VK_WG_REDUCE_HELPERS
shared float s_wg_red[32];
float wg_sum_f32(float v) {
    float s = subgroupAdd(v);
    if (gl_NumSubgroups == 1u) return s;
    if (gl_SubgroupInvocationID == 0u) s_wg_red[gl_SubgroupID] = s;
    barrier();
    float tot = 0.0;
    for (uint i = 0u; i < gl_NumSubgroups; ++i) tot += s_wg_red[i];
    barrier();
    return tot;
}
float wg_max_f32(float v) {
    float m = subgroupMax(v);
    if (gl_NumSubgroups == 1u) return m;
    if (gl_SubgroupInvocationID == 0u) s_wg_red[gl_SubgroupID] = m;
    barrier();
    float best = s_wg_red[0];
    for (uint i = 1u; i < gl_NumSubgroups; ++i) best = max(best, s_wg_red[i]);
    barrier();
    return best;
}
#endif

#ifdef SI_VK_KV_STORE_I8_NVFP4
shared float s_soar_num[32];
shared float s_soar_den[32];
shared uint  s_soar_w0[32];
shared uint  s_soar_w1[32];
shared float s_soar_score0;
shared uint  s_soar_pick1;
shared uint  s_fp8_1[32];
shared float s_i4_err[32];
shared uint  s_i4_cand[32];
shared uint  s_i4_sc[32];
shared uint  s_i4_zc[32];
shared uint  s_i4_lo[32];
shared uint  s_i4_hi[32];

int vk_f32_to_e0m3_s32(float x) {
    float r = clamp(roundEven(x), -7.0, 7.0);
    return int(r);
}
uint vk_s32_to_e0m3_nib(int q) {
    return (q < 0) ? (8u | uint(-q)) : (uint(q) & 7u);
}

void kv_nvfp4_soar_ls_block(uint d0, uint d1, float head_scale, float bam,
                            out uint out_sc, out uint out_w0, out uint out_w1,
                            out float out_snum, out float out_sden) {
    out_sc = 0u; out_w0 = 0u; out_w1 = 0u; out_snum = 0.0; out_sden = 0.0;
    if (head_scale <= 0.0 || bam <= 0.0) return;
    uint sc6  = f32_to_fp8_e4m3_pos(bam / (6.0 * head_scale));
    uint sc4  = f32_to_fp8_e4m3_pos(bam / (4.0 * head_scale));
    uint sc6c = (sc6 < 0x7Eu && head_scale * fp8_e4m3_pos_to_f32(sc6) * 6.0 < bam) ? (sc6 + 1u) : sc6;
    uint sc4c = (sc4 < 0x7Eu && head_scale * fp8_e4m3_pos_to_f32(sc4) * 4.0 < bam) ? (sc4 + 1u) : sc4;
    uint sc6m = (sc6 > 1u) ? (sc6 - 1u) : sc6;
    uint sc4m = (sc4 > 1u) ? (sc4 - 1u) : sc4;
    uint cands[6] = uint[6](sc6, sc6c, sc4, sc4c, sc6m, sc4m);
    uint blen = d1 - d0;
    float bx[16];
    for (uint i = 0u; i < blen; ++i) bx[i] = s_vec[d0 + i];
    float inv_hs = 1.0 / head_scale;
    uint best_sc = sc6, best_w0 = 0u, best_w1 = 0u;
    float best_loss = 3.402823466e+38, best_num = 0.0, best_den = 0.0;
    for (int ci = 0; ci < 6; ++ci) {
        uint c = cands[ci];
        if (c == 0u) continue;
        bool dup = false;
        for (int pj = 0; pj < ci; ++pj) if (cands[pj] == c) { dup = true; break; }
        if (dup) continue;
        float ec = head_scale * fp8_e4m3_pos_to_f32(c);
        float ic = (ec > 0.0) ? (1.0 / ec) : 0.0;
        uint cur_w0 = 0u, cur_w1 = 0u;
        float loss = 0.0, num = 0.0, den = 0.0;
        for (uint i = 0u; i < blen; ++i) {
            float x = bx[i];
            uint nb = f32_to_fp4_e2m1(x * ic);
            if (i < 8u) cur_w0 |= (nb & 0xFu) << (i * 4u);
            else        cur_w1 |= (nb & 0xFu) << ((i - 8u) * 4u);
            float cv = fp4_e2m1_to_f32(nb);
            float r = cv * ec - x;
            loss = fma(r, r, loss);
            num  = fma(x, cv, num);
            den  = fma(cv, cv, den);
        }
        if (loss < best_loss * 0.9999 || (loss <= best_loss * 1.0001 && c < best_sc)) {
            best_loss = loss; best_sc = c; best_w0 = cur_w0; best_w1 = cur_w1; best_num = num; best_den = den;
        }
        if (den > 0.0 && num > 0.0) {
            uint ls_c = f32_to_fp8_e4m3_pos((num / den) * inv_hs);
            if (ls_c > 0u && ls_c != c) {
                float els = head_scale * fp8_e4m3_pos_to_f32(ls_c);
                float de = els - ec;
                float loss_ls = fma(de, fma(de, den, 2.0 * fma(ec, den, -num)), loss);
                if (loss_ls < best_loss * 0.9999 || (loss_ls <= best_loss * 1.0001 && ls_c < best_sc)) {
                    best_loss = loss_ls; best_sc = ls_c; best_w0 = cur_w0; best_w1 = cur_w1; best_num = num; best_den = den;
                }
            }
        }
    }
    out_sc = best_sc;
    out_w0 = best_w0;
    out_w1 = best_w1;
    float sb = fp8_e4m3_pos_to_f32(best_sc);
    out_snum = sb * best_num;
    out_sden = (sb * sb) * best_den;
}

bool kv_store_i8_or_nvfp4(bool is_v, uint dst_base, uint tid, float amax) {
    bool use_x05 = (pc.kv_dtype == 5u) || ((pc.kv_dtype == 9u || pc.kv_dtype == 10u) && is_v);
    uint eff_dt = is_v ? kv_v_dt(pc.kv_dtype) : kv_k_dt(pc.kv_dtype);
    if (eff_dt == 17u || eff_dt == 18u) {
        bool is5    = (eff_dt == 17u);
        int  kHalf  = is5 ? 16 : 32;
        float f_lvl = is5 ? 32.0 : 64.0;
        float inv_l = is5 ? (1.0 / 32.0) : (1.0 / 64.0);
        uint n_blks = (pc.head_dim + 15u) >> 4u;
        uint sc_w   = (n_blks + 3u) >> 2u;
        uint lo_w   = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
        uint hi_w   = is5 ? ((((pc.head_dim + 7u) >> 3u) + 3u) >> 2u)
                          : ((((pc.head_dim + 3u) >> 2u) + 3u) >> 2u);
        float my_sc = 0.0;
        float my_zf = 0.0;
        if (tid < n_blks) {
            uint d0 = tid << 4u;
            uint d1 = min(d0 + 16u, pc.head_dim);
            uint blen = d1 - d0;
            float bx[16];
            float vmin = s_vec[d0], vmax = s_vec[d0], x_sum = 0.0;
            for (uint i = 0u; i < 16u; ++i) {
                float v = (i < blen) ? s_vec[d0 + i] : 0.0;
                bx[i] = v;
                if (i < blen) {
                    vmin = min(vmin, v);
                    vmax = max(vmax, v);
                    x_sum += v;
                }
            }
            float inv_blen = (blen == 16u) ? 0.0625 : (1.0 / float(blen));
            float x_mean = x_sum * inv_blen;
            my_zf = 0.5 * (vmin + vmax);
            if (vmax > vmin) {
                my_sc = (vmax - vmin) * inv_l;
                for (int it = 0; it < 4; ++it) {
                    float inv = (my_sc > 1.0e-30) ? (1.0 / my_sc) : 0.0;
                    float q_sum = 0.0, qq_sum = 0.0, xq_sum = 0.0;
                    for (uint i = 0u; i < 16u; ++i) {
                        if (i < blen) {
                            int qi = clamp(int(floor((bx[i] - my_zf) * inv)), -kHalf, kHalf - 1);
                            float fq = float(qi) + 0.5;
                            q_sum += fq;
                            qq_sum += fq * fq;
                            xq_sum += bx[i] * fq;
                        }
                    }
                    float q_mean = q_sum / float(blen);
                    float var_q = qq_sum - q_sum * q_mean;
                    if (var_q > 1.0e-6) {
                        float inv_vq = 1.0 / var_q; inv_vq = fma(fma(-var_q, inv_vq, 1.0), inv_vq, inv_vq); float sc_new = (xq_sum - x_sum * q_mean) * inv_vq;
                        if (sc_new > 1.0e-30) {
                            my_sc = sc_new;
                            my_zf = x_mean - my_sc * q_mean;
                        }
                    }
                }
            }
            s_soar_num[tid] = my_sc;
            s_soar_den[tid] = my_zf;
        }
        float gs_max = wg_max_f32((tid < n_blks) ? my_sc : 0.0);
        float gz_max = wg_max_f32((tid < n_blks) ? abs(my_zf) : 0.0);
        uint gs_h = f32_to_f16_rne(gs_max * f_lvl);
        uint gz_h = f32_to_f16_rne(gz_max);
        uint hdr  = (gs_h & 0xFFFFu) | ((gz_h & 0xFFFFu) << 16u);
        if (tid == 0u) write_dst(is_v, dst_base, hdr);
        vec2 g2 = unpackHalf2x16(hdr);
        float gs_f = g2.x * inv_l;
        float gz_f = g2.y;
        float inv_gs = (gs_f > 0.0) ? (255.0 / gs_f) : 0.0;
        float inv_gz = (gz_f > 0.0) ? (127.0 / gz_f) : 0.0;
        if (tid < n_blks) {
            uint d0 = tid << 4u;
            uint d1 = min(d0 + 16u, pc.head_dim);
            uint blen = d1 - d0;
            int su_i = (gs_f > 0.0) ? clamp(int(roundEven(s_soar_num[tid] * inv_gs)), 0, 255) : 0;
            float sc_q = gs_f * (float(su_i) * (1.0 / 255.0));
            float inv_q = (sc_q > 1.0e-30) ? (1.0 / sc_q) : 0.0;
            float zf_adj = s_soar_den[tid];
            if (sc_q > 1.0e-30 && gz_f > 0.0) {
                float x_sum_r = 0.0, q_sum_r = 0.0;
                for (uint i = 0u; i < 16u; ++i) {
                    if (i < blen) {
                        float xv = s_vec[d0 + i];
                        int qi = clamp(int(floor((xv - zf_adj) * inv_q)), -kHalf, kHalf - 1);
                        x_sum_r += xv;
                        q_sum_r += float(qi) + 0.5;
                    }
                }
                zf_adj = (x_sum_r - sc_q * q_sum_r) * ((blen == 16u) ? 0.0625 : (1.0 / float(blen)));
            }
            int zi_i = (gz_f > 0.0) ? clamp(int(roundEven(zf_adj * inv_gz)), -127, 127) : 0;
            s_soar_w0[tid] = uint(su_i) & 0xFFu;
            s_soar_w1[tid] = uint(zi_i) & 0xFFu;
            float zf_q = gz_f * (float(zi_i) * (1.0 / 127.0));
            uint lo_a = 0u, lo_b = 0u, hi_v = 0u;
            for (uint i = 0u; i < 16u; ++i) {
                uint u = 0u;
                if (i < blen) {
                    int qi = (sc_q > 1.0e-30)
                        ? clamp(int(floor((s_vec[d0 + i] - zf_q) * inv_q)), -kHalf, kHalf - 1) : 0;
                    u = uint(qi + kHalf);
                }
                if (i < 8u) lo_a |= (u & 0x0Fu) << (i * 4u);
                else        lo_b |= (u & 0x0Fu) << ((i - 8u) * 4u);
                if (is5) hi_v |= ((u >> 4u) & 0x01u) << i;
                else     hi_v |= ((u >> 4u) & 0x03u) << (i * 2u);
            }
            uint lo_off = dst_base + 1u + 2u * sc_w;
            write_dst(is_v, lo_off + tid * 2u, lo_a);
            if (tid * 2u + 1u < lo_w) write_dst(is_v, lo_off + tid * 2u + 1u, lo_b);
            if (!is5) {
                write_dst(is_v, lo_off + lo_w + tid, hi_v);
            } else {
                s_fp8_1[tid] = hi_v & 0xFFFFu;
            }
        }
        barrier();
        if (tid < sc_w) {
            uint pk0 = 0u, pk1 = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                uint b = tid * 4u + k;
                if (b < n_blks) {
                    pk0 |= s_soar_w0[b] << (k * 8u);
                    pk1 |= s_soar_w1[b] << (k * 8u);
                }
            }
            write_dst(is_v, dst_base + 1u + tid,        pk0);
            write_dst(is_v, dst_base + 1u + sc_w + tid, pk1);
        }
        if (is5) {
            uint hi_off = dst_base + 1u + 2u * sc_w + lo_w;
            for (uint w = tid; w < hi_w; w += 32u) {
                uint b0 = w * 2u;
                uint v0 = (b0 < n_blks) ? s_fp8_1[b0] : 0u;
                uint v1 = (b0 + 1u < n_blks) ? s_fp8_1[b0 + 1u] : 0u;
                write_dst(is_v, hi_off + w, v0 | (v1 << 16u));
            }
        }
        return true;
    }
    if (eff_dt == 15u) {
        uint n_blks = (pc.head_dim + 15u) >> 4u;
        uint sc_w   = (n_blks + 3u) >> 2u;
        uint dat_w  = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
        uint tot_w  = 1u + 2u * sc_w + dat_w;
        if (!(amax > 0.0)) {
            for (uint w = tid; w < tot_w; w += 32u) write_dst(is_v, dst_base + w, 0u);
            return true;
        }
        float g = amax * (1.0 / (448.0 * 7.0));
        float inv_g = 1.0 / g;
        inv_g = inv_g * fma(-g, inv_g, 2.0);
        float inv_7g = inv_g * (1.0 / 7.0);
        if (tid == 0u) write_dst(is_v, dst_base, floatBitsToUint(g));
        // Parallelize the 12 (zi x dd) SOAR-LS candidates across all 32 WG threads (4x faster at HD<=128, 2x at HD=256!)
        uint tpb = (n_blks <= 8u) ? 4u : ((n_blks <= 16u) ? 2u : 1u);
        uint blk = tid / tpb;
        uint sub = tid - blk * tpb;
        float best_err = 3.402823466e+38;
        uint  best_cand = 999u;
        uint  best_sc = 1u, best_zc = 0u;
        uint  bp_lo = 0u, bp_hi = 0u;
        bool  const_blk = true;
        uint  blen = 0u;
        float f_blen = 16.0, inv_blen = 0.0625, x_sum = 0.0, x_mean = 0.0;
        float bx[16];
        if (blk < n_blks) {
            uint d0 = blk << 4u;
            uint d1 = min(d0 + 16u, pc.head_dim);
            blen = d1 - d0;
            f_blen = float(blen);
            inv_blen = (blen == 16u) ? 0.0625 : (1.0 / f_blen);
            float vmin = s_vec[d0], vmax = s_vec[d0];
            for (uint i = 0u; i < 16u; ++i) {
                float v = (i < blen) ? s_vec[d0 + i] : 0.0;
                bx[i] = v;
                if (i < blen) {
                    vmin = min(vmin, v);
                    vmax = max(vmax, v);
                    x_sum += v;
                }
            }
            x_mean = x_sum * inv_blen;
            float mid = 0.5 * (vmin + vmax);
            if (!(vmax > vmin)) {
                if (sub == 0u) {
                    best_err = 0.0; best_cand = 0u;
                    best_sc = 0u;
                    best_zc = f32_to_fp8_e4m3_signed(mid * inv_7g);
                }
            } else {
                const_blk = false;
                float z_inits[3] = float[3](0.0, mid, x_mean);
                for (uint cand = sub; cand < 12u; cand += tpb) {
                    uint zi = cand >> 2u;
                    int  dd = int(cand & 3u) - 1;
                    uint zc0 = (zi == 0u) ? 0u : f32_to_fp8_e4m3_signed(z_inits[zi] * inv_7g);
                    float zf0 = (zi == 0u) ? 0.0 : (g * 7.0 * fp8_e4m3_signed_to_f32(zc0));
                    float bmax = 0.0;
                    for (uint i = 0u; i < 16u; ++i) {
                        if (i < blen) bmax = max(bmax, abs(bx[i] - zf0));
                    }
                    if (!(bmax > 0.0)) continue;
                    int base = int(f32_to_fp8_e4m3_pos(bmax * inv_7g));
                    uint ci = uint(clamp(base + dd, 1, 0x7E));
                    float sc = g * fp8_e4m3_pos_to_f32(ci);
                    float inv = 1.0 / sc;
                    inv = inv * fma(-sc, inv, 2.0);
                    uint p_lo = 0u, p_hi = 0u;
                    float q_sum = 0.0, qq_sum = 0.0, xq_sum = 0.0;
                    float loss = 0.0, e_sum = 0.0, eq_sum = 0.0;
                    for (uint i = 0u; i < 16u; ++i) {
                        if (i < blen) {
                            float x = bx[i];
                            int q = clamp(int(roundEven((x - zf0) * inv)), -7, 7);
                            uint nb = (q < 0) ? (8u | uint(-q)) : (uint(q) & 7u);
                            if (i < 8u) p_lo |= (nb << (i * 4u));
                            else        p_hi |= (nb << ((i - 8u) * 4u));
                            float fq = float(q);
                            q_sum  += fq;
                            qq_sum  = fma(fq, fq, qq_sum);
                            xq_sum  = fma(x, fq, xq_sum);
                            float e = x - fma(sc, fq, zf0);
                            loss    = fma(e, e, loss);
                            e_sum  += e;
                            eq_sum  = fma(e, fq, eq_sum);
                        }
                    }
                    if (loss < best_err) {
                        best_err = loss; best_cand = cand * 2u; best_sc = ci; best_zc = zc0;
                        bp_lo = p_lo; bp_hi = p_hi;
                    }
                    float q_mean = q_sum * inv_blen;
                    float var_q = qq_sum - q_sum * q_mean;
                    if (var_q > 1.0e-6) {
                        float inv_vq = 1.0 / var_q;
                        inv_vq = inv_vq * fma(-var_q, inv_vq, 2.0);
                        float sc_star = (xq_sum - x_sum * q_mean) * inv_vq;
                        if (sc_star > 0.0) {
                            uint ls_sc = uint(clamp(int(f32_to_fp8_e4m3_pos(sc_star * inv_g)), 1, 0x7E));
                            float lsc = g * fp8_e4m3_pos_to_f32(ls_sc);
                            float z_star = x_mean - lsc * q_mean;
                            uint ls_zc = f32_to_fp8_e4m3_signed(z_star * inv_7g);
                            float lzf = g * 7.0 * fp8_e4m3_signed_to_f32(ls_zc);
                            float ds = lsc - sc;
                            float dz = lzf - zf0;
                            float err_ls = loss
                                + ds * fma(ds, qq_sum, 2.0 * fma(dz, q_sum, -eq_sum))
                                + dz * fma(f_blen, dz, -2.0 * e_sum);
                            if (err_ls < best_err) {
                                best_err = err_ls; best_cand = cand * 2u + 1u; best_sc = ls_sc; best_zc = ls_zc;
                                bp_lo = p_lo; bp_hi = p_hi;
                            }
                        }
                    }
                }
            }
        }
        s_i4_err[tid]  = best_err;
        s_i4_cand[tid] = best_cand;
        s_i4_sc[tid]   = best_sc;
        s_i4_zc[tid]   = best_zc;
        s_i4_lo[tid]   = bp_lo;
        s_i4_hi[tid]   = bp_hi;
        barrier();
        if (blk < n_blks && sub == 0u) {
            for (uint s = 1u; s < tpb; ++s) {
                uint o = tid + s;
                float oe = s_i4_err[o];
                uint  oc = s_i4_cand[o];
                if (oe < best_err || (oe == best_err && oc < best_cand)) {
                    best_err = oe; best_cand = oc;
                    best_sc = s_i4_sc[o]; best_zc = s_i4_zc[o];
                    bp_lo = s_i4_lo[o]; bp_hi = s_i4_hi[o];
                }
            }
            s_i4_err[tid]  = best_err;
            s_i4_cand[tid] = best_cand;
            s_i4_sc[tid]   = best_sc;
            s_i4_zc[tid]   = best_zc;
            s_i4_lo[tid]   = bp_lo;
            s_i4_hi[tid]   = bp_hi;
        }
        barrier();
        // Post-winner coordinate-descent + parallel 3x3 FP8 (sc, zc) neighbor polish across tpb threads
        if (blk < n_blks && !const_blk) {
            uint base_t = blk * tpb;
            uint w_sc = s_i4_sc[base_t];
            uint w_zc = s_i4_zc[base_t];
            best_err  = s_i4_err[base_t];
            best_cand = s_i4_cand[base_t];
            best_sc   = w_sc;
            best_zc   = w_zc;
            bp_lo     = s_i4_lo[base_t];
            bp_hi     = s_i4_hi[base_t];
            uint zs = w_zc & 0x80u;
            int zm0 = int(w_zc & 0x7Fu);
            const int kDs[8] = int[8](-1, -1, -1,  0,  0,  1,  1,  1);
            const int kDz[8] = int[8](-1,  0,  1, -1,  1, -1,  0,  1);
            for (uint nb = sub; nb < 9u; nb += tpb) {
                uint ci = w_sc;
                uint zc = w_zc;
                bool ok = true;
                if (nb > 0u) {
                    ci = uint(clamp(int(w_sc) + kDs[nb - 1u], 1, 0x7E));
                    int zm = zm0 + kDz[nb - 1u];
                    if (zm < 0 || zm > 0x7E) ok = false;
                    else zc = zs | uint(zm);
                }
                if (!ok) continue;
                float sc = g * fp8_e4m3_pos_to_f32(ci);
                float zf = g * 7.0 * fp8_e4m3_signed_to_f32(zc);
                float inv = 1.0 / sc;
                inv = inv * fma(-sc, inv, 2.0);
                uint p_lo = 0u, p_hi = 0u;
                float q_sum = 0.0, qq_sum = 0.0, xq_sum = 0.0, err = 0.0;
                for (uint i = 0u; i < 16u; ++i) {
                    if (i < blen) {
                        float x = bx[i];
                        int q = clamp(int(roundEven((x - zf) * inv)), -7, 7);
                        uint nib = (q < 0) ? (8u | uint(-q)) : (uint(q) & 7u);
                        if (i < 8u) p_lo |= (nib << (i * 4u));
                        else        p_hi |= (nib << ((i - 8u) * 4u));
                        float fq = float(q);
                        q_sum += fq;
                        qq_sum = fma(fq, fq, qq_sum);
                        xq_sum = fma(x, fq, xq_sum);
                        float e = x - fma(sc, fq, zf);
                        err = fma(e, e, err);
                    }
                }
                if (err < best_err) {
                    best_err = err; best_cand = 100u + nb * 2u; best_sc = ci; best_zc = zc;
                    bp_lo = p_lo; bp_hi = p_hi;
                }
                if (nb == 0u) {
                    float q_mean = q_sum * inv_blen;
                    float var_q = qq_sum - q_sum * q_mean;
                    if (var_q > 1.0e-6) {
                        float inv_vq = 1.0 / var_q;
                        inv_vq = inv_vq * fma(-var_q, inv_vq, 2.0);
                        float sc_star = (xq_sum - x_sum * q_mean) * inv_vq;
                        if (sc_star > 0.0) {
                            uint ls_sc = uint(clamp(int(f32_to_fp8_e4m3_pos(sc_star * inv_g)), 1, 0x7E));
                            float lsc = g * fp8_e4m3_pos_to_f32(ls_sc);
                            uint ls_zc = f32_to_fp8_e4m3_signed((x_mean - lsc * q_mean) * inv_7g);
                            float lzf = g * 7.0 * fp8_e4m3_signed_to_f32(ls_zc);
                            float linv = 1.0 / lsc;
                            linv = linv * fma(-lsc, linv, 2.0);
                            uint q2_lo = 0u, q2_hi = 0u;
                            float err2 = 0.0;
                            for (uint i = 0u; i < 16u; ++i) {
                                if (i < blen) {
                                    float x = bx[i];
                                    int q = clamp(int(roundEven((x - lzf) * linv)), -7, 7);
                                    uint nib = (q < 0) ? (8u | uint(-q)) : (uint(q) & 7u);
                                    if (i < 8u) q2_lo |= (nib << (i * 4u));
                                    else        q2_hi |= (nib << ((i - 8u) * 4u));
                                    float e = x - fma(lsc, float(q), lzf);
                                    err2 = fma(e, e, err2);
                                }
                            }
                            if (err2 < best_err) {
                                best_err = err2; best_cand = 101u; best_sc = ls_sc; best_zc = ls_zc;
                                bp_lo = q2_lo; bp_hi = q2_hi;
                            }
                        }
                    }
                }
            }
            s_i4_err[tid]  = best_err;
            s_i4_cand[tid] = best_cand;
            s_i4_sc[tid]   = best_sc;
            s_i4_zc[tid]   = best_zc;
            s_i4_lo[tid]   = bp_lo;
            s_i4_hi[tid]   = bp_hi;
        }
        barrier();
        if (blk < n_blks && sub == 0u) {
            if (!const_blk) {
                for (uint s = 1u; s < tpb; ++s) {
                    uint o = tid + s;
                    float oe = s_i4_err[o];
                    uint  oc = s_i4_cand[o];
                    if (oe < best_err || (oe == best_err && oc < best_cand)) {
                        best_err = oe; best_cand = oc;
                        best_sc = s_i4_sc[o]; best_zc = s_i4_zc[o];
                        bp_lo = s_i4_lo[o]; bp_hi = s_i4_hi[o];
                    }
                }
            }
            s_fp8[blk]   = best_sc;
            s_fp8_1[blk] = best_zc;
            uint p_off = dst_base + 1u + 2u * sc_w;
            write_dst(is_v, p_off + blk * 2u, bp_lo);
            if (blk * 2u + 1u < dat_w) write_dst(is_v, p_off + blk * 2u + 1u, bp_hi);
        }
        barrier();
        if (tid < sc_w) {
            uint pk0 = 0u, pk1 = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                uint b = tid * 4u + k;
                if (b < n_blks) {
                    pk0 |= (s_fp8[b]   & 0xFFu) << (k * 8u);
                    pk1 |= (s_fp8_1[b] & 0xFFu) << (k * 8u);
                }
            }
            write_dst(is_v, dst_base + 1u + tid,        pk0);
            write_dst(is_v, dst_base + 1u + sc_w + tid, pk1);
        }
        return true;
    }
    if (eff_dt == 11u) {
        uint n_blks = (pc.head_dim + 15u) >> 4u;
        uint sc_w   = (n_blks + 3u) >> 2u;
        uint dat_w  = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
        uint tot_w  = 1u + sc_w + 2u * dat_w;
        if (!(amax > 0.0)) {
            for (uint w = tid; w < tot_w; w += 32u) write_dst(is_v, dst_base + w, 0u);
            return true;
        }
        float g = amax / (448.0 * (112.0 / 15.0));
        float inv_g = 1.0 / g;
        if (tid == 0u) write_dst(is_v, dst_base, floatBitsToUint(g));
        if (tid < n_blks) {
            uint d0 = tid << 4u;
            uint d1 = min(d0 + 16u, pc.head_dim);
            uint blen = d1 - d0;
            float bmax = 0.0;
            float bx[16];
            for (uint i = 0u; i < 16u; ++i) {
                float v = (i < blen) ? s_vec[d0 + i] : 0.0;
                bx[i] = v;
                bmax = max(bmax, abs(v));
            }
            uint best_sc = 0u;
            uint bp0_lo = 0u, bp0_hi = 0u, bp1_lo = 0u, bp1_hi = 0u;
            if (bmax > 0.0) {
                int base = int(f32_to_fp8_e4m3_pos((bmax * inv_g) / (112.0 / 15.0)));
                float best_err = 3.402823466e+38;
                best_sc = uint(clamp(base, 1, 0x7E));
                for (int dd = 0; dd <= 3; ++dd) {
                    uint ci = uint(clamp(base + dd, 1, 0x7E));
                    float sc = g * fp8_e4m3_pos_to_f32(ci);
                    float inv = 1.0 / sc;
                    uint p0_lo = 0u, p0_hi = 0u, p1_lo = 0u, p1_hi = 0u;
                    float loss = 0.0, num = 0.0, den = 0.0;
                    for (uint i = 0u; i < 16u; ++i) {
                        if (i < blen) {
                            float x = bx[i];
                            float u = x * inv;
                            int q0 = vk_f32_to_e0m3_s32(u);
                            int q1 = vk_f32_to_e0m3_s32((u - float(q0)) * 15.0);
                            uint n0 = vk_s32_to_e0m3_nib(q0);
                            uint n1 = vk_s32_to_e0m3_nib(q1);
                            if (i < 8u) { p0_lo |= (n0 << (i * 4u)); p1_lo |= (n1 << (i * 4u)); }
                            else        { p0_hi |= (n0 << ((i - 8u) * 4u)); p1_hi |= (n1 << ((i - 8u) * 4u)); }
                            float qt = float(q0) + (1.0 / 15.0) * float(q1);
                            float e = x - sc * qt;
                            loss = fma(e, e, loss);
                            num  = fma(x, qt, num);
                            den  = fma(qt, qt, den);
                        }
                    }
                    if (!(den > 0.0)) continue;
                    if (loss < best_err) {
                        best_err = loss; best_sc = ci;
                        bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                    }
                    if (num > 0.0) {
                        uint ls = f32_to_fp8_e4m3_pos((num / den) * inv_g);
                        if (ls > 0u && ls != ci) {
                            float lsc = g * fp8_e4m3_pos_to_f32(ls);
                            float de = lsc - sc;
                            float err_ls = loss + de * (de * den + 2.0 * (sc * den - num));
                            if (err_ls < best_err) {
                                best_err = err_ls; best_sc = ls;
                                bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                            }
                        }
                    }
                }
            }
            s_fp8[tid] = best_sc;
            uint w0 = tid << 1u;
            if (w0 < dat_w)      { write_dst(is_v, dst_base + 1u + sc_w + w0, bp0_lo); write_dst(is_v, dst_base + 1u + sc_w + dat_w + w0, bp1_lo); }
            if (w0 + 1u < dat_w) { write_dst(is_v, dst_base + 1u + sc_w + w0 + 1u, bp0_hi); write_dst(is_v, dst_base + 1u + sc_w + dat_w + w0 + 1u, bp1_hi); }
        }
        barrier();
        for (uint w = tid; w < sc_w; w += 32u) {
            uint pk = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                uint b = (w << 2u) + k;
                if (b < n_blks) pk |= (s_fp8[b] & 0xFFu) << (k * 8u);
            }
            write_dst(is_v, dst_base + 1u + w, pk);
        }
        return true;
    }
    if (eff_dt == 13u) {
        uint n_blks = (pc.head_dim + 15u) >> 4u;
        uint sc_w   = (n_blks + 3u) >> 2u;
        uint dat_w  = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
        uint tot_w  = 1u + 2u * sc_w + 2u * dat_w;
        if (!(amax > 0.0)) {
            for (uint w = tid; w < tot_w; w += 32u) write_dst(is_v, dst_base + w, 0u);
            return true;
        }
        float g = amax / (448.0 * 7.0);
        float inv_g = 1.0 / g;
        if (tid == 0u) write_dst(is_v, dst_base, floatBitsToUint(g));
        if (tid < n_blks) {
            uint d0 = tid << 4u;
            uint d1 = min(d0 + 16u, pc.head_dim);
            uint blen = d1 - d0;
            float bmax = 0.0;
            float bx[16];
            for (uint i = 0u; i < 16u; ++i) {
                float v = (i < blen) ? s_vec[d0 + i] : 0.0;
                bx[i] = v;
                bmax = max(bmax, abs(v));
            }
            uint best_s0 = 0u, best_s1 = 0u;
            uint bp0_lo = 0u, bp0_hi = 0u, bp1_lo = 0u, bp1_hi = 0u;
            if (bmax > 0.0) {
                int base0 = int(f32_to_fp8_e4m3_pos((bmax * inv_g) / 7.0));
                float best_err = 3.402823466e+38;
                best_s0 = uint(clamp(base0, 1, 0x7E));
                int kD0[4] = int[4](-1, 0, 1, 2);
                int kD1[2] = int[2](0, 2);
                for (int k0 = 0; k0 < 4; ++k0) {
                    uint ci0 = uint(clamp(base0 + kD0[k0], 1, 0x7E));
                    float sc0 = g * fp8_e4m3_pos_to_f32(ci0);
                    float inv0 = 1.0 / sc0;
                    uint p0_lo = 0u, p0_hi = 0u;
                    float r1[16];
                    float r1_max = 0.0;
                    for (uint i = 0u; i < 16u; ++i) {
                        if (i < blen) {
                            int q0 = vk_f32_to_e0m3_s32(bx[i] * inv0);
                            uint n0 = vk_s32_to_e0m3_nib(q0);
                            if (i < 8u) p0_lo |= (n0 << (i * 4u));
                            else        p0_hi |= (n0 << ((i - 8u) * 4u));
                            float rv = bx[i] - float(q0) * sc0;
                            r1[i] = rv;
                            r1_max = max(r1_max, abs(rv));
                        } else {
                            r1[i] = 0.0;
                        }
                    }
                    if (!(r1_max > 0.0)) {
                        best_err = 0.0; best_s0 = ci0; best_s1 = 0u;
                        bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = 0u; bp1_hi = 0u;
                        break;
                    }
                    int base1 = int(f32_to_fp8_e4m3_pos((r1_max * 16.0 * inv_g) / 7.0));
                    for (int k1 = 0; k1 < 2; ++k1) {
                        uint ci1 = uint(clamp(base1 + kD1[k1], 1, 0x7E));
                        float sc1 = g * fp8_e4m3_pos_to_f32(ci1) * 0.0625;
                        float inv1 = 1.0 / sc1;
                        uint p1_lo = 0u, p1_hi = 0u;
                        float loss = 0.0, num = 0.0, den = 0.0;
                        for (uint i = 0u; i < 16u; ++i) {
                            if (i < blen) {
                                int q1 = vk_f32_to_e0m3_s32(r1[i] * inv1);
                                uint n1 = vk_s32_to_e0m3_nib(q1);
                                if (i < 8u) p1_lo |= (n1 << (i * 4u));
                                else        p1_hi |= (n1 << ((i - 8u) * 4u));
                                float fq1 = float(q1);
                                float e = r1[i] - sc1 * fq1;
                                loss = fma(e, e, loss);
                                num  = fma(r1[i], fq1, num);
                                den  = fma(fq1, fq1, den);
                            }
                        }
                        if (!(den > 0.0)) continue;
                        if (loss < best_err) {
                            best_err = loss; best_s0 = ci0; best_s1 = ci1;
                            bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                        }
                        if (num > 0.0) {
                            uint ls1 = f32_to_fp8_e4m3_pos((num / den) * 16.0 * inv_g);
                            if (ls1 > 0u && ls1 != ci1) {
                                float lsc1 = g * fp8_e4m3_pos_to_f32(ls1) * 0.0625;
                                float de = lsc1 - sc1;
                                float err_ls = loss + de * (de * den + 2.0 * (sc1 * den - num));
                                if (err_ls < best_err) {
                                    best_err = err_ls; best_s0 = ci0; best_s1 = ls1;
                                    bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                                }
                            }
                        }
                    }
                }
            }
            s_fp8[tid] = best_s0;
            s_fp8_1[tid] = best_s1;
            uint w0 = tid << 1u;
            uint p0_base = 1u + 2u * sc_w;
            if (w0 < dat_w)      { write_dst(is_v, dst_base + p0_base + w0, bp0_lo); write_dst(is_v, dst_base + p0_base + dat_w + w0, bp1_lo); }
            if (w0 + 1u < dat_w) { write_dst(is_v, dst_base + p0_base + w0 + 1u, bp0_hi); write_dst(is_v, dst_base + p0_base + dat_w + w0 + 1u, bp1_hi); }
        }
        barrier();
        for (uint w = tid; w < sc_w; w += 32u) {
            uint pk0 = 0u, pk1 = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                uint b = (w << 2u) + k;
                if (b < n_blks) {
                    pk0 |= (s_fp8[b] & 0xFFu) << (k * 8u);
                    pk1 |= (s_fp8_1[b] & 0xFFu) << (k * 8u);
                }
            }
            write_dst(is_v, dst_base + 1u + w, pk0);
            write_dst(is_v, dst_base + 1u + sc_w + w, pk1);
        }
        return true;
    }
    if (eff_dt == 9u) {
        // Planar FP16-per-32 Q8_0 key layout: [n_blk32 x uint16 FP16 scales (4B-aligned)][head_dim x int8]
        uint n_blks = (pc.head_dim + 31u) >> 5u;
        uint sc_w   = ((n_blks * 2u) + 3u) >> 2u;
        if (tid < n_blks) {
            uint d0 = tid << 5u;
            uint d1 = min(d0 + 32u, pc.head_dim);
            float bam = 0.0;
            for (uint d = d0; d < d1; ++d) bam = max(bam, abs(s_vec[d]));
            uint sc_h = pack_f16_rne(vec2(bam / 127.0, 0.0)) & 0xFFFFu;
            if (pc.kv_dtype >= 15u && pc.kv_dtype <= 20u) {
                float sc0 = unpackHalf2x16(sc_h).x;
                if (sc0 > 0.0) {
                    float inv0 = 1.0 / sc0;
                    float qq = 0.0, xq = 0.0;
                    for (uint d = d0; d < d1; ++d) {
                        float xv = s_vec[d];
                        float fq = float(clamp(int(roundEven(xv * inv0)), -127, 127));
                        qq = fma(fq, fq, qq);
                        xq = fma(xv, fq, xq);
                    }
                    if (qq > 0.0 && xq > 0.0) {
                        uint ls_h = pack_f16_rne(vec2(xq / qq, 0.0)) & 0xFFFFu;
                        float sc_ls = unpackHalf2x16(ls_h).x;
                        if (sc_ls > 0.0 && ls_h != sc_h && bam <= 127.5 * sc_ls) {
                            float inv_ls = 1.0 / sc_ls;
                            float err0 = 0.0, err1 = 0.0;
                            for (uint d = d0; d < d1; ++d) {
                                float xv = s_vec[d];
                                float q0 = float(clamp(int(roundEven(xv * inv0)), -127, 127));
                                float q1 = float(clamp(int(roundEven(xv * inv_ls)), -127, 127));
                                float e0 = xv - sc0 * q0;
                                float e1 = xv - sc_ls * q1;
                                err0 = fma(e0, e0, err0);
                                err1 = fma(e1, e1, err1);
                            }
                            if (err1 < err0) sc_h = ls_h;
                        }
                    }
                }
            }
            s_fp8[tid] = sc_h;
        }
        barrier();
        for (uint w = tid; w < sc_w; w += 32u) {
            uint b0 = w << 1u;
            uint lo = (b0 < n_blks) ? (s_fp8[b0] & 0xFFFFu) : 0u;
            uint hi = (b0 + 1u < n_blks) ? (s_fp8[b0 + 1u] & 0xFFFFu) : 0u;
            write_dst(is_v, dst_base + w, lo | (hi << 16u));
        }
        uint n_words = (pc.head_dim + 3u) >> 2u;
        for (uint w = tid; w < n_words; w += 32u) {
            uint d_base = w << 2u;
            uint b = d_base >> 5u;
            float sc_f = (b < n_blks) ? unpackHalf2x16(s_fp8[b]).x : 0.0;
            float inv = (sc_f > 0.0) ? (1.0 / sc_f) : 0.0;
            uint pk = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                uint d = d_base + k;
                int q = (d < pc.head_dim) ? clamp(int(roundEven(s_vec[d] * inv)), -127, 127) : 0;
                pk |= (uint(q) & 0xFFu) << (k * 8u);
            }
            write_dst(is_v, dst_base + sc_w + w, pk);
        }
        return true;
    }
    if (eff_dt == 2u) {
        float scale = amax / 127.0;
        float inv = (scale > 0.0) ? (1.0 / scale) : 0.0;
        if (tid == 0u) write_dst(is_v, dst_base, floatBitsToUint(scale));
        uint n_words = (pc.head_dim + 3u) >> 2u;
        for (uint w = tid; w < n_words; w += 32u) {
            uint pk = 0u;
            for (uint b = 0u; b < 4u; ++b) {
                uint d = (w << 2u) + b;
                int q = (d < pc.head_dim) ? clamp(int(round(s_vec[d] * inv)), -127, 127) : 0;
                pk |= (uint(q) & 0xFFu) << (b * 8u);
            }
            write_dst(is_v, dst_base + 1u + w, pk);
        }
        return true;
    }
    if (eff_dt == 5u) {
        float head_scale = (amax > 0.0) ? (amax / (6.0 * 448.0)) : 0.0;
        if (tid == 0u) write_dst(is_v, dst_base, floatBitsToUint(head_scale));
        uint n_blks = (pc.head_dim + 15u) >> 4u;
        uint sc_w   = (n_blks + 3u) >> 2u;
        uint dat_w  = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
        float inv_head_6 = (head_scale > 0.0) ? (1.0 / (6.0 * head_scale)) : 0.0;
        if (use_x05) {
            uint d0 = tid << 4u;
            uint d1 = min(d0 + 16u, pc.head_dim);
            float bam = 0.0;
            if (tid < n_blks) {
                for (uint d = d0; d < d1; ++d) bam = max(bam, abs(s_vec[d]));
                uint bsc0, bw0_0, bw1_0; float snum0, sden0;
                kv_nvfp4_soar_ls_block(d0, d1, head_scale, bam, bsc0, bw0_0, bw1_0, snum0, sden0);
                s_fp8[tid] = bsc0;
                s_soar_w0[tid] = bw0_0;
                s_soar_w1[tid] = bw1_0;
                s_soar_num[tid] = snum0;
                s_soar_den[tid] = sden0;
            }
            barrier();
            if (tid == 0u) {
                float tot_num0 = 0.0, tot_den0 = 0.0;
                for (uint b = 0u; b < n_blks; ++b) { tot_num0 += s_soar_num[b]; tot_den0 += s_soar_den[b]; }
                s_soar_score0 = (tot_den0 > 0.0 && tot_num0 > 0.0) ? ((tot_num0 * tot_num0) / tot_den0) : 0.0;
                if (tot_den0 > 0.0 && tot_num0 > 0.0) write_dst(is_v, dst_base, floatBitsToUint(tot_num0 / tot_den0));
            }
            barrier();
            uint bsc1 = 0u, bw0_1 = 0u, bw1_1 = 0u; float snum1 = 0.0, sden1 = 0.0;
            float head_scale_1 = (amax > 0.0) ? (amax / (4.0 * 448.0)) : 0.0;
            if (tid < n_blks && head_scale_1 > 0.0) {
                kv_nvfp4_soar_ls_block(d0, d1, head_scale_1, bam, bsc1, bw0_1, bw1_1, snum1, sden1);
            }
            if (tid < n_blks) {
                s_soar_num[tid] = snum1;
                s_soar_den[tid] = sden1;
            }
            barrier();
            if (tid == 0u) {
                float tot_num1 = 0.0, tot_den1 = 0.0;
                for (uint b = 0u; b < n_blks; ++b) { tot_num1 += s_soar_num[b]; tot_den1 += s_soar_den[b]; }
                float score1 = (tot_den1 > 0.0 && tot_num1 > 0.0) ? ((tot_num1 * tot_num1) / tot_den1) : 0.0;
                uint pick = (head_scale_1 > 0.0 && score1 > s_soar_score0 * 1.00001) ? 1u : 0u;
                s_soar_pick1 = pick;
                if (pick != 0u) write_dst(is_v, dst_base, floatBitsToUint(tot_num1 / tot_den1));
            }
            barrier();
            if (tid < n_blks) {
                if (s_soar_pick1 != 0u) {
                    s_fp8[tid] = bsc1;
                    if (tid * 2u + 0u < dat_w) write_dst(is_v, dst_base + 1u + sc_w + tid * 2u + 0u, bw0_1);
                    if (tid * 2u + 1u < dat_w) write_dst(is_v, dst_base + 1u + sc_w + tid * 2u + 1u, bw1_1);
                } else {
                    if (tid * 2u + 0u < dat_w) write_dst(is_v, dst_base + 1u + sc_w + tid * 2u + 0u, s_soar_w0[tid]);
                    if (tid * 2u + 1u < dat_w) write_dst(is_v, dst_base + 1u + sc_w + tid * 2u + 1u, s_soar_w1[tid]);
                }
            }
            barrier();
        } else {
            if (tid < n_blks) {
                uint d0 = tid << 4u;
                uint d1 = min(d0 + 16u, pc.head_dim);
                float bam = 0.0;
                for (uint d = d0; d < d1; ++d) bam = max(bam, abs(s_vec[d]));
                s_fp8[tid] = (head_scale > 0.0) ? f32_to_fp8_e4m3_pos(bam * inv_head_6) : 0u;
            }
            barrier();
        }
        for (uint w = tid; w < sc_w; w += 32u) {
            uint pk = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                uint b = (w << 2u) + k;
                if (b < n_blks) pk |= (s_fp8[b] & 0xFFu) << (k * 8u);
            }
            write_dst(is_v, dst_base + 1u + w, pk);
        }
        if (!use_x05) {
            for (uint w = tid; w < dat_w; w += 32u) {
                uint d_base = w << 3u;
                uint b = d_base >> 4u;
                float eff_s = (b < n_blks) ? (head_scale * fp8_e4m3_pos_to_f32(s_fp8[b])) : 0.0;
                float inv_s = (eff_s > 0.0) ? (1.0 / eff_s) : 0.0;
                uint pk = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    uint d = d_base + j;
                    uint nib = (d < pc.head_dim) ? f32_to_fp4_e2m1(s_vec[d] * inv_s) : 0u;
                    pk |= (nib & 0x0Fu) << (j * 4u);
                }
                write_dst(is_v, dst_base + 1u + sc_w + w, pk);
            }
        }
        return true;
    }
    if (eff_dt == 6u) {
        float scale = (amax > 0.0) ? (amax / 448.0) : 0.0;
        float inv = (scale > 0.0) ? (1.0 / scale) : 0.0;
        if (tid == 0u) write_dst(is_v, dst_base, floatBitsToUint(scale));
        uint n_words = (pc.head_dim + 3u) >> 2u;
        for (uint w = tid; w < n_words; w += 32u) {
            uint pk = 0u;
            for (uint b = 0u; b < 4u; ++b) {
                uint d = (w << 2u) + b;
                if (d < pc.head_dim) pk |= f32_to_fp8_e4m3_signed(s_vec[d] * inv) << (b * 8u);
            }
            write_dst(is_v, dst_base + 1u + w, pk);
        }
        return true;
    }
    if (eff_dt == 7u || eff_dt == 8u) {
        uint n_blks = (pc.head_dim + 31u) >> 5u;
        uint sc_w   = (n_blks + 3u) >> 2u;
        float fmt_max = (eff_dt == 7u) ? 448.0 : 6.0;
        if (tid < n_blks) {
            uint d0 = tid << 5u;
            uint d1 = min(d0 + 32u, pc.head_dim);
            float bam = 0.0;
            for (uint d = d0; d < d1; ++d) bam = max(bam, abs(s_vec[d]));
            s_fp8[tid] = kv_ue8m0_from_amax(bam, fmt_max);
        }
        barrier();
        for (uint w = tid; w < sc_w; w += 32u) {
            uint pk = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                uint b = (w << 2u) + k;
                if (b < n_blks) pk |= (s_fp8[b] & 0xFFu) << (k * 8u);
            }
            write_dst(is_v, dst_base + w, pk);
        }
        if (eff_dt == 7u) {
            uint n_words = (pc.head_dim + 3u) >> 2u;
            for (uint w = tid; w < n_words; w += 32u) {
                uint d_base = w << 2u;
                uint b = d_base >> 5u;
                float inv_s = (b < n_blks) ? kv_ue8m0_inv_f32(s_fp8[b]) : 0.0;
                uint pk = 0u;
                for (uint k = 0u; k < 4u; ++k) {
                    uint d = d_base + k;
                    if (d < pc.head_dim) pk |= f32_to_fp8_e4m3_signed(s_vec[d] * inv_s) << (k * 8u);
                }
                write_dst(is_v, dst_base + sc_w + w, pk);
            }
        } else {
            uint dat_w = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
            for (uint w = tid; w < dat_w; w += 32u) {
                uint d_base = w << 3u;
                uint b = d_base >> 5u;
                float inv_s = (b < n_blks) ? kv_ue8m0_inv_f32(s_fp8[b]) : 0.0;
                uint pk = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    uint d = d_base + j;
                    uint nib = (d < pc.head_dim) ? f32_to_fp4_e2m1(s_vec[d] * inv_s) : 0u;
                    pk |= (nib & 0x0Fu) << (j * 4u);
                }
                write_dst(is_v, dst_base + sc_w + w, pk);
            }
        }
        return true;
    }
    return false;
}
#endif

#if defined(SI_VK_QUANT_UNIT_HELPERS) || defined(SI_VK_MOE_QUANT_UNIT)
#define SI_DEFINE_UNALIGNED_READERS(PREFIX, BUF) \
uint PREFIX##_u16(uint byte_off) { \
    uint wi = byte_off >> 2u; \
    uint sh = (byte_off & 3u) * 8u; \
    if (sh <= 16u) return (BUF[wi] >> sh) & 0xFFFFu; \
    return (BUF[wi] >> 24u) | ((BUF[wi + 1u] & 0xFFu) << 8u); \
} \
uint PREFIX##_u32(uint byte_off) { \
    uint wi = byte_off >> 2u; \
    uint sh = (byte_off & 3u) * 8u; \
    if (sh == 0u) return BUF[wi]; \
    return (BUF[wi] >> sh) | (BUF[wi + 1u] << (32u - sh)); \
}

// Even-aligned (2B) IQ3_XXS raw loader: 98B/superblock guarantees (boff & 1u)==0, so parity a2 is
// subgroup-uniform across 8 lanes and halves loads (4 vs 8) on odd blocks while eliminating per-word branches.
#define SI_IQ3XXS_LOAD_RAW(BUF, ROW_BASE, UNIT, D_OUT, AUX_OUT, Q0_OUT, Q1_OUT) do { \
    uint _bo = (ROW_BASE) + ((UNIT) >> 3u) * 98u; \
    uint _u  = (UNIT) & 7u; \
    bool _a2 = ((_bo & 2u) != 0u); \
    uint _dw = (BUF)[_bo >> 2u]; \
    (D_OUT)  = _a2 ? unpackHalf2x16(_dw).y : unpackHalf2x16(_dw).x; \
    uint _qi = (_bo + 2u + (_u << 3u)) >> 2u; \
    uint _ai = (_bo + 66u + (_u << 2u)) >> 2u; \
    if (_a2) { \
        (Q0_OUT)  = (BUF)[_qi]; \
        (Q1_OUT)  = (BUF)[_qi + 1u]; \
        (AUX_OUT) = (BUF)[_ai]; \
    } else { \
        uint _w0 = (BUF)[_qi], _w1 = (BUF)[_qi + 1u], _w2 = (BUF)[_qi + 2u]; \
        (Q0_OUT)  = (_w0 >> 16u) | (_w1 << 16u); \
        (Q1_OUT)  = (_w1 >> 16u) | (_w2 << 16u); \
        (AUX_OUT) = ((BUF)[_ai] >> 16u) | ((BUF)[_ai + 1u] << 16u); \
    } \
} while (false)

#define SI_DEFINE_IQ3XXS_UNIT_DOT(FN_NAME, BUF) \
SI_DEFINE_UNALIGNED_READERS(FN_NAME, BUF) \
float FN_NAME(uint row_base, uint unit, \
              vec4 x0, vec4 x1, vec4 x2, vec4 x3, \
              vec4 x4, vec4 x5, vec4 x6, vec4 x7) { \
    float d; uint aux, q0, q1; \
    SI_IQ3XXS_LOAD_RAW(BUF, row_base, unit, d, aux, q0, q1); \
    float db = d * (0.5 + float(aux >> 28u)) * 0.5; \
    uint k0 = aux & 127u; \
    uint s0 = (sKsign[k0 >> 2u] >> ((k0 & 3u) * 8u)) & 0xFFu; \
    uint k1 = (aux >> 7u) & 127u; \
    uint s1 = (sKsign[k1 >> 2u] >> ((k1 & 3u) * 8u)) & 0xFFu; \
    uint k2 = (aux >> 14u) & 127u; \
    uint s2 = (sKsign[k2 >> 2u] >> ((k2 & 3u) * 8u)) & 0xFFu; \
    uint k3 = (aux >> 21u) & 127u; \
    uint s3 = (sKsign[k3 >> 2u] >> ((k3 & 3u) * 8u)) & 0xFFu; \
    float sq = dot4_grid(x0, sGrid[q0 & 0xFFu], s0) + \
               dot4_grid(x1, sGrid[(q0 >> 8u) & 0xFFu], s0 >> 4u) + \
               dot4_grid(x2, sGrid[(q0 >> 16u) & 0xFFu], s1) + \
               dot4_grid(x3, sGrid[q0 >> 24u], s1 >> 4u) + \
               dot4_grid(x4, sGrid[q1 & 0xFFu], s2) + \
               dot4_grid(x5, sGrid[(q1 >> 8u) & 0xFFu], s2 >> 4u) + \
               dot4_grid(x6, sGrid[(q1 >> 16u) & 0xFFu], s3) + \
               dot4_grid(x7, sGrid[q1 >> 24u], s3 >> 4u); \
    return sq * db; \
}

#define SI_DEFINE_IQ4XS_UNIT_DOT(FN_NAME, BUF) \
float FN_NAME##_q(uint q, vec4 xlo, vec4 xhi) { \
    return fma(xlo.x, sIq4Nl[q & 0xFu], \
           fma(xlo.y, sIq4Nl[(q >> 8u) & 0xFu], \
           fma(xlo.z, sIq4Nl[(q >> 16u) & 0xFu], \
           fma(xlo.w, sIq4Nl[(q >> 24u) & 0xFu], \
           fma(xhi.x, sIq4Nl[(q >> 4u) & 0xFu], \
           fma(xhi.y, sIq4Nl[(q >> 12u) & 0xFu], \
           fma(xhi.z, sIq4Nl[(q >> 20u) & 0xFu], \
               xhi.w * sIq4Nl[q >> 28u]))))))); \
} \
float FN_NAME(uint row_base, uint unit, \
              vec4 x0, vec4 x1, vec4 x2, vec4 x3, \
              vec4 x4, vec4 x5, vec4 x6, vec4 x7) { \
    uint w_base = (row_base + (unit >> 3u) * 136u) >> 2u; \
    uint u = unit & 7u; \
    uint h0 = BUF[w_base], h1 = BUF[w_base + 1u]; \
    float d = unpackHalf2x16(h0 & 0xFFFFu).x; \
    uint sl_b = (h1 >> ((u >> 1u) * 8u)) & 0xFFu; \
    uint ls = ((sl_b >> ((u & 1u) * 4u)) & 0x0Fu) | ((((h0 >> 16u) >> (2u * u)) & 3u) << 4u); \
    uint qw = w_base + 2u + (u << 2u); \
    float sq = FN_NAME##_q(BUF[qw + 0u], x0, x4) + \
               FN_NAME##_q(BUF[qw + 1u], x1, x5) + \
               FN_NAME##_q(BUF[qw + 2u], x2, x6) + \
               FN_NAME##_q(BUF[qw + 3u], x3, x7); \
    return sq * (d * float(int(ls) - 32)); \
}
#endif

#ifdef SI_VK_MOE_QUANT_UNIT
uint quant_row_bytes(uint dt, uint K) {
    if (dt == 3u)  return (K >> 5u) * 34u;   // Q8_0
    if (dt == 5u)  return (K >> 8u) * 144u;  // Q4_K
    if (dt == 6u)  return (K >> 8u) * 210u;  // Q6_K
    if (dt == 9u)  return (K >> 8u) * 176u;  // Q5_K
    if (dt == 16u) return (K >> 8u) * 136u;  // IQ4_XS
    if (dt == 19u) return (K >> 8u) * 66u;   // IQ2_XXS
    if (dt == 20u) return (K >> 8u) * 74u;   // IQ2_XS
    if (dt == 21u) return (K >> 8u) * 82u;   // IQ2_S
    return (K >> 8u) * 98u;                  // IQ3_XXS (22u)
}

#define SI_DEFINE_QUANT_UNIT_DOT(FN_NAME, BUF) \
SI_DEFINE_IQ3XXS_UNIT_DOT(FN_NAME##_iq3, BUF) \
SI_DEFINE_IQ4XS_UNIT_DOT(FN_NAME##_iq4, BUF) \
float FN_NAME(uint dt, uint row_base, uint unit, \
              vec4 x0, vec4 x1, vec4 x2, vec4 x3, \
              vec4 x4, vec4 x5, vec4 x6, vec4 x7, float sa) { \
    if (dt == 22u) return FN_NAME##_iq3(row_base, unit, x0, x1, x2, x3, x4, x5, x6, x7); \
    if (dt == 16u) return FN_NAME##_iq4(row_base, unit, x0, x1, x2, x3, x4, x5, x6, x7); \
    if (dt == 5u) { /* Q4_K: 144B / 256 (4-byte aligned) */ \
        uint w0 = (row_base + (unit >> 3u) * 144u) >> 2u; \
        uint u = unit & 7u; \
        uint sh = (u & 1u) * 4u; \
        vec2 dd = unpackHalf2x16(BUF[w0]); \
        uint sc, mn; \
        get_scale_min_k4_words(u, BUF[w0 + 1u], BUF[w0 + 2u], BUF[w0 + 3u], sc, mn); \
        uint qb = w0 + 4u + (u >> 1u) * 8u; \
        float sq = dot4_nib(x0, BUF[qb + 0u] >> sh) + dot4_nib(x1, BUF[qb + 1u] >> sh) + \
                   dot4_nib(x2, BUF[qb + 2u] >> sh) + dot4_nib(x3, BUF[qb + 3u] >> sh) + \
                   dot4_nib(x4, BUF[qb + 4u] >> sh) + dot4_nib(x5, BUF[qb + 5u] >> sh) + \
                   dot4_nib(x6, BUF[qb + 6u] >> sh) + dot4_nib(x7, BUF[qb + 7u] >> sh); \
        return fma(dd.x * float(sc), sq, -dd.y * float(mn) * sa); \
    } \
    if (dt == 9u) { /* Q5_K: 176B / 256 (4-byte aligned) */ \
        uint w0 = (row_base + (unit >> 3u) * 176u) >> 2u; \
        uint u = unit & 7u; \
        uint sh = (u & 1u) * 4u; \
        vec2 dd = unpackHalf2x16(BUF[w0]); \
        uint sc, mn; \
        get_scale_min_k4_words(u, BUF[w0 + 1u], BUF[w0 + 2u], BUF[w0 + 3u], sc, mn); \
        uint qhb = w0 + 4u; \
        uint qb = w0 + 12u + (u >> 1u) * 8u; \
        float sq = dot4_q5(x0, BUF[qb + 0u] >> sh, BUF[qhb + 0u], u) + \
                   dot4_q5(x1, BUF[qb + 1u] >> sh, BUF[qhb + 1u], u) + \
                   dot4_q5(x2, BUF[qb + 2u] >> sh, BUF[qhb + 2u], u) + \
                   dot4_q5(x3, BUF[qb + 3u] >> sh, BUF[qhb + 3u], u) + \
                   dot4_q5(x4, BUF[qb + 4u] >> sh, BUF[qhb + 4u], u) + \
                   dot4_q5(x5, BUF[qb + 5u] >> sh, BUF[qhb + 5u], u) + \
                   dot4_q5(x6, BUF[qb + 6u] >> sh, BUF[qhb + 6u], u) + \
                   dot4_q5(x7, BUF[qb + 7u] >> sh, BUF[qhb + 7u], u); \
        return fma(dd.x * float(sc), sq, -dd.y * float(mn) * sa); \
    } \
    if (dt == 6u) { /* Q6_K: 210B / 256 */ \
        uint bo = row_base + (unit >> 3u) * 210u; \
        uint u = unit & 7u; \
        uint n = u >> 2u; \
        uint t = u & 3u; \
        uint lo_sh = (t >= 2u) ? 4u : 0u; \
        uint qh_sh = t * 2u; \
        uint ql_off = bo + n * 64u + (t & 1u) * 32u; \
        uint qh_off = bo + 128u + n * 32u; \
        uint sc_w = FN_NAME##_iq3_u16(bo + 192u + n * 8u + t * 2u); \
        float d = unpackHalf2x16(FN_NAME##_iq3_u16(bo + 208u)).x; \
        float d0 = d * float(bitfieldExtract(int(sc_w), 0, 8)); \
        float d1 = d * float(bitfieldExtract(int(sc_w), 8, 8)); \
        float s0 = dot_q6_4(x0, FN_NAME##_iq3_u32(ql_off +  0u), FN_NAME##_iq3_u32(qh_off +  0u), lo_sh, qh_sh) + \
                   dot_q6_4(x1, FN_NAME##_iq3_u32(ql_off +  4u), FN_NAME##_iq3_u32(qh_off +  4u), lo_sh, qh_sh) + \
                   dot_q6_4(x2, FN_NAME##_iq3_u32(ql_off +  8u), FN_NAME##_iq3_u32(qh_off +  8u), lo_sh, qh_sh) + \
                   dot_q6_4(x3, FN_NAME##_iq3_u32(ql_off + 12u), FN_NAME##_iq3_u32(qh_off + 12u), lo_sh, qh_sh); \
        float s1 = dot_q6_4(x4, FN_NAME##_iq3_u32(ql_off + 16u), FN_NAME##_iq3_u32(qh_off + 16u), lo_sh, qh_sh) + \
                   dot_q6_4(x5, FN_NAME##_iq3_u32(ql_off + 20u), FN_NAME##_iq3_u32(qh_off + 20u), lo_sh, qh_sh) + \
                   dot_q6_4(x6, FN_NAME##_iq3_u32(ql_off + 24u), FN_NAME##_iq3_u32(qh_off + 24u), lo_sh, qh_sh) + \
                   dot_q6_4(x7, FN_NAME##_iq3_u32(ql_off + 28u), FN_NAME##_iq3_u32(qh_off + 28u), lo_sh, qh_sh); \
        return fma(s0, d0, s1 * d1); \
    } \
    /* Q8_0 (3u): 34B / 32 */ \
    uint bo = row_base + unit * 34u; \
    float d = unpackHalf2x16(FN_NAME##_iq3_u16(bo)).x; \
    float s = dot_u32_i8_v4(FN_NAME##_iq3_u32(bo +  2u), x0) + dot_u32_i8_v4(FN_NAME##_iq3_u32(bo +  6u), x1) + \
              dot_u32_i8_v4(FN_NAME##_iq3_u32(bo + 10u), x2) + dot_u32_i8_v4(FN_NAME##_iq3_u32(bo + 14u), x3) + \
              dot_u32_i8_v4(FN_NAME##_iq3_u32(bo + 18u), x4) + dot_u32_i8_v4(FN_NAME##_iq3_u32(bo + 22u), x5) + \
              dot_u32_i8_v4(FN_NAME##_iq3_u32(bo + 26u), x6) + dot_u32_i8_v4(FN_NAME##_iq3_u32(bo + 30u), x7); \
    return s * d; \
}
#endif

#if defined(SI_VK_DP4A_BLK) || defined(SI_VK_MOE_DP4A_UNIT)
// Pack 4 signed 6-bit quants (q_u6 - 32 in [-32, +31]) into 4 int8 bytes branchlessly with zero inter-byte carry:
// qh2 in {0..3} -> (qh2 + 14) in {0x0E..0x11}; shifting left 4 and masking 0xF0 yields {0xE0, 0xF0, 0x00, 0x10}.
uint q6_pack4(uint ql_w, uint qh_w, uint lo_sh, uint qh_sh) {
    uint ql4 = (ql_w >> lo_sh) & 0x0F0F0F0Fu;
    uint qh2 = (qh_w >> qh_sh) & 0x03030303u;
    return (((qh2 + 0x0E0E0E0Eu) << 4u) & 0xF0F0F0F0u) | ql4;
}

// Shared Q4_K (5u), Q5_K (9u), Q6_K (6u) 32-element DP4A unit unpacker used by both GEMM and MoE shaders.
// BLK_OFF is a 2-byte aligned byte offset for Q6_K (210B/256), and a 4-byte word offset for Q4_K (144B) / Q5_K (176B).
#define SI_VK_DP4A_UNPACK_K_UNIT(BUF, DT, BLK_OFF, U, SH, B0, B1, DS, DM) do { \
    if ((DT) == 6u) { \
        uint _bo    = (BLK_OFF); \
        bool _unal  = (_bo & 2u) != 0u; \
        uint _n     = (U) >> 2u; \
        uint _t     = (U) & 3u; \
        uint _lsh   = (_t & 2u) * 2u; \
        uint _qsh   = _t * 2u; \
        uint _qlo   = _n * 64u + (_t & 1u) * 32u; \
        uint _qho   = 128u + _n * 32u; \
        uint _sco   = 192u + _n * 8u + _t * 2u; \
        uint _dw    = (BUF)[(_bo + 208u) >> 2u]; \
        float _d    = _unal ? unpackHalf2x16(_dw).y : unpackHalf2x16(_dw).x; \
        uint _sw    = (BUF)[(_bo + _sco) >> 2u] >> (((_bo + _sco) & 2u) * 8u); \
        (DS) = _d * float(bitfieldExtract(int(_sw), 0, 8)); \
        (DM) = _d * float(bitfieldExtract(int(_sw), 8, 8)); \
        uint _qlwi  = (_bo + _qlo) >> 2u; \
        uint _qhwi  = (_bo + _qho) >> 2u; \
        uint _ql0 = (BUF)[_qlwi + 0u], _ql1 = (BUF)[_qlwi + 1u], _ql2 = (BUF)[_qlwi + 2u], _ql3 = (BUF)[_qlwi + 3u], _ql4 = (BUF)[_qlwi + 4u]; \
        uint _qh0 = (BUF)[_qhwi + 0u], _qh1 = (BUF)[_qhwi + 1u], _qh2 = (BUF)[_qhwi + 2u], _qh3 = (BUF)[_qhwi + 3u], _qh4 = (BUF)[_qhwi + 4u]; \
        (B0) = uvec4( \
            q6_pack4(_unal ? ((_ql0 >> 16u) | (_ql1 << 16u)) : _ql0, _unal ? ((_qh0 >> 16u) | (_qh1 << 16u)) : _qh0, _lsh, _qsh), \
            q6_pack4(_unal ? ((_ql1 >> 16u) | (_ql2 << 16u)) : _ql1, _unal ? ((_qh1 >> 16u) | (_qh2 << 16u)) : _qh1, _lsh, _qsh), \
            q6_pack4(_unal ? ((_ql2 >> 16u) | (_ql3 << 16u)) : _ql2, _unal ? ((_qh2 >> 16u) | (_qh3 << 16u)) : _qh2, _lsh, _qsh), \
            q6_pack4(_unal ? ((_ql3 >> 16u) | (_ql4 << 16u)) : _ql3, _unal ? ((_qh3 >> 16u) | (_qh4 << 16u)) : _qh3, _lsh, _qsh)); \
        uint _ql5 = (BUF)[_qlwi + 5u], _ql6 = (BUF)[_qlwi + 6u], _ql7 = (BUF)[_qlwi + 7u], _ql8 = (BUF)[_qlwi + 8u]; \
        uint _qh5 = (BUF)[_qhwi + 5u], _qh6 = (BUF)[_qhwi + 6u], _qh7 = (BUF)[_qhwi + 7u], _qh8 = (BUF)[_qhwi + 8u]; \
        (B1) = uvec4( \
            q6_pack4(_unal ? ((_ql4 >> 16u) | (_ql5 << 16u)) : _ql4, _unal ? ((_qh4 >> 16u) | (_qh5 << 16u)) : _qh4, _lsh, _qsh), \
            q6_pack4(_unal ? ((_ql5 >> 16u) | (_ql6 << 16u)) : _ql5, _unal ? ((_qh5 >> 16u) | (_qh6 << 16u)) : _qh5, _lsh, _qsh), \
            q6_pack4(_unal ? ((_ql6 >> 16u) | (_ql7 << 16u)) : _ql6, _unal ? ((_qh6 >> 16u) | (_qh7 << 16u)) : _qh6, _lsh, _qsh), \
            q6_pack4(_unal ? ((_ql7 >> 16u) | (_ql8 << 16u)) : _ql7, _unal ? ((_qh7 >> 16u) | (_qh8 << 16u)) : _qh7, _lsh, _qsh)); \
    } else { \
        uint _bo = (BLK_OFF); \
        vec2 _dd = unpackHalf2x16((BUF)[_bo]); \
        uint _sc, _mn; \
        get_scale_min_k4_words((U), (BUF)[_bo + 1u], (BUF)[_bo + 2u], (BUF)[_bo + 3u], _sc, _mn); \
        (DS) = _dd.x * float(_sc); \
        (DM) = -_dd.y * float(_mn); \
        if ((DT) == 9u) { \
            uint _qhb = _bo + 4u; \
            uint _qb  = _bo + 12u + ((U) >> 1u) * 8u; \
            (B0) = uvec4( \
                (((BUF)[_qb + 0u] >> (SH)) & 0x0F0F0F0Fu) | ((((BUF)[_qhb + 0u] >> (U)) & 0x01010101u) << 4u), \
                (((BUF)[_qb + 1u] >> (SH)) & 0x0F0F0F0Fu) | ((((BUF)[_qhb + 1u] >> (U)) & 0x01010101u) << 4u), \
                (((BUF)[_qb + 2u] >> (SH)) & 0x0F0F0F0Fu) | ((((BUF)[_qhb + 2u] >> (U)) & 0x01010101u) << 4u), \
                (((BUF)[_qb + 3u] >> (SH)) & 0x0F0F0F0Fu) | ((((BUF)[_qhb + 3u] >> (U)) & 0x01010101u) << 4u)); \
            (B1) = uvec4( \
                (((BUF)[_qb + 4u] >> (SH)) & 0x0F0F0F0Fu) | ((((BUF)[_qhb + 4u] >> (U)) & 0x01010101u) << 4u), \
                (((BUF)[_qb + 5u] >> (SH)) & 0x0F0F0F0Fu) | ((((BUF)[_qhb + 5u] >> (U)) & 0x01010101u) << 4u), \
                (((BUF)[_qb + 6u] >> (SH)) & 0x0F0F0F0Fu) | ((((BUF)[_qhb + 6u] >> (U)) & 0x01010101u) << 4u), \
                (((BUF)[_qb + 7u] >> (SH)) & 0x0F0F0F0Fu) | ((((BUF)[_qhb + 7u] >> (U)) & 0x01010101u) << 4u)); \
        } else { \
            uint _qb = _bo + 4u + ((U) >> 1u) * 8u; \
            (B0) = uvec4( \
                ((BUF)[_qb + 0u] >> (SH)) & 0x0F0F0F0Fu, \
                ((BUF)[_qb + 1u] >> (SH)) & 0x0F0F0F0Fu, \
                ((BUF)[_qb + 2u] >> (SH)) & 0x0F0F0F0Fu, \
                ((BUF)[_qb + 3u] >> (SH)) & 0x0F0F0F0Fu); \
            (B1) = uvec4( \
                ((BUF)[_qb + 4u] >> (SH)) & 0x0F0F0F0Fu, \
                ((BUF)[_qb + 5u] >> (SH)) & 0x0F0F0F0Fu, \
                ((BUF)[_qb + 6u] >> (SH)) & 0x0F0F0F0Fu, \
                ((BUF)[_qb + 7u] >> (SH)) & 0x0F0F0F0Fu); \
        } \
    } \
} while (false)

int dp4a_half(uvec4 b, uvec4 a) {
    int s = dotPacked4x8EXT(int(b.x), int(a.x));
    s += dotPacked4x8EXT(int(b.y), int(a.y));
    s += dotPacked4x8EXT(int(b.z), int(a.z));
    s += dotPacked4x8EXT(int(b.w), int(a.w));
    return s;
}
int dp4a_blk(uvec4 b0, uvec4 b1, uvec4 a0, uvec4 a1) {
    return dp4a_half(b0, a0) + dp4a_half(b1, a1);
}
// Coalesced 8-lane-per-pair (68B = 17 uint = 2 Q8_0 blocks = 64 elements) loader for SIMD8/16/32/64.
// Adjacent lanes (lane8 = 0..7) read 2 contiguous 32B bursts (B[wp+0..7], B[wp+9..16]) + 1 uniform word B[wp+8],
// eliminating 8-way cache-line scatter and cutting live weight registers 4x vs per-lane 17-word loads.
#define SI_VK_Q8_0_LOAD_PAIR_COALESCED(BUF, WP, LANE8, SUB_BASE, DA_OUT, DB_OUT, WA_OUT, WB_OUT) do { \
    uint _u0   = (BUF)[(WP) + (LANE8)]; \
    uint _u8   = (BUF)[(WP) + 8u]; \
    uint _u1   = (BUF)[(WP) + 9u + (LANE8)]; \
    uint _next = subgroupShuffle(_u0, (SUB_BASE) + (((LANE8) + 1u) & 7u)); \
    uint _hi0  = ((LANE8) == 7u) ? _u8 : _next; \
    (DA_OUT)   = unpackHalf2x16(subgroupShuffle(_u0, (SUB_BASE))).x; \
    (DB_OUT)   = unpackHalf2x16(_u8).y; \
    (WA_OUT)   = (_u0 >> 16u) | (_hi0 << 16u); \
    (WB_OUT)   = _u1; \
} while (false)
#endif

#ifdef SI_VK_MOE_DP4A_UNIT
uint grid_neg4_dp4a(uint g, uint sm4) {
    // Spread 4 sign bits into byte LSBs {0,8,16,24} via single multiply (max lower-byte sum 227 < 256, zero carry).
    // Every IQ3_XXS grid byte is in {1,3,5,7,9,11,13,15} (>= 1), so (g^(ones*255))+ones is exact int8 negation.
    uint ones = ((sm4 & 15u) * 0x00204081u) & 0x01010101u;
    return (g ^ (ones * 255u)) + ones;
}

void unpack_iq4_pair_dp4a(uint q, out uint wlo, out uint whi) {
    // sIq4Pair[byte] = u8(kIq4Nl[lo]) | (u8(kIq4Nl[hi]) << 16): halves SLM loads from 8 to 4 per uint32.
    uint p0 = sIq4Pair[q & 0xFFu];
    uint p1 = sIq4Pair[(q >> 8u) & 0xFFu];
    uint p2 = sIq4Pair[(q >> 16u) & 0xFFu];
    uint p3 = sIq4Pair[q >> 24u];
    uint lo01_hi01 = p0 | (p1 << 8u);
    uint lo23_hi23 = p2 | (p3 << 8u);
    wlo = (lo01_hi01 & 0xFFFFu) | (lo23_hi23 << 16u);
    whi = (lo01_hi01 >> 16u) | (lo23_hi23 & 0xFFFF0000u);
}

#define SI_LOAD_DP4A_MOE_LUTS_NOBARRIER(NEED_IQ3, NEED_KSIGN, NEED_IQ4, LANE, LY) \
    if ((NEED_IQ3) || (NEED_KSIGN) || (NEED_IQ4)) { \
        uint _ltid = (LY) * gl_WorkGroupSize.x + (LANE); \
        uint _lwgn = gl_WorkGroupSize.x * gl_WorkGroupSize.y; \
        if ((NEED_IQ3) || (NEED_IQ4)) { \
            for (uint _li = _ltid; _li < 256u; _li += _lwgn) { \
                if (NEED_IQ3) sGrid[_li] = LUT[3616u + _li]; \
                if (NEED_IQ4) sIq4Pair[_li] = LUT[8480u + _li]; \
            } \
        } \
        if ((NEED_KSIGN) && _ltid < 32u) sKsign[_ltid] = LUT[_ltid]; \
    }

#define SI_LOAD_DP4A_MOE_LUTS(NEED_IQ3, NEED_KSIGN, NEED_IQ4, LANE, LY) \
    if ((NEED_IQ3) || (NEED_KSIGN) || (NEED_IQ4)) { \
        SI_LOAD_DP4A_MOE_LUTS_NOBARRIER(NEED_IQ3, NEED_KSIGN, NEED_IQ4, LANE, LY); \
        barrier(); \
    }

#define SI_DEFINE_DP4A_MOE_UNIT_UNPACK(FN_NAME, BUF) \
SI_DEFINE_UNALIGNED_READERS(FN_NAME, BUF) \
void FN_NAME(uint dt, uint row_base, uint unit, out uvec4 w0, out uvec4 w1, out float ds, out float dm) { \
    if (dt == 22u) { /* IQ3_XXS: 98B / 256 (always 2-byte aligned, subgroup-uniform parity) */ \
        float d; uint aux, q0, q1; \
        SI_IQ3XXS_LOAD_RAW(BUF, row_base, unit, d, aux, q0, q1); \
        ds = d * (0.5 + float(aux >> 28u)) * 0.5; \
        dm = 0.0; \
        uint k0 = aux & 127u; \
        uint s0 = (sKsign[k0 >> 2u] >> ((k0 & 3u) * 8u)) & 0xFFu; \
        uint k1 = (aux >> 7u) & 127u; \
        uint s1 = (sKsign[k1 >> 2u] >> ((k1 & 3u) * 8u)) & 0xFFu; \
        uint k2 = (aux >> 14u) & 127u; \
        uint s2 = (sKsign[k2 >> 2u] >> ((k2 & 3u) * 8u)) & 0xFFu; \
        uint k3 = (aux >> 21u) & 127u; \
        uint s3 = (sKsign[k3 >> 2u] >> ((k3 & 3u) * 8u)) & 0xFFu; \
        w0 = uvec4(grid_neg4_dp4a(sGrid[q0 & 0xFFu], s0), \
                   grid_neg4_dp4a(sGrid[(q0 >> 8u) & 0xFFu], s0 >> 4u), \
                   grid_neg4_dp4a(sGrid[(q0 >> 16u) & 0xFFu], s1), \
                   grid_neg4_dp4a(sGrid[q0 >> 24u], s1 >> 4u)); \
        w1 = uvec4(grid_neg4_dp4a(sGrid[q1 & 0xFFu], s2), \
                   grid_neg4_dp4a(sGrid[(q1 >> 8u) & 0xFFu], s2 >> 4u), \
                   grid_neg4_dp4a(sGrid[(q1 >> 16u) & 0xFFu], s3), \
                   grid_neg4_dp4a(sGrid[q1 >> 24u], s3 >> 4u)); \
        return; \
    } \
    if (dt == 20u) { /* IQ2_XS: 74B / 256 (2-byte aligned, two 16-elem half-scales in ds/dm) */ \
        uint _bo = row_base + (unit >> 3u) * 74u; \
        uint _u  = unit & 7u; \
        bool _a2 = ((_bo & 2u) != 0u); \
        uint _dw = BUF[_bo >> 2u]; \
        float _d = _a2 ? unpackHalf2x16(_dw).y : unpackHalf2x16(_dw).x; \
        uint _so = _bo + 66u + _u; \
        uint _sc = (BUF[_so >> 2u] >> ((_so & 3u) * 8u)) & 0xFFu; \
        ds = _d * (0.5 + float(_sc & 0x0Fu)) * 0.25; \
        dm = _d * (0.5 + float(_sc >> 4u)) * 0.25; \
        uint _qi = (_bo + 2u + (_u << 3u)) >> 2u; \
        uint _q01, _q23; \
        if (_a2) { \
            _q01 = BUF[_qi]; \
            _q23 = BUF[_qi + 1u]; \
        } else { \
            uint _t0 = BUF[_qi], _t1 = BUF[_qi + 1u], _t2 = BUF[_qi + 2u]; \
            _q01 = (_t0 >> 16u) | (_t1 << 16u); \
            _q23 = (_t1 >> 16u) | (_t2 << 16u); \
        } \
        uint _qa = _q01 & 0xFFFFu, _qb = _q01 >> 16u; \
        uint _qc = _q23 & 0xFFFFu, _qd = _q23 >> 16u; \
        uint _ga = 544u + ((_qa & 511u) << 1u), _ka = _qa >> 9u; \
        uint _gb = 544u + ((_qb & 511u) << 1u), _kb = _qb >> 9u; \
        uint _gc = 544u + ((_qc & 511u) << 1u), _kc = _qc >> 9u; \
        uint _gd = 544u + ((_qd & 511u) << 1u), _kd = _qd >> 9u; \
        uint _sa = (sKsign[_ka >> 2u] >> ((_ka & 3u) * 8u)) & 0xFFu; \
        uint _sb = (sKsign[_kb >> 2u] >> ((_kb & 3u) * 8u)) & 0xFFu; \
        uint _sc2 = (sKsign[_kc >> 2u] >> ((_kc & 3u) * 8u)) & 0xFFu; \
        uint _sd = (sKsign[_kd >> 2u] >> ((_kd & 3u) * 8u)) & 0xFFu; \
        w0 = uvec4(grid_neg4_dp4a(LUT[_ga], _sa), grid_neg4_dp4a(LUT[_ga + 1u], _sa >> 4u), \
                   grid_neg4_dp4a(LUT[_gb], _sb), grid_neg4_dp4a(LUT[_gb + 1u], _sb >> 4u)); \
        w1 = uvec4(grid_neg4_dp4a(LUT[_gc], _sc2), grid_neg4_dp4a(LUT[_gc + 1u], _sc2 >> 4u), \
                   grid_neg4_dp4a(LUT[_gd], _sd), grid_neg4_dp4a(LUT[_gd + 1u], _sd >> 4u)); \
        return; \
    } \
    if (dt == 21u) { /* IQ2_S: 82B / 256 (2-byte aligned, two 16-elem half-scales in ds/dm) */ \
        uint _bo = row_base + (unit >> 3u) * 82u; \
        uint _u  = unit & 7u; \
        bool _a2 = ((_bo & 2u) != 0u); \
        uint _dw = BUF[_bo >> 2u]; \
        float _d = _a2 ? unpackHalf2x16(_dw).y : unpackHalf2x16(_dw).x; \
        uint _ho = _bo + 66u + _u; \
        uint _qh = (BUF[_ho >> 2u] >> ((_ho & 3u) * 8u)) & 0xFFu; \
        uint _so = _bo + 74u + _u; \
        uint _sc = (BUF[_so >> 2u] >> ((_so & 3u) * 8u)) & 0xFFu; \
        ds = _d * (0.5 + float(_sc & 0x0Fu)) * 0.25; \
        dm = _d * (0.5 + float(_sc >> 4u)) * 0.25; \
        uint _qi = (_bo + 2u + (_u << 2u)) >> 2u; \
        uint _si = (_bo + 34u + (_u << 2u)) >> 2u; \
        uint _ql = _a2 ? BUF[_qi] : ((BUF[_qi] >> 16u) | (BUF[_qi + 1u] << 16u)); \
        uint _sg = _a2 ? BUF[_si] : ((BUF[_si] >> 16u) | (BUF[_si + 1u] << 16u)); \
        uint _ga = 1568u + (((_ql & 0xFFu) | ((_qh << 8u) & 0x300u)) << 1u); \
        uint _gb = 1568u + ((((_ql >> 8u) & 0xFFu) | ((_qh << 6u) & 0x300u)) << 1u); \
        uint _gc = 1568u + ((((_ql >> 16u) & 0xFFu) | ((_qh << 4u) & 0x300u)) << 1u); \
        uint _gd = 1568u + ((((_ql >> 24u) & 0xFFu) | ((_qh << 2u) & 0x300u)) << 1u); \
        uint _sa = _sg & 0xFFu, _sb = (_sg >> 8u) & 0xFFu, _sc2 = (_sg >> 16u) & 0xFFu, _sd = _sg >> 24u; \
        w0 = uvec4(grid_neg4_dp4a(LUT[_ga], _sa), grid_neg4_dp4a(LUT[_ga + 1u], _sa >> 4u), \
                   grid_neg4_dp4a(LUT[_gb], _sb), grid_neg4_dp4a(LUT[_gb + 1u], _sb >> 4u)); \
        w1 = uvec4(grid_neg4_dp4a(LUT[_gc], _sc2), grid_neg4_dp4a(LUT[_gc + 1u], _sc2 >> 4u), \
                   grid_neg4_dp4a(LUT[_gd], _sd), grid_neg4_dp4a(LUT[_gd + 1u], _sd >> 4u)); \
        return; \
    } \
    if (dt == 19u) { /* IQ2_XXS: 66B / 256 (2-byte aligned, single 32-elem scale in ds) */ \
        uint _bo = row_base + (unit >> 3u) * 66u; \
        uint _u  = unit & 7u; \
        bool _a2 = ((_bo & 2u) != 0u); \
        uint _dw = BUF[_bo >> 2u]; \
        float _d = _a2 ? unpackHalf2x16(_dw).y : unpackHalf2x16(_dw).x; \
        uint _qi = (_bo + 2u + (_u << 3u)) >> 2u; \
        uint _q0, _q1; \
        if (_a2) { \
            _q0 = BUF[_qi]; \
            _q1 = BUF[_qi + 1u]; \
        } else { \
            uint _t0 = BUF[_qi], _t1 = BUF[_qi + 1u], _t2 = BUF[_qi + 2u]; \
            _q0 = (_t0 >> 16u) | (_t1 << 16u); \
            _q1 = (_t1 >> 16u) | (_t2 << 16u); \
        } \
        ds = _d * (0.5 + float(_q1 >> 28u)) * 0.25; \
        dm = 0.0; \
        uint _ka = _q1 & 127u, _kb = (_q1 >> 7u) & 127u, _kc = (_q1 >> 14u) & 127u, _kd = (_q1 >> 21u) & 127u; \
        uint _sa = (sKsign[_ka >> 2u] >> ((_ka & 3u) * 8u)) & 0xFFu; \
        uint _sb = (sKsign[_kb >> 2u] >> ((_kb & 3u) * 8u)) & 0xFFu; \
        uint _sc2 = (sKsign[_kc >> 2u] >> ((_kc & 3u) * 8u)) & 0xFFu; \
        uint _sd = (sKsign[_kd >> 2u] >> ((_kd & 3u) * 8u)) & 0xFFu; \
        uint _ga = 32u + ((_q0 & 0xFFu) << 1u); \
        uint _gb = 32u + (((_q0 >> 8u) & 0xFFu) << 1u); \
        uint _gc = 32u + (((_q0 >> 16u) & 0xFFu) << 1u); \
        uint _gd = 32u + ((_q0 >> 24u) << 1u); \
        w0 = uvec4(grid_neg4_dp4a(LUT[_ga], _sa), grid_neg4_dp4a(LUT[_ga + 1u], _sa >> 4u), \
                   grid_neg4_dp4a(LUT[_gb], _sb), grid_neg4_dp4a(LUT[_gb + 1u], _sb >> 4u)); \
        w1 = uvec4(grid_neg4_dp4a(LUT[_gc], _sc2), grid_neg4_dp4a(LUT[_gc + 1u], _sc2 >> 4u), \
                   grid_neg4_dp4a(LUT[_gd], _sd), grid_neg4_dp4a(LUT[_gd + 1u], _sd >> 4u)); \
        return; \
    } \
    if (dt == 16u) { /* IQ4_XS: 136B / 256 (4-byte aligned) */ \
        uint w_base = (row_base + (unit >> 3u) * 136u) >> 2u; \
        uint u = unit & 7u; \
        uint h0 = BUF[w_base], h1 = BUF[w_base + 1u]; \
        float d = unpackHalf2x16(h0 & 0xFFFFu).x; \
        uint sl_b = (h1 >> ((u >> 1u) * 8u)) & 0xFFu; \
        uint ls = ((sl_b >> ((u & 1u) * 4u)) & 0x0Fu) | ((((h0 >> 16u) >> (2u * u)) & 3u) << 4u); \
        ds = d * float(int(ls) - 32); \
        dm = 0.0; \
        uint qw = w_base + 2u + (u << 2u); \
        unpack_iq4_pair_dp4a(BUF[qw + 0u], w0.x, w1.x); \
        unpack_iq4_pair_dp4a(BUF[qw + 1u], w0.y, w1.y); \
        unpack_iq4_pair_dp4a(BUF[qw + 2u], w0.z, w1.z); \
        unpack_iq4_pair_dp4a(BUF[qw + 3u], w0.w, w1.w); \
        return; \
    } \
    if (dt == 6u) { /* Q6_K: 210B / 256 (2-byte aligned) */ \
        uint u = unit & 7u; \
        SI_VK_DP4A_UNPACK_K_UNIT(BUF, 6u, row_base + (unit >> 3u) * 210u, u, (u & 1u) * 4u, w0, w1, ds, dm); \
        return; \
    } \
    if (dt == 9u) { /* Q5_K: 176B / 256 (4-byte aligned) */ \
        uint u = unit & 7u; \
        SI_VK_DP4A_UNPACK_K_UNIT(BUF, 9u, (row_base + (unit >> 3u) * 176u) >> 2u, u, (u & 1u) * 4u, w0, w1, ds, dm); \
        return; \
    } \
    if (dt == 5u) { /* Q4_K: 144B / 256 (4-byte aligned) */ \
        uint u = unit & 7u; \
        SI_VK_DP4A_UNPACK_K_UNIT(BUF, 5u, (row_base + (unit >> 3u) * 144u) >> 2u, u, (u & 1u) * 4u, w0, w1, ds, dm); \
        return; \
    } \
    /* Q8_0 (3u): 34B / 32 (always 2-byte aligned -> exactly 9 word loads instead of 18) */ \
    dm = 0.0; \
    uint bo = row_base + unit * 34u; \
    uint wi = bo >> 2u; \
    uint w00 = BUF[wi]; \
    if ((bo & 2u) != 0u) { \
        ds = unpackHalf2x16(w00).y; \
        w0 = uvec4(BUF[wi + 1u], BUF[wi + 2u], BUF[wi + 3u], BUF[wi + 4u]); \
        w1 = uvec4(BUF[wi + 5u], BUF[wi + 6u], BUF[wi + 7u], BUF[wi + 8u]); \
    } else { \
        ds = unpackHalf2x16(w00).x; \
        uint t1 = BUF[wi + 1u], t2 = BUF[wi + 2u], t3 = BUF[wi + 3u], t4 = BUF[wi + 4u]; \
        uint t5 = BUF[wi + 5u], t6 = BUF[wi + 6u], t7 = BUF[wi + 7u], t8 = BUF[wi + 8u]; \
        w0 = uvec4((w00 >> 16u) | (t1 << 16u), (t1 >> 16u) | (t2 << 16u), \
                   (t2 >> 16u) | (t3 << 16u), (t3 >> 16u) | (t4 << 16u)); \
        w1 = uvec4((t4 >> 16u) | (t5 << 16u), (t5 >> 16u) | (t6 << 16u), \
                   (t6 >> 16u) | (t7 << 16u), (t7 >> 16u) | (t8 << 16u)); \
    } \
}

#define SI_DEFINE_DP4A_MOE_UNIT_DOT(FN_NAME, BUF) \
SI_DEFINE_DP4A_MOE_UNIT_UNPACK(FN_NAME##_unpack, BUF) \
float FN_NAME(uint dt, uint row_base, uint unit, uvec4 av0, uvec4 av1, float da, float sa) { \
    uvec4 _w0, _w1; \
    float _ds, _dm; \
    FN_NAME##_unpack(dt, row_base, unit, _w0, _w1, _ds, _dm); \
    if (dt == 6u || dt == 20u || dt == 21u) { \
        return fma(float(dp4a_half(_w0, av0)), _ds * da, float(dp4a_half(_w1, av1)) * (_dm * da)); \
    } \
    if (dt == 5u || dt == 9u) { \
        return fma(float(dp4a_blk(_w0, _w1, av0, av1)), _ds * da, _dm * sa); \
    } \
    return float(dp4a_blk(_w0, _w1, av0, av1)) * (_ds * da); \
}

// 1-superblock (8-unit) x 8-token cooperative SIMD8 SLM loader for grouped DP4A MoE:
// With 128 threads/WG (16xSIMD8), loads all up-to-8 tokens in <= 1 uvec4 load per thread.
// SXS (activation slab sums) is loaded only when NEED_AS is true (compile-time constant for Q4_K/Q5_K).
#define SI_VK_DP4A_LOAD_SLM8(AQ4, AD, SXQ, SXD, SXS, SBASE, LANE, LY, CNT, UBASE, N_UNITS, TOT_SLABS, NEED_AS) do { \
    uint _tid  = (LY) * 8u + (LANE); \
    uint _wgn  = gl_WorkGroupSize.y * 8u; \
    uint _ulen = min(8u, (N_UNITS) - (UBASE)); \
    uint _nvec = (CNT) * 16u; \
    for (uint _idx = _tid; _idx < _nvec; _idx += _wgn) { \
        uint _tk = _idx >> 4u; \
        uint _h  = (_idx >> 3u) & 1u; \
        uint _u  = _idx & 7u; \
        if (_u < _ulen) { \
            uint _gu = (SBASE)[_tk] + (UBASE) + _u; \
            (SXQ)[_idx] = (AQ4)[(_gu << 1u) + _h]; \
            if (_h == 0u) { \
                uint _do = (_tk << 3u) + _u; \
                (SXD)[_do] = (AD)[_gu]; \
                if (NEED_AS) (SXS)[_do] = (AD)[(TOT_SLABS) + _gu]; \
            } \
        } \
    } \
    barrier(); \
} while (false)

#define SI_VK_DP4A_ACCUM_TERM(DT, W0, W1, DS, DM, X0, X1, DA, SA, ACC) do { \
    if ((DT) == 6u || (DT) == 20u || (DT) == 21u) { \
        (ACC) = fma(float(dp4a_half((W0), (X0))), (DS) * (DA), \
                    fma(float(dp4a_half((W1), (X1))), (DM) * (DA), (ACC))); \
    } else if ((DT) == 5u || (DT) == 9u) { \
        (ACC) = fma(float(dp4a_half((W0), (X0)) + dp4a_half((W1), (X1))), (DS) * (DA), \
                    fma((DM), (SA), (ACC))); \
    } else { \
        (ACC) = fma(float(dp4a_half((W0), (X0)) + dp4a_half((W1), (X1))), (DS) * (DA), (ACC)); \
    } \
} while (false)

#define SI_VK_DP4A_ACCUM1_SLM(DTA, DTB, SXQ, SXD, SXS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UL, TK, AA, AB) do { \
    uint _qk = ((TK) << 4u) + (UL); \
    uint _do = ((TK) << 3u) + (UL); \
    uvec4 _x0 = (SXQ)[_qk]; \
    uvec4 _x1 = (SXQ)[_qk + 8u]; \
    float _da = (SXD)[_do]; \
    float _sa = (((DTA) == 5u || (DTA) == 9u || (DTB) == 5u || (DTB) == 9u)) ? (SXS)[_do] : 0.0; \
    SI_VK_DP4A_ACCUM_TERM(DTA, WA0, WA1, DSA, DMA, _x0, _x1, _da, _sa, AA); \
    SI_VK_DP4A_ACCUM_TERM(DTB, WB0, WB1, DSB, DMB, _x0, _x1, _da, _sa, AB); \
} while (false)

#define SI_VK_DP4A_ACCUM8_PAIR_SLM(DTA, DTB, SXQ, SXD, SXS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UL, CNT, AA0, AA1, AA2, AA3, AA4, AA5, AA6, AA7, AB0, AB1, AB2, AB3, AB4, AB5, AB6, AB7) do { \
    SI_VK_DP4A_ACCUM1_SLM(DTA, DTB, SXQ, SXD, SXS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UL, 0u, AA0, AB0); \
    if ((CNT) > 1u) { \
        SI_VK_DP4A_ACCUM1_SLM(DTA, DTB, SXQ, SXD, SXS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UL, 1u, AA1, AB1); \
        if ((CNT) > 2u) { \
            SI_VK_DP4A_ACCUM1_SLM(DTA, DTB, SXQ, SXD, SXS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UL, 2u, AA2, AB2); \
            if ((CNT) > 3u) SI_VK_DP4A_ACCUM1_SLM(DTA, DTB, SXQ, SXD, SXS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UL, 3u, AA3, AB3); \
        } \
    } \
    if ((CNT) > 4u) { \
        SI_VK_DP4A_ACCUM1_SLM(DTA, DTB, SXQ, SXD, SXS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UL, 4u, AA4, AB4); \
        if ((CNT) > 5u) { \
            SI_VK_DP4A_ACCUM1_SLM(DTA, DTB, SXQ, SXD, SXS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UL, 5u, AA5, AB5); \
            if ((CNT) > 6u) { \
                SI_VK_DP4A_ACCUM1_SLM(DTA, DTB, SXQ, SXD, SXS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UL, 6u, AA6, AB6); \
                if ((CNT) > 7u) SI_VK_DP4A_ACCUM1_SLM(DTA, DTB, SXQ, SXD, SXS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UL, 7u, AA7, AB7); \
            } \
        } \
    } \
} while (false)

#define SI_VK_DP4A_ACCUM1_GLB(DTA, DTB, AQ4, AD, SBASE, TOT_SLABS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UNIT, TK, AA, AB) do { \
    uint _ik = (SBASE)[(TK)] + (UNIT); uint _qk = _ik << 1u; \
    uvec4 _x0 = (AQ4)[_qk], _x1 = (AQ4)[_qk + 1u]; float _da = (AD)[_ik]; \
    float _sa = (((DTA) == 5u || (DTA) == 9u || (DTB) == 5u || (DTB) == 9u)) ? (AD)[(TOT_SLABS) + _ik] : 0.0; \
    SI_VK_DP4A_ACCUM_TERM(DTA, WA0, WA1, DSA, DMA, _x0, _x1, _da, _sa, AA); \
    SI_VK_DP4A_ACCUM_TERM(DTB, WB0, WB1, DSB, DMB, _x0, _x1, _da, _sa, AB); \
} while (false)

#define SI_VK_DP4A_ACCUM8_PAIR(DTA, DTB, AQ4, AD, SBASE, TOT_SLABS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UNIT, CNT, AA0, AA1, AA2, AA3, AA4, AA5, AA6, AA7, AB0, AB1, AB2, AB3, AB4, AB5, AB6, AB7) do { \
    SI_VK_DP4A_ACCUM1_GLB(DTA, DTB, AQ4, AD, SBASE, TOT_SLABS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UNIT, 0u, AA0, AB0); \
    if ((CNT) > 1u) { \
        SI_VK_DP4A_ACCUM1_GLB(DTA, DTB, AQ4, AD, SBASE, TOT_SLABS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UNIT, 1u, AA1, AB1); \
        if ((CNT) > 2u) { \
            SI_VK_DP4A_ACCUM1_GLB(DTA, DTB, AQ4, AD, SBASE, TOT_SLABS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UNIT, 2u, AA2, AB2); \
            if ((CNT) > 3u) SI_VK_DP4A_ACCUM1_GLB(DTA, DTB, AQ4, AD, SBASE, TOT_SLABS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UNIT, 3u, AA3, AB3); \
        } \
    } \
    if ((CNT) > 4u) { \
        SI_VK_DP4A_ACCUM1_GLB(DTA, DTB, AQ4, AD, SBASE, TOT_SLABS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UNIT, 4u, AA4, AB4); \
        if ((CNT) > 5u) { \
            SI_VK_DP4A_ACCUM1_GLB(DTA, DTB, AQ4, AD, SBASE, TOT_SLABS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UNIT, 5u, AA5, AB5); \
            if ((CNT) > 6u) { \
                SI_VK_DP4A_ACCUM1_GLB(DTA, DTB, AQ4, AD, SBASE, TOT_SLABS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UNIT, 6u, AA6, AB6); \
                if ((CNT) > 7u) SI_VK_DP4A_ACCUM1_GLB(DTA, DTB, AQ4, AD, SBASE, TOT_SLABS, WA0, WA1, DSA, DMA, WB0, WB1, DSB, DMB, UNIT, 7u, AA7, AB7); \
            } \
        } \
    } \
} while (false)
#endif

// Shared 2-column SPEC_M subgroup reduction and alpha/beta output store epilogue.
// Safe across SIMD8/16/32/64: m_base and m are subgroup-uniform, so early break preserves subgroupAdd convergence.
// Lane-distributed subgroup reduction scatter (SPEC_M <= 16, subgroup size >= 8):
// Lanes 0..7 receive tokens [0..min(8,SPEC_M)-1] in LO_OUT and [8..SPEC_M-1] in HI_OUT,
// enabling full 8-lane SIMD global stores and activation/mix ops instead of 1-lane scalar sends.
#define SI_VK_SG_REDUCE_M_1(ACC, LO_OUT, HI_OUT, LANE) do { \
    (LO_OUT) = 0.0; (HI_OUT) = 0.0; \
    for (uint _m = 0u; _m < SPEC_M; ++_m) { \
        float _rv = subgroupAdd((ACC)[_m]); \
        if (_m < 8u) { if ((LANE) == _m) (LO_OUT) = _rv; } \
        else         { if ((LANE) == (_m - 8u)) (HI_OUT) = _rv; } \
    } \
} while (false)

#define SI_VK_SG_REDUCE_M_2(ACC0, ACC1, LO0, LO1, HI0, HI1, LANE) do { \
    (LO0) = 0.0; (LO1) = 0.0; (HI0) = 0.0; (HI1) = 0.0; \
    for (uint _m = 0u; _m < SPEC_M; ++_m) { \
        float _rv0 = subgroupAdd((ACC0)[_m]); \
        float _rv1 = subgroupAdd((ACC1)[_m]); \
        if (_m < 8u) { if ((LANE) == _m) { (LO0) = _rv0; (LO1) = _rv1; } } \
        else         { if ((LANE) == (_m - 8u)) { (HI0) = _rv0; (HI1) = _rv1; } } \
    } \
} while (false)

#define SI_VK_MROW_STORE_2COL(ACC0, ACC1, M_BASE, COL0, HAS1, LANE) do { \
    if (SPEC_M == 1u) { \
        float _r0 = subgroupAdd((ACC0)[0]) * pc.alpha; \
        float _r1 = subgroupAdd((ACC1)[0]) * pc.alpha; \
        if ((LANE) == 0u && (M_BASE) < pc.M) { \
            uint _idx0 = (M_BASE) * pc.N + (COL0); \
            C[_idx0] = (pc.beta == 0.0) ? _r0 : fma(pc.beta, C[_idx0], _r0); \
            if (HAS1) { \
                uint _idx1 = _idx0 + 1u; \
                C[_idx1] = (pc.beta == 0.0) ? _r1 : fma(pc.beta, C[_idx1], _r1); \
            } \
        } \
    } else { \
        float _r0_lo, _r1_lo, _r0_hi, _r1_hi; \
        SI_VK_SG_REDUCE_M_2(ACC0, ACC1, _r0_lo, _r1_lo, _r0_hi, _r1_hi, LANE); \
        if ((LANE) < min(8u, SPEC_M) && ((M_BASE) + (LANE)) < pc.M) { \
            uint _idx0 = ((M_BASE) + (LANE)) * pc.N + (COL0); \
            float _v0 = _r0_lo * pc.alpha; \
            C[_idx0] = (pc.beta == 0.0) ? _v0 : fma(pc.beta, C[_idx0], _v0); \
            if (HAS1) { \
                uint _idx1 = _idx0 + 1u; \
                float _v1 = _r1_lo * pc.alpha; \
                C[_idx1] = (pc.beta == 0.0) ? _v1 : fma(pc.beta, C[_idx1], _v1); \
            } \
        } \
        if (SPEC_M > 8u && (LANE) < (SPEC_M - 8u) && ((M_BASE) + 8u + (LANE)) < pc.M) { \
            uint _idx0 = ((M_BASE) + 8u + (LANE)) * pc.N + (COL0); \
            float _v0 = _r0_hi * pc.alpha; \
            C[_idx0] = (pc.beta == 0.0) ? _v0 : fma(pc.beta, C[_idx0], _v0); \
            if (HAS1) { \
                uint _idx1 = _idx0 + 1u; \
                float _v1 = _r1_hi * pc.alpha; \
                C[_idx1] = (pc.beta == 0.0) ? _v1 : fma(pc.beta, C[_idx1], _v1); \
            } \
        } \
    } \
} while (false)

#endif
