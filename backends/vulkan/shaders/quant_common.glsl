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
    uint v = u & 0x7Fu;
    uint e = (v >> 3u) & 0x0Fu;
    uint m = v & 0x07u;
    if (e == 0u) return float(m) * (1.0 / 512.0);
    return uintBitsToFloat(((e + 120u) << 23u) | (m << 20u));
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
    bool neg = (v & 0x80u) != 0u;
    uint e = (v >> 3u) & 0x0Fu;
    uint m = v & 0x07u;
    float val = (e == 0u)
        ? (float(m) * (1.0 / 512.0))
        : ((1.0 + float(m) * 0.125) * exp2(float(int(e) - 7)));
    return neg ? -val : val;
}

uint kv_head_words(uint dt, uint hd) {
    if (dt == 0u) return hd;
    if (dt == 1u) return hd >> 1u;
    if (dt == 2u) return 1u + ((hd + 3u) >> 2u);
    uint lo_w = (((hd + 1u) >> 1u) + 3u) >> 2u;
    if (dt == 3u) return 1u + lo_w;
    if (dt == 5u) {
        uint sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        return 1u + sc_w + lo_w;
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

void unpack_q6_h2(uint ql4, uint qh4, uint lo_sh, uint qh_sh, f16vec2 hsc, out f16vec2 w01, out f16vec2 w23) {
    const f16vec2 k1056 = f16vec2(float16_t(1056.0));
    uint q6 = ((ql4 >> lo_sh) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh) & 0x03030303u) << 4u);
    w01 = (bits_to_f16x2(((q6 & 0x3Fu) | ((q6 & 0x3F00u) << 8u)) | 0x64006400u) - k1056) * hsc;
    w23 = (bits_to_f16x2((((q6 >> 16u) & 0x3Fu) | ((q6 >> 8u) & 0x003F0000u)) | 0x64006400u) - k1056) * hsc;
}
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
#endif
#endif

#ifdef SI_VK_KV_ELEM_LOADERS
float load_k_elem(uint base_w, uint d, float sc) {
    if (pc.kv_dtype == 0u) return uintBitsToFloat(K[base_w + d]);
    if (pc.kv_dtype == 1u) {
        vec2 h2 = unpackHalf2x16(K[base_w + (d >> 1u)]);
        return ((d & 1u) == 0u) ? h2.x : h2.y;
    }
    if (pc.kv_dtype == 2u) {
        int q = bitfieldExtract(int(K[base_w + 1u + (d >> 2u)]), int((d & 3u) * 8u), 8);
        return float(q) * sc;
    }
    if (pc.kv_dtype == 5u) {
        uint blk  = d >> 4u;
        uint sc_w = (((pc.head_dim + 15u) >> 4u) + 3u) >> 2u;
        uint fp8  = (K[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint nib  = (K[base_w + 1u + sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        return fp4_e2m1_to_f32(nib) * (sc * fp8_e4m3_pos_to_f32(fp8));
    }
    uint nib = (K[base_w + 1u + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
    if (pc.kv_dtype == 3u) return (float(nib) - 7.5) * sc;
    uint lo_w = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
    uint hi2 = (K[base_w + 1u + lo_w + (d >> 4u)] >> ((d & 15u) * 2u)) & 0x03u;
    return (float(nib | (hi2 << 4u)) - 31.5) * sc;
}

float load_v_elem(uint base_w, uint d, float sc) {
    if (pc.kv_dtype == 0u) return uintBitsToFloat(V[base_w + d]);
    if (pc.kv_dtype == 1u) {
        vec2 h2 = unpackHalf2x16(V[base_w + (d >> 1u)]);
        return ((d & 1u) == 0u) ? h2.x : h2.y;
    }
    if (pc.kv_dtype == 2u) {
        int q = bitfieldExtract(int(V[base_w + 1u + (d >> 2u)]), int((d & 3u) * 8u), 8);
        return float(q) * sc;
    }
    if (pc.kv_dtype == 5u) {
        uint blk  = d >> 4u;
        uint sc_w = (((pc.head_dim + 15u) >> 4u) + 3u) >> 2u;
        uint fp8  = (V[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        uint nib  = (V[base_w + 1u + sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        return fp4_e2m1_to_f32(nib) * (sc * fp8_e4m3_pos_to_f32(fp8));
    }
    uint nib = (V[base_w + 1u + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
    if (pc.kv_dtype == 3u) return (float(nib) - 7.5) * sc;
    uint lo_w = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
    uint hi2 = (V[base_w + 1u + lo_w + (d >> 4u)] >> ((d & 15u) * 2u)) & 0x03u;
    return (float(nib | (hi2 << 4u)) - 31.5) * sc;
}
#endif

#ifdef SI_VK_WG_REDUCE_HELPERS
shared float s_wg_red[8];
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
bool kv_store_i8_or_nvfp4(bool is_v, uint dst_base, uint tid, float amax) {
    if (pc.kv_dtype == 2u) {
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
    if (pc.kv_dtype == 5u) {
        float head_scale = (amax > 0.0) ? (amax / (6.0 * 448.0)) : 0.0;
        if (tid == 0u) write_dst(is_v, dst_base, floatBitsToUint(head_scale));
        uint n_blks = (pc.head_dim + 15u) >> 4u;
        uint sc_w   = (n_blks + 3u) >> 2u;
        uint dat_w  = (((pc.head_dim + 1u) >> 1u) + 3u) >> 2u;
        float inv_head_6 = (head_scale > 0.0) ? (1.0 / (6.0 * head_scale)) : 0.0;
        if (tid < n_blks) {
            uint d0 = tid << 4u;
            uint d1 = min(d0 + 16u, pc.head_dim);
            float bam = 0.0;
            for (uint d = d0; d < d1; ++d) bam = max(bam, abs(s_vec[d]));
            s_fp8[tid] = (head_scale > 0.0) ? f32_to_fp8_e4m3_pos(bam * inv_head_6) : 0u;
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
        return true;
    }
    return false;
}
#endif

#endif
