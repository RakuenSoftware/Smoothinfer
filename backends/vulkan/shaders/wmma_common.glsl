// Shared WMMA quantized weight dequantization and tile epilogue helpers for Smoothinfer Vulkan shaders.
// Expects B[], C[], sB[], sC[], sNvfp4Pair[], pc, and B_DTYPE to be declared by the including shader.
#ifndef SI_VK_WMMA_COMMON_GLSL
#define SI_VK_WMMA_COMMON_GLSL

uint read_u8(uint byte_off) {
    return (B[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

uint read_u16(uint byte_off) {
    uint wi = byte_off >> 2u;
    uint sh = (byte_off & 3u) * 8u;
    if (sh <= 16u) return (B[wi] >> sh) & 0xFFFFu;
    return (B[wi] >> 24u) | ((B[wi + 1u] & 0xFFu) << 8u);
}

uint read_u32(uint byte_off) {
    uint wi = byte_off >> 2u;
    uint sh = (byte_off & 3u) * 8u;
    if (sh == 0u) return B[wi];
    return (B[wi] >> sh) | (B[wi + 1u] << (32u - sh));
}

void store_tile(coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> mC,
                uint m_base, uint n_base, uint sg, uint lane) {
    if (m_base >= pc.M || n_base >= pc.N) return;
    uint out_stride = (pc.ldc > 0u) ? pc.ldc : pc.N;
    if (m_base + 16u <= pc.M && n_base + 16u <= pc.N && pc.beta == 0.0 && pc.alpha == 1.0) {
        coopMatStore(mC, C, m_base * out_stride + n_base, out_stride, gl_CooperativeMatrixLayoutRowMajor);
        return;
    }
    uint c_off = sg * 256u;
    coopMatStore(mC, sC, c_off, 16u, gl_CooperativeMatrixLayoutRowMajor);
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    for (uint idx = lane; idx < 256u; idx += 32u) {
        uint r = idx >> 4u;
        uint c = idx & 15u;
        uint gm = m_base + r;
        uint gn = n_base + c;
        if (gm < pc.M && gn < pc.N) {
            float v = pc.alpha * sC[c_off + idx];
            uint out_idx = gm * out_stride + gn;
            C[out_idx] = (pc.beta == 0.0) ? v : fma(pc.beta, C[out_idx], v);
        }
    }
    subgroupMemoryBarrierShared();
    subgroupBarrier();
}

void store_nvfp4_16_s14(uint dst, uint wa, uint wb, float sc_f32) {
    if (sc_f32 <= 3.99) {
        f16vec2 hsc = f16vec2(float16_t(sc_f32 * 16384.0));
        sB[dst + 0u] = pack_h2(bits_to_f16x2(nvfp4_byte_to_f16x2_s14( wa         & 0xFFu)) * hsc);
        sB[dst + 1u] = pack_h2(bits_to_f16x2(nvfp4_byte_to_f16x2_s14((wa >>  8u) & 0xFFu)) * hsc);
        sB[dst + 2u] = pack_h2(bits_to_f16x2(nvfp4_byte_to_f16x2_s14((wa >> 16u) & 0xFFu)) * hsc);
        sB[dst + 3u] = pack_h2(bits_to_f16x2(nvfp4_byte_to_f16x2_s14( wa >> 24u         )) * hsc);
        sB[dst + 4u] = pack_h2(bits_to_f16x2(nvfp4_byte_to_f16x2_s14( wb         & 0xFFu)) * hsc);
        sB[dst + 5u] = pack_h2(bits_to_f16x2(nvfp4_byte_to_f16x2_s14((wb >>  8u) & 0xFFu)) * hsc);
        sB[dst + 6u] = pack_h2(bits_to_f16x2(nvfp4_byte_to_f16x2_s14((wb >> 16u) & 0xFFu)) * hsc);
        sB[dst + 7u] = pack_h2(bits_to_f16x2(nvfp4_byte_to_f16x2_s14( wb >> 24u         )) * hsc);
    } else {
        f16vec2 k14 = f16vec2(float16_t(16384.0));
        f16vec2 hsc = f16vec2(float16_t(sc_f32));
        sB[dst + 0u] = pack_h2((bits_to_f16x2(nvfp4_byte_to_f16x2_s14( wa         & 0xFFu)) * k14) * hsc);
        sB[dst + 1u] = pack_h2((bits_to_f16x2(nvfp4_byte_to_f16x2_s14((wa >>  8u) & 0xFFu)) * k14) * hsc);
        sB[dst + 2u] = pack_h2((bits_to_f16x2(nvfp4_byte_to_f16x2_s14((wa >> 16u) & 0xFFu)) * k14) * hsc);
        sB[dst + 3u] = pack_h2((bits_to_f16x2(nvfp4_byte_to_f16x2_s14( wa >> 24u         )) * k14) * hsc);
        sB[dst + 4u] = pack_h2((bits_to_f16x2(nvfp4_byte_to_f16x2_s14( wb         & 0xFFu)) * k14) * hsc);
        sB[dst + 5u] = pack_h2((bits_to_f16x2(nvfp4_byte_to_f16x2_s14((wb >>  8u) & 0xFFu)) * k14) * hsc);
        sB[dst + 6u] = pack_h2((bits_to_f16x2(nvfp4_byte_to_f16x2_s14((wb >> 16u) & 0xFFu)) * k14) * hsc);
        sB[dst + 7u] = pack_h2((bits_to_f16x2(nvfp4_byte_to_f16x2_s14( wb >> 24u         )) * k14) * hsc);
    }
}

void store_nvfp4_32(uint sb_dst, uint w0, uint w1, uint w2, uint w3, float sc0, float sc1) {
    store_nvfp4_16_s14(sb_dst + 0u, w0, w1, sc0);
    store_nvfp4_16_s14(sb_dst + 8u, w2, w3, sc1);
}

void dequant_store_b_shared(uint kk, uint n_g, uint sb_dst, uint nb32, uint nb256,
                            bool q6_reload, inout float q6_d,
                            inout uint q6_s0, inout uint q6_s1, inout uint q6_s2, inout uint q6_s3) {
    if (B_DTYPE == 3u) {
        uint blk  = kk >> 5u;
        uint boff = (n_g * nb32 + blk) * 34u;
        bool unal = (boff & 2u) != 0u;
        uint wi   = boff >> 2u;
        uint prev = B[wi];
        f16vec2 hd = f16vec2(float16_t(unal ? unpackHalf2x16(prev).y : unpackHalf2x16(prev).x));
        for (uint g = 0u; g < 8u; ++g) {
            uint next = B[wi + 1u + g];
            uint w = unal ? next : ((prev >> 16u) | (next << 16u));
            prev = next;
            f16vec2 w01, w23;
            unpack_i8_h2(w, hd, w01, w23);
            sB[sb_dst + (g << 1u) + 0u] = pack_h2(w01);
            sB[sb_dst + (g << 1u) + 1u] = pack_h2(w23);
        }
    } else if (B_DTYPE == 6u) {
        uint blk  = kk >> 8u;
        uint u    = (kk >> 5u) & 7u;
        uint boff = (n_g * nb256 + blk) * 210u;
        bool unal = (boff & 2u) != 0u;
        if (q6_reload) {
            uint dw = B[(boff + 208u) >> 2u];
            q6_d = unal ? unpackHalf2x16(dw).y : unpackHalf2x16(dw).x;
            uint swi = (boff + 192u) >> 2u;
            uint c0 = B[swi + 0u]; uint c1 = B[swi + 1u]; uint c2 = B[swi + 2u]; uint c3 = B[swi + 3u];
            uint c4 = B[swi + 4u];
            q6_s0 = unal ? ((c0 >> 16u) | (c1 << 16u)) : c0;
            q6_s1 = unal ? ((c1 >> 16u) | (c2 << 16u)) : c1;
            q6_s2 = unal ? ((c2 >> 16u) | (c3 << 16u)) : c2;
            q6_s3 = unal ? ((c3 >> 16u) | (c4 << 16u)) : c3;
        }
        uint n = u >> 2u;
        uint t = u & 3u;
        uint spair_w = (u < 2u) ? q6_s0 : ((u < 4u) ? q6_s1 : ((u < 6u) ? q6_s2 : q6_s3));
        uint spair   = spair_w >> ((u & 1u) * 16u);
        f16vec2 hds0 = f16vec2(float16_t(q6_d * float(bitfieldExtract(int(spair), 0, 8))));
        f16vec2 hds1 = f16vec2(float16_t(q6_d * float(bitfieldExtract(int(spair), 8, 8))));

        uint ql_wi = (boff + n * 64u + (t & 1u) * 32u) >> 2u;
        uint qh_wi = (boff + 128u + n * 32u) >> 2u;
        uint lo_sh = (t >= 2u) ? 4u : 0u;
        uint qh_sh = t * 2u;
        uint ql_c = B[ql_wi];
        uint qh_c = B[qh_wi];
        for (uint g = 0u; g < 8u; ++g) {
            uint ql_n = B[ql_wi + g + 1u];
            uint qh_n = B[qh_wi + g + 1u];
            uint ql4 = unal ? ((ql_c >> 16u) | (ql_n << 16u)) : ql_c;
            uint qh4 = unal ? ((qh_c >> 16u) | (qh_n << 16u)) : qh_c;
            ql_c = ql_n; qh_c = qh_n;
            f16vec2 w01, w23;
            unpack_q6_h2(ql4, qh4, lo_sh, qh_sh, (g < 4u) ? hds0 : hds1, w01, w23);
            sB[sb_dst + (g << 1u) + 0u] = pack_h2(w01);
            sB[sb_dst + (g << 1u) + 1u] = pack_h2(w23);
        }
    } else if (B_DTYPE == 4u) {
        uint blk  = kk >> 5u;
        uint boff = (n_g * nb32 + blk) * 18u;
        float d   = unpackHalf2x16(read_u16(boff)).x;
        for (uint g = 0u; g < 4u; ++g) {
            uint w = read_u32(boff + 2u + (g << 2u));
            sB[sb_dst + (g << 1u) + 0u] = pack_f16_rte(vec2(float(int(w & 0x0Fu) - 8), float(int((w >>  8u) & 0x0Fu) - 8)) * d);
            sB[sb_dst + (g << 1u) + 1u] = pack_f16_rte(vec2(float(int((w >> 16u) & 0x0Fu) - 8), float(int((w >> 24u) & 0x0Fu) - 8)) * d);
            uint wh = w >> 4u;
            sB[sb_dst + 8u + (g << 1u) + 0u] = pack_f16_rte(vec2(float(int(wh & 0x0Fu) - 8), float(int((wh >>  8u) & 0x0Fu) - 8)) * d);
            sB[sb_dst + 8u + (g << 1u) + 1u] = pack_f16_rte(vec2(float(int((wh >> 16u) & 0x0Fu) - 8), float(int((wh >> 24u) & 0x0Fu) - 8)) * d);
        }
    } else if (B_DTYPE == 1u) {
        uint w_base = (n_g * pc.K + kk) >> 1u;
        for (uint g = 0u; g < 16u; ++g) sB[sb_dst + g] = B[w_base + g];
    } else if (B_DTYPE == 2u) {
        uint w_base = (n_g * pc.K + kk) >> 1u;
        for (uint g = 0u; g < 16u; ++g) {
            uint pk = B[w_base + g];
            sB[sb_dst + g] = pack_f16_rte(vec2(uintBitsToFloat((pk & 0xFFFFu) << 16u), uintBitsToFloat(pk & 0xFFFF0000u)));
        }
    } else if (B_DTYPE == 0u) {
        uint w_base = n_g * pc.K + kk;
        for (uint g = 0u; g < 16u; ++g) {
            sB[sb_dst + g] = pack_f16_rte(vec2(uintBitsToFloat(B[w_base + (g << 1u)]), uintBitsToFloat(B[w_base + (g << 1u) + 1u])));
        }
    } else if (B_DTYPE == 7u) {
        uint byte_base = n_g * pc.K + kk;
        for (uint g = 0u; g < 8u; ++g) {
            uint w = read_u32(byte_base + (g << 2u));
            sB[sb_dst + (g << 1u) + 0u] = pack_f16_rte(vec2(fp8_e4m3_to_f32(w & 0xFFu), fp8_e4m3_to_f32((w >> 8u) & 0xFFu)));
            sB[sb_dst + (g << 1u) + 1u] = pack_f16_rte(vec2(fp8_e4m3_to_f32((w >> 16u) & 0xFFu), fp8_e4m3_to_f32((w >> 24u) & 0xFFu)));
        }
    } else if (B_DTYPE == 8u) {
        uint blk  = kk >> 5u;
        uint boff = (n_g * nb32 + blk) * 17u;
        uint e    = read_u8(boff);
        float sc  = (e == 255u) ? 0.0 : uintBitsToFloat((e < 2u) ? (0x00400000u << e) : (e << 23u));
        for (uint g = 0u; g < 4u; ++g) {
            uint w = read_u32(boff + 1u + (g << 2u));
            sB[sb_dst + (g << 1u) + 0u] = pack_f16_rte(vec2(kFp4Lut[w & 0x0Fu], kFp4Lut[(w >> 8u) & 0x0Fu]) * sc);
            sB[sb_dst + (g << 1u) + 1u] = pack_f16_rte(vec2(kFp4Lut[(w >> 16u) & 0x0Fu], kFp4Lut[(w >> 24u) & 0x0Fu]) * sc);
            uint wh = w >> 4u;
            sB[sb_dst + 8u + (g << 1u) + 0u] = pack_f16_rte(vec2(kFp4Lut[wh & 0x0Fu], kFp4Lut[(wh >> 8u) & 0x0Fu]) * sc);
            sB[sb_dst + 8u + (g << 1u) + 1u] = pack_f16_rte(vec2(kFp4Lut[(wh >> 16u) & 0x0Fu], kFp4Lut[(wh >> 24u) & 0x0Fu]) * sc);
        }
    } else if (B_DTYPE == 9u) {
        uint blk = kk >> 8u;
        uint u   = (kk >> 5u) & 7u;
        uint bw  = (n_g * nb256 + blk) * 44u;
        vec2 dd  = unpackHalf2x16(B[bw]);
        uint sc, mn;
        get_scale_min_k4_words(u, B[bw + 1u], B[bw + 2u], B[bw + 3u], sc, mn);
        float ds = dd.x * float(sc);
        float dm = -dd.y * float(mn);
        uint qh_w = bw + 4u;
        uint qs_w = bw + 12u + (u >> 1u) * 8u;
        uint sh = (u & 1u) * 4u;
        for (uint g = 0u; g < 8u; ++g) {
            uint q4 = B[qs_w + g] >> sh;
            uint qh = B[qh_w + g];
            float v0 = fma(float((q4 & 0x0Fu) | (((qh >> u) & 1u) << 4u)), ds, dm);
            float v1 = fma(float(((q4 >>  8u) & 0x0Fu) | ((((qh >>  8u) >> u) & 1u) << 4u)), ds, dm);
            float v2 = fma(float(((q4 >> 16u) & 0x0Fu) | ((((qh >> 16u) >> u) & 1u) << 4u)), ds, dm);
            float v3 = fma(float(((q4 >> 24u) & 0x0Fu) | ((((qh >> 24u) >> u) & 1u) << 4u)), ds, dm);
            sB[sb_dst + (g << 1u) + 0u] = pack_f16_rte(vec2(v0, v1));
            sB[sb_dst + (g << 1u) + 1u] = pack_f16_rte(vec2(v2, v3));
        }
    } else if (B_DTYPE == 11u) {
        uint nib_cols = pc.K >> 1u;
        uint sc_cols  = pc.K >> 4u;
        uint row_byte = n_g * (nib_cols + sc_cols);
        uint nib_off  = row_byte + (kk >> 1u);
        uint sc_off   = row_byte + nib_cols + (kk >> 4u);
        float sc0 = fp8_e4m3_pos_to_f32(read_u8(sc_off + 0u));
        float sc1 = fp8_e4m3_pos_to_f32(read_u8(sc_off + 1u));
        store_nvfp4_32(sb_dst, read_u32(nib_off + 0u), read_u32(nib_off + 4u),
                       read_u32(nib_off + 8u), read_u32(nib_off + 12u), sc0, sc1);
    }
}

#endif
