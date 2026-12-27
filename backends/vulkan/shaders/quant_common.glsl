// Shared GGML/activation helpers for Smoothinfer Vulkan compute shaders.
#ifndef SI_VK_QUANT_COMMON_GLSL
#define SI_VK_QUANT_COMMON_GLSL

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

#endif
