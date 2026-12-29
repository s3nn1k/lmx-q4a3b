layout(buffer_reference, std430, buffer_reference_align = 4) buffer KVP { uint v[]; };

KVP kv_page(U32 tab, uint pos, uint pt) {
    uint pg = pos / pt;
    return KVP(uvec2(tab.v[2u * pg], tab.v[2u * pg + 1u]));
}

uint kv_row(uint pos, uint pt, uint n_kv, uint kvh, uint hw) {
    return ((pos % pt) * n_kv + kvh) * hw;
}

uint kv_words(uint hd, uint kvq) {
    switch (kvq) {
        case 0u: return hd / 2u;
        case 1u: return hd / 4u + hd / 64u;
        default: return hd / 8u + hd / 64u;
    }
}

uint kv_scale_base(uint hd, uint kvq) {
    return kvq == 2u ? hd / 8u : hd / 4u;
}

float kv_scale(KVP r, uint kb, uint hd, uint blk, uint kvq) {
    uint sw = r.v[kb + kv_scale_base(hd, kvq) + (blk >> 1)];
    return unpackHalf2x16(sw >> (16u * (blk & 1u))).x;
}

float kv_val(KVP r, uint kb, uint d, uint hd, uint kvq) {
    switch (kvq) {
        case 0u: return unpackHalf2x16(r.v[kb + (d >> 1)] >> (16u * (d & 1u))).x;
        case 1u: {
            uint w = r.v[kb + (d >> 2)];
            return float(int(w << (24u - 8u * (d & 3u))) >> 24) * kv_scale(r, kb, hd, d >> 5, kvq);
        }
        default: {
            uint w = r.v[kb + (d >> 3)];
            uint q = (w >> (4u * (d & 7u))) & 0xFu;
            return float(int(q << 28) >> 28) * kv_scale(r, kb, hd, d >> 5, kvq);
        }
    }
}

vec4 kv_q8x4(uint w) {
    return vec4(float(int(w << 24) >> 24), float(int(w << 16) >> 24), float(int(w << 8) >> 24), float(int(w) >> 24));
}

vec4 kv_q4x4(uint w, uint hi) {
    uint x = hi == 0u ? w : (w >> 16);
    return vec4(float(int(x << 28) >> 28), float(int(x << 24) >> 28), float(int(x << 20) >> 28), float(int(x << 16) >> 28));
}
