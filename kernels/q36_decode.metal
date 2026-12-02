#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

static inline float q36_rope_neox(float value, float paired, uint dim, uint position) {
    if (dim >= 64) return value;
    const uint pair_index = dim < 32 ? dim : dim - 32;
    const float angle = float(position) * pow(10000000.0f, -float(pair_index) / 32.0f);
    return dim < 32 ? value * cos(angle) - paired * sin(angle)
                    : value * cos(angle) + paired * sin(angle);
}

static inline float q36_rope_imrope(float value, float paired, uint dim, uint4 position) {
    if (dim >= 64) return value;
    const uint pair_index = dim < 32 ? dim : dim - 32;
    uint axis_position = position.x;
    if (pair_index % 3 == 1 && pair_index < 33) axis_position = position.y;
    else if (pair_index % 3 == 2 && pair_index < 30) axis_position = position.z;
    else if (pair_index % 3 != 0 || pair_index >= 33) axis_position = position.w;
    const float angle = float(axis_position) * pow(10000000.0f, -float(pair_index) / 32.0f);
    return dim < 32 ? value * cos(angle) - paired * sin(angle)
                    : value * cos(angle) + paired * sin(angle);
}

struct MatVecParams {
    uint input_count;
    uint output_count;
    uint row_bytes;
};

struct MatMulParams {
    uint input_count;
    uint output_count;
    uint token_count;
    uint row_bytes;
};

struct ExpertMatMulParams {
    uint input_count;
    uint output_count;
    uint token_count;
    uint row_bytes;
    uint expert_bytes;
    uint route_input;
};

struct BlockQ8_0 { half d; char qs[32]; };
struct BlockQ4_0 { half d; uchar qs[16]; };
struct BlockQ4_K { half d; half dmin; uchar scales[12]; uchar qs[128]; };
struct BlockQ6_K { uchar ql[128]; uchar qh[64]; char scales[16]; half d; };

static inline uint q36_q4_cache_code(float value, float scale) {
    if (scale == 0.0f) return 8U;
    return uint(clamp(int(floor(value / scale + 8.5f)), 0, 15));
}

static inline void q36_q4_cache_pack(device BlockQ4_0 * block, float low_value,
                                      float high_value, ushort lane) {
    const float maximum = simd_max(max(low_value, high_value));
    const float minimum = simd_min(min(low_value, high_value));
    const float extreme = maximum >= -minimum ? maximum : minimum;
    const half stored_scale = extreme == 0.0f ? 0.0h : half(-extreme / 8.0f);
    const float scale = float(stored_scale);
    if (lane == 0) block->d = stored_scale;
    if (lane < 16) {
        const uint low = q36_q4_cache_code(low_value, scale);
        const uint high = q36_q4_cache_code(high_value, scale);
        block->qs[lane] = uchar(low | (high << 4));
    }
}

static inline float q36_q4_cache_block_load(device const BlockQ4_0 * block, uint within) {
    const uchar packed = block->qs[within % 16];
    const uchar code = within < 16 ? packed & 0x0f : packed >> 4;
    return float(block->d) * float(int(code) - 8);
}

static inline float q36_q4_cache_nibble_load(device const BlockQ4_0 * block,
                                              uint nibble, bool high) {
    const uchar packed = block->qs[nibble];
    const uchar code = high ? packed >> 4 : packed & 0x0f;
    return float(block->d) * float(int(code) - 8);
}

static inline float q36_q4_cache_load(device const BlockQ4_0 * cache,
                                       ulong vector_index, uint dim) {
    return q36_q4_cache_block_load(cache + vector_index * 8 + dim / 32, dim % 32);
}

// Minimal dependency closure adapted from pinned llama.cpp kernel_mul_mm.  A is
// direct GGUF packed row-major weights; B and C are token-major float matrices.
template<typename Block, short NL, void (*DQ)(device const Block *, short, thread half4x4 &)>
static inline void q36_matmul_packed(device const uchar * weights,
                                     device const float * input,
                                     device float * output,
                                     constant MatMulParams & p,
                                     threadgroup uchar * memory,
                                     uint2 group, ushort thread_index,
                                     ushort simdgroup_index) {
    threadgroup half * a = (threadgroup half *) memory;
    threadgroup half * b = (threadgroup half *) (memory + 4096);
    constexpr short rows = 64;
    constexpr short tokens = 32;
    constexpr short depth = 32;
    constexpr short load_a = 2;
    constexpr short load_b = 4;
    const uint row0 = group.y * rows;
    const uint token0 = group.x * tokens;
    const short valid_rows = short(min(ulong(rows), ulong(p.output_count - row0)));
    const short valid_tokens = short(min(ulong(tokens), ulong(p.token_count - token0)));
    const short local_row = min(short(thread_index / load_a), short(valid_rows - 1));
    const short local_token = min(short(thread_index / load_b), short(valid_tokens - 1));
    short il = short(thread_index % load_a);
    const short block_offset = il / NL;
    device const Block * x = (device const Block *)
        (weights + ulong(row0 + uint(local_row)) * p.row_bytes) + block_offset;
    const short input_lane = 8 * short(thread_index % load_b);
    device const float * y = input + ulong(token0 + uint(local_token)) * p.input_count + input_lane;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 accum[8];
    for (short i = 0; i < 8; ++i) accum[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint k = 0; k < p.input_count; k += depth) {
        half4x4 temporary;
        DQ(x, il, temporary);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short i = 0; i < 16; ++i) {
            const short sx = 2 * short(thread_index % load_a) + i / 8;
            const short sy = short(thread_index / load_a) / 8;
            const short lx = short(thread_index / load_a) % 8;
            const short ly = i % 8;
            a[64 * (8 * sx + sy) + 8 * ly + lx] = temporary[i / 4][i % 4];
        }
        const short sx = short(thread_index % load_b);
        const short sy = short(thread_index / load_b) / 8;
        const short ly = short(thread_index / load_b) % 8;
        const short ib = 4 * sx + sy;
        half4 loaded = half4(0.0h);
        if (k + uint(input_lane) < p.input_count) {
            loaded = half4(float4(y[0], y[1], y[2], y[3]));
        }
        *(threadgroup half4 *)(b + 64 * ib + 8 * ly) = loaded;
        if (k + uint(input_lane) + 4U < p.input_count) {
            *(threadgroup half4 *)(b + 64 * ib + 8 * ly + 4) =
                half4(float4(y[4], y[5], y[6], y[7]));
        } else {
            *(threadgroup half4 *)(b + 64 * ib + 8 * ly + 4) = half4(0.0h);
        }
        il = (il + 2 < NL) ? il + 2 : il % 2;
        x = (il < 2) ? x + (2 + NL - 1) / NL : x;
        y += depth;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half * aa = a + 4 * 64 * (simdgroup_index % 2);
        threadgroup const half * bb = b + 2 * 64 * (simdgroup_index / 2);
        for (short ik = 0; ik < 4; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; ++i) simdgroup_load(ma[i], aa + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; ++i) simdgroup_load(mb[i], bb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; ++i) simdgroup_multiply_accumulate(accum[i], mb[i / 4], ma[i % 4], accum[i]);
            aa += 8 * 64;
            bb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * temporary = (threadgroup float *) memory +
        32 * (simdgroup_index & 1) + 16 * (simdgroup_index >> 1) * rows;
    for (short i = 0; i < 8; ++i) {
        simdgroup_store(accum[i], temporary + 8 * (i % 4) + 8 * rows * (i / 4), rows, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index == 0) {
        for (uint j = thread_index; j < uint(valid_tokens); j += tokens) {
            device float * destination = output + ulong(token0 + j) * p.output_count + row0;
            threadgroup float * source = (threadgroup float *) memory + j * rows;
            for (uint i = 0; i < uint(valid_rows); ++i) destination[i] = source[i];
        }
    }
}

template<short TOKEN_TILE, typename Block, short NL, void (*DQ)(device const Block *, short, thread half4x4 &)>
static inline void q36_matmul_tensor(device const uchar * weights,
                                     device const float * input,
                                     device float * output,
                                     constant MatMulParams & p,
                                     threadgroup uchar * memory,
                                     uint2 group, ushort thread_index) {
    constexpr int tile_rows = 64;
    constexpr int tile_tokens = TOKEN_TILE;
    constexpr int tile_depth = 32;
    constexpr int work_items = tile_rows * 2;
    constexpr int threads = 128;
    const int row0 = int(group.y) * tile_rows;
    const int token0 = int(group.x) * tile_tokens;
    threadgroup half * staged = (threadgroup half *) memory;
    auto staged_tensor = tensor(staged, dextents<int32_t, 2>(tile_depth, tile_rows));
    device float * input_base = (device float *) input;
    auto input_tensor = tensor(input_base, dextents<int32_t, 2>(int(p.input_count), int(p.token_count)),
                               array<int, 2>({1, int(p.input_count)}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(tile_tokens, tile_rows, static_cast<int>(dynamic_extent),
                                             false, true, true,
                                             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> multiply;
    auto destination = multiply.template get_destination_cooperative_tensor<decltype(input_tensor), decltype(staged_tensor), float>();
    for (int depth0 = 0; depth0 < int(p.input_count); depth0 += tile_depth) {
        for (int work = int(thread_index); work < work_items; work += threads) {
            const int row = work / 2;
            const int chunk = work % 2;
            const int depth = depth0 + chunk * 16;
            if (row0 + row < int(p.output_count) && depth < int(p.input_count)) {
                device const Block * source = (device const Block *)
                    (weights + ulong(row0 + row) * p.row_bytes) + depth / (16 * NL);
                half4x4 values;
                DQ(source, short((depth / 16) % NL), values);
                for (short i = 0; i < 16; ++i) staged[row * tile_depth + chunk * 16 + i] = values[i/4][i%4];
            } else {
                for (short i = 0; i < 16; ++i) staged[row * tile_depth + chunk * 16 + i] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int extent = min(tile_depth, int(p.input_count) - depth0);
        auto a = tensor(staged, dextents<int32_t, 2>(extent, tile_rows), array<int, 2>({1, tile_depth}));
        auto b = tensor(input_base + depth0 + token0 * int(p.input_count),
                        dextents<int32_t, 2>(extent, int(p.token_count) - token0),
                        array<int, 2>({1, int(p.input_count)}));
        multiply.run(b, a, destination);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto out = tensor(output, dextents<int32_t, 2>(int(p.output_count), int(p.token_count)),
                      array<int, 2>({1, int(p.output_count)}));
    destination.store(out.slice(row0, token0));
}

static inline float q8_value(device const uchar * row, uint index) {
    device const BlockQ8_0 * block = (device const BlockQ8_0 *) row + index / 32;
    return float(block->d) * float(block->qs[index % 32]);
}

static inline uchar2 q4_scale_min(device const uchar * scales, uint group) {
    return group < 4
        ? uchar2(scales[group] & 63, scales[group + 4] & 63)
        : uchar2((scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
                 (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4));
}

static inline float q4_value(device const uchar * row, uint index) {
    device const BlockQ4_K * block = (device const BlockQ4_K *) row + index / 256;
    const uint local = index % 256;
    const uint half_block = local / 64;
    const uint within = local % 64;
    const uint group = half_block * 2 + within / 32;
    const uchar2 scale_min = q4_scale_min(block->scales, group);
    const uchar packed = block->qs[half_block * 32 + within % 32];
    const uint quant = within < 32 ? packed & 15 : packed >> 4;
    return float(block->d) * float(scale_min.x) * float(quant)
         - float(block->dmin) * float(scale_min.y);
}

static inline float q6_value(device const uchar * row, uint index) {
    device const BlockQ6_K * block = (device const BlockQ6_K *) row + index / 256;
    const uint local = index % 256;
    const uint half_block = local / 128;
    const uint within = local % 128;
    const uint lane = within % 32;
    const uint quadrant = within / 32;
    const uint ql_base = half_block * 64;
    const uint qh_base = half_block * 32;
    const uchar low_byte = block->ql[ql_base + lane + ((quadrant & 1) ? 32 : 0)];
    const uint low = quadrant < 2 ? low_byte & 15 : low_byte >> 4;
    const uint high = (block->qh[qh_base + lane] >> (2 * quadrant)) & 3;
    const int quant = int(low | (high << 4)) - 32;
    const int scale = int(block->scales[half_block * 8 + lane / 16 + 2 * quadrant]);
    return float(block->d) * float(scale * quant);
}

static inline void q36_dequant_f32(device const float4x4 * block, short il, thread half4x4 & result) {
    (void) il;
    result = half4x4(*block);
}

static inline void q36_dequant_f16(device const half4x4 * block, short il, thread half4x4 & result) {
    (void) il;
    result = *block;
}

static inline void q36_dequant_q8(device const BlockQ8_0 * block, short il, thread half4x4 & result) {
    device const packed_char4 * values = (device const packed_char4 *) block->qs;
    const float scale = float(block->d);
    for (short i = 0; i < 4; ++i) result[i] = half4(float4(values[4 * il + i]) * scale);
}

static inline void q36_dequant_q4(device const BlockQ4_K * block, short il, thread half4x4 & result) {
    device const uchar * values = block->qs + (il / 4) * 32 + 16 * (il & 1);
    const short scale_group = (il / 4) * 2;
    const uchar2 sm = q4_scale_min(block->scales, uint(scale_group + il / 2 % 2));
    il &= 3;
    const float scale = float(block->d) * float(sm.x) * (il < 2 ? 1.0f : 1.0f / 16.0f);
    const float minimum = float(block->dmin) * float(sm.y);
    const ushort mask = il < 2 ? 0x0f : 0xf0;
    for (short i = 0; i < 16; ++i) result[i / 4][i % 4] = half(scale * float(values[i] & mask) - minimum);
}

static inline void q36_dequant_q6(device const BlockQ6_K * block, short il, thread half4x4 & result) {
    device const ushort * low = (device const ushort *) block->ql;
    device const ushort * high = (device const ushort *) block->qh;
    low += 32 * (il / 8) + 16 * ((il / 2) & 1) + 8 * (il & 1);
    high += 16 * (il / 8) + 8 * (il & 1);
    const float combined = float(block->d) * float(block->scales[(il % 2) + 2 * (il / 2)]);
    il = (il / 2) & 3;
    const uint mask_high = il > 1 ? (il > 2 ? 0xc0c0c0c0 : 0x30303030) : (il > 0 ? 0x0c0c0c0c : 0x03030303);
    const uint mask_low = il > 1 ? 0xf0f0f0f0 : 0x0f0f0f0f;
    const uchar shift_right_high = il > 2 ? 2 : 0;
    const uchar shift_left_high = il > 1 ? 0 : (il > 0 ? 2 : 4);
    const uchar shift_right_low = il > 1 ? 4 : 0;
    for (short i = 0; i < 4; ++i) {
        const uint lows = (uint(low[2*i]) | (uint(low[2*i+1]) << 16)) & mask_low;
        const uint highs = (uint(high[2*i]) | (uint(high[2*i+1]) << 16)) & mask_high;
        const uint q = ((highs << shift_left_high) >> shift_right_high) | (lows >> shift_right_low);
        result[i][0] = half(combined * (float(q & 0xff) - 32.0f));
        result[i][1] = half(combined * (float((q >> 8) & 0xff) - 32.0f));
        result[i][2] = half(combined * (float((q >> 16) & 0xff) - 32.0f));
        result[i][3] = half(combined * (float((q >> 24) & 0xff) - 32.0f));
    }
}

kernel void q36_matmul_f32(device const uchar * weights [[buffer(0)]], device const float * input [[buffer(1)]],
                           device float * output [[buffer(2)]], constant MatMulParams & p [[buffer(3)]],
                           threadgroup uchar * memory [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                           ushort thread_index [[thread_index_in_threadgroup]],
                           ushort simdgroup_index [[simdgroup_index_in_threadgroup]]) {
    (void) simdgroup_index;
    q36_matmul_tensor<128, float4x4, 1, q36_dequant_f32>(weights, input, output, p, memory, group, thread_index);
}

kernel void q36_matmul_f16(device const uchar * weights [[buffer(0)]], device const float * input [[buffer(1)]],
                           device float * output [[buffer(2)]], constant MatMulParams & p [[buffer(3)]],
                           threadgroup uchar * memory [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                           ushort thread_index [[thread_index_in_threadgroup]],
                           ushort simdgroup_index [[simdgroup_index_in_threadgroup]]) {
    (void) simdgroup_index;
    q36_matmul_tensor<128, half4x4, 1, q36_dequant_f16>(weights, input, output, p, memory, group, thread_index);
}

kernel void q36_matmul_q8_0(device const uchar * weights [[buffer(0)]], device const float * input [[buffer(1)]],
                            device float * output [[buffer(2)]], constant MatMulParams & p [[buffer(3)]],
                            threadgroup uchar * memory [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                            ushort thread_index [[thread_index_in_threadgroup]],
                            ushort simdgroup_index [[simdgroup_index_in_threadgroup]]) {
    (void) simdgroup_index;
    q36_matmul_tensor<128, BlockQ8_0, 2, q36_dequant_q8>(weights, input, output, p, memory, group, thread_index);
}

kernel void q36_matmul_q4_k(device const uchar * weights [[buffer(0)]], device const float * input [[buffer(1)]],
                            device float * output [[buffer(2)]], constant MatMulParams & p [[buffer(3)]],
                            threadgroup uchar * memory [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                            ushort thread_index [[thread_index_in_threadgroup]],
                            ushort simdgroup_index [[simdgroup_index_in_threadgroup]]) {
    (void) simdgroup_index;
    q36_matmul_tensor<128, BlockQ4_K, 16, q36_dequant_q4>(weights, input, output, p, memory, group, thread_index);
}

kernel void q36_matmul_q6_k(device const uchar * weights [[buffer(0)]], device const float * input [[buffer(1)]],
                            device float * output [[buffer(2)]], constant MatMulParams & p [[buffer(3)]],
                            threadgroup uchar * memory [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                            ushort thread_index [[thread_index_in_threadgroup]],
                            ushort simdgroup_index [[simdgroup_index_in_threadgroup]]) {
    (void) simdgroup_index;
    q36_matmul_tensor<128, BlockQ6_K, 16, q36_dequant_q6>(weights, input, output, p, memory, group, thread_index);
}

kernel void q36_matmul_q4_expert(device const uchar * weights [[buffer(0)]], device const float * input [[buffer(1)]],
                                 device float * output [[buffer(2)]], constant MatMulParams & p [[buffer(3)]],
                                 threadgroup uchar * memory [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                                 ushort thread_index [[thread_index_in_threadgroup]]) {
    q36_matmul_tensor<32, BlockQ4_K, 16, q36_dequant_q4>(weights, input, output, p, memory, group, thread_index);
}

kernel void q36_route_map(device const uint * selected [[buffer(0)]], device uint * counts [[buffer(1)]],
                          device uint * ids [[buffer(2)]], constant uint & token_count [[buffer(3)]],
                          uint expert [[thread_position_in_grid]]) {
    if (expert >= 256) return;
    uint count = 0;
    for (uint token = 0; token < token_count; ++token) {
        for (uint choice = 0; choice < 8; ++choice) {
            const uint route = token * 8 + choice;
            if (selected[route] == expert) ids[expert * token_count + count++] = route;
        }
    }
    counts[expert] = count;
}

kernel void q36_matmul_q4_id(device const uchar * weights [[buffer(0)]], device const float * input [[buffer(1)]],
                             device const uint * counts [[buffer(2)]], device const uint * ids [[buffer(3)]],
                             device float * output [[buffer(4)]], constant ExpertMatMulParams & p [[buffer(5)]],
                             threadgroup uchar * memory [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
                             ushort thread_index [[thread_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr short nr0 = 64, nr1 = 32, nk = 32, nl0 = 2, nl1 = 4;
    const uint expert = group.z, row0 = group.y * nr0, route0 = group.x * nr1;
    const uint expert_routes = counts[expert];
    if (route0 >= expert_routes) return;
    const short valid_rows = short(min(ulong(nr0), ulong(p.output_count - row0)));
    const short valid_routes = short(min(ulong(nr1), ulong(expert_routes - route0)));
    const short local_row = min(short(thread_index / nl0), short(valid_rows - 1));
    const short local_route = min(short(thread_index / nl1), short(valid_routes - 1));
    const short il0 = short(thread_index % nl0);
    short il = il0;
    device const BlockQ4_K * x = (device const BlockQ4_K *)
        (weights + ulong(expert) * p.expert_bytes + ulong(row0 + uint(local_row)) * p.row_bytes);
    const uint route_id = ids[expert * p.token_count + route0 + uint(local_route)];
    const uint source_row = p.route_input != 0 ? route_id : route_id / 8;
    const short iy = 8 * short(thread_index % nl1);
    device const float * y = input + ulong(source_row) * p.input_count + iy;
    threadgroup half * a = (threadgroup half *) memory;
    threadgroup half * b = (threadgroup half *) (memory + 4096);
    auto ta = tensor<threadgroup half, dextents<int32_t,2>, tensor_inline>(a, dextents<int32_t,2>(nk,nr0));
    auto tb = tensor<threadgroup half, dextents<int32_t,2>, tensor_inline>(b, dextents<int32_t,2>(nr1,nk));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(nr1,nr0,nk,false,true,false,
                                             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> multiply;
    auto destination = multiply.get_destination_cooperative_tensor<decltype(ta),decltype(tb),float>();
    for (uint depth0 = 0; depth0 < p.input_count; depth0 += nk) {
        half4x4 values;
        q36_dequant_q4(x + il0 / 16, il, values);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short i=0;i<16;++i) {
            const short sx=2*il0+i/8, sy=short(thread_index/nl0)/8;
            const short lx=i%8, ly=short(thread_index/nl0)%8;
            a[nk*(8*sy+ly)+8*sx+lx]=values[i/4][i%4];
        }
        const short sx=short(thread_index%nl1), sy=short(thread_index/nl1)/8;
        const short ly=short(thread_index/nl1)%8;
        *(threadgroup half2x4 *)(b + nk*(8*sy+ly)+8*sx)=half2x4(*((device const float2x4 *)y));
        il = (il + 2 < 16) ? il + 2 : il % 2;
        x = (il < 2) ? x + 1 : x;
        y += nk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sb=tb.slice(0,0);
        auto sa=ta.slice(0,0);
        multiply.run(sb,sa,destination);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto staged = tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>((threadgroup float *)memory,
                                                                             dextents<int32_t,2>(nr0,nr1));
    destination.store(staged);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j=short(simdgroup);j<valid_routes;j+=4) {
        const uint id=ids[expert*p.token_count+route0+uint(j)];
        device float * dst=output+ulong(id)*p.output_count+row0;
        threadgroup float * src=(threadgroup float *)memory+j*nr0;
        for(uint i=lane;i<uint(valid_rows);i+=32) dst[i]=src[i];
    }
}

kernel void q36_weight_routes(device float * output [[buffer(0)]], device const float * routes [[buffer(1)]],
                              device const float * weights [[buffer(2)]], constant uint2 & shape [[buffer(3)]],
                              uint2 i [[thread_position_in_grid]]) {
    if(i.x>=shape.x||i.y>=shape.y)return;
    float sum=0.0f;
    for(uint choice=0;choice<8;++choice){const uint route=i.y*8+choice;
        sum+=routes[ulong(route)*shape.x+i.x]*weights[route];}
    output[ulong(i.y)*shape.x+i.x]=sum;
}

#define DEFINE_MATVEC(name, expression) \
kernel void name(device const uchar * weights [[buffer(0)]], \
                 device const float * input [[buffer(1)]], \
                 device float * output [[buffer(2)]], \
                 constant MatVecParams & p [[buffer(3)]], \
                 ushort lane [[thread_index_in_simdgroup]], \
                 uint row [[threadgroup_position_in_grid]]) { \
    if (row >= p.output_count) return; \
    device const uchar * row_data = weights + ulong(row) * p.row_bytes; \
    float sum = 0.0f; \
    for (uint i = lane; i < p.input_count; i += 32) { \
        sum += (expression) * input[i]; \
    } \
    sum = simd_sum(sum); \
    if (lane == 0) output[row] = sum; \
}

DEFINE_MATVEC(q36_matvec_f32, ((device const float *) row_data)[i])

// Adapted from pinned llama.cpp ggml-metal's kernel_mul_mv_q6_K_f32_impl.
kernel void q36_matvec_q6_k(device const uchar * weights [[buffer(0)]],
                            device const float * input [[buffer(1)]],
                            device float * output [[buffer(2)]],
                            constant MatVecParams & p [[buffer(3)]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort simdgroup [[simdgroup_index_in_threadgroup]],
                            uint group [[threadgroup_position_in_grid]]) {
    constexpr ushort rows = 2;
    constexpr ushort simdgroups = 2;
    const uint first_row = (group * simdgroups + simdgroup) * rows;
    if (first_row >= p.output_count) return;
    const uint block_count = p.input_count / 256;
    const ushort thread_pair = lane / 2;
    const ushort block_phase = lane % 2;
    const ushort half_block = thread_pair / 8;
    const ushort element4 = thread_pair % 8;
    const ushort element0 = 4 * element4;
    const ushort scale_index = 8 * half_block + element0 / 16;
    const ushort input_offset = 128 * half_block + element0;
    const ushort low_offset = 64 * half_block + element0;
    const ushort high_offset = 32 * half_block + element0;
    float sums[rows] = { 0.0f, 0.0f };
    for (uint block = block_phase; block < block_count; block += 2) {
        float values[16];
        device const float * y = input + block * 256 + input_offset;
        for (ushort i = 0; i < 4; ++i) {
            values[4*i] = y[i];
            values[4*i + 1] = y[i + 32];
            values[4*i + 2] = y[i + 64];
            values[4*i + 3] = y[i + 96];
        }
        for (ushort row = 0; row < rows; ++row) {
            if (first_row + row >= p.output_count) break;
            device const BlockQ6_K * quant = (device const BlockQ6_K *)
                (weights + ulong(first_row + row) * p.row_bytes) + block;
            device const uchar * q1 = quant->ql + low_offset;
            device const uchar * q2 = q1 + 32;
            device const uchar * qh = quant->qh + high_offset;
            device const char * scale = quant->scales + scale_index;
            float4 products = 0.0f;
            for (ushort i = 0; i < 4; ++i) {
                products[0] += values[4*i] * (float((q1[i] & 0x0f) | ((qh[i] & 0x03) << 4)) - 32.0f);
                products[1] += values[4*i + 1] * (float((q2[i] & 0x0f) | ((qh[i] & 0x0c) << 2)) - 32.0f);
                products[2] += values[4*i + 2] * (float((q1[i] >> 4) | (qh[i] & 0x30)) - 32.0f);
                products[3] += values[4*i + 3] * (float((q2[i] >> 4) | ((qh[i] & 0xc0) >> 2)) - 32.0f);
            }
            sums[row] += float(quant->d) *
                (products[0] * float(scale[0]) + products[1] * float(scale[2]) +
                 products[2] * float(scale[4]) + products[3] * float(scale[6]));
        }
    }
    for (ushort row = 0; row < rows; ++row) {
        const float total = simd_sum(sums[row]);
        if (lane == 0 && first_row + row < p.output_count) output[first_row + row] = total;
    }
}

// Adapted from pinned llama.cpp ggml-metal's kernel_mul_mv_q8_0_f32_impl.
kernel void q36_matvec_q8_0(device const uchar * weights [[buffer(0)]],
                            device const float * input [[buffer(1)]],
                            device float * output [[buffer(2)]],
                            constant MatVecParams & p [[buffer(3)]],
                            threadgroup float * shared [[threadgroup(0)]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort simdgroup [[simdgroup_index_in_threadgroup]],
                            uint group [[threadgroup_position_in_grid]]) {
    constexpr ushort rows = 2;
    constexpr ushort simdgroups = 4;
    constexpr ushort quants_per_thread = 8;
    const uint first_row = group * rows;
    const uint block_count = p.input_count / 32;
    const ushort ix = lane / 4;
    const ushort il = lane % 4;
    const uint first_block = simdgroup * quants_per_thread + ix;
    float sums[rows] = { 0.0f, 0.0f };
    device const BlockQ8_0 * row_blocks[rows];
    for (ushort row = 0; row < rows; ++row) {
        row_blocks[row] = (device const BlockQ8_0 *)
            (weights + ulong(min(first_row + uint(row), p.output_count - 1)) * p.row_bytes);
    }
    device const float * y = input + first_block * 32 + il * quants_per_thread;
    for (uint block = first_block; block < block_count; block += simdgroups * quants_per_thread) {
        float input8[quants_per_thread];
        for (ushort i = 0; i < quants_per_thread; ++i) input8[i] = y[i];
        for (ushort row = 0; row < rows; ++row) {
            device const BlockQ8_0 * blocks = row_blocks[row];
            device const char * q = blocks[block].qs + il * quants_per_thread;
            float dot8 = 0.0f;
            for (ushort i = 0; i < quants_per_thread; ++i) dot8 += float(q[i]) * input8[i];
            sums[row] += dot8 * float(blocks[block].d);
        }
        y += simdgroups * quants_per_thread * 32;
    }
    for (ushort row = 0; row < rows; ++row) {
        sums[row] = simd_sum(sums[row]);
    }
    for (ushort row = 0; row < rows; ++row) {
        threadgroup float * row_shared = shared + row * 32;
        if (simdgroup == 0) row_shared[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        for (ushort row = 0; row < rows; ++row) shared[row * 32 + simdgroup] = sums[row];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort row = 0; row < rows; ++row) {
        const float total = simd_sum(shared[row * 32 + lane]);
        if (lane == 0 && simdgroup == 0 && first_row + row < p.output_count) {
            output[first_row + row] = total;
        }
    }
}

// Adapted from pinned llama.cpp ggml-metal's kernel_mul_mv_q4_K_f32_impl.
// Two SIMD groups process four rows per threadgroup directly from GGUF Q4_K.
static inline void q36_q4_k_mv(device const uchar * weights, device const float * input,
                               device float * output, MatVecParams p,
                               uint group, ushort lane, ushort simdgroup) {
    constexpr ushort rows_per_simd = 2;
    constexpr ushort simdgroups = 2;
    constexpr ushort mask1 = 0x3f3f;
    constexpr ushort mask2 = 0x0f0f;
    constexpr ushort mask3 = 0xc0c0;
    const ushort ix = lane / 8;
    const ushort it = lane % 8;
    const ushort iq = it / 4;
    const ushort ir = it % 4;
    const uint first_row = (group * simdgroups + simdgroup) * rows_per_simd;
    if (first_row >= p.output_count) return;
    const uint block_count = p.input_count / 256;
    device const BlockQ4_K * blocks =
        (device const BlockQ4_K *) (weights + ulong(first_row) * p.row_bytes);
    device const float * y = input + ix * 256 + 64 * iq + 8 * ir;
    float low[16];
    float high[16];
    float sums[rows_per_simd] = { 0.0f, 0.0f };
    ushort scale_words[4];
    thread const uchar * scales8 = (thread const uchar *) scale_words;
    for (uint block_index = ix; block_index < block_count; block_index += 4) {
        float4 input_sums = 0.0f;
        for (ushort i = 0; i < 8; ++i) {
            low[i] = y[i]; input_sums[0] += low[i];
            low[i + 8] = y[i + 32]; input_sums[1] += low[i + 8];
            high[i] = y[i + 128]; input_sums[2] += high[i];
            high[i + 8] = y[i + 160]; input_sums[3] += high[i + 8];
        }
        device const ushort * scale = (device const ushort *) blocks[block_index].scales + iq;
        device const ushort * q1 = (device const ushort *) blocks[block_index].qs + 16 * iq + 4 * ir;
        device const half * factors = &blocks[block_index].d;
        for (ushort row = 0; row < rows_per_simd; ++row) {
            if (first_row + row >= p.output_count) break;
            scale_words[0] = scale[0] & mask1;
            scale_words[1] = scale[2] & mask1;
            scale_words[2] = ((scale[4] >> 0) & mask2) | ((scale[0] & mask3) >> 2);
            scale_words[3] = ((scale[4] >> 4) & mask2) | ((scale[2] & mask3) >> 2);
            device const ushort * q2 = q1 + 32;
            float4 acc1 = 0.0f;
            float4 acc2 = 0.0f;
            for (ushort i = 0; i < 4; ++i) {
                acc1[0] += low[2*i] * float(q1[i] & 0x000f);
                acc1[1] += low[2*i + 1] * float(q1[i] & 0x0f00);
                acc1[2] += low[2*i + 8] * float(q1[i] & 0x00f0);
                acc1[3] += low[2*i + 9] * float(q1[i] & 0xf000);
                acc2[0] += high[2*i] * float(q2[i] & 0x000f);
                acc2[1] += high[2*i + 1] * float(q2[i] & 0x0f00);
                acc2[2] += high[2*i + 8] * float(q2[i] & 0x00f0);
                acc2[3] += high[2*i + 9] * float(q2[i] & 0xf000);
            }
            sums[row] += float(factors[0]) *
                ((acc1[0] + acc1[1] / 256.0f) * float(scales8[0]) +
                 (acc1[2] + acc1[3] / 256.0f) * float(scales8[1]) / 16.0f +
                 (acc2[0] + acc2[1] / 256.0f) * float(scales8[4]) +
                 (acc2[2] + acc2[3] / 256.0f) * float(scales8[5]) / 16.0f) -
                float(factors[1]) *
                dot(input_sums, float4(scales8[2], scales8[3], scales8[6], scales8[7]));
            q1 += p.row_bytes / 2;
            scale += p.row_bytes / 2;
            factors += p.row_bytes / 2;
        }
        y += 4 * 256;
    }
    for (ushort row = 0; row < rows_per_simd; ++row) {
        const float sum = simd_sum(sums[row]);
        if (lane == 0 && first_row + row < p.output_count) output[first_row + row] = sum;
    }
}

kernel void q36_matvec_q4_k(device const uchar * weights [[buffer(0)]],
                            device const float * input [[buffer(1)]],
                            device float * output [[buffer(2)]],
                            constant MatVecParams & p [[buffer(3)]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort simdgroup [[simdgroup_index_in_threadgroup]],
                            uint group [[threadgroup_position_in_grid]]) {
    q36_q4_k_mv(weights, input, output, p, group, lane, simdgroup);
}

struct ExpertParams { uint input_count; uint output_count; uint row_bytes; uint expert_bytes; uint choice; };
struct CacheLocation { uint slot; uint generation; };
constant uint Q36_MAX_CACHE_SLOTS = 10240;
struct DirectExpertCache {
    array<device const uchar *, Q36_MAX_CACHE_SLOTS> prefix [[id(0)]];
    array<device const uchar *, Q36_MAX_CACHE_SLOTS> down [[id(Q36_MAX_CACHE_SLOTS)]];
};

kernel void q36_embedding_q4(device const uchar * weights [[buffer(0)]], device float * output [[buffer(1)]],
                             constant uint & token [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < 2048) output[i] = q4_value(weights + ulong(token) * 1152ul, i);
}

kernel void q36_rms_norm(device const float * input [[buffer(0)]], device const float * weight [[buffer(1)]],
                         device float * output [[buffer(2)]], constant uint & count [[buffer(3)]],
                         uint thread_index [[thread_position_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]],
                         threadgroup float * partial [[threadgroup(0)]]) {
    float sum = 0.0f;
    for (uint i = thread_index; i < count; i += 256) sum += input[i] * input[i];
    sum = simd_sum(sum);
    if (lane == 0) partial[simdgroup] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) sum = simd_sum(lane < 8 ? partial[lane] : 0.0f);
    if (thread_index == 0) partial[0] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(partial[0] / float(count) + 1.0e-6f);
    for (uint i = thread_index; i < count; i += 256) output[i] = input[i] * weight[i] * scale;
}

kernel void q36_add_inplace(device float * destination [[buffer(0)]], device const float * source [[buffer(1)]],
                            constant uint & count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) destination[i] += source[i];
}

kernel void q36_full_attention_depth0(device const float * query_gate [[buffer(0)]], device const float * value [[buffer(1)]],
                                      device float * output [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= 4096) return;
    const uint head = i / 256;
    const uint element = i % 256;
    const float gate = query_gate[head * 512 + 256 + element];
    output[i] = value[(head / 8) * 256 + element] / (1.0f + exp(-gate));
}

kernel void q36_kv_prepare(device const float * key [[buffer(0)]], device const float * value [[buffer(1)]],
                           device const float * norm_weight [[buffer(2)]], device BlockQ4_0 * key_cache [[buffer(3)]],
                           device BlockQ4_0 * value_cache [[buffer(4)]], constant uint3 & range [[buffer(5)]],
                           ushort lane [[thread_index_in_simdgroup]], uint kv_head [[threadgroup_position_in_grid]]) {
    const uint position = range.x;
    if (position >= range.y) return;
    float sum = 0.0f;
    for (uint block = 0; block < 8; ++block) {
        const uint dim = lane + block * 32;
        const float item = key[kv_head * 256 + dim];
        sum += item * item;
    }
    const float norm_scale = rsqrt(simd_sum(sum) / 256.0f + 1.0e-6f);
    const ulong vector_index = ulong(position) * 2 + kv_head;
    for (uint block = 0; block < 8; ++block) {
        const uint low_dim = (lane & 15U) + block * 32;
        const uint high_dim = low_dim + 16;
        const uint low_pair = low_dim < 32 ? low_dim + 32 : low_dim < 64 ? low_dim - 32 : low_dim;
        const uint high_pair = high_dim < 32 ? high_dim + 32 : high_dim < 64 ? high_dim - 32 : high_dim;
        const float low_key = q36_rope_neox(key[kv_head * 256 + low_dim] * norm_weight[low_dim] * norm_scale,
                                            key[kv_head * 256 + low_pair] * norm_weight[low_pair] * norm_scale,
                                            low_dim, range.z);
        const float high_key = q36_rope_neox(key[kv_head * 256 + high_dim] * norm_weight[high_dim] * norm_scale,
                                             key[kv_head * 256 + high_pair] * norm_weight[high_pair] * norm_scale,
                                             high_dim, range.z);
        q36_q4_cache_pack(key_cache + vector_index * 8 + block, low_key, high_key, lane);
        q36_q4_cache_pack(value_cache + vector_index * 8 + block,
                           value[kv_head * 256 + low_dim], value[kv_head * 256 + high_dim], lane);
    }
}

kernel void q36_query_prepare(device const float * query_gate [[buffer(0)]],
                              device const float * norm_weight [[buffer(1)]], device float * query [[buffer(2)]],
                              constant uint & position [[buffer(3)]], threadgroup float * partial [[threadgroup(0)]],
                              ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]],
                              uint head [[threadgroup_position_in_grid]], uint dim [[thread_position_in_threadgroup]]) {
    const uint offset = head * 512 + dim;
    float sum = simd_sum(query_gate[offset] * query_gate[offset]);
    if (lane == 0) partial[simdgroup] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) sum = simd_sum(lane < 8 ? partial[lane] : 0.0f);
    if (dim == 0) partial[0] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(partial[0] / 256.0f + 1.0e-6f);
    const uint pair_dim = dim < 32 ? dim + 32 : dim < 64 ? dim - 32 : dim;
    const float value_q = query_gate[offset] * norm_weight[dim] * scale;
    const float paired = query_gate[head * 512 + pair_dim] * norm_weight[pair_dim] * scale;
    query[head * 256 + dim] = q36_rope_neox(value_q, paired, dim, position);
}

kernel void q36_attention_scores(device const float * query [[buffer(0)]], device const BlockQ4_0 * key_cache [[buffer(1)]],
                                 device float * scores [[buffer(2)]], constant uint2 & range [[buffer(3)]],
                                 threadgroup float * partial [[threadgroup(0)]],
                                 ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                 uint2 group [[threadgroup_position_in_grid]], uint2 thread_pos [[thread_position_in_threadgroup]]) {
    const uint token = group.x;
    const uint head = group.y;
    const uint dim = thread_pos.x;
    const uint position = range.x;
    const uint capacity = range.y;
    if (position >= capacity || token > position) return;
    const uint kv_head = head / 8;
    const float key = q36_q4_cache_load(key_cache, ulong(token) * 2 + kv_head, dim);
    float sum = simd_sum(query[head * 256 + dim] * key);
    if (lane == 0) partial[simdgroup] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) sum = simd_sum(lane < 8 ? partial[lane] : 0.0f);
    if (dim == 0) scores[ulong(head) * capacity + token] = sum * rsqrt(256.0f);
}

kernel void q36_attention_softmax(device float * scores [[buffer(0)]], constant uint2 & range [[buffer(1)]],
                                  threadgroup float * partial [[threadgroup(0)]],
                                  ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                  uint head [[threadgroup_position_in_grid]], uint dim [[thread_position_in_threadgroup]]) {
    const uint position = range.x;
    const uint capacity = range.y;
    if (position >= capacity) return;
    float local_maximum = -INFINITY;
    for (uint token = dim; token <= position; token += 256) {
        local_maximum = max(local_maximum, scores[ulong(head) * capacity + token]);
    }
    local_maximum = simd_max(local_maximum);
    if (lane == 0) partial[simdgroup] = local_maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) local_maximum = simd_max(lane < 8 ? partial[lane] : -INFINITY);
    if (dim == 0) partial[0] = local_maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float maximum = partial[0];
    float local_sum = 0.0f;
    for (uint token = dim; token <= position; token += 256) {
        local_sum += exp(scores[ulong(head) * capacity + token] - maximum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    local_sum = simd_sum(local_sum);
    if (lane == 0) partial[simdgroup] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) local_sum = simd_sum(lane < 8 ? partial[lane] : 0.0f);
    if (dim == 0) partial[0] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint token = dim; token <= position; token += 256) {
        const ulong offset = ulong(head) * capacity + token;
        scores[offset] = exp(scores[offset] - maximum) / partial[0];
    }
}

kernel void q36_attention_output(device const float * query_gate [[buffer(0)]], device const BlockQ4_0 * value_cache [[buffer(1)]],
                                 device const float * scores [[buffer(2)]], device float * output [[buffer(3)]],
                                 constant uint2 & range [[buffer(4)]], uint head [[threadgroup_position_in_grid]],
                                 uint dim [[thread_position_in_threadgroup]]) {
    const uint position = range.x;
    const uint capacity = range.y;
    if (position >= capacity) return;
    const uint kv_head = head / 8;
    const uint block_index = dim / 32;
    const uint within = dim % 32;
    const uint nibble = within % 16;
    const bool high = within >= 16;
    device const BlockQ4_0 * block = value_cache + ulong(kv_head) * 8 + block_index;
    float sum = 0.0f;
    for (uint token = 0; token <= position; ++token) {
        const float cached = q36_q4_cache_nibble_load(block, nibble, high);
        sum += scores[ulong(head) * capacity + token] * cached;
        block += 16;
    }
    const float gate = query_gate[head * 512 + 256 + dim];
    output[head * 256 + dim] = sum / (1.0f + exp(-gate));
}

kernel void q36_conv_silu_depth0(device const float * qkv [[buffer(0)]], device const float * kernel_weights [[buffer(1)]],
                                 device float * output [[buffer(2)]], device float * state [[buffer(3)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i < 8192) {
        const float value = state[i] * kernel_weights[i * 4] +
                            state[8192 + i] * kernel_weights[i * 4 + 1] +
                            state[16384 + i] * kernel_weights[i * 4 + 2] +
                            qkv[i] * kernel_weights[i * 4 + 3];
        state[i] = state[8192 + i];
        state[8192 + i] = state[16384 + i];
        state[16384 + i] = qkv[i];
        output[i] = value / (1.0f + exp(-value));
    }
}

kernel void q36_gdn_depth0(device const float * conv [[buffer(0)]], device const float * beta [[buffer(1)]],
                           device const float * alpha [[buffer(2)]], device const float * dt [[buffer(3)]],
                           device const float * a [[buffer(4)]], device float * state [[buffer(5)]],
                           device float * output [[buffer(6)]], constant uint & position [[buffer(7)]],
                           ushort tx [[thread_index_in_simdgroup]],
                           ushort row_group [[simdgroup_index_in_threadgroup]],
                           uint2 group [[threadgroup_position_in_grid]]) {
    const uint head = group.y;
    const uint row = group.x * 4 + row_group;
    const uint key_head = head % 16;
    float qsum = 0.0f, ksum = 0.0f;
    for (uint j = tx; j < 128; j += 32) {
        const float q = conv[key_head * 128 + j];
        const float k = conv[2048 + key_head * 128 + j];
        qsum += q*q; ksum += k*k;
    }
    const float qscale = rsqrt(simd_sum(qsum) + 1.0e-6f);
    const float kscale = rsqrt(simd_sum(ksum) + 1.0e-6f);
    const float b = 1.0f / (1.0f + exp(-beta[head]));
    const float decay = exp(a[head] * log(1.0f + exp(alpha[head] + dt[head])));
    device float * state_row = state + (head * 128 + row) * 128;
    float local[4];
    float state_k = 0.0f;
    for (ushort j = 0; j < 4; ++j) {
        const uint col = tx * 4 + j;
        local[j] = state_row[col] * decay;
        state_k += local[j] * conv[2048 + key_head * 128 + col] * kscale;
    }
    const float delta = (conv[4096 + head * 128 + row] - simd_sum(state_k)) * b;
    float result = 0.0f;
    for (ushort j = 0; j < 4; ++j) {
        const uint col = tx * 4 + j;
        local[j] += conv[2048 + key_head * 128 + col] * kscale * delta;
        state_row[col] = local[j];
        result += local[j] * conv[key_head * 128 + col] * qscale;
    }
    result = simd_sum(result) * rsqrt(128.0f);
    if (tx == 0) {
        if (position == 0) {
            float direct_q = 0.0f, direct_k = 0.0f, direct_dot = 0.0f;
            for (uint col = 0; col < 128; ++col) {
                const float qv = conv[key_head * 128 + col];
                const float kv = conv[2048 + key_head * 128 + col];
                direct_q += qv*qv; direct_k += kv*kv; direct_dot += qv*kv;
            }
            result = direct_dot * rsqrt(direct_q + 1.0e-6f) * rsqrt(direct_k + 1.0e-6f) *
                     conv[4096 + head * 128 + row] * b * rsqrt(128.0f);
        }
        output[head * 128 + row] = result;
    }
}

kernel void q36_gdn_norm_gate(device const float * input [[buffer(0)]], device const float * weight [[buffer(1)]],
                              device const float * gate [[buffer(2)]], device float * output [[buffer(3)]],
                              ushort lane [[thread_index_in_simdgroup]],
                              uint head [[threadgroup_position_in_grid]]) {
    const uint base = head * 128;
    float sum = 0.0f;
    for (uint j = lane; j < 128; j += 32) sum += input[base+j] * input[base+j];
    const float scale = rsqrt(simd_sum(sum) / 128.0f + 1.0e-6f);
    for (uint element = lane; element < 128; element += 32) {
        const uint i = base + element;
        const float z = gate[i];
        output[i] = input[i] * weight[element] * scale * z / (1.0f + exp(-z));
    }
}

// One-threadgroup bitonic ordering adapted from the pinned llama.cpp argsort
// boundary. Equal values are ordered by ascending expert index to preserve the
// prior sequential scan's exact tie-breaking. Weight evaluation intentionally
// remains serial so its floating-point operation order is unchanged.
kernel void q36_top8(device const float * logits [[buffer(0)]], device uint * indices [[buffer(1)]],
                     device float * weights [[buffer(2)]],
                     threadgroup uint * order [[threadgroup(0)]],
                     ushort lane [[thread_position_in_threadgroup]]) {
    order[lane] = uint(lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort width = 2; width <= 256; width *= 2) {
        for (ushort stride = width / 2; stride > 0; stride /= 2) {
            const ushort peer = lane ^ stride;
            if (peer > lane) {
                const uint left = order[lane];
                const uint right = order[peer];
                const float left_value = logits[left];
                const float right_value = logits[right];
                const bool left_precedes = left_value > right_value ||
                    (left_value == right_value && left < right);
                const bool right_precedes = right_value > left_value ||
                    (right_value == left_value && right < left);
                const bool ascending_half = (lane & width) != 0;
                if ((!ascending_half && right_precedes) || (ascending_half && left_precedes)) {
                    order[lane] = right;
                    order[peer] = left;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (lane != 0) return;
    float maximum = logits[0];
    for (uint j = 1; j < 256; ++j) maximum = max(maximum, logits[j]);
    float selected_sum = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        const uint best = order[k];
        const float best_value = exp(logits[best] - maximum);
        indices[k] = best; weights[k] = best_value; selected_sum += best_value;
    }
    for (uint k = 0; k < 8; ++k) weights[k] /= selected_sum;
}

kernel void q36_expert_matvec_q4(device const uchar * weights [[buffer(0)]], device const float * input [[buffer(1)]],
                                 device float * output [[buffer(2)]], device const uint * indices [[buffer(3)]],
                                 constant ExpertParams & p [[buffer(4)]], ushort lane [[thread_index_in_simdgroup]],
                                 ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                 uint2 group [[threadgroup_position_in_grid]]) {
    const uint choice = group.y;
    const MatVecParams matrix = { p.input_count, p.output_count, p.row_bytes };
    q36_q4_k_mv(weights + ulong(indices[choice]) * p.expert_bytes,
                input + (p.choice != 0 ? choice * p.input_count : 0),
                output + choice * p.output_count, matrix, group.x, lane, simdgroup);
}

kernel void q36_resolve_cached_routes(device const uint * selected [[buffer(0)]],
                                      device const CacheLocation * locations [[buffer(1)]],
                                      device const uint * slot_generations [[buffer(2)]],
                                      device uint * slots [[buffer(3)]],device uint * generations [[buffer(4)]],
                                      device uint * misses [[buffer(5)]],constant uint2 & shape [[buffer(6)]],
                                      uint thread_index [[thread_position_in_grid]]) {
    if (thread_index != 0) return;
    uint miss_count = 0;
    for (uint choice = 0; choice < 8; ++choice) {
        const uint expert = selected[choice];
        const CacheLocation location = locations[shape.x * 256 + expert];
        const bool valid = location.slot < shape.y && slot_generations[location.slot] == location.generation;
        slots[choice] = valid ? location.slot : 0xffffffffu;
        generations[choice] = valid ? location.generation : 0;
        if (!valid) {
            misses[1 + 2 * miss_count] = choice;
            misses[2 + 2 * miss_count] = expert;
            ++miss_count;
        }
    }
    misses[0] = miss_count;
}

kernel void q36_cached_selected_matvec_q4(constant DirectExpertCache & cache [[buffer(0)]],device const float * input [[buffer(1)]],
                                          device float * output [[buffer(2)]],device const uint * slots [[buffer(3)]],
                                          device const uint * generations [[buffer(4)]],
                                          constant ExpertParams & p [[buffer(6)]],constant uint2 & shape [[buffer(7)]],
                                          ushort lane [[thread_index_in_simdgroup]],ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                          uint2 group [[threadgroup_position_in_grid]]) {
    const uint choice = group.y;
    const uint slot = slots[choice];
    if (slot >= shape.y || generations[choice] == 0) return;
    const MatVecParams matrix = { p.input_count, p.output_count, p.row_bytes };
    device const uchar * weights = shape.x < 2 ? cache.prefix[slot] + ulong(shape.x) * 589824ul : cache.down[slot];
    q36_q4_k_mv(weights,
                input + (p.choice != 0 ? choice * p.input_count : 0),output + choice * p.output_count,
                matrix,group.x,lane,simdgroup);
}

kernel void q36_silu_mul(device const float * gate [[buffer(0)]], device const float * up [[buffer(1)]],
                         device float * output [[buffer(2)]], constant uint & count [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < count) output[i] = gate[i] / (1.0f + exp(-gate[i])) * up[i];
}

kernel void q36_zero(device float * output [[buffer(0)]], constant uint & count [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < count) output[i] = 0.0f;
}

kernel void q36_accumulate_expert(device float * output [[buffer(0)]], device const float * expert [[buffer(1)]],
                                  device const float * weights [[buffer(2)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i < 2048) {
        float sum = 0.0f;
        for (uint choice = 0; choice < 8; ++choice) sum += expert[choice * 2048 + i] * weights[choice];
        output[i] += sum;
    }
}

kernel void q36_add_shared(device float * output [[buffer(0)]], device const float * shared [[buffer(1)]],
                           device const float * gate [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < 2048) output[i] += shared[i] / (1.0f + exp(-gate[0]));
}

kernel void q36_finalize_norm(device float * hidden [[buffer(0)]],
                              device const float * routed [[buffer(1)]],
                              device const float * route_weights [[buffer(2)]],
                              device const float * shared [[buffer(3)]],
                              device const float * shared_gate [[buffer(4)]],
                              device const float * norm_weight [[buffer(5)]],
                              device float * normalized [[buffer(6)]],
                              threadgroup float * partial [[threadgroup(0)]],
                              uint tid [[thread_position_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    float values[8];
    float square_sum = 0.0f;
    const float shared_scale = 1.0f / (1.0f + exp(-shared_gate[0]));
    for (uint item = 0U; item < 8U; ++item) {
        const uint index = tid + item * 256U;
        float routed_sum = 0.0f;
        for (uint choice = 0U; choice < 8U; ++choice)
            routed_sum += routed[choice * 2048U + index] * route_weights[choice];
        volatile float rounded_routed = routed_sum;
        float moe = rounded_routed;
        moe += shared[index] * shared_scale;
        volatile float rounded_moe = moe;
        float value = hidden[index];
        value += rounded_moe;
        hidden[index] = value;
        values[item] = value;
        square_sum += value * value;
    }
    square_sum = simd_sum(square_sum);
    if (lane == 0) partial[simdgroup] = square_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0)
        square_sum = simd_sum(lane < 8 ? partial[lane] : 0.0f);
    if (tid == 0)
        partial[0] = square_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(partial[0] / 2048.0f + 1.0e-6f);
    for (uint item = 0U; item < 8U; ++item) {
        const uint index = tid + item * 256U;
        normalized[index] = values[item] * norm_weight[index] * scale;
    }
}

#ifdef Q36_KV_FIXTURES
kernel void q36_q4_cache_fixture_pack(device const float * input [[buffer(0)]],
                                       device BlockQ4_0 * output [[buffer(1)]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint pair_lane = lane & 15U;
    q36_q4_cache_pack(output, input[pair_lane], input[pair_lane + 16], lane);
}

kernel void q36_q4_cache_fixture_unpack(device const BlockQ4_0 * input [[buffer(0)]],
                                         device float * output [[buffer(1)]],
                                         uint dim [[thread_position_in_grid]]) {
    if (dim < 32) output[dim] = q36_q4_cache_load(input, 0, dim);
}
#endif

kernel void q36_embedding_batch(device const uchar * weights [[buffer(0)]], device const uint * token_ids [[buffer(1)]],
                                device float * output [[buffer(2)]], constant uint & token_count [[buffer(3)]],
                                uint2 i [[thread_position_in_grid]]) {
    if (i.x < 2048 && i.y < token_count) output[ulong(i.y) * 2048 + i.x] = q4_value(weights + ulong(token_ids[i.y]) * 1152ul, i.x);
}

kernel void q36_rms_norm_batch(device const float * input [[buffer(0)]], device const float * weight [[buffer(1)]],
                               device float * output [[buffer(2)]], constant uint & count [[buffer(3)]],
                               threadgroup float * partial [[threadgroup(0)]],
                               uint token [[threadgroup_position_in_grid]], uint thread_index [[thread_position_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const ulong base = ulong(token) * count;
    float sum = 0.0f;
    for (uint i = thread_index; i < count; i += 256) sum += input[base+i] * input[base+i];
    sum = simd_sum(sum);
    if (lane == 0) partial[simdgroup] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) sum = simd_sum(lane < 8 ? partial[lane] : 0.0f);
    if (thread_index == 0) partial[0] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(partial[0] / float(count) + 1.0e-6f);
    for (uint i = thread_index; i < count; i += 256) output[base+i] = input[base+i] * weight[i] * scale;
}

kernel void q36_add_batch(device float * destination [[buffer(0)]], device const float * source [[buffer(1)]],
                          constant uint & count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) destination[i] += source[i];
}

kernel void q36_conv_silu_batch(device const float * qkv [[buffer(0)]], device const float * kernel_weights [[buffer(1)]],
                                device float * output [[buffer(2)]], device float * state [[buffer(3)]],
                                constant uint & token_count [[buffer(4)]], uint channel [[thread_position_in_grid]]) {
    if (channel >= 8192) return;
    float s0 = state[channel], s1 = state[8192 + channel], s2 = state[16384 + channel];
    for (uint token = 0; token < token_count; ++token) {
        const float x = qkv[ulong(token) * 8192 + channel];
        const float value = s0 * kernel_weights[channel * 4] + s1 * kernel_weights[channel * 4 + 1] +
                            s2 * kernel_weights[channel * 4 + 2] + x * kernel_weights[channel * 4 + 3];
        output[ulong(token) * 8192 + channel] = value / (1.0f + exp(-value));
        s0 = s1; s1 = s2; s2 = x;
    }
    state[channel] = s0; state[8192 + channel] = s1; state[16384 + channel] = s2;
}

kernel void q36_gdn_normalize_batch(device float * conv [[buffer(0)]], constant uint & token_count [[buffer(1)]],
                                    ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                    uint2 group [[threadgroup_position_in_grid]]) {
    const uint key_head = group.x * 4 + simdgroup;
    const uint token = group.y;
    if (key_head >= 16 || token >= token_count) return;
    const ulong base = ulong(token) * 8192;
    float qsum = 0.0f, ksum = 0.0f;
    for (uint j = lane; j < 128; j += 32) {
        const float q = conv[base + key_head * 128 + j];
        const float k = conv[base + 2048 + key_head * 128 + j];
        qsum += q*q; ksum += k*k;
    }
    const float qs = rsqrt(simd_sum(qsum) + 1.0e-6f);
    const float ks = rsqrt(simd_sum(ksum) + 1.0e-6f);
    for (uint j = lane; j < 128; j += 32) {
        conv[base + key_head * 128 + j] *= qs;
        conv[base + 2048 + key_head * 128 + j] *= ks;
    }
}

kernel void q36_gdn_batch(device const float * conv [[buffer(0)]], device const float * beta [[buffer(1)]],
                          device const float * alpha [[buffer(2)]], device const float * dt [[buffer(3)]],
                          device const float * a [[buffer(4)]], device float * state [[buffer(5)]],
                          device float * output [[buffer(6)]], constant uint & token_count [[buffer(7)]],
                          ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    const uint row = group.x * 4 + simdgroup;
    const uint head = group.y;
    const uint key_head = head % 16;
    device float * state_row = state + (head * 128 + row) * 128;
    float local[4];
    for (ushort j = 0; j < 4; ++j) local[j] = state_row[lane * 4 + j];
    for (uint token = 0; token < token_count; ++token) {
        const ulong base = ulong(token) * 8192;
        const float b = 1.0f / (1.0f + exp(-beta[ulong(token) * 32 + head]));
        const float decay = exp(a[head] * log(1.0f + exp(alpha[ulong(token) * 32 + head] + dt[head])));
        float state_k = 0.0f;
        for (ushort j = 0; j < 4; ++j) {
            local[j] *= decay;
            state_k += local[j] * conv[base + 2048 + key_head * 128 + lane * 4 + j];
        }
        const float delta = (conv[base + 4096 + head * 128 + row] - simd_sum(state_k)) * b;
        float result = 0.0f;
        for (ushort j = 0; j < 4; ++j) {
            const uint col = lane * 4 + j;
            local[j] += conv[base + 2048 + key_head * 128 + col] * delta;
            result += local[j] * conv[base + key_head * 128 + col];
        }
        result = simd_sum(result) * rsqrt(128.0f);
        if (lane == 0) output[ulong(token) * 4096 + head * 128 + row] = result;
    }
    for (ushort j = 0; j < 4; ++j) state_row[lane * 4 + j] = local[j];
}

kernel void q36_gdn_norm_gate_batch(device const float * input [[buffer(0)]], device const float * weight [[buffer(1)]],
                                    device const float * gate [[buffer(2)]], device float * output [[buffer(3)]],
                                    constant uint & token_count [[buffer(4)]], ushort lane [[thread_index_in_simdgroup]],
                                    ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                    uint2 group [[threadgroup_position_in_grid]]) {
    const uint head = group.x * 4 + simdgroup, token = group.y;
    if (head >= 32 || token >= token_count) return;
    const ulong base = ulong(token) * 4096 + head * 128;
    float sum = 0.0f;
    for (uint j = lane; j < 128; j += 32) sum += input[base+j] * input[base+j];
    const float scale = rsqrt(simd_sum(sum) / 128.0f + 1.0e-6f);
    for (uint element = lane; element < 128; element += 32) {
        const float z = gate[base + element];
        output[base + element] = input[base + element] * weight[element] * scale * z / (1.0f + exp(-z));
    }
}

kernel void q36_kv_prepare_batch(device const float * key [[buffer(0)]], device const float * value [[buffer(1)]],
                                  device const float * norm_weight [[buffer(2)]], device BlockQ4_0 * key_cache [[buffer(3)]],
                                  device BlockQ4_0 * value_cache [[buffer(4)]], constant uint4 & range [[buffer(5)]],
                                  ushort lane [[thread_index_in_simdgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint token = group.y, kv_head = group.x, position = range.x + token;
    if (token >= range.y || position < range.x || position >= range.z) return;
    const ulong input_base = ulong(token) * 512 + kv_head * 256;
    float sum=0.0f;
    for(uint dim=lane;dim<256;dim+=32)sum+=key[input_base+dim]*key[input_base+dim];
    const float scale=rsqrt(simd_sum(sum)/256.0f+1.0e-6f);
    const ulong vector_index = ulong(position) * 2 + kv_head;
    for(uint block=0;block<8;++block){
        const uint low_dim=(lane&15U)+block*32,high_dim=low_dim+16;
        const uint low_pair=low_dim<32?low_dim+32:low_dim<64?low_dim-32:low_dim;
        const uint high_pair=high_dim<32?high_dim+32:high_dim<64?high_dim-32:high_dim;
        const float low_key=q36_rope_neox(key[input_base+low_dim]*norm_weight[low_dim]*scale,
                                         key[input_base+low_pair]*norm_weight[low_pair]*scale,low_dim,range.w+token);
        const float high_key=q36_rope_neox(key[input_base+high_dim]*norm_weight[high_dim]*scale,
                                          key[input_base+high_pair]*norm_weight[high_pair]*scale,high_dim,range.w+token);
        q36_q4_cache_pack(key_cache + vector_index * 8 + block,
                           low_key, high_key, lane);
        q36_q4_cache_pack(value_cache + vector_index * 8 + block,
                           value[input_base+low_dim], value[input_base+high_dim], lane);
    }
}

kernel void q36_attention_batch(device const float * query_gate [[buffer(0)]], device const float * norm_weight [[buffer(1)]],
                                 device const BlockQ4_0 * key_cache [[buffer(2)]], device const BlockQ4_0 * value_cache [[buffer(3)]],
                                 device float * output [[buffer(4)]], constant uint4 & range [[buffer(5)]],
                                 ushort lane [[thread_index_in_simdgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint head = group.x, token = group.y, position = range.x + token;
    if (token >= range.y || position < range.x || position >= range.z) return;
    const ulong qbase = ulong(token) * 8192 + head * 512;
    float norm=0.0f;
    for(uint dim=lane;dim<256;dim+=32)norm+=query_gate[qbase+dim]*query_gate[qbase+dim];
    const float qscale=rsqrt(simd_sum(norm)/256.0f+1.0e-6f);
    float query[8],accumulated[8];
    for(uint j=0;j<8;++j){const uint dim=lane+j*32;const uint pair_dim=dim<32?dim+32:dim<64?dim-32:dim;
        query[j]=q36_rope_neox(query_gate[qbase+dim]*norm_weight[dim]*qscale,
                               query_gate[qbase+pair_dim]*norm_weight[pair_dim]*qscale,dim,range.w+token);
        accumulated[j]=0.0f;}
    const uint kv_head = head / 8;
    const uint nibble = lane & 15U;
    const bool high = lane >= 16;
    device const BlockQ4_0 * key_blocks=key_cache+ulong(kv_head)*8;
    device const BlockQ4_0 * value_blocks=value_cache+ulong(kv_head)*8;
    float maximum = -INFINITY, denominator = 0.0f;
    for (uint source = 0; source <= position; ++source) {
        float score=0.0f;
        for(uint j=0;j<8;++j)score+=query[j]*q36_q4_cache_nibble_load(key_blocks+j,nibble,high);
        score=simd_sum(score)*rsqrt(256.0f);
        const float next_max=max(maximum,score);
        const float old_scale=exp(maximum-next_max),new_scale=exp(score-next_max);
        for(uint j=0;j<8;++j){const float cached=q36_q4_cache_nibble_load(value_blocks+j,nibble,high);
            accumulated[j]=accumulated[j]*old_scale+cached*new_scale;}
        denominator = denominator * old_scale + new_scale;
        maximum = next_max;
        key_blocks += 16;
        value_blocks += 16;
    }
    for(uint j=0;j<8;++j){const uint dim=lane+j*32;const float gate=query_gate[qbase+256+dim];
        output[ulong(token)*4096+head*256+dim]=accumulated[j]/denominator/(1.0f+exp(-gate));}
}

kernel void q36_kv_prepare_batch_mrope(device const float * key [[buffer(0)]], device const float * value [[buffer(1)]],
                                        device const float * norm_weight [[buffer(2)]], device BlockQ4_0 * key_cache [[buffer(3)]],
                                        device BlockQ4_0 * value_cache [[buffer(4)]], constant uint4 & range [[buffer(5)]],
                                        device const uint * positions [[buffer(6)]],
                                        ushort lane [[thread_index_in_simdgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint token = group.y, kv_head = group.x, cache_position = range.x + token;
    if (token >= range.y || cache_position < range.x || cache_position >= range.z) return;
    const uint4 position = uint4(positions[token], positions[range.y + token],
                                 positions[2 * range.y + token], positions[3 * range.y + token]);
    const ulong input_base = ulong(token) * 512 + kv_head * 256;
    float sum=0.0f;
    for(uint dim=lane;dim<256;dim+=32)sum+=key[input_base+dim]*key[input_base+dim];
    const float scale=rsqrt(simd_sum(sum)/256.0f+1.0e-6f);
    const ulong vector_index = ulong(cache_position) * 2 + kv_head;
    for(uint block=0;block<8;++block){
        const uint low_dim=(lane&15U)+block*32,high_dim=low_dim+16;
        const uint low_pair=low_dim<32?low_dim+32:low_dim<64?low_dim-32:low_dim;
        const uint high_pair=high_dim<32?high_dim+32:high_dim<64?high_dim-32:high_dim;
        const float low_key=q36_rope_imrope(key[input_base+low_dim]*norm_weight[low_dim]*scale,
                                            key[input_base+low_pair]*norm_weight[low_pair]*scale,low_dim,position);
        const float high_key=q36_rope_imrope(key[input_base+high_dim]*norm_weight[high_dim]*scale,
                                             key[input_base+high_pair]*norm_weight[high_pair]*scale,high_dim,position);
        q36_q4_cache_pack(key_cache + vector_index * 8 + block, low_key, high_key, lane);
        q36_q4_cache_pack(value_cache + vector_index * 8 + block,
                           value[input_base+low_dim], value[input_base+high_dim], lane);
    }
}

kernel void q36_attention_batch_mrope(device const float * query_gate [[buffer(0)]], device const float * norm_weight [[buffer(1)]],
                                       device const BlockQ4_0 * key_cache [[buffer(2)]], device const BlockQ4_0 * value_cache [[buffer(3)]],
                                       device float * output [[buffer(4)]], constant uint4 & range [[buffer(5)]],
                                       device const uint * positions [[buffer(6)]],
                                       ushort lane [[thread_index_in_simdgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint head = group.x, token = group.y, cache_position = range.x + token;
    if (token >= range.y || cache_position < range.x || cache_position >= range.z) return;
    const uint4 position = uint4(positions[token], positions[range.y + token],
                                 positions[2 * range.y + token], positions[3 * range.y + token]);
    const ulong qbase = ulong(token) * 8192 + head * 512;
    float norm=0.0f;
    for(uint dim=lane;dim<256;dim+=32)norm+=query_gate[qbase+dim]*query_gate[qbase+dim];
    const float qscale=rsqrt(simd_sum(norm)/256.0f+1.0e-6f);
    float query[8],accumulated[8];
    for(uint j=0;j<8;++j){const uint dim=lane+j*32;const uint pair_dim=dim<32?dim+32:dim<64?dim-32:dim;
        query[j]=q36_rope_imrope(query_gate[qbase+dim]*norm_weight[dim]*qscale,
                                 query_gate[qbase+pair_dim]*norm_weight[pair_dim]*qscale,dim,position);
        accumulated[j]=0.0f;}
    const uint kv_head = head / 8;
    float maximum = -INFINITY, denominator = 0.0f;
    for (uint source = 0; source <= cache_position; ++source) {
        const ulong vector_index=ulong(source)*2+kv_head;
        float score=0.0f;
        for(uint j=0;j<8;++j)score+=query[j]*q36_q4_cache_load(key_cache,vector_index,lane+j*32);
        score=simd_sum(score)*rsqrt(256.0f);
        const float next_max=max(maximum,score);
        const float old_scale=exp(maximum-next_max),new_scale=exp(score-next_max);
        for(uint j=0;j<8;++j){const float cached=q36_q4_cache_load(value_cache,vector_index,lane+j*32);
            accumulated[j]=accumulated[j]*old_scale+cached*new_scale;}
        denominator = denominator * old_scale + new_scale;
        maximum = next_max;
    }
    for(uint j=0;j<8;++j){const uint dim=lane+j*32;const float gate=query_gate[qbase+256+dim];
        output[ulong(token)*4096+head*256+dim]=accumulated[j]/denominator/(1.0f+exp(-gate));}
}

kernel void q36_top8_batch(device const float * logits [[buffer(0)]], device uint * indices [[buffer(1)]],
                           device float * weights [[buffer(2)]], constant uint & token_count [[buffer(3)]],
                           uint token [[thread_position_in_grid]]) {
    if (token >= token_count) return;
    device const float * row = logits + ulong(token) * 256;
    device uint * selected = indices + ulong(token) * 8;
    device float * selected_weights = weights + ulong(token) * 8;
    float maximum = row[0];
    for (uint j = 1; j < 256; ++j) maximum = max(maximum, row[j]);
    float selected_sum = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        uint best = 0; float best_value = -INFINITY;
        for (uint j = 0; j < 256; ++j) {
            bool used = false;
            for (uint p = 0; p < k; ++p) used = used || selected[p] == j;
            const float candidate = exp(row[j] - maximum);
            if (!used && candidate > best_value) { best = j; best_value = candidate; }
        }
        selected[k] = best; selected_weights[k] = best_value; selected_sum += best_value;
    }
    for (uint k = 0; k < 8; ++k) selected_weights[k] /= selected_sum;
}

kernel void q36_gather_routes(device const float * input [[buffer(0)]], device const uint * route_ids [[buffer(1)]],
                              device float * output [[buffer(2)]], constant uint2 & shape [[buffer(3)]],
                              uint2 i [[thread_position_in_grid]]) {
    if (i.x < shape.x && i.y < shape.y) {
        const uint token = route_ids[i.y] / 8;
        output[ulong(i.y) * shape.x + i.x] = input[ulong(token) * shape.x + i.x];
    }
}

kernel void q36_scatter_routes(device float * output [[buffer(0)]], device const float * routes [[buffer(1)]],
                               device const uint * inverse [[buffer(2)]], device const float * weights [[buffer(3)]],
                               constant uint2 & shape [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x >= shape.x || i.y >= shape.y) return;
    float sum = 0.0f;
    for (uint choice = 0; choice < 8; ++choice) {
        const uint route = i.y * 8 + choice;
        sum += routes[ulong(inverse[route]) * shape.x + i.x] * weights[route];
    }
    output[ulong(i.y) * shape.x + i.x] = sum;
}

kernel void q36_silu_mul_batch(device const float * gate [[buffer(0)]], device const float * up [[buffer(1)]],
                               device float * output [[buffer(2)]], constant uint & count [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
    if (i < count) output[i] = gate[i] / (1.0f + exp(-gate[i])) * up[i];
}

kernel void q36_silu_mul_ids(device const float * gate [[buffer(0)]], device const float * up [[buffer(1)]],
                             device float * output [[buffer(2)]], device const uint * count [[buffer(3)]],
                             device const uint * ids [[buffer(4)]], constant uint & width [[buffer(5)]],
                             uint i [[thread_position_in_grid]]) {
    const uint local_route = i / width;
    if (local_route < count[0]) {
        const ulong offset = ulong(ids[local_route]) * width + i % width;
        output[offset] = gate[offset] / (1.0f + exp(-gate[offset])) * up[offset];
    }
}

kernel void q36_add_shared_batch(device float * output [[buffer(0)]], device const float * shared [[buffer(1)]],
                                  device const float * gate [[buffer(2)]], constant uint2 & shape [[buffer(3)]],
                                  uint2 i [[thread_position_in_grid]]) {
    if (i.x < shape.x && i.y < shape.y) {
        const ulong offset = ulong(i.y) * shape.x + i.x;
        output[offset] += shared[offset] / (1.0f + exp(-gate[i.y]));
    }
}

// Gate V: fixed Qwen3.6 vision-tower path.  These kernels intentionally expose
// only the operations absent from the established text path; dense Q8/F16
// projection reuses q36_matmul_q8_0 and q36_matmul_f16 above.
struct VisionPatchParams { uint width; uint height; uint patches_x; uint patches_y; };

kernel void q36_vision_patch_embed(device const float * pixels [[buffer(0)]],
                                    device const float * weight_0 [[buffer(1)]],
                                    device const float * weight_1 [[buffer(2)]],
                                    device const float * bias [[buffer(3)]],
                                    device const float * positions [[buffer(4)]],
                                    device float * output [[buffer(5)]],
                                    constant VisionPatchParams & p [[buffer(6)]],
                                    uint2 i [[thread_position_in_grid]]) {
    const uint dim = i.x, token = i.y;
    const uint token_count = p.patches_x * p.patches_y;
    if (dim >= 1152 || token >= token_count) return;
    const uint merged_x = p.patches_x / 2;
    const uint group = token / 4, sub = token & 3;
    const uint patch_x = (group % merged_x) * 2 + (sub & 1);
    const uint patch_y = (group / merged_x) * 2 + (sub >> 1);
    float value = bias[dim];
    for (uint channel = 0; channel < 3; ++channel) {
        for (uint y = 0; y < 16; ++y) {
            const ulong pixel_base = ulong(channel) * p.width * p.height + ulong(patch_y * 16 + y) * p.width + patch_x * 16;
            const ulong weight_base = ulong(dim) * 3 * 16 * 16 + channel * 16 * 16 + y * 16;
            for (uint x = 0; x < 16; ++x) {
                value += pixels[pixel_base + x] * (weight_0[weight_base + x] + weight_1[weight_base + x]);
            }
        }
    }
    const float source_x = p.patches_x == 1 ? 0.0f : float(patch_x) * 47.0f / float(p.patches_x - 1);
    const float source_y = p.patches_y == 1 ? 0.0f : float(patch_y) * 47.0f / float(p.patches_y - 1);
    const uint x0 = uint(floor(source_x)), y0 = uint(floor(source_y));
    const uint x1 = min(x0 + 1, 47u), y1 = min(y0 + 1, 47u);
    const float xf = source_x - float(x0), yf = source_y - float(y0);
    const float p00 = positions[ulong(y0 * 48 + x0) * 1152 + dim];
    const float p10 = positions[ulong(y0 * 48 + x1) * 1152 + dim];
    const float p01 = positions[ulong(y1 * 48 + x0) * 1152 + dim];
    const float p11 = positions[ulong(y1 * 48 + x1) * 1152 + dim];
    value += mix(mix(p00, p10, xf), mix(p01, p11, xf), yf);
    output[ulong(token) * 1152 + dim] = value;
}

kernel void q36_vision_layer_norm(device const float * input [[buffer(0)]],
                                   device const float * weight [[buffer(1)]],
                                   device const float * bias [[buffer(2)]],
                                   device float * output [[buffer(3)]],
                                   constant uint2 & shape [[buffer(4)]],
                                   threadgroup float * partial [[threadgroup(0)]],
                                   uint token [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]],
                                   ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    if (token >= shape.y) return;
    const ulong base = ulong(token) * shape.x;
    float sum = 0.0f, square = 0.0f;
    for (uint dim = tid; dim < shape.x; dim += 256) {
        const float v = input[base + dim]; sum += v; square += v * v;
    }
    sum = simd_sum(sum); square = simd_sum(square);
    if (lane == 0) { partial[simdgroup] = sum; partial[8 + simdgroup] = square; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
        sum = simd_sum(lane < 8 ? partial[lane] : 0.0f);
        square = simd_sum(lane < 8 ? partial[8 + lane] : 0.0f);
        if (lane == 0) { partial[0] = sum / float(shape.x); partial[1] = square / float(shape.x); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = partial[0];
    const float scale = rsqrt(max(0.0f, partial[1] - mean * mean) + 1.0e-6f);
    for (uint dim = tid; dim < shape.x; dim += 256)
        output[base + dim] = (input[base + dim] - mean) * scale * weight[dim] + bias[dim];
}

kernel void q36_vision_add_bias(device float * values [[buffer(0)]],
                                device const float * bias [[buffer(1)]],
                                constant uint2 & shape [[buffer(2)]],
                                uint2 i [[thread_position_in_grid]]) {
    if (i.x < shape.x && i.y < shape.y) values[ulong(i.y) * shape.x + i.x] += bias[i.x];
}

kernel void q36_vision_qkv_rope(device float * qkv [[buffer(0)]],
                                constant uint3 & shape [[buffer(1)]],
                                uint3 i [[thread_position_in_grid]]) {
    const uint dim = i.x, head = i.y, token = i.z;
    if (dim >= 36 || head >= 16 || token >= shape.z) return;
    const uint merged_x = shape.x / 2;
    const uint group = token / 4, sub = token & 3;
    const uint x = (group % merged_x) * 2 + (sub & 1);
    const uint y = (group / merged_x) * 2 + (sub >> 1);
    const uint axis_position = dim < 18 ? y : x;
    const uint frequency = dim < 18 ? dim : dim - 18;
    const float angle = float(axis_position) * pow(10000.0f, -float(frequency) / 18.0f);
    const float c = cos(angle), s = sin(angle);
    const ulong token_base = ulong(token) * 3456;
    for (uint part = 0; part < 2; ++part) {
        const ulong base = token_base + part * 1152 + head * 72;
        const float low = qkv[base + dim], high = qkv[base + dim + 36];
        qkv[base + dim] = low * c - high * s;
        qkv[base + dim + 36] = low * s + high * c;
    }
}

kernel void q36_vision_attention(device const float * qkv [[buffer(0)]],
                                  device float * output [[buffer(1)]],
                                  constant uint & token_count [[buffer(2)]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  uint2 group [[threadgroup_position_in_grid]]) {
    const uint head = group.x, query_token = group.y;
    if (head >= 16 || query_token >= token_count) return;
    const ulong query_base = ulong(query_token) * 3456 + head * 72;
    float accum[3] = {0.0f, 0.0f, 0.0f};
    float maximum = -INFINITY, denominator = 0.0f;
    for (uint source = 0; source < token_count; ++source) {
        const ulong key_base = ulong(source) * 3456 + 1152 + head * 72;
        float dot = 0.0f;
        for (uint dim = lane; dim < 72; dim += 32) dot += qkv[query_base + dim] * qkv[key_base + dim];
        const float score = simd_sum(dot) * rsqrt(72.0f);
        const float next_max = max(maximum, score);
        const float old_scale = exp(maximum - next_max), new_scale = exp(score - next_max);
        const ulong value_base = ulong(source) * 3456 + 2304 + head * 72;
        for (uint j = 0; j < 3; ++j) {
            const uint dim = lane + j * 32;
            const float v = dim < 72 ? qkv[value_base + dim] : 0.0f;
            accum[j] = accum[j] * old_scale + v * new_scale;
        }
        denominator = denominator * old_scale + new_scale;
        maximum = next_max;
    }
    const ulong out_base = ulong(query_token) * 1152 + head * 72;
    for (uint j = 0; j < 3; ++j) {
        const uint dim = lane + j * 32;
        if (dim < 72) output[out_base + dim] = accum[j] / denominator;
    }
}

kernel void q36_vision_gelu(device float * values [[buffer(0)]],
                            constant uint & count [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    if (i < count) {
        const float x = values[i];
        values[i] = 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
    }
}

kernel void q36_vision_merge(device const float * input [[buffer(0)]],
                             device float * output [[buffer(1)]],
                             constant uint & visual_tokens [[buffer(2)]],
                             uint2 i [[thread_position_in_grid]]) {
    if (i.x < 4608 && i.y < visual_tokens) {
        const uint patch = i.x / 1152, dim = i.x % 1152;
        output[ulong(i.y) * 4608 + i.x] = input[ulong(i.y * 4 + patch) * 1152 + dim];
    }
}
