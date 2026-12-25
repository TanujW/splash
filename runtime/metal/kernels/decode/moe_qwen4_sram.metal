// ============================================================================
// runtime/metal/kernels/decode/moe_qwen4_sram.metal
// In-SRAM Fused Qwen4-35B-A3B MoE Decode Micro-Megakernel.
//
// Qwen4-35B-A3B geometry: hiddenSize = 2048, expertIntermediateSize = 512,
// experts = 256, expertsPerToken = 8, sharedSlices = 1.
//
// In speculative decode (1..16 rows), >90% of active routed expert tiles hold
// 1..4 rows. Keeping the entire 512-wide BF16 SwiGLU intermediate inside
// on-chip threadgroup SRAM (4 x 512 x 2B = 4 KiB) eliminates:
//   1. All device-coherent DRAM writes/reads of expertIntermediate
//   2. All cross-threadgroup atomic spin-polling (MOE_CHAINED_POLLS)
//   3. All global device-scope seq_cst fences between gate/up and down
//   4. Launch overhead of 48 tiny threadgroups per expert tile -> 1 threadgroup
//
// Bit-exact with moe_gate_up_column + moe_gguf_expert_tile column path.
// ============================================================================
#pragma clang fp reassociate(off)
#include "metal/abi/MoE.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

#include <metal_stdlib>
using namespace metal;

namespace {

constant constexpr uint kSramThreads = 128u;      // 4 simdgroups per active expert tile
constant constexpr ushort kSramChunkRows = 4;     // 4 x 512 x 2B = 4 KiB on-chip SRAM
constant constexpr uint kSramMaxInter = 512u;     // Qwen4-35B-A3B expertIntermediateSize

constant uint kSramFormat0 [[function_constant(MOE_CONSTANT_FORMAT0)]];
constant uint kSramFormat1 [[function_constant(MOE_CONSTANT_FORMAT1)]];
constant uint kSramFormat2 [[function_constant(MOE_CONSTANT_FORMAT2)]];
constant uint kSramFormat3 [[function_constant(MOE_CONSTANT_FORMAT3)]];
constant uint kSramDownFormat0 [[function_constant(MOE_CONSTANT_DOWN_FORMAT0)]];
constant uint kSramDownFormat1 [[function_constant(MOE_CONSTANT_DOWN_FORMAT1)]];

struct SramGateUpFormats {
  template <class Body> void operator()(uint format, Body body) const {
    if (kSramFormat3 != kSramFormat2 && format == kSramFormat3) return quant_format_switch(kSramFormat3, body);
    if (kSramFormat2 != kSramFormat1 && format == kSramFormat2) return quant_format_switch(kSramFormat2, body);
    if (kSramFormat1 != kSramFormat0 && format == kSramFormat1) return quant_format_switch(kSramFormat1, body);
    quant_format_switch(kSramFormat0, body);
  }
};

struct SramDownFormats {
  template <class Body> void operator()(uint format, Body body) const {
    if (kSramDownFormat1 != kSramDownFormat0 && format == kSramDownFormat1)
      return quant_format_switch(kSramDownFormat1, body);
    quant_format_switch(kSramDownFormat0, body);
  }
};

struct SramRowPtrs {
  device const bfloat *row[kSramChunkRows];
};

template <class Formats, class RowAt>
__attribute__((noinline)) void sram_column_dot(Formats formats, RowAt row_at, uint rows, uint K, MoeGgufSegment s,
                                               uint column, threadgroup half2 *table,
                                               thread float (&sums)[kSramChunkRows]) {
  formats(s.format, [&](auto f) {
    column_dot_rows<decltype(f), kSramChunkRows>(row_at, rows, K, s.w0, s.w1, s.meta, column, 0, K / 32, table, sums);
  });
}

template <ushort Tables, uint Shared>
inline void moe_qwen4_sram_body(device const bfloat *input, device const MoeTileDescriptor *tiles,
                                device const uint *tile_count, device uchar *gsw0, device uchar *gsw1,
                                device uchar *gsmeta, device uchar *usw0, device uchar *usw1, device uchar *usmeta,
                                device const uint *slots, device const float *expert_scales,
                                device const uint *grouped_routes, device uchar *dsw0, device uchar *dsw1,
                                device uchar *dsmeta, device bfloat *output, constant MoeGgufChainedParams &p,
                                constant ulong *chunks, uint2 group, uint tid, threadgroup bfloat *tg_inter,
                                threadgroup half2 *tl_gu, threadgroup half2 *tl_down) {
  const uint t = moe_first_tile(tile_count, p.gate_up.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.gate_up.tiles)) return;

  const MoeTileDescriptor tile = tiles[t];
  const uint K = p.gate_up.input_size;
  const uint I = p.gate_up.output_size;
  const uint N = p.down.output_size;

  const MoeGgufSegment gs =
      moe_gate_up_segment<Shared>(false, tile.expert, p.gate_up, slots, chunks, gsw0, gsw1, gsmeta, usw0, usw1, usmeta);
  const MoeGgufSegment us =
      moe_gate_up_segment<Shared>(true, tile.expert, p.gate_up, slots, chunks, gsw0, gsw1, gsmeta, usw0, usw1, usmeta);
  const MoeGgufSegment ds =
      moe_gguf_segment<Shared>(tile.expert, p.down.experts, I, N, p.down.routed_format, p.down.shared_format, slots,
                               chunks, p.down.floor_slots, p.down.chunk_slots, 2, dsw0, dsw1, dsmeta);

  const float g_scale = moe_expert_scale(expert_scales, tile.expert, p.gate_up.experts, 0);
  const float u_scale = moe_expert_scale(expert_scales, tile.expert, p.gate_up.experts, 1);
  const float d_scale = moe_expert_scale(expert_scales, tile.expert, p.down.experts, 2);

  threadgroup half2 *tl_gate = tl_gu;
  threadgroup half2 *up_table = Tables == 2 ? (tl_gu + kQuantPairTableEntries) : tl_gu;

  // Fill codebook pair tables once per expert tile across all 128 threads.
  bool any_table = false;
  SramGateUpFormats gu_formats;
  SramDownFormats down_formats;
  gu_formats(gs.format, [&](auto f) { any_table |= quant_pair_entries<decltype(f)>(tl_gate, tid, kSramThreads); });
  if constexpr (Tables == 2) {
    gu_formats(us.format, [&](auto f) { any_table |= quant_pair_entries<decltype(f)>(up_table, tid, kSramThreads); });
  }
  down_formats(ds.format, [&](auto f) { any_table |= quant_pair_entries<decltype(f)>(tl_down, tid, kSramThreads); });
  if (any_table) threadgroup_barrier(mem_flags::mem_threadgroup);

  // Process the expert tile's live rows in chunks of kSramChunkRows (4 rows).
  // >90% of Qwen4-35B-A3B routed expert tiles complete in a single pass.
  for (uint row0 = 0; row0 < tile.rows; row0 += kSramChunkRows) {
    const uint live = min(uint(kSramChunkRows), tile.rows - row0);
    SramRowPtrs in_ptrs;
#pragma unroll
    for (uint r = 0; r < kSramChunkRows; ++r) {
      const uint g_row = tile.first_row + row0 + min(r, live - 1);
      const uint src_row = p.gate_up.input_rows ? (grouped_routes[g_row] / p.gate_up.routes_per_row) : g_row;
      in_ptrs.row[r] = input + ulong(src_row) * K;
    }

    // Phase 1: Gate + Up + SwiGLU directly into on-chip threadgroup SRAM.
    for (uint col = tid; col < I; col += kSramThreads) {
      float g_sums[kSramChunkRows];
      float u_sums[kSramChunkRows];
      sram_column_dot(gu_formats, [in_ptrs](uint r) { return in_ptrs.row[r]; }, live, K, gs, col, tl_gate, g_sums);
      sram_column_dot(gu_formats, [in_ptrs](uint r) { return in_ptrs.row[r]; }, live, K, us, col, up_table, u_sums);
#pragma unroll
      for (uint r = 0; r < kSramChunkRows; ++r) {
        if (r >= live) break;
        const float gv = float(bfloat(g_sums[r] * g_scale));
        const float uv = float(bfloat(u_sums[r] * u_scale));
        tg_inter[r * kSramMaxInter + col] = bfloat(uv * splash_silu(gv));
      }
    }

    // On-chip barrier (~2 ns) replaces coherent DRAM + atomic polling.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Down projection reading directly out of threadgroup SRAM.
    // Capture tg_base by value (avoids thread-memory lambda frame under shader validation).
    threadgroup const bfloat *tg_base = tg_inter;
    for (uint col = tid; col < N; col += kSramThreads) {
      float d_sums[kSramChunkRows];
      sram_column_dot(down_formats,
                      [tg_base](uint r) { return tg_base + r * kSramMaxInter; },
                      live, I, ds, col, tl_down, d_sums);
#pragma unroll
      for (uint r = 0; r < kSramChunkRows; ++r) {
        if (r >= live) break;
        output[ulong(tile.first_row + row0 + r) * N + col] = bfloat(d_sums[r] * d_scale);
      }
    }

    if (row0 + kSramChunkRows < tile.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

} // namespace

template <ushort Tables, uint Shared>
kernel void moe_expert_qwen4_sram(
    device const bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]], device uchar *gsw1 [[buffer(4)]],
    device uchar *gsmeta [[buffer(5)]], device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
    device uchar *usmeta [[buffer(8)]], device const uint *slots [[buffer(9)]],
    device const float *expert_scales [[buffer(10)]], device const uint *grouped_routes [[buffer(11)]],
    device uchar *dsw0 [[buffer(12)]], device uchar *dsw1 [[buffer(13)]], device uchar *dsmeta [[buffer(14)]],
    device bfloat *output [[buffer(15)]], constant MoeGgufChainedParams &p [[buffer(16)]],
    constant ulong *chunks [[buffer(17)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  // Total threadgroup memory: 4 KiB (inter) + 2..3 KiB (pair tables) <= 7 KiB.
  alignas(16) threadgroup bfloat tg_inter[kSramChunkRows * kSramMaxInter];
  threadgroup half2 tl_gu[Tables * kQuantPairTableEntries];
  threadgroup half2 tl_down[kQuantPairTableEntries];
  moe_qwen4_sram_body<Tables, Shared>(input, tiles, tile_count, gsw0, gsw1, gsmeta, usw0, usw1, usmeta, slots,
                                      expert_scales, grouped_routes, dsw0, dsw1, dsmeta, output, p, chunks, group, tid,
                                      tg_inter, tl_gu, tl_down);
}

using MoeExpertQwen4SramKernel = void(device const bfloat *, device const MoeTileDescriptor *, device const uint *,
                                      device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                      device uchar *, device const uint *, device const float *, device const uint *,
                                      device uchar *, device uchar *, device uchar *, device bfloat *,
                                      constant MoeGgufChainedParams &, constant ulong *, uint2, uint);

template [[host_name("moe_expert_gguf_qwen4_sram")]] kernel MoeExpertQwen4SramKernel moe_expert_qwen4_sram<1, 1>;
template [[host_name("moe_expert_gguf_qwen4_sram_mixed")]] kernel MoeExpertQwen4SramKernel moe_expert_qwen4_sram<2, 1>;
