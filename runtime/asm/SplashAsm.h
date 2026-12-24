#pragma once

// Hand-written AArch64 (Apple Silicon Darwin ARM64) assembly primitives for Splash.
// Every struct layout below is frozen by static_assert and shared verbatim with
// runtime/asm/*.s.
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Cached raw Objective-C IMP function pointers + selectors for Metal compute
// encoding. Eliminates objc_msgSend selector lookup and Objective-C ARC overhead
// on every dispatch in the Qwen4-35B-A3B hot decode loop (~650-850 dispatches/step).
typedef struct SplashMetalImpTable {
  void *imp_set_pipeline;         // offset 0:   setComputePipelineState:
  void *sel_set_pipeline;         // offset 8
  void *imp_set_buffers;          // offset 16:  setBuffers:offsets:withRange:
  void *sel_set_buffers;          // offset 24
  void *imp_set_bytes;            // offset 32:  setBytes:length:atIndex:
  void *sel_set_bytes;            // offset 40
  void *imp_dispatch;             // offset 48:  dispatchThreadgroups:threadsPerThreadgroup:
  void *sel_dispatch;             // offset 56
  void *imp_dispatch_indirect;    // offset 64:  dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:
  void *sel_dispatch_indirect;    // offset 72
  void *imp_use_resources;        // offset 80:  useResources:count:usage:
  void *sel_use_resources;        // offset 88
  void *imp_exec_icb;             // offset 96:  executeCommandsInBuffer:withRange:
  void *sel_exec_icb;             // offset 104
  void *reserved[2];              // offset 112..127 (pad to 128B Apple cache line)
} SplashMetalImpTable;

// Inline constant bytes binding for a single Metal dispatch.
typedef struct SplashAsmBytesBinding {
  const void *data;               // offset 0
  uint64_t length;                // offset 8
  uint32_t index;                 // offset 16
  uint32_t pad;                   // offset 20
} SplashAsmBytesBinding;

// Flat, 128-byte (1 Apple Silicon L1/L2 cache line) dispatch record consumed by
// splash_asm_encode_dispatches.
typedef struct SplashAsmDispatch {
  void *pipeline;                            // offset 0:   id<MTLComputePipelineState>
  const void *const *buffers;                // offset 8:   array of 31 __unsafe_unretained id<MTLBuffer>
  const uint64_t *offsets;                   // offset 16:  array of 31 NSUInteger byte offsets
  const SplashAsmBytesBinding *bytes;        // offset 24:  array of bytes bindings
  void *indirect_buffer;                     // offset 32:  id<MTLBuffer> or NULL for direct dispatch
  uint64_t indirect_offset;                  // offset 40:  byte offset into indirect_buffer
  uint64_t groups[3];                        // offset 48:  MTLSize threadgroupsPerGrid (24 bytes)
  uint64_t threads[3];                       // offset 72:  MTLSize threadsPerThreadgroup (24 bytes)
  uint32_t buffer_mask;                      // offset 96:  31-bit mask of bound buffer argument slots
  uint32_t bytes_count;                      // offset 100: number of SplashAsmBytesBinding entries
  const void *table_addrs;                   // offset 104: GPU address table bytes (or NULL)
  uint32_t table_bytes;                      // offset 112: byte size of address table
  uint32_t table_index;                      // offset 116: Metal buffer index for address table
  uint32_t flags;                            // offset 120: reserved / hint flags
  uint32_t pad;                              // offset 124
} SplashAsmDispatch;

#ifdef __cplusplus
static_assert(sizeof(SplashMetalImpTable) == 128, "SplashMetalImpTable must be 128 bytes");
static_assert(offsetof(SplashMetalImpTable, imp_set_pipeline) == 0);
static_assert(offsetof(SplashMetalImpTable, imp_set_buffers) == 16);
static_assert(offsetof(SplashMetalImpTable, imp_set_bytes) == 32);
static_assert(offsetof(SplashMetalImpTable, imp_dispatch) == 48);
static_assert(offsetof(SplashMetalImpTable, imp_dispatch_indirect) == 64);
static_assert(offsetof(SplashMetalImpTable, imp_use_resources) == 80);
static_assert(offsetof(SplashMetalImpTable, imp_exec_icb) == 96);

static_assert(sizeof(SplashAsmBytesBinding) == 24, "SplashAsmBytesBinding must be 24 bytes");
static_assert(offsetof(SplashAsmBytesBinding, data) == 0);
static_assert(offsetof(SplashAsmBytesBinding, length) == 8);
static_assert(offsetof(SplashAsmBytesBinding, index) == 16);

static_assert(sizeof(SplashAsmDispatch) == 128, "SplashAsmDispatch must be 128 bytes (1 cache line)");
static_assert(offsetof(SplashAsmDispatch, pipeline) == 0);
static_assert(offsetof(SplashAsmDispatch, buffers) == 8);
static_assert(offsetof(SplashAsmDispatch, offsets) == 16);
static_assert(offsetof(SplashAsmDispatch, bytes) == 24);
static_assert(offsetof(SplashAsmDispatch, indirect_buffer) == 32);
static_assert(offsetof(SplashAsmDispatch, indirect_offset) == 40);
static_assert(offsetof(SplashAsmDispatch, groups) == 48);
static_assert(offsetof(SplashAsmDispatch, threads) == 72);
static_assert(offsetof(SplashAsmDispatch, buffer_mask) == 96);
static_assert(offsetof(SplashAsmDispatch, bytes_count) == 100);
static_assert(offsetof(SplashAsmDispatch, table_addrs) == 104);
static_assert(offsetof(SplashAsmDispatch, table_bytes) == 112);
static_assert(offsetof(SplashAsmDispatch, table_index) == 116);
static_assert(offsetof(SplashAsmDispatch, flags) == 120);
#endif

// ---- runtime/asm/metal_encode_arm64.s ----
// Encodes `count` dispatches into `encoder` using cached Metal IMPs with
// hardware prefetching, redundant pipeline-state elision, and rbit/clz
// contiguous buffer-range coalescing.
void splash_asm_encode_dispatches(void *encoder,
                                  const SplashMetalImpTable *imps,
                                  const SplashAsmDispatch *dispatches,
                                  uint64_t count);

// Calls useResources:count:usage: via cached IMP.
void splash_asm_use_resources(void *encoder,
                              const SplashMetalImpTable *imps,
                              const void *const *resources,
                              uint64_t count,
                              uint64_t usage);

// Replays a pre-encoded MTLIndirectCommandBuffer `steps` times via cached IMP.
void splash_asm_replay_icb(void *encoder,
                           const SplashMetalImpTable *imps,
                           void *icb,
                           uint64_t cmd_count,
                           uint64_t steps);

// ---- runtime/asm/ring_sync_arm64.s ----
uint64_t splash_asm_cntvct(void);
uint64_t splash_asm_cntfrq(void);
void splash_asm_release_u32(volatile uint32_t *ptr, uint32_t val);
uint32_t splash_asm_acquire_u32(const volatile uint32_t *ptr);
uint32_t splash_asm_spin_wait_u32(const volatile uint32_t *ptr, uint32_t target, uint64_t max_spins);
uint32_t splash_asm_drain_token_ring(const volatile uint64_t *ring,
                                     uint32_t capacity_mask,
                                     volatile uint32_t *tail_ptr,
                                     int32_t *out_tokens,
                                     uint32_t max_out);

// ---- runtime/asm/ple_ngram_arm64.s ----
// Frozen parameter block for splash_asm_qwen4_ple_rows (avoids Darwin ARM64
// packed stack-argument ABI differences for >8 arguments).
typedef struct SplashPleHashArgs {
  const uint32_t *tokens;         // offset 0
  const uint32_t *history;        // offset 8
  const uint64_t *multipliers;    // offset 16
  const uint32_t *vocabs;         // offset 24
  const uint32_t *offsets;        // offset 32
  uint32_t *out;                  // offset 40
  uint64_t position;              // offset 48
  uint32_t token_count;           // offset 56
  uint32_t eos;                   // offset 60
  uint32_t heads_per_ngram;       // offset 64
  uint32_t ngram;                 // offset 68
} SplashPleHashArgs;

#ifdef __cplusplus
static_assert(sizeof(SplashPleHashArgs) == 72, "SplashPleHashArgs must be 72 bytes");
static_assert(offsetof(SplashPleHashArgs, tokens) == 0);
static_assert(offsetof(SplashPleHashArgs, history) == 8);
static_assert(offsetof(SplashPleHashArgs, multipliers) == 16);
static_assert(offsetof(SplashPleHashArgs, vocabs) == 24);
static_assert(offsetof(SplashPleHashArgs, offsets) == 32);
static_assert(offsetof(SplashPleHashArgs, out) == 40);
static_assert(offsetof(SplashPleHashArgs, position) == 48);
static_assert(offsetof(SplashPleHashArgs, token_count) == 56);
static_assert(offsetof(SplashPleHashArgs, eos) == 60);
static_assert(offsetof(SplashPleHashArgs, heads_per_ngram) == 64);
static_assert(offsetof(SplashPleHashArgs, ngram) == 68);
#endif

// Fast Qwen4 2-gram / 3-gram PLE table row hash in AArch64 assembly.
void splash_asm_qwen4_ple_rows(const SplashPleHashArgs *args);

// Fast 64-byte-unrolled Apple Silicon NEON streaming copy for PLE / KV rows.
void splash_asm_copy_bytes_neon(uint8_t *dst, const uint8_t *src, uint64_t nbytes);

// ---- runtime/asm/lookup_arm64.s ----
// Binary-compatible layout with splash::model::LookupIndex::{Node, Edge}.
typedef struct SplashLookupNode {
  uint32_t depth;
  uint32_t end;
  uint32_t first_token;
  uint32_t first_child;
  uint32_t second_token;
  uint32_t second_child;
} SplashLookupNode;

typedef struct SplashLookupEdge {
  uint32_t parent;
  uint32_t child;
} SplashLookupEdge;

#ifdef __cplusplus
static_assert(sizeof(SplashLookupNode) == 24, "SplashLookupNode must match LookupIndex::Node (24B)");
static_assert(sizeof(SplashLookupEdge) == 8, "SplashLookupEdge must match LookupIndex::Edge (8B)");
#endif

uint64_t splash_asm_lookup_locate(const uint32_t *tokens,
                                  const SplashLookupNode *nodes,
                                  const SplashLookupEdge *table,
                                  uint64_t table_mask,
                                  uint32_t parent,
                                  uint32_t pos);

// Vectorized ARM64 NEON backward suffix token matcher (4 uint32 tokens/iter).
uint32_t splash_asm_match_suffix_neon(const uint32_t *tokens,
                                      uint32_t pos,
                                      uint32_t old_pos,
                                      uint32_t start_common,
                                      uint32_t max_depth);

// ---- runtime/asm/simd_kernels_arm64.s ----
// Hardware unrolled ARMv8 CRC32C (4x unrolled crc32cx + 32/16/8 tail).
uint32_t splash_asm_crc32c(const uint8_t *data, uint64_t len, uint32_t init_crc);

// Bit-exact round-to-nearest-even FP32 -> BF16 bulk converter in ARM64 NEON.
void splash_asm_f32_to_bf16_neon(const float *src, uint16_t *dst, uint64_t count);

// In-place ARM64 NEON Fast Walsh-Hadamard Transform (n must be power of 2 >= 8).
void splash_asm_fwht_f32_neon(float *data, uint32_t n);

// ARMv9.2-A SME2 (Apple M4/M5/M6) tiled outer-product SGEMM micro-kernel
// C[M x N] += A[M x K] * B[K x N] (row-major; requires FEAT_SME at runtime).
void splash_asm_sme2_gemm_f32(const float *A,
                              const float *B,
                              float *C,
                              uint32_t M,
                              uint32_t N,
                              uint32_t K);

#ifdef __cplusplus
}
#endif
