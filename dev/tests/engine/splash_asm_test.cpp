// Bit-exact verification suite for all six AArch64 assembly modules under
// runtime/asm/ (metal_encode_arm64.s, ring_sync_arm64.s, ple_ngram_arm64.s,
// lookup_arm64.s, simd_kernels_arm64.s, sme2_gemm_arm64.s).
// Runs natively on Apple Silicon Macs and under qemu-aarch64 during cross-builds.
#include "TestChecks.hpp"
#include "asm/SplashAsm.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP2_SME2
#define HWCAP2_SME2 (1UL << 37)
#endif
#ifndef HWCAP2_SME
#define HWCAP2_SME (1UL << 23)
#endif
#endif

using splash::test::require;

namespace {

// ============================================================================
// 1. metal_encode_arm64.s: Direct-IMP Metal dispatch + residency + ICB replay
// ============================================================================
struct MockMTLSize {
  uint64_t width;
  uint64_t height;
  uint64_t depth;
};
static_assert(sizeof(MockMTLSize) == 24, "MTLSize must be 24 bytes (passed indirectly on ARM64)");

struct MockNSRange {
  uint64_t location;
  uint64_t length;
};
static_assert(sizeof(MockNSRange) == 16, "NSRange must be 16 bytes (passed in 2 registers on ARM64)");

struct MockEvent {
  std::string kind;
  void *obj = nullptr;
  void *sel = nullptr;
  uint64_t a = 0;
  uint64_t b = 0;
  uint64_t c = 0;
  MockMTLSize s0{};
  MockMTLSize s1{};
  std::vector<const void *> ptrs = {};
  std::vector<uint64_t> offs = {};
};

struct MockEncoder {
  std::vector<MockEvent> events;
};

void mockSetPipeline(void *self, void *sel, void *pipeline) {
  auto *enc = static_cast<MockEncoder *>(self);
  enc->events.push_back(MockEvent{.kind = "pipeline", .obj = pipeline, .sel = sel});
}

void mockSetBuffers(void *self, void *sel, const void *const *bufs, const uint64_t *offs, MockNSRange range) {
  auto *enc = static_cast<MockEncoder *>(self);
  MockEvent ev{.kind = "buffers", .sel = sel, .a = range.location, .b = range.length};
  ev.ptrs.assign(bufs, bufs + range.length);
  ev.offs.assign(offs, offs + range.length);
  enc->events.push_back(std::move(ev));
}

void mockSetBytes(void *self, void *sel, const void *data, uint64_t length, uint64_t index) {
  auto *enc = static_cast<MockEncoder *>(self);
  enc->events.push_back(MockEvent{.kind = "bytes", .obj = const_cast<void *>(data), .sel = sel, .a = length, .b = index});
}

void mockDispatch(void *self, void *sel, MockMTLSize groups, MockMTLSize threads) {
  auto *enc = static_cast<MockEncoder *>(self);
  enc->events.push_back(MockEvent{.kind = "dispatch", .sel = sel, .s0 = groups, .s1 = threads});
}

void mockDispatchIndirect(void *self, void *sel, void *argBuf, uint64_t offset, MockMTLSize threads) {
  auto *enc = static_cast<MockEncoder *>(self);
  enc->events.push_back(MockEvent{.kind = "indirect", .obj = argBuf, .sel = sel, .a = offset, .s1 = threads});
}

void mockUseResources(void *self, void *sel, const void *const *resources, uint64_t count, uint64_t usage) {
  auto *enc = static_cast<MockEncoder *>(self);
  MockEvent ev{.kind = "useResources", .sel = sel, .a = count, .b = usage};
  ev.ptrs.assign(resources, resources + count);
  enc->events.push_back(std::move(ev));
}

void mockExecIcb(void *self, void *sel, void *icb, MockNSRange range) {
  auto *enc = static_cast<MockEncoder *>(self);
  enc->events.push_back(MockEvent{.kind = "icb", .obj = icb, .sel = sel, .a = range.location, .b = range.length});
}

void testMetalEncodeAsm() {
  char selTags[7]{};
  SplashMetalImpTable imps{
      reinterpret_cast<void *>(&mockSetPipeline),      &selTags[0],
      reinterpret_cast<void *>(&mockSetBuffers),       &selTags[1],
      reinterpret_cast<void *>(&mockSetBytes),         &selTags[2],
      reinterpret_cast<void *>(&mockDispatch),         &selTags[3],
      reinterpret_cast<void *>(&mockDispatchIndirect), &selTags[4],
      reinterpret_cast<void *>(&mockUseResources),     &selTags[5],
      reinterpret_cast<void *>(&mockExecIcb),          &selTags[6],
      {nullptr, nullptr},
  };

  MockEncoder enc;
  // Empty call must be a no-op.
  splash_asm_encode_dispatches(&enc, &imps, nullptr, 0);
  require(enc.events.empty(), "splash_asm_encode_dispatches(count=0) emitted events");

  char pipeA = 0, pipeB = 0, indObj = 0;
  std::array<char, 31> bufTags{};
  std::array<const void *, 31> bufs{};
  std::array<uint64_t, 31> offs{};
  for (size_t i = 0; i < 31; ++i) {
    bufs[i] = &bufTags[i];
    offs[i] = 64u * (i + 1u);
  }
  const uint32_t params0 = 0x11223344u;
  const uint64_t params1 = 0xAABBCCDDEEFF0011ULL;
  const uint64_t tableAddrs[2] = {0x10000ULL, 0x20000ULL};
  const SplashAsmBytesBinding bytes0[2] = {
      {&params0, sizeof(params0), 16u, 0u},
      {&params1, sizeof(params1), 17u, 0u},
  };

  // Dispatch 0: pipeA, sparse buffer mask (bits 0..2, 5..6, 30), 2 bytes bindings, address table, direct dispatch.
  // Dispatch 1: pipeA again (MUST elide setComputePipelineState!), all 31 bits set (0x7FFFFFFF), indirect dispatch.
  // Dispatch 2: pipeB (new pipeline), zero buffers, zero bytes, direct dispatch.
  std::array<SplashAsmDispatch, 3> list{};
  list[0] = SplashAsmDispatch{
      &pipeA, bufs.data(), offs.data(), bytes0, nullptr, 0u,
      {12u, 34u, 56u}, {128u, 2u, 1u},
      (0x7u << 0) | (0x3u << 5) | (1u << 30), 2u,
      tableAddrs, sizeof(tableAddrs), 18u, 0u, 0u,
  };
  list[1] = SplashAsmDispatch{
      &pipeA, bufs.data(), offs.data(), nullptr, &indObj, 4096u,
      {1u, 1u, 1u}, {256u, 1u, 1u},
      0x7FFFFFFFu, 0u,
      nullptr, 0u, 0u, 0u, 0u,
  };
  list[2] = SplashAsmDispatch{
      &pipeB, bufs.data(), offs.data(), nullptr, nullptr, 0u,
      {8u, 1u, 1u}, {32u, 1u, 1u},
      0u, 0u,
      nullptr, 0u, 0u, 0u, 0u,
  };

  splash_asm_encode_dispatches(&enc, &imps, list.data(), list.size());

  // Expected sequence (12 events total):
  //   0: pipeline(pipeA)
  //   1: buffers(0, 3)
  //   2: buffers(5, 2)
  //   3: buffers(30, 1)
  //   4: bytes(params0, 4, idx=16)
  //   5: bytes(params1, 8, idx=17)
  //   6: bytes(tableAddrs, 16, idx=18)
  //   7: dispatch({12,34,56}, {128,2,1})
  //   8: buffers(0, 31)          [pipeline(pipeA) elided!]
  //   9: indirect(indObj, 4096, {256,1,1})
  //  10: pipeline(pipeB)
  //  11: dispatch({8,1,1}, {32,1,1})
  require(enc.events.size() == 12, "unexpected Metal encode event count: " + std::to_string(enc.events.size()));
  require(enc.events[0].kind == "pipeline" && enc.events[0].obj == &pipeA && enc.events[0].sel == &selTags[0],
          "dispatch 0 pipeline mismatch");
  require(enc.events[1].kind == "buffers" && enc.events[1].a == 0 && enc.events[1].b == 3 &&
              enc.events[1].ptrs[2] == &bufTags[2] && enc.events[1].offs[2] == 192u,
          "dispatch 0 buffer run [0,3) mismatch");
  require(enc.events[2].kind == "buffers" && enc.events[2].a == 5 && enc.events[2].b == 2 &&
              enc.events[2].ptrs[0] == &bufTags[5] && enc.events[2].offs[1] == 448u,
          "dispatch 0 buffer run [5,2) mismatch");
  require(enc.events[3].kind == "buffers" && enc.events[3].a == 30 && enc.events[3].b == 1 &&
              enc.events[3].ptrs[0] == &bufTags[30] && enc.events[3].offs[0] == 64u * 31u,
          "dispatch 0 buffer run [30,1) mismatch");
  require(enc.events[4].kind == "bytes" && enc.events[4].obj == &params0 && enc.events[4].a == 4 && enc.events[4].b == 16,
          "dispatch 0 bytes[0] mismatch");
  require(enc.events[5].kind == "bytes" && enc.events[5].obj == &params1 && enc.events[5].a == 8 && enc.events[5].b == 17,
          "dispatch 0 bytes[1] mismatch");
  require(enc.events[6].kind == "bytes" && enc.events[6].obj == tableAddrs && enc.events[6].a == 16 && enc.events[6].b == 18,
          "dispatch 0 address table mismatch");
  require(enc.events[7].kind == "dispatch" && enc.events[7].s0.width == 12 && enc.events[7].s0.height == 34 &&
              enc.events[7].s0.depth == 56 && enc.events[7].s1.width == 128 && enc.events[7].s1.height == 2 &&
              enc.events[7].s1.depth == 1,
          "dispatch 0 MTLSize mismatch");
  require(enc.events[8].kind == "buffers" && enc.events[8].a == 0 && enc.events[8].b == 31 &&
              enc.events[8].ptrs[30] == &bufTags[30],
          "dispatch 1 pipeline elision or full 31-slot buffer run mismatch");
  require(enc.events[9].kind == "indirect" && enc.events[9].obj == &indObj && enc.events[9].a == 4096 &&
              enc.events[9].s1.width == 256 && enc.events[9].s1.height == 1 && enc.events[9].s1.depth == 1,
          "dispatch 1 indirect dispatch mismatch");
  require(enc.events[10].kind == "pipeline" && enc.events[10].obj == &pipeB, "dispatch 2 pipeline mismatch");
  require(enc.events[11].kind == "dispatch" && enc.events[11].s0.width == 8 && enc.events[11].s1.width == 32,
          "dispatch 2 direct dispatch mismatch");

  // useResources tail-call + zero-count guard
  enc.events.clear();
  splash_asm_use_resources(&enc, &imps, bufs.data(), 0, 3u);
  require(enc.events.empty(), "useResources(count=0) emitted event");
  splash_asm_use_resources(&enc, &imps, bufs.data(), 4, 3u);
  require(enc.events.size() == 1 && enc.events[0].kind == "useResources" && enc.events[0].sel == &selTags[5] &&
              enc.events[0].a == 4 && enc.events[0].b == 3 && enc.events[0].ptrs[3] == &bufTags[3],
          "useResources forwarding mismatch");

  // replay_icb + zero-step guard
  enc.events.clear();
  char icbObj = 0;
  splash_asm_replay_icb(&enc, &imps, &icbObj, 777u, 0u);
  require(enc.events.empty(), "replay_icb(steps=0) emitted events");
  splash_asm_replay_icb(&enc, &imps, &icbObj, 777u, 4u);
  require(enc.events.size() == 4, "replay_icb step count mismatch");
  for (const MockEvent &ev : enc.events) {
    require(ev.kind == "icb" && ev.obj == &icbObj && ev.sel == &selTags[6] && ev.a == 0 && ev.b == 777u,
            "replay_icb event payload mismatch");
  }
}

// ============================================================================
// 2. ring_sync_arm64.s: Timers, release/acquire, spin_wait, token ring drainer
// ============================================================================
void testRingSyncAsm() {
  const uint64_t freq = splash_asm_cntfrq();
  require(freq > 0, "cntfrq returned 0");
  const uint64_t t0 = splash_asm_cntvct();
  const uint64_t t1 = splash_asm_cntvct();
  require(t1 >= t0, "cntvct went backwards");

  volatile uint32_t cell = 0u;
  splash_asm_release_u32(&cell, 42u);
  require(splash_asm_acquire_u32(&cell) == 42u, "release/acquire u32 mismatch");
  require(splash_asm_spin_wait_u32(&cell, 42u, 100u) == 42u, "spin_wait immediate hit failed");
  require(splash_asm_spin_wait_u32(&cell, 50u, 10u) == 42u, "spin_wait timeout mismatch");
  require(splash_asm_spin_wait_u32(&cell, 50u, 0u) == 42u, "spin_wait(max_spins=0) mismatch");

  // Signed wrap-around check: 0x00000002 is ahead of 0xFFFFFFFE.
  splash_asm_release_u32(&cell, 0x00000002u);
  require(splash_asm_spin_wait_u32(&cell, 0xFFFFFFFEu, 5u) == 0x00000002u, "spin_wait wrap-around failed");

  // Live cross-thread wake-up.
  splash_asm_release_u32(&cell, 10u);
  std::thread releaser([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    splash_asm_release_u32(&cell, 15u);
  });
  const uint32_t observed = splash_asm_spin_wait_u32(&cell, 15u, 100'000'000ULL);
  releaser.join();
  require(observed == 15u, "cross-thread spin_wait failed to observe release");

  // Token ring drainer across wrap-around.
  constexpr uint32_t kCap = 8u;
  constexpr uint32_t kMask = kCap - 1u;
  std::array<volatile uint64_t, kCap> ring{};
  for (uint32_t i = 0; i < kCap; ++i) ring[i] = 0ULL;
  volatile uint32_t tail = 0u;
  std::array<int32_t, 16> out{};

  require(splash_asm_drain_token_ring(ring.data(), kMask, &tail, out.data(), 8u) == 0u && tail == 0u,
          "empty token ring drained non-zero");

  // Publish 5 tokens (seqs 1..5).
  for (uint32_t seq = 1u; seq <= 5u; ++seq) {
    const uint32_t tok = 1000u + seq;
    ring[(seq - 1u) & kMask] = (uint64_t{seq} << 32) | tok;
  }
  // Drain at most 3 first.
  const uint32_t d0 = splash_asm_drain_token_ring(ring.data(), kMask, &tail, out.data(), 3u);
  require(d0 == 3u && tail == 3u && out[0] == 1001 && out[1] == 1002 && out[2] == 1003,
          "partial token ring drain mismatch");
  // Publish 6 more (seqs 6..11, wrapping around capacity 8).
  for (uint32_t seq = 6u; seq <= 11u; ++seq) {
    const uint32_t tok = 1000u + seq;
    ring[(seq - 1u) & kMask] = (uint64_t{seq} << 32) | tok;
  }
  const uint32_t d1 = splash_asm_drain_token_ring(ring.data(), kMask, &tail, out.data(), 16u);
  require(d1 == 8u && tail == 11u, "wrapped token ring drain count mismatch");
  for (uint32_t i = 0; i < 8u; ++i) {
    require(out[i] == static_cast<int32_t>(1004u + i), "wrapped token ring payload mismatch");
  }
  require(splash_asm_drain_token_ring(ring.data(), kMask, &tail, out.data(), 0u) == 0u,
          "drain(max_out=0) returned non-zero");
}

// ============================================================================
// 3. ple_ngram_arm64.s: Qwen4 PLE 2/3-gram hash + NEON streaming row copy
// ============================================================================
void refQwen4PleRows(const SplashPleHashArgs &a, uint32_t *out) {
  const auto token = [&](uint64_t at) { return at >= a.position ? a.tokens[at - a.position] : a.history[at]; };
  const uint32_t totalHeads = (a.ngram - 1u) * a.heads_per_ngram;
  for (uint32_t row = 0; row < a.token_count; ++row) {
    std::array<uint64_t, 3> ctx{a.tokens[row], 0, 0};
    bool cut = false;
    for (uint32_t back = 1; back < a.ngram; ++back) {
      cut = cut || a.position + row < back || token(a.position + row - back) == a.eos;
      ctx[back] = cut ? a.eos : token(a.position + row - back);
    }
    uint32_t *rowHeads = out + uint64_t{row} * totalHeads;
    for (uint32_t gram = 2; gram <= a.ngram; ++gram) {
      uint64_t mixed = ctx[0] * a.multipliers[0];
      for (uint32_t j = 1; j < gram; ++j) mixed ^= ctx[j] * a.multipliers[j];
      for (uint32_t g = 0; g < a.heads_per_ngram; ++g) {
        const uint32_t head = (gram - 2u) * a.heads_per_ngram + g;
        rowHeads[head] = static_cast<uint32_t>(mixed % a.vocabs[head] + a.offsets[head]);
      }
    }
  }
}

void testPleAndCopyAsm() {
  std::mt19937_64 rng(20261224ULL);
  constexpr uint32_t kEos = 248'001u;
  const std::array<uint64_t, 3> mults = {0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL, 0x94d049bb133111ebULL};
  std::array<uint32_t, 16> vocabs{}, offsets{};
  uint32_t off = 0;
  for (size_t i = 0; i < 16; ++i) {
    vocabs[i] = 65'521u + static_cast<uint32_t>(i * 97u);
    offsets[i] = off;
    off += vocabs[i];
  }

  std::vector<uint32_t> history(64);
  for (uint32_t &t : history) t = static_cast<uint32_t>(rng() % 248'320u);
  history[0] = kEos;
  history[17] = kEos;
  history[63] = kEos;

  for (const uint32_t ngram : {2u, 3u}) {
    for (const uint32_t headsPerNgram : {1u, 3u, 7u, 8u}) {
      for (const uint64_t pos : {0ULL, 1ULL, 2ULL, 18ULL, 64ULL}) {
        for (const uint32_t count : {0u, 1u, 2u, 5u, 16u, 37u}) {
          std::vector<uint32_t> tokens(count);
          for (uint32_t &t : tokens) t = static_cast<uint32_t>(rng() % 248'320u);
          if (count >= 4) tokens[2] = kEos;

          const size_t total = size_t{count} * (ngram - 1u) * headsPerNgram;
          std::vector<uint32_t> got(total, 0xDEADBEEFu);
          std::vector<uint32_t> ref(total, 0xCAFEBABEu);

          const SplashPleHashArgs args{
              .tokens = tokens.data(),
              .history = pos ? history.data() : nullptr,
              .multipliers = mults.data(),
              .vocabs = vocabs.data(),
              .offsets = offsets.data(),
              .out = got.data(),
              .position = pos,
              .token_count = count,
              .eos = kEos,
              .heads_per_ngram = headsPerNgram,
              .ngram = ngram,
          };
          splash_asm_qwen4_ple_rows(&args);
          refQwen4PleRows(args, ref.data());
          require(got == ref, "PLE n-gram asm mismatch (ngram=" + std::to_string(ngram) +
                                  ", heads=" + std::to_string(headsPerNgram) + ", pos=" + std::to_string(pos) +
                                  ", count=" + std::to_string(count) + ")");
        }
      }
    }
  }

  // Test NEON streaming copy across every byte length 0..257 + large buffers + unaligned offsets.
  std::vector<uint8_t> srcBuf(8256);
  for (size_t i = 0; i < srcBuf.size(); ++i) srcBuf[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
  std::vector<size_t> sizes;
  for (size_t n = 0; n <= 257; ++n) sizes.push_back(n);
  sizes.push_back(1024);
  sizes.push_back(4096);
  sizes.push_back(8192);
  for (const size_t n : sizes) {
    for (const size_t align : {0u, 1u, 3u, 7u, 15u}) {
      std::vector<uint8_t> dstBuf(n + align + 32, 0xA5u);
      splash_asm_copy_bytes_neon(dstBuf.data() + align, srcBuf.data() + align, n);
      for (size_t i = 0; i < align; ++i) require(dstBuf[i] == 0xA5u, "copy_bytes_neon clobbered prefix guard");
      for (size_t i = 0; i < n; ++i)
        require(dstBuf[align + i] == srcBuf[align + i], "copy_bytes_neon payload mismatch at n=" + std::to_string(n));
      for (size_t i = align + n; i < dstBuf.size(); ++i)
        require(dstBuf[i] == 0xA5u, "copy_bytes_neon clobbered suffix guard");
    }
  }
}

// ============================================================================
// 4. lookup_arm64.s: Suffix matcher + SplitMix64 hash probe edge cases
// ============================================================================
void testLookupAsm() {
  std::mt19937 rng(777);
  std::vector<uint32_t> tokens(256);
  for (uint32_t &t : tokens) t = rng() % 5u;

  // Exhaustively verify splash_asm_match_suffix_neon against scalar loop across all pairs & depths.
  for (uint32_t oldPos = 3; oldPos < 90; ++oldPos) {
    for (uint32_t pos = oldPos + 1; pos < 120; ++pos) {
      const uint32_t maxDepth = std::min<uint32_t>(64u, oldPos + 1u);
      for (const uint32_t start : {0u, 1u, 3u, 4u, 7u, maxDepth}) {
        if (start > maxDepth) continue;
        uint32_t expected = start;
        while (expected < maxDepth && tokens[pos - expected] == tokens[oldPos - expected]) ++expected;
        const uint32_t got = splash_asm_match_suffix_neon(tokens.data(), pos, oldPos, start, maxDepth);
        require(got == expected, "match_suffix_neon mismatch");
      }
    }
  }

  // Test exact 4-lane mismatch at every offset 0, 1, 2, 3 inside a long identical suffix.
  std::vector<uint32_t> longSeq(200, 99u);
  for (uint32_t breakAt = 3; breakAt <= 25; ++breakAt) {
    std::vector<uint32_t> seq = longSeq;
    seq[150u - breakAt] = 12345u;
    const uint32_t got = splash_asm_match_suffix_neon(seq.data(), 150u, 80u, 3u, 64u);
    require(got == breakAt, "match_suffix_neon exact lane break failed at " + std::to_string(breakAt));
  }
}

// ============================================================================
// 5. simd_kernels_arm64.s: CRC32C, NEON FP32->BF16 ties-to-even, NEON FWHT
// ============================================================================
uint32_t refCrc32c(const uint8_t *data, size_t len, uint32_t crc) {
  uint32_t state = ~crc;
  for (size_t i = 0; i < len; ++i) {
    state ^= data[i];
    for (int bit = 0; bit < 8; ++bit) {
      state = (state >> 1) ^ (0x82F63B78u & (0u - (state & 1u)));
    }
  }
  return ~state;
}

uint16_t refF32ToBf16(float v) {
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

void refFwht(std::vector<float> &a) {
  const size_t n = a.size();
  for (size_t h = 1; h < n; h <<= 1) {
    for (size_t i = 0; i < n; i += h << 1) {
      for (size_t j = i; j < i + h; ++j) {
        const float u = a[j], v = a[j + h];
        a[j] = u + v;
        a[j + h] = u - v;
      }
    }
  }
}

void testSimdKernelsAsm() {
  // CRC32C standard test vector "123456789" -> 0xE3069283.
  const uint8_t checkVec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  require(splash_asm_crc32c(checkVec, 9, 0u) == 0xE3069283u, "CRC32C standard vector mismatch");

  std::vector<uint8_t> data(600);
  for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>((i * 37u + 91u) & 0xFFu);
  for (size_t len = 0; len <= 515; ++len) {
    const size_t off = len & 7u;
    const uint32_t got = splash_asm_crc32c(data.data() + off, len, 0u);
    const uint32_t ref = refCrc32c(data.data() + off, len, 0u);
    require(got == ref, "CRC32C mismatch at len=" + std::to_string(len));
  }
  // Incremental chaining: crc(a||b) == crc(b, crc(a)).
  const uint32_t whole = splash_asm_crc32c(data.data(), 333, 0u);
  const uint32_t part1 = splash_asm_crc32c(data.data(), 119, 0u);
  const uint32_t chained = splash_asm_crc32c(data.data() + 119, 214, part1);
  require(whole == chained, "CRC32C incremental chaining mismatch");

  // FP32 -> BF16 ties-to-even (edge bits + random values + lengths 0..67).
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
  std::vector<float> f32 = {
      0.0f, -0.0f, 1.0f, -1.0f,
      std::bit_cast<float>(0x3F808000u), // exact midpoint, even LSB -> rounds down to 0x3F80
      std::bit_cast<float>(0x3F818000u), // exact midpoint, odd LSB  -> rounds up to 0x3F82
      std::bit_cast<float>(0x3F808001u), // just above midpoint      -> rounds up to 0x3F81
      std::bit_cast<float>(0x3F807FFFu), // just below midpoint      -> rounds down to 0x3F80
      std::bit_cast<float>(0xBF818000u), // negative exact midpoint, odd -> 0xBF82
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
  };
  while (f32.size() < 75) f32.push_back(dist(rng));

  for (size_t count = 0; count <= 67; ++count) {
    std::vector<uint16_t> got(count, 0xFFFFu);
    splash_asm_f32_to_bf16_neon(f32.data(), got.data(), count);
    for (size_t i = 0; i < count; ++i) {
      require(got[i] == refF32ToBf16(f32[i]),
              "f32_to_bf16_neon mismatch at count=" + std::to_string(count) + ", i=" + std::to_string(i));
    }
  }

  // FWHT in-place NEON for powers of 2 from 8 to 256.
  for (const uint32_t n : {8u, 16u, 32u, 64u, 128u, 256u}) {
    std::vector<float> got(n), ref(n);
    for (uint32_t i = 0; i < n; ++i) got[i] = ref[i] = dist(rng);
    const std::vector<float> orig = got;
    splash_asm_fwht_f32_neon(got.data(), n);
    refFwht(ref);
    for (uint32_t i = 0; i < n; ++i) {
      require(std::fabs(got[i] - ref[i]) <= 1e-4f * std::max(1.0f, std::fabs(ref[i])),
              "fwht_f32_neon mismatch at n=" + std::to_string(n));
    }
    // Verify involution: FWHT(FWHT(x)) == n * x.
    splash_asm_fwht_f32_neon(got.data(), n);
    for (uint32_t i = 0; i < n; ++i) {
      const float expected = orig[i] * static_cast<float>(n);
      require(std::fabs(got[i] - expected) <= 1e-3f * std::max(1.0f, std::fabs(expected)),
              "fwht_f32_neon involution mismatch at n=" + std::to_string(n));
    }
  }
}

// ============================================================================
// 6. sme2_gemm_arm64.s: ARMv9.2-A SME2 tiled SGEMM + d8..d15 ABI check
// ============================================================================
bool hasSme2Runtime() {
#if defined(__APPLE__)
  int has = 0;
  size_t len = sizeof(has);
  return sysctlbyname("hw.optional.arm.FEAT_SME2", &has, &len, nullptr, 0) == 0 && has != 0;
#elif defined(__linux__) && defined(__aarch64__)
  const unsigned long hw2 = getauxval(AT_HWCAP2);
  return (hw2 & HWCAP2_SME) != 0 || (hw2 & HWCAP2_SME2) != 0;
#else
  return false;
#endif
}

bool testSme2GemmAsm() {
  if (!hasSme2Runtime()) {
    std::cout << "  sme2_gemm_arm64: SKIPPED (CPU does not advertise FEAT_SME2)\n";
    return false;
  }
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  // Verify callee-saved d8..d15 survive smstart/smstop intact.
  const std::array<std::tuple<uint32_t, uint32_t, uint32_t>, 6> shapes = {{
      {0, 4, 4},
      {1, 1, 1},
      {7, 9, 5},
      {16, 16, 16},
      {17, 33, 29},
      {35, 19, 64},
  }};
  for (const auto &[M, N, K] : shapes) {
    std::vector<float> A(size_t{M} * K), B(size_t{K} * N), C(size_t{M} * N), refC(size_t{M} * N);
    for (float &v : A) v = dist(rng);
    for (float &v : B) v = dist(rng);
    for (size_t i = 0; i < C.size(); ++i) C[i] = refC[i] = dist(rng);

    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t n = 0; n < N; ++n) {
        double acc = refC[size_t{m} * N + n];
        for (uint32_t k = 0; k < K; ++k) acc += double(A[size_t{m} * K + k]) * double(B[size_t{k} * N + n]);
        refC[size_t{m} * N + n] = static_cast<float>(acc);
      }

    // Pin recognizable sentinel values into d8..d15 across the SME2 call.
    double s8 = 1.25, s9 = -2.5, s10 = 3.75, s11 = -4.125;
    double s12 = 5.5, s13 = -6.25, s14 = 7.875, s15 = -8.0625;
#if defined(__aarch64__)
    asm volatile("" : "+w"(s8), "+w"(s9), "+w"(s10), "+w"(s11), "+w"(s12), "+w"(s13), "+w"(s14), "+w"(s15));
#endif
    splash_asm_sme2_gemm_f32(A.data(), B.data(), C.data(), M, N, K);
#if defined(__aarch64__)
    asm volatile("" : "+w"(s8), "+w"(s9), "+w"(s10), "+w"(s11), "+w"(s12), "+w"(s13), "+w"(s14), "+w"(s15));
#endif
    require(s8 == 1.25 && s9 == -2.5 && s10 == 3.75 && s11 == -4.125 &&
                s12 == 5.5 && s13 == -6.25 && s14 == 7.875 && s15 == -8.0625,
            "sme2_gemm_f32 clobbered callee-saved d8..d15!");

    for (size_t i = 0; i < C.size(); ++i) {
      const float err = std::fabs(C[i] - refC[i]);
      require(err <= 1e-4f * std::max(1.0f, std::fabs(refC[i])),
              "sme2_gemm_f32 numerical mismatch at (" + std::to_string(M) + "x" + std::to_string(N) + "x" +
                  std::to_string(K) + "), idx=" + std::to_string(i));
    }
  }
  return true;
}

} // namespace

int main() {
  try {
    testMetalEncodeAsm();
    std::cout << "  metal_encode_arm64: PASS\n";
    testRingSyncAsm();
    std::cout << "  ring_sync_arm64:    PASS\n";
    testPleAndCopyAsm();
    std::cout << "  ple_ngram_arm64:    PASS\n";
    testLookupAsm();
    std::cout << "  lookup_arm64:       PASS\n";
    testSimdKernelsAsm();
    std::cout << "  simd_kernels_arm64: PASS\n";
    if (testSme2GemmAsm()) std::cout << "  sme2_gemm_arm64:    PASS\n";
    std::cout << "splash asm suite: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "splash asm suite: FAIL: " << error.what() << '\n';
    return 1;
  }
}
