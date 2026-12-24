// ============================================================================
// runtime/asm/lookup_arm64.s
// Pure AArch64 + NEON prompt-lookup speculative drafting engine.
// Bit-exact drop-in for splash::model::LookupIndex::{locate, suffix match}.
//
// Accelerates code-edit and long-prompt suffix matching on Apple Silicon:
//   - Single 64-bit Edge loads + inline SplitMix64 hashing in locate()
//   - Vectorized 4-token-per-cycle NEON backward suffix matching
// ============================================================================

    .section __TEXT,__text,regular,pure_instructions
    .p2align 4

// ----------------------------------------------------------------------------
// uint64_t splash_asm_lookup_locate(const uint32_t *tokens,          // x0
//                                   const SplashLookupNode *nodes,   // x1
//                                   const SplashLookupEdge *table,   // x2
//                                   uint64_t table_mask,             // x3
//                                   uint32_t parent,                 // w4
//                                   uint32_t pos)                    // w5
//
// SplashLookupNode layout (24 bytes): [depth@0, end@4, first@8, second@16]
// SplashLookupEdge layout (8 bytes):  [parent@0, child@4]
// kLeaf = 0x80000000
// ----------------------------------------------------------------------------
    .globl _splash_asm_lookup_locate
    .p2align 4
_splash_asm_lookup_locate:
    .cfi_startproc
    // depth = nodes[parent].depth (offset = parent * 24 = (parent * 3) << 3)
    mov     w6, w4                      // zero-extend parent into x6
    add     x7, x6, x6, lsl #1          // x7 = parent * 3
    add     x7, x1, x7, lsl #3          // x7 = &nodes[parent] (parent * 24)
    ldr     w7, [x7]                    // w7 = depth = nodes[parent].depth

    // token = tokens[pos - depth]
    sub     w8, w5, w7                  // zero-extended into x8
    ldr     w8, [x0, x8, lsl #2]        // w8 = token (zero-extended into x8)

    // Load SplitMix64 constants:
    //   x14 = 0xbf58476d1ce4e5b9
    //   x15 = 0x94d049bb133111eb
    movz    x14, #0xe5b9
    movk    x14, #0x1ce4, lsl #16
    movk    x14, #0x476d, lsl #32
    movk    x14, #0xbf58, lsl #48

    movz    x15, #0x11eb
    movk    x15, #0x1331, lsl #16
    movk    x15, #0x49bb, lsl #32
    movk    x15, #0x94d0, lsl #48

    // key = ((uint64_t)parent << 32) | token
    orr     x9, x8, x6, lsl #32

    // Fast-path root 3-token mix when parent == 0
    cbnz    w4, Lloc_mix
    sub     w10, w5, #1                 // pos - 1
    sub     w11, w5, #2                 // pos - 2
    ldr     w10, [x0, x10, lsl #2]      // x10 = t1 = tokens[pos - 1]
    ldr     w11, [x0, x11, lsl #2]      // x11 = t2 = tokens[pos - 2]
    mul     x12, x10, x14
    mul     x13, x11, x15
    eor     x9, x9, x12
    eor     x9, x9, x13

Lloc_mix:
    // key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9
    eor     x9, x9, x9, lsr #30
    mul     x9, x9, x14
    // key = (key ^ (key >> 27)) * 0x94d049bb133111eb
    eor     x9, x9, x9, lsr #27
    mul     x9, x9, x15
    // at = (key ^ (key >> 31)) & table_mask
    eor     x9, x9, x9, lsr #31
    and     x9, x9, x3                  // x9 = at

    .p2align 4
Lloc_probe:
    // Load entire 8-byte Edge {parent: lo32, child: hi32} in one instruction
    ldr     x12, [x2, x9, lsl #3]
    lsr     x13, x12, #32               // w13 = e.child
    cbz     w13, Lloc_found             // empty slot -> return at
    cmp     w12, w4                     // e.parent == parent?
    b.ne    Lloc_advance

    // prev = (e.child & kLeaf) ? (e.child ^ kLeaf) : nodes[e.child].end
    tbz     w13, #31, Lloc_internal_child
    and     w16, w13, #0x7fffffff       // leaf: prev = e.child & ~kLeaf
    b       Lloc_verify
Lloc_internal_child:
    add     x16, x13, x13, lsl #1       // child * 3
    add     x16, x1, x16, lsl #3        // &nodes[child] (child * 24)
    ldr     w16, [x16, #4]              // nodes[child].end
    b       Lloc_verify
Lloc_advance:
    add     x9, x9, #1
    and     x9, x9, x3
    b       Lloc_probe
Lloc_verify:
    // Check tokens[prev - depth] == token
    sub     w17, w16, w7
    ldr     w17, [x0, x17, lsl #2]
    cmp     w17, w8
    b.ne    Lloc_advance
    // If parent != 0, match is confirmed
    cbnz    w4, Lloc_found
    // Root: also verify tokens[prev - 1] == t1 && tokens[prev - 2] == t2
    sub     w17, w16, #1
    ldr     w17, [x0, x17, lsl #2]
    cmp     w17, w10
    b.ne    Lloc_advance
    sub     w17, w16, #2
    ldr     w17, [x0, x17, lsl #2]
    cmp     w17, w11
    b.ne    Lloc_advance

Lloc_found:
    mov     x0, x9
    ret
    .cfi_endproc

// ----------------------------------------------------------------------------
// uint32_t splash_asm_match_suffix_neon(const uint32_t *tokens, // x0
//                                       uint32_t pos,           // w1
//                                       uint32_t old_pos,       // w2
//                                       uint32_t start_common,  // w3
//                                       uint32_t max_depth)     // w4
//
// Computes the largest `common` in [start_common, max_depth] such that for all
// k in [start_common, common): tokens[pos - k] == tokens[old_pos - k].
//
// Uses 128-bit NEON loads comparing 4 tokens at once in reverse order.
// ----------------------------------------------------------------------------
    .globl _splash_asm_match_suffix_neon
    .p2align 4
_splash_asm_match_suffix_neon:
    .cfi_startproc
    mov     w5, w3                      // w5 = common = start_common
    cmp     w5, w4
    b.hs    Lms_done

    // Pointers to tokens[pos - common] and tokens[old_pos - common]
    sub     w6, w1, w5                  // pos - common
    sub     w7, w2, w5                  // old_pos - common
    add     x8, x0, x6, lsl #2          // x8 = &tokens[pos - common]
    add     x9, x0, x7, lsl #2          // x9 = &tokens[old_pos - common]
    sub     w10, w4, w5                 // w10 = remaining = max_depth - common

    cmp     w10, #4
    b.lo    Lms_scalar

    .p2align 3
Lms_neon_loop:
    // Load 4 tokens ending at x8 and x9: [x8 - 12 .. x8] -> 16 bytes
    ldr     q0, [x8, #-12]
    ldr     q1, [x9, #-12]
    cmeq    v2.4s, v0.4s, v1.4s         // lane = 0xFFFFFFFF iff equal
    uminv   s3, v2.4s                   // all equal iff min == 0xFFFFFFFF
    fmov    w11, s3
    cmn     w11, #1                     // compare w11 == 0xFFFFFFFF (-1)
    b.ne    Lms_scalar                  // mismatch inside this 4-token chunk

    add     w5, w5, #4
    sub     x8, x8, #16
    sub     x9, x9, #16
    sub     w10, w10, #4
    cmp     w10, #4
    b.hs    Lms_neon_loop

    cbz     w10, Lms_done

    .p2align 3
Lms_scalar:
    ldr     w11, [x8], #-4
    ldr     w12, [x9], #-4
    cmp     w11, w12
    b.ne    Lms_done
    add     w5, w5, #1
    subs    w10, w10, #1
    b.ne    Lms_scalar

Lms_done:
    mov     w0, w5
    ret
    .cfi_endproc
