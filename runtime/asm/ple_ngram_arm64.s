// ============================================================================
// runtime/asm/ple_ngram_arm64.s
// Pure AArch64 assembly for Qwen4-35B-A3B Per-Layer N-gram Embedding (PLE)
// row hashing and high-throughput NEON streaming row-staging copies.
// ============================================================================

    .section __TEXT,__text,regular,pure_instructions
    .p2align 4

// ----------------------------------------------------------------------------
// void splash_asm_qwen4_ple_rows(const SplashPleHashArgs *args)  // x0
//
// Computes 2-gram .. ngram (2 or 3 for Qwen4-35B-A3B) PLE table indices for
// each token in args->tokens[0..token_count-1], bit-exact with qwen4PleRows().
//
// Optimizations:
//   - Incremental n-gram XOR accumulation: 3-gram reuses 2-gram mix (saves 2 muls)
//   - 2x unrolled modulo head loop so Apple Silicon's out-of-order dividers
//     overlap two independent udiv instructions simultaneously
//   - Zero heap allocations, zero stack spills in inner head loop
// ----------------------------------------------------------------------------
    .globl _splash_asm_qwen4_ple_rows
    .p2align 4
_splash_asm_qwen4_ple_rows:
    .cfi_startproc
    ldr     w8, [x0, #56]               // w8 = token_count
    cbz     w8, Lple_ret

    stp     x19, x20, [sp, #-96]!
    .cfi_def_cfa_offset 96
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    add     x29, sp, #80
    .cfi_def_cfa w29, 16
    .cfi_offset w30, -8
    .cfi_offset w29, -16

    ldp     x19, x20, [x0, #0]          // x19 = tokens, x20 = history
    ldp     x21, x22, [x0, #16]         // x21 = multipliers, x22 = vocabs
    ldp     x23, x24, [x0, #32]         // x23 = offsets, x24 = out
    ldr     x25, [x0, #48]              // x25 = position
    ldp     w26, w27, [x0, #56]         // w26 = token_count, w27 = eos
    ldp     w28, w9,  [x0, #64]         // w28 = heads_per_ngram, w9 = ngram

    // Preload multipliers[0..2] (Qwen4 uses ngram <= 3)
    ldr     x10, [x21, #0]              // x10 = mult[0]
    ldr     x11, [x21, #8]              // x11 = mult[1]
    mov     x12, #0
    cmp     w9, #3
    b.lo    Lple_no_m2
    ldr     x12, [x21, #16]             // x12 = mult[2]
Lple_no_m2:
    mov     x13, #0                     // x13 = row = 0

    .p2align 4
Lple_row_loop:
    // context[0] = tokens[row] (zero-extended 64-bit)
    ldr     w14, [x19, x13, lsl #2]     // x14 = c0
    add     x15, x25, x13               // x15 = abs_pos = position + row

    // Compute context[1] (back = 1)
    mov     w16, w27                    // default c1 = eos
    mov     w17, #1                     // w17 = cut (1 = cut, 0 = live)
    cbz     x15, Lple_c1_done           // abs_pos < 1 -> cut
    sub     x0, x15, #1                 // at = abs_pos - 1
    cmp     x0, x25
    b.hs    Lple_c1_from_tok
    ldr     w1, [x20, x0, lsl #2]       // history[at]
    b       Lple_c1_check
Lple_c1_from_tok:
    sub     x2, x13, #1                 // row - 1
    ldr     w1, [x19, x2, lsl #2]       // tokens[row - 1]
Lple_c1_check:
    cmp     w1, w27
    b.eq    Lple_c1_done                // token == eos -> cut
    mov     w16, w1                     // c1 = token
    mov     w17, #0                     // cut = false
Lple_c1_done:

    // Compute 2-gram mixed hash: x3 = c0 * mult[0] ^ c1 * mult[1]
    mul     x3, x14, x10
    mul     x4, x16, x11
    eor     x3, x3, x4                  // x3 = mixed_2gram

    // Emit 2-gram heads: head = 0 .. heads_per_ngram - 1 (2x unrolled)
    // Walk vocabs (x14) and offsets (x16) sequentially from head 0 through all grams.
    mov     x14, x22                    // x14 = &vocabs[0]
    mov     x16, x23                    // x16 = &offsets[0]
    mov     w4, w28                     // w4 = remaining heads in this gram

    .p2align 3
Lple_g2_pair:
    cmp     w4, #2
    b.lo    Lple_g2_tail
    ldp     w6, w7, [x14], #8           // vocab0, vocab1 (zero-extended into x6, x7)
    udiv    x0, x3, x6
    udiv    x1, x3, x7
    msub    x0, x0, x6, x3              // rem0 = mixed % vocab0
    msub    x1, x1, x7, x3              // rem1 = mixed % vocab1
    ldp     w6, w7, [x16], #8           // off0, off1
    add     w0, w0, w6
    add     w1, w1, w7
    stp     w0, w1, [x24], #8           // store 2 heads, advance out += 8B
    sub     w4, w4, #2
    b       Lple_g2_pair

Lple_g2_tail:
    cbz     w4, Lple_check_gram3
    ldr     w6, [x14], #4
    udiv    x0, x3, x6
    msub    x0, x0, x6, x3
    ldr     w7, [x16], #4
    add     w0, w0, w7
    str     w0, [x24], #4

Lple_check_gram3:
    cmp     w9, #3
    b.lo    Lple_next_row

    // Compute context[2] (back = 2)
    mov     w5, w27                     // default c2 = eos (x5 zero-extended)
    cbnz    w17, Lple_c2_done           // already cut at back=1
    cmp     x15, #2
    b.lo    Lple_c2_done                // abs_pos < 2 -> cut
    sub     x0, x15, #2                 // at = abs_pos - 2
    cmp     x0, x25
    b.hs    Lple_c2_from_tok
    ldr     w1, [x20, x0, lsl #2]       // history[at]
    b       Lple_c2_check
Lple_c2_from_tok:
    sub     x2, x13, #2                 // row - 2
    ldr     w1, [x19, x2, lsl #2]       // tokens[row - 2]
Lple_c2_check:
    cmp     w1, w27
    csel    w5, w27, w1, eq             // c2 = (token == eos) ? eos : token
Lple_c2_done:

    // 3-gram mixed hash reuses 2-gram mix: x3 ^= c2 * mult[2]
    mul     x4, x5, x12
    eor     x3, x3, x4                  // x3 = mixed_3gram

    // Emit 3-gram heads (x14 and x16 already point at head = heads_per_ngram)
    mov     w4, w28

    .p2align 3
Lple_g3_pair:
    cmp     w4, #2
    b.lo    Lple_g3_tail
    ldp     w6, w7, [x14], #8           // vocab0, vocab1
    udiv    x0, x3, x6
    udiv    x1, x3, x7
    msub    x0, x0, x6, x3
    msub    x1, x1, x7, x3
    ldp     w6, w7, [x16], #8           // off0, off1
    add     w0, w0, w6
    add     w1, w1, w7
    stp     w0, w1, [x24], #8
    sub     w4, w4, #2
    b       Lple_g3_pair

Lple_g3_tail:
    cbz     w4, Lple_next_row
    ldr     w6, [x14], #4
    udiv    x0, x3, x6
    msub    x0, x0, x6, x3
    ldr     w7, [x16], #4
    add     w0, w0, w7
    str     w0, [x24], #4

Lple_next_row:
    add     x13, x13, #1
    cmp     w13, w26
    b.lo    Lple_row_loop

    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
Lple_ret:
    ret
    .cfi_endproc

// ----------------------------------------------------------------------------
// void splash_asm_copy_bytes_neon(uint8_t *dst,       // x0
//                                 const uint8_t *src, // x1
//                                 uint64_t nbytes)    // x2
//
// High-throughput Apple Silicon 64B-per-iter NEON copy with streaming prefetch
// for Qwen4 PLE row staging and KV page transfers.
// ----------------------------------------------------------------------------
    .globl _splash_asm_copy_bytes_neon
    .p2align 4
_splash_asm_copy_bytes_neon:
    .cfi_startproc
    cmp     x2, #64
    b.lo    Lcpy_16

    .p2align 4
Lcpy_64_loop:
    prfm    pldl1strm, [x1, #256]
    ldp     q0, q1, [x1, #0]
    ldp     q2, q3, [x1, #32]
    add     x1, x1, #64
    stp     q0, q1, [x0, #0]
    stp     q2, q3, [x0, #32]
    add     x0, x0, #64
    sub     x2, x2, #64
    cmp     x2, #64
    b.hs    Lcpy_64_loop

Lcpy_16:
    cmp     x2, #16
    b.lo    Lcpy_8
Lcpy_16_loop:
    ldr     q0, [x1], #16
    str     q0, [x0], #16
    sub     x2, x2, #16
    cmp     x2, #16
    b.hs    Lcpy_16_loop

Lcpy_8:
    tbz     x2, #3, Lcpy_4
    ldr     x8, [x1], #8
    str     x8, [x0], #8
Lcpy_4:
    tbz     x2, #2, Lcpy_2
    ldr     w8, [x1], #4
    str     w8, [x0], #4
Lcpy_2:
    tbz     x2, #1, Lcpy_1
    ldrh    w8, [x1], #2
    strh    w8, [x0], #2
Lcpy_1:
    tbz     x2, #0, Lcpy_done
    ldrb    w8, [x1]
    strb    w8, [x0]
Lcpy_done:
    ret
    .cfi_endproc
