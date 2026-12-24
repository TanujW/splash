// ============================================================================
// runtime/asm/sme2_gemm_arm64.s
// Apple Silicon M4 / M5 / M6 ARMv9.2-A SME2 hardware matrix-tile micro-kernel.
// Computes C[M x N] += A[M x K] * B[K x N] (row-major FP32) using streaming
// SVE + ZA outer-product tiles (fmopa za0.s).
//
// IMPORTANT: Must be gated at runtime by FEAT_SME / FEAT_SME2 capability check
// (sysctlbyname("hw.optional.arm.FEAT_SME2")) so M1/M2/M3 Macs never execute
// streaming-SVE instructions.
// ============================================================================

    .arch armv9.2-a+sme2
    .section __TEXT,__text,regular,pure_instructions
    .p2align 4

// ----------------------------------------------------------------------------
// void splash_asm_sme2_gemm_f32(const float *A, // x0: [M x K] row-major
//                               const float *B, // x1: [K x N] row-major
//                               float *C,       // x2: [M x N] row-major
//                               uint32_t M,     // w3
//                               uint32_t N,     // w4
//                               uint32_t K)     // w5
//
// Uses dynamic SVL (cntw = 16 floats on Apple M4/M5/M6 -> 16x16 = 256 FMAs/op)
// with predicate masking (whilelt) so arbitrary M, N, K dimensions work
// without padding or scalar edge loops!
// ----------------------------------------------------------------------------
    .globl _splash_asm_sme2_gemm_f32
    .p2align 4
_splash_asm_sme2_gemm_f32:
    .cfi_startproc
    cbz     w3, Lsme_ret
    cbz     w4, Lsme_ret
    cbz     w5, Lsme_ret

    stp     x19, x20, [sp, #-144]!
    .cfi_def_cfa_offset 144
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     d8,  d9,  [sp, #64]
    stp     d10, d11, [sp, #80]
    stp     d12, d13, [sp, #96]
    stp     d14, d15, [sp, #112]
    stp     x29, x30, [sp, #128]
    add     x29, sp, #128
    .cfi_def_cfa w29, 16
    .cfi_offset w30, -8
    .cfi_offset w29, -16

    // Zero-extend M, N, K into x19, x20, x21
    mov     w19, w3                     // x19 = M
    mov     w20, w4                     // x20 = N
    mov     w21, w5                     // x21 = K
    lsl     x22, x21, #2                // x22 = K_bytes = K * 4 (A row stride)
    lsl     x23, x20, #2                // x23 = N_bytes = N * 4 (B & C row stride)

    // Enter Streaming SVE + ZA mode (zeroes z0..z31; d8..d15 are safely saved above)
    smstart
    cntw    x24                         // x24 = SVL_S (16 on Apple M4/M5/M6)
    mov     x25, #0                     // x25 = m = 0

    .p2align 4
Lsme_m_loop:
    whilelt p0.s, x25, x19              // p0 = active rows in [m, m + SVL_S)
    mov     x26, #0                     // x26 = n = 0

    .p2align 4
Lsme_n_loop:
    whilelt p1.s, x26, x20              // p1 = active cols in [n, n + SVL_S)

    // Load existing C[m..m+SVL_S-1, n..n+SVL_S-1] into ZA0 horizontal slices
    zero    {za0.s}
    mov     w12, #0                     // slice index
    sub     x8, x19, x25                // remaining M rows
    cmp     x8, x24
    csel    x8, x24, x8, hs             // tile_m = min(SVL_S, M - m)
    mul     x9, x25, x23                // m * N_bytes
    add     x9, x2, x9                  // &C[m, 0]
    add     x9, x9, x26, lsl #2         // &C[m, n]

Lsme_load_c:
    ld1w    {za0h.s[w12, 0]}, p1/z, [x9]
    add     x9, x9, x23
    add     w12, w12, #1
    cmp     x12, x8
    b.lo    Lsme_load_c

    // Accumulate outer products over k = 0 .. K - 1
    mov     x10, #0                     // x10 = k = 0
    mul     x11, x25, x22               // m * K_bytes
    add     x11, x0, x11                // &A[m, 0]
    add     x13, x1, x26, lsl #2        // &B[0, n]

    // Allocate SVL_B (= SVL_S * 4, always 16-byte aligned) on stack for A-column staging
    lsl     x7, x24, #2
    sub     sp, sp, x7

    .p2align 4
Lsme_k_loop:
    // Gather tile_m elements A[m + r, k] into stack scratch [sp]
    add     x14, x11, x10, lsl #2       // &A[m, k]
    mov     x15, #0
    mov     x16, sp
Lsme_gather_a:
    ldr     w17, [x14]
    str     w17, [x16], #4
    add     x14, x14, x22               // next row of A (+ K*4)
    add     x15, x15, #1
    cmp     x15, x8
    b.lo    Lsme_gather_a

    // Vector load A-column -> z0.s, B-row -> z1.s, outer-product FMA -> za0.s!
    ld1w    {z0.s}, p0/z, [sp]
    ld1w    {z1.s}, p1/z, [x13]
    fmopa   za0.s, p0/m, p1/m, z0.s, z1.s

    add     x13, x13, x23               // &B[k + 1, n]
    add     x10, x10, #1
    cmp     x10, x21
    b.lo    Lsme_k_loop

    add     sp, sp, x7

    // Store ZA0 horizontal slices back to C[m..m+tile_m-1, n..n+SVL_S-1]
    mov     w12, #0
    mul     x9, x25, x23
    add     x9, x2, x9
    add     x9, x9, x26, lsl #2

Lsme_store_c:
    st1w    {za0h.s[w12, 0]}, p1, [x9]
    add     x9, x9, x23
    add     w12, w12, #1
    cmp     x12, x8
    b.lo    Lsme_store_c

    add     x26, x26, x24               // n += SVL_S
    cmp     x26, x20
    b.lo    Lsme_n_loop

    add     x25, x25, x24               // m += SVL_S
    cmp     x25, x19
    b.lo    Lsme_m_loop

    smstop

    ldp     x29, x30, [sp, #128]
    ldp     d14, d15, [sp, #112]
    ldp     d12, d13, [sp, #96]
    ldp     d10, d11, [sp, #80]
    ldp     d8,  d9,  [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #144
Lsme_ret:
    ret
    .cfi_endproc
