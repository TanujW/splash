// ============================================================================
// runtime/asm/simd_kernels_arm64.s
// Hand-tuned Apple Silicon AArch64 hardware CRC32C, bit-exact NEON FP32->BF16
// ties-to-even quantization, and in-place NEON Fast Walsh-Hadamard Transform.
// ============================================================================

    .section __TEXT,__text,regular,pure_instructions
    .p2align 4

// ----------------------------------------------------------------------------
// uint32_t splash_asm_crc32c(const uint8_t *data, // x0
//                            uint64_t len,        // x1
//                            uint32_t init_crc)   // w2
//
// 4x-unrolled 64-bit ARMv8 hardware Castagnoli CRC32C with streaming prefetch
// and 8/4/2/1-byte hardware tail. Bit-exact with splash::model::crc32c().
// ----------------------------------------------------------------------------
    .globl _splash_asm_crc32c
    .p2align 4
_splash_asm_crc32c:
    .cfi_startproc
    mvn     w2, w2                      // state = ~init_crc
    cmp     x1, #32
    b.lo    Lcrc_8

    .p2align 4
Lcrc_32_loop:
    prfm    pldl1strm, [x0, #256]
    ldp     x8, x9, [x0, #0]
    ldp     x10, x11, [x0, #16]
    add     x0, x0, #32
    crc32cx w2, w2, x8
    crc32cx w2, w2, x9
    crc32cx w2, w2, x10
    crc32cx w2, w2, x11
    sub     x1, x1, #32
    cmp     x1, #32
    b.hs    Lcrc_32_loop

Lcrc_8:
    cmp     x1, #8
    b.lo    Lcrc_4
Lcrc_8_loop:
    ldr     x8, [x0], #8
    crc32cx w2, w2, x8
    sub     x1, x1, #8
    cmp     x1, #8
    b.hs    Lcrc_8_loop

Lcrc_4:
    tbz     x1, #2, Lcrc_2
    ldr     w8, [x0], #4
    crc32cw w2, w2, w8
Lcrc_2:
    tbz     x1, #1, Lcrc_1
    ldrh    w8, [x0], #2
    crc32ch w2, w2, w8
Lcrc_1:
    tbz     x1, #0, Lcrc_done
    ldrb    w8, [x0]
    crc32cb w2, w2, w8
Lcrc_done:
    mvn     w0, w2                      // return ~state
    ret
    .cfi_endproc

// ----------------------------------------------------------------------------
// void splash_asm_f32_to_bf16_neon(const float *src, // x0
//                                  uint16_t *dst,    // x1
//                                  uint64_t count)   // x2
//
// Bit-exact round-to-nearest-even FP32 -> BF16 matching splash::roundBfloat16:
//   bf16 = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
// Processes 8 floats per iteration in ARM64 NEON using uzp2 to pack upper halves.
// ----------------------------------------------------------------------------
    .globl _splash_asm_f32_to_bf16_neon
    .p2align 4
_splash_asm_f32_to_bf16_neon:
    .cfi_startproc
    cbz     x2, Lbf_done

    mov     w8, #0x7fff
    dup     v7.4s, w8                   // v7 = {0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF}
    mov     w9, #1
    dup     v6.4s, w9                   // v6 = {1, 1, 1, 1}

    cmp     x2, #8
    b.lo    Lbf_scalar

    .p2align 4
Lbf_vec8:
    prfm    pldl1strm, [x0, #256]
    ldp     q0, q1, [x0], #32           // 8 x uint32 float bits
    ushr    v2.4s, v0.4s, #16
    ushr    v3.4s, v1.4s, #16
    and     v2.16b, v2.16b, v6.16b      // lsb_odd = (bits >> 16) & 1
    and     v3.16b, v3.16b, v6.16b
    add     v0.4s, v0.4s, v7.4s         // bits + 0x7FFF
    add     v1.4s, v1.4s, v7.4s
    add     v0.4s, v0.4s, v2.4s         // + lsb_odd
    add     v1.4s, v1.4s, v3.4s
    uzp2    v4.8h, v0.8h, v1.8h         // extract upper 16 bits of all 8 lanes
    str     q4, [x1], #16
    sub     x2, x2, #8
    cmp     x2, #8
    b.hs    Lbf_vec8

    cbz     x2, Lbf_done

    .p2align 3
Lbf_scalar:
    ldr     w10, [x0], #4
    lsr     w11, w10, #16
    and     w11, w11, #1
    add     w10, w10, w8                // + 0x7fff (preloaded in w8)
    add     w10, w10, w11
    lsr     w10, w10, #16
    strh    w10, [x1], #2
    subs    x2, x2, #1
    b.ne    Lbf_scalar

Lbf_done:
    ret
    .cfi_endproc

// ----------------------------------------------------------------------------
// void splash_asm_fwht_f32_neon(float *data,  // x0
//                               uint32_t n)   // w1 (power of 2, n >= 8)
//
// In-place unnormalized Fast Walsh-Hadamard Transform in ARM64 NEON.
// Stages 1 (stride 1) and 2 (stride 2) run fused inside NEON registers;
// stages 3..log2(n) (stride >= 4) run fully vectorized 4-float butterflies.
// ----------------------------------------------------------------------------
    .globl _splash_asm_fwht_f32_neon
    .p2align 4
_splash_asm_fwht_f32_neon:
    .cfi_startproc
    cmp     w1, #8
    b.lo    Lfwht_done

    // Stage 1 (h = 1) + Stage 2 (h = 2) fused over every 8-float block:
    // For each 4-float quad [a, b, c, d]:
    //   h=1 -> [a+b, a-b, c+d, c-d]
    //   h=2 -> [a+b+c+d, a-b+c-d, a+b-c-d, a-b-c+d]
    mov     x2, x0                      // ptr = data
    lsr     w3, w1, #3                  // blocks = n / 8

    .p2align 4
Lfwht_s12:
    ldp     q0, q1, [x2]                // q0 = [a0,b0,c0,d0], q1 = [a1,b1,c1,d1]
    // h = 1 across both quads:
    trn1    v2.4s, v0.4s, v1.4s         // [a0, a1, c0, c1]
    trn2    v3.4s, v0.4s, v1.4s         // [b0, b1, d0, d1]
    fadd    v4.4s, v2.4s, v3.4s         // [a0+b0, a1+b1, c0+d0, c1+d1]
    fsub    v5.4s, v2.4s, v3.4s         // [a0-b0, a1-b1, c0-d0, c1-d1]
    trn1    v0.4s, v4.4s, v5.4s         // [a0+b0, a0-b0, c0+d0, c0-d0]
    trn2    v1.4s, v4.4s, v5.4s         // [a1+b1, a1-b1, c1+d1, c1-d1]

    // h = 2 across both quads (64-bit lo/hi halves of q0 and q1):
    trn1    v2.2d, v0.2d, v1.2d         // [q0.lo, q1.lo]
    trn2    v3.2d, v0.2d, v1.2d         // [q0.hi, q1.hi]
    fadd    v4.4s, v2.4s, v3.4s         // [q0.lo+q0.hi, q1.lo+q1.hi]
    fsub    v5.4s, v2.4s, v3.4s         // [q0.lo-q0.hi, q1.lo-q1.hi]
    trn1    v0.2d, v4.2d, v5.2d         // [q0.lo+q0.hi, q0.lo-q0.hi]
    trn2    v1.2d, v4.2d, v5.2d         // [q1.lo+q1.hi, q1.lo-q1.hi]

    stp     q0, q1, [x2], #32
    subs    w3, w3, #1
    b.ne    Lfwht_s12

    // Remaining stages h = 4, 8, 16, ..., n/2 (all multiples of 4 floats = 16B)
    mov     x4, #4                      // x4 = h (in floats)
    mov     w5, w1                      // zero-extended n in x5

    .p2align 4
Lfwht_stage:
    lsl     x6, x4, #1                  // x6 = step = 2 * h (in floats)
    lsl     x7, x4, #2                  // x7 = h_bytes = h * 4
    lsl     x8, x6, #2                  // x8 = step_bytes = 2 * h * 4
    mov     x9, #0                      // x9 = base offset in floats

    .p2align 3
Lfwht_block:
    add     x10, x0, x9, lsl #2         // p0 = &data[base]
    add     x11, x10, x7                // p1 = &data[base + h]
    mov     x12, x4                     // remaining floats in half-block

    .p2align 3
Lfwht_inner:
    ldr     q0, [x10]
    ldr     q1, [x11]
    fadd    v2.4s, v0.4s, v1.4s
    fsub    v3.4s, v0.4s, v1.4s
    str     q2, [x10], #16
    str     q3, [x11], #16
    subs    x12, x12, #4
    b.ne    Lfwht_inner

    add     x9, x9, x6                  // base += 2 * h
    cmp     x9, x5
    b.lo    Lfwht_block

    mov     x4, x6                      // h *= 2
    cmp     x4, x5
    b.lo    Lfwht_stage

Lfwht_done:
    ret
    .cfi_endproc
