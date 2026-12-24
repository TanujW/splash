// ============================================================================
// runtime/asm/metal_encode_arm64.s
// Bare-metal Apple Silicon (arm64-apple-darwin) Metal compute command encoder
// and Indirect Command Buffer (ICB) replay loop.
//
// Eliminates Objective-C objc_msgSend selector dispatch, ARC retain/release,
// and C++ iterator overhead across the ~650-850 Metal dispatches executed per
// Qwen4-35B-A3B decode step.
//
// ABI: Apple Darwin AAPCS64 (x18 reserved — never touched; 16-byte SP align;
//      24-byte MTLSize passed by hidden pointer to caller-owned stack copy).
// ============================================================================

    .section __TEXT,__text,regular,pure_instructions
    .p2align 4

// ----------------------------------------------------------------------------
// void splash_asm_encode_dispatches(void *encoder,                   // x0
//                                   const SplashMetalImpTable *imps, // x1
//                                   const SplashAsmDispatch *list,   // x2
//                                   uint64_t count)                  // x3
//
// Stack frame layout (144 bytes total, 16-byte aligned):
//   [sp +   0 ..  23] : scratch MTLSize copy #0 (threadsPerThreadgroup, 24B)
//   [sp +  32 ..  55] : scratch MTLSize copy #1 (threadgroupsPerGrid,   24B)
//   [sp +  64 .. 143] : saved callee registers x19..x28, x29, x30 (10 * 8 = 80B? wait: 12 regs = 96B!)
//
// Let's allocate 160 bytes cleanly:
//   [sp +   0 ..  23] : threads copy (24B)
//   [sp +  32 ..  55] : groups  copy (24B)
//   [sp +  64 ..  79] : x19, x20
//   [sp +  80 ..  95] : x21, x22
//   [sp +  96 .. 111] : x23, x24
//   [sp + 112 .. 127] : x25, x26
//   [sp + 128 .. 143] : x27, x28
//   [sp + 144 .. 159] : x29, x30
// ----------------------------------------------------------------------------
    .globl _splash_asm_encode_dispatches
    .p2align 4
_splash_asm_encode_dispatches:
    .cfi_startproc
    cbz     x3, Lenc_empty

    sub     sp, sp, #160
    .cfi_def_cfa_offset 160
    stp     x19, x20, [sp, #64]
    stp     x21, x22, [sp, #80]
    stp     x23, x24, [sp, #96]
    stp     x25, x26, [sp, #112]
    stp     x27, x28, [sp, #128]
    stp     x29, x30, [sp, #144]
    add     x29, sp, #144
    .cfi_def_cfa w29, 16
    .cfi_offset w30, -8
    .cfi_offset w29, -16

    mov     x19, x0                     // x19 = id<MTLComputeCommandEncoder>
    mov     x20, x1                     // x20 = const SplashMetalImpTable *
    mov     x21, x2                     // x21 = current SplashAsmDispatch *
    mov     x22, x3                     // x22 = remaining dispatch count
    mov     x24, #0                     // x24 = last bound MTLComputePipelineState (elision cache)

    // Prefetch first two 128B dispatch cache lines immediately
    prfm    pldl1keep, [x21]
    prfm    pldl1keep, [x21, #128]

    .p2align 4
Lenc_loop:
    // Prefetch 2 dispatches (256B = 2 Apple Silicon cache lines) ahead
    prfm    pldl1keep, [x21, #256]

    // 1. Pipeline state binding with redundant-bind elision
    ldr     x2, [x21, #0]               // x2 = item->pipeline
    cmp     x2, x24
    b.eq    Lenc_buffers
    mov     x24, x2                     // update cached pipeline
    ldp     x16, x1, [x20, #0]          // x16 = imp_set_pipeline, x1 = sel_set_pipeline
    mov     x0, x19                     // self = encoder
    blr     x16

Lenc_buffers:
    // 2. Coalesced buffer bindings via rbit/clz bitmask scan
    //    Finds maximal contiguous runs [first, first + run_len) in 3 instructions.
    ldr     w23, [x21, #96]             // w23 = buffer_mask (31-bit)
    cbz     w23, Lenc_bytes
    ldp     x25, x26, [x21, #8]         // x25 = buffers[], x26 = offsets[]

    .p2align 3
Lenc_buf_run:
    rbit    w8, w23
    clz     w27, w8                     // w27 = first = ctz(unbound)
    lsr     w9, w23, w27                // w9  = unbound >> first
    mvn     w10, w9
    rbit    w10, w10
    clz     w28, w10                    // w28 = count = cto(unbound >> first)

    // Call imp_set_buffers(encoder, sel, buffers + first, offsets + first, NSRange{first, count})
    ldp     x16, x1, [x20, #16]         // x16 = imp_set_buffers, x1 = sel_set_buffers
    mov     x0, x19
    add     x2, x25, x27, lsl #3        // buffers + first
    add     x3, x26, x27, lsl #3        // offsets + first
    mov     x4, x27                     // range.location = first
    mov     x5, x28                     // range.length   = count
    blr     x16

    // Clear bits [first .. first + count - 1] from w23 (64-bit shift avoids count==32 UB)
    mov     x11, #1
    lsl     x11, x11, x28               // (1ULL << count)
    sub     x11, x11, #1                // (1ULL << count) - 1
    lsl     x11, x11, x27               // mask << first
    bic     w23, w23, w11               // unbound &= ~mask
    cbnz    w23, Lenc_buf_run

Lenc_bytes:
    // 3. Inline bytes bindings: imp_set_bytes(encoder, sel, data, length, index)
    ldr     w23, [x21, #100]            // w23 = bytes_count
    cbz     w23, Lenc_table
    ldr     x25, [x21, #24]             // x25 = const SplashAsmBytesBinding *

    .p2align 3
Lenc_bytes_loop:
    ldp     x2, x3, [x25, #0]           // x2 = data, x3 = length
    ldr     w4, [x25, #16]              // x4 = index (zero-extended)
    ldp     x16, x1, [x20, #32]         // x16 = imp_set_bytes, x1 = sel_set_bytes
    mov     x0, x19
    blr     x16
    add     x25, x25, #24               // sizeof(SplashAsmBytesBinding) == 24
    subs    w23, w23, #1
    b.ne    Lenc_bytes_loop

Lenc_table:
    // 4. Optional GPU address table (setBytes at table_index)
    ldr     x2, [x21, #104]             // x2 = table_addrs
    cbz     x2, Lenc_dispatch
    ldr     w3, [x21, #112]             // x3 = table_bytes
    ldr     w4, [x21, #116]             // x4 = table_index
    ldp     x16, x1, [x20, #32]         // x16 = imp_set_bytes, x1 = sel_set_bytes
    mov     x0, x19
    blr     x16

Lenc_dispatch:
    // 5. Copy threadsPerThreadgroup (24B at offset 72) to [sp + 0..23]
    ldr     q0, [x21, #72]
    ldr     x10, [x21, #88]
    str     q0, [sp, #0]
    str     x10, [sp, #16]

    // Check indirect vs direct dispatch
    ldr     x2, [x21, #32]              // x2 = indirect_buffer
    cbnz    x2, Lenc_dispatch_indirect

    // Direct: copy threadgroupsPerGrid (24B at offset 48) to [sp + 32..55]
    ldr     q1, [x21, #48]
    ldr     x11, [x21, #64]
    str     q1, [sp, #32]
    str     x11, [sp, #48]

    ldp     x16, x1, [x20, #48]         // x16 = imp_dispatch, x1 = sel_dispatch
    mov     x0, x19
    add     x2, sp, #32                 // &groups_copy
    mov     x3, sp                      // &threads_copy
    blr     x16
    b       Lenc_next

Lenc_dispatch_indirect:
    // Indirect: imp_dispatch_indirect(encoder, sel, argbuf, offset, &threads_copy)
    ldr     x3, [x21, #40]              // x3 = indirect_offset
    mov     x4, sp                      // x4 = &threads_copy
    ldp     x16, x1, [x20, #64]         // x16 = imp_dispatch_indirect, x1 = sel_dispatch_indirect
    mov     x0, x19
    blr     x16

Lenc_next:
    add     x21, x21, #128              // next 128-byte SplashAsmDispatch
    subs    x22, x22, #1
    b.ne    Lenc_loop

    ldp     x19, x20, [sp, #64]
    ldp     x21, x22, [sp, #80]
    ldp     x23, x24, [sp, #96]
    ldp     x25, x26, [sp, #112]
    ldp     x27, x28, [sp, #128]
    ldp     x29, x30, [sp, #144]
    add     sp, sp, #160
Lenc_empty:
    ret
    .cfi_endproc

// ----------------------------------------------------------------------------
// void splash_asm_use_resources(void *encoder,                   // x0
//                               const SplashMetalImpTable *imps, // x1
//                               const void *const *resources,    // x2
//                               uint64_t count,                  // x3
//                               uint64_t usage)                  // x4
// Tail-call directly into Metal's cached IMP (zero stack frame!).
// ----------------------------------------------------------------------------
    .globl _splash_asm_use_resources
    .p2align 4
_splash_asm_use_resources:
    .cfi_startproc
    cbz     x3, Luse_done
    ldp     x16, x1, [x1, #80]          // x16 = imp_use_resources, x1 = sel_use_resources
    br      x16                         // tail-call (x0,x1,x2,x3,x4 already in place!)
Luse_done:
    ret
    .cfi_endproc

// ----------------------------------------------------------------------------
// void splash_asm_replay_icb(void *encoder,                   // x0
//                            const SplashMetalImpTable *imps, // x1
//                            void *icb,                       // x2
//                            uint64_t cmd_count,              // x3
//                            uint64_t steps)                  // x4
// Replays a pre-encoded MTLIndirectCommandBuffer `steps` times via cached IMP.
// ----------------------------------------------------------------------------
    .globl _splash_asm_replay_icb
    .p2align 4
_splash_asm_replay_icb:
    .cfi_startproc
    cbz     x4, Licb_done
    stp     x19, x20, [sp, #-64]!
    .cfi_def_cfa_offset 64
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #48]
    add     x29, sp, #48
    .cfi_def_cfa w29, 16
    .cfi_offset w30, -8
    .cfi_offset w29, -16

    mov     x19, x0                     // encoder
    ldp     x20, x21, [x1, #96]         // x20 = imp_exec_icb, x21 = sel_exec_icb
    mov     x22, x2                     // icb
    mov     x23, x3                     // cmd_count (NSRange.length)
    mov     x24, x4                     // steps remaining

    .p2align 3
Licb_loop:
    mov     x0, x19                     // self = encoder
    mov     x1, x21                     // _cmd = executeCommandsInBuffer:withRange:
    mov     x2, x22                     // icb
    mov     x3, #0                      // range.location = 0
    mov     x4, x23                     // range.length   = cmd_count
    blr     x20
    subs    x24, x24, #1
    b.ne    Licb_loop

    ldp     x29, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
Licb_done:
    ret
    .cfi_endproc
