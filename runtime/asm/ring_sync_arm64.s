// ============================================================================
// runtime/asm/ring_sync_arm64.s
// Lock-free Apple Silicon AArch64 GPU<->CPU synchronization, awake-step release
// barrier, hardware cycle timer, and sequence-numbered token ring drainer.
// ============================================================================

    .section __TEXT,__text,regular,pure_instructions
    .p2align 4

// uint64_t splash_asm_cntvct(void)
// Direct ARM64 virtual counter read (no mach_absolute_time function-call overhead).
    .globl _splash_asm_cntvct
    .p2align 4
_splash_asm_cntvct:
    .cfi_startproc
    isb
    mrs     x0, cntvct_el0
    ret
    .cfi_endproc

// uint64_t splash_asm_cntfrq(void)
    .globl _splash_asm_cntfrq
    .p2align 4
_splash_asm_cntfrq:
    .cfi_startproc
    mrs     x0, cntfrq_el0
    ret
    .cfi_endproc

// void splash_asm_release_u32(volatile uint32_t *ptr, uint32_t val)
// Full system-scope store release so a spinning Apple GPU thread in
// host_step_wait (thread_scope(3)) observes the update within <2 us.
    .globl _splash_asm_release_u32
    .p2align 4
_splash_asm_release_u32:
    .cfi_startproc
    dmb     ishst
    stlr    w1, [x0]
    dsb     sy
    ret
    .cfi_endproc

// uint32_t splash_asm_acquire_u32(const volatile uint32_t *ptr)
    .globl _splash_asm_acquire_u32
    .p2align 4
_splash_asm_acquire_u32:
    .cfi_startproc
    ldar    w0, [x0]
    ret
    .cfi_endproc

// uint32_t splash_asm_spin_wait_u32(const volatile uint32_t *ptr, // x0
//                                   uint32_t target,              // w1
//                                   uint64_t max_spins)           // x2
// Spins with load-acquire + yield until (int32_t)(*ptr - target) >= 0 or
// max_spins iterations elapse. Returns last observed value.
    .globl _splash_asm_spin_wait_u32
    .p2align 4
_splash_asm_spin_wait_u32:
    .cfi_startproc
    cbz     x2, Lspin_once
    .p2align 3
Lspin_loop:
    ldar    w8, [x0]
    sub     w9, w8, w1
    cmp     w9, #0
    b.ge    Lspin_hit
    yield
    subs    x2, x2, #1
    b.ne    Lspin_loop
    mov     w0, w8
    ret
Lspin_once:
    ldar    w8, [x0]
Lspin_hit:
    mov     w0, w8
    ret
    .cfi_endproc

// uint32_t splash_asm_drain_token_ring(const volatile uint64_t *ring, // x0
//                                      uint32_t capacity_mask,        // w1 (pow2 - 1)
//                                      volatile uint32_t *tail_ptr,   // x2
//                                      int32_t *out_tokens,           // x3
//                                      uint32_t max_out)              // w4
// Lock-free GPU->CPU token ring drainer. Each 64-bit slot holds:
//   hi32 = 1-based sequence number (tail + 1)
//   lo32 = emitted int32 token id
// Returns number of drained tokens and publishes updated tail with stlr.
    .globl _splash_asm_drain_token_ring
    .p2align 4
_splash_asm_drain_token_ring:
    .cfi_startproc
    mov     w5, #0                      // w5 = drained count
    cbz     w4, Lring_done
    ldr     w6, [x2]                    // w6 = current tail

    .p2align 3
Lring_loop:
    and     w7, w6, w1                  // slot_idx = tail & capacity_mask
    add     x8, x0, x7, lsl #3          // &ring[slot_idx]
    ldar    x9, [x8]                    // acquire 64-bit slot (hi=seq, lo=token)
    add     w10, w6, #1                 // expected_seq = tail + 1
    lsr     x11, x9, #32                // actual_seq   = slot >> 32
    cmp     w11, w10
    b.ne    Lring_publish
    str     w9, [x3, x5, lsl #2]        // out_tokens[drained] = (int32_t)slot
    add     w6, w6, #1                  // tail++
    add     w5, w5, #1                  // drained++
    cmp     w5, w4
    b.lo    Lring_loop

Lring_publish:
    cbz     w5, Lring_done
    stlr    w6, [x2]                    // publish updated tail to GPU
Lring_done:
    mov     w0, w5
    ret
    .cfi_endproc
