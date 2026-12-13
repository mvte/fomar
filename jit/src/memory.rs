//! Runtime helpers callable from JIT-compiled Cranelift code (prefix safe region access,
//! fast parallel NT call/tail/import/bridge dispatch, CPUID/XGETBV, atomics, REP strings,
//! x87 fallback, and relocatable helper table for persistent on-device code cache).

use crate::cpu::*;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

// Optional NT hooks bound by nt_driver64.h at arming.
pub static NT_TURN_ENTER: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
pub static NT_TURN_LEAVE: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
pub static NT_TURN_QUANTUM: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
pub static NT_IMPORT_TABLE: AtomicPtr<SeImportEntry64> = AtomicPtr::new(core::ptr::null_mut());
pub static NT_IMPORT_COUNT: AtomicU32 = AtomicU32::new(0);
pub static NT_EXIT_POLL: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
pub static NT_BRIDGE_FN: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());

/// Direct NT JIT/kernel lookup callback registered by `lib.rs` (avoids circular init).
pub static NT_DIRECT_LOOKUP: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());

/// Stable helper IDs for position-independent relocatable machine code (`cache.rs`).
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HelperId {
    LoadU64 = 0,
    StoreU64 = 1,
    LoadXmm = 2,
    StoreXmm = 3,
    CallGuest = 4,
    TailGuest = 5,
    CallNtGuest = 6,
    TailNtGuest = 7,
    Cpuid = 8,
    Xgetbv = 9,
    Poll = 10,
    PollNt = 11,
    LockCmpxchg = 12,
    LockXadd = 13,
    LockRmw = 14,
    LockCmpxchg16b = 15,
    Idiv = 16,
    Mul128 = 17,
    RepString = 18,
    X87Op = 19,
    Unsupported = 20,
    CallNtDirect = 21,
}

pub const HELPER_COUNT: usize = 22;

/// Resolve a `HelperId` to its current process virtual address (ASLR-safe across runs).
pub fn helper_address(id: u16) -> Option<u64> {
    use crate::lower::{se_jit_idiv, se_jit_mul128, se_jit_unsupported};
    let ptr: usize = match id {
        0 => se_jit_load_u64 as *const () as usize,
        1 => se_jit_store_u64 as *const () as usize,
        2 => se_jit_load_xmm as *const () as usize,
        3 => se_jit_store_xmm as *const () as usize,
        4 => se_jit_call_guest as *const () as usize,
        5 => se_jit_tail_guest as *const () as usize,
        6 => se_jit_call_nt_guest as *const () as usize,
        7 => se_jit_tail_nt_guest as *const () as usize,
        8 => se_jit_cpuid as *const () as usize,
        9 => se_jit_xgetbv as *const () as usize,
        10 => se_jit_poll as *const () as usize,
        11 => se_jit_poll_nt as *const () as usize,
        12 => se_jit_lock_cmpxchg as *const () as usize,
        13 => se_jit_lock_xadd as *const () as usize,
        14 => se_jit_lock_rmw as *const () as usize,
        15 => se_jit_lock_cmpxchg16b as *const () as usize,
        16 => se_jit_idiv as *const () as usize,
        17 => se_jit_mul128 as *const () as usize,
        18 => se_jit_rep_string as *const () as usize,
        19 => se_jit_x87_op as *const () as usize,
        20 => se_jit_unsupported as *const () as usize,
        21 => se_jit_call_nt_direct as *const () as usize,
        _ => return None,
    };
    Some(ptr as u64)
}

#[inline]
unsafe fn region_ptr(c: *mut SeCpu, addr: u64, size: usize, write: bool) -> *mut u8 {
    let cpu = &mut *c;
    if cpu.error != SE_OK {
        return core::ptr::null_mut();
    }
    let regs = cpu.regions;
    let count = cpu.region_count;
    if regs.is_null() {
        cpu.error = SE_MEMORY;
        return core::ptr::null_mut();
    }
    let sz = size as u64;
    for i in 0..count {
        let r = &*regs.add(i);
        if addr >= r.base && r.size >= sz && (addr - r.base) <= (r.size - sz) {
            if write && r.writable == 0 {
                cpu.error = SE_MEMORY;
                return core::ptr::null_mut();
            }
            return r.data.add((addr - r.base) as usize);
        }
    }
    cpu.error = SE_MEMORY;
    core::ptr::null_mut()
}

#[inline]
unsafe fn mem_ptr_flex(c: *mut SeCpu, addr: u64, size: usize, write: bool, identity: bool) -> *mut u8 {
    if identity {
        if addr < 0x10000 {
            (*c).error = SE_MEMORY;
            return core::ptr::null_mut();
        }
        addr as *mut u8
    } else {
        region_ptr(c, addr, size, write)
    }
}

#[no_mangle]
pub unsafe extern "C" fn se_jit_load_u64(c: *mut SeCpu, addr: u64, size: u32) -> u64 {
    let n = size as usize;
    let p = region_ptr(c, addr, n, false);
    if p.is_null() {
        return 0;
    }
    match n {
        1 => core::ptr::read_unaligned(p) as u64,
        2 => core::ptr::read_unaligned(p as *const u16) as u64,
        4 => core::ptr::read_unaligned(p as *const u32) as u64,
        8 => core::ptr::read_unaligned(p as *const u64),
        _ => {
            (*c).error = SE_MEMORY;
            0
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn se_jit_store_u64(c: *mut SeCpu, addr: u64, val: u64, size: u32) {
    let n = size as usize;
    let p = region_ptr(c, addr, n, true);
    if p.is_null() {
        return;
    }
    match n {
        1 => core::ptr::write_unaligned(p, val as u8),
        2 => core::ptr::write_unaligned(p as *mut u16, val as u16),
        4 => core::ptr::write_unaligned(p as *mut u32, val as u32),
        8 => core::ptr::write_unaligned(p as *mut u64, val),
        _ => {
            (*c).error = SE_MEMORY;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn se_jit_load_xmm(c: *mut SeCpu, addr: u64, dst_idx: u32, size: u32) {
    let n = size as usize;
    let p = region_ptr(c, addr, n, false);
    if p.is_null() || dst_idx >= 16 {
        return;
    }
    let dst = &mut (*c).xmm[dst_idx as usize];
    *dst = [0u8; 16];
    core::ptr::copy_nonoverlapping(p, dst.as_mut_ptr(), n.min(16));
}

#[no_mangle]
pub unsafe extern "C" fn se_jit_store_xmm(c: *mut SeCpu, addr: u64, src_idx: u32, size: u32) {
    let n = size as usize;
    let p = region_ptr(c, addr, n, true);
    if p.is_null() || src_idx >= 16 {
        return;
    }
    let src = &(*c).xmm[src_idx as usize];
    core::ptr::copy_nonoverlapping(src.as_ptr(), p, n.min(16));
}

#[inline]
fn parity_even(v: u64) -> u64 {
    if ((v as u8).count_ones() & 1) == 0 { FLAG_PF } else { 0 }
}

#[inline]
fn width_mask(size: usize) -> u64 {
    match size {
        1 => 0xff,
        2 => 0xffff,
        4 => 0xffff_ffff,
        _ => u64::MAX,
    }
}

#[inline]
fn sign_bit(size: usize) -> u64 {
    match size {
        1 => 0x80,
        2 => 0x8000,
        4 => 0x8000_0000,
        _ => 0x8000_0000_0000_0000,
    }
}

fn compute_sub_flags(a: u64, b: u64, size: usize) -> u64 {
    let mask = width_mask(size);
    let sb = sign_bit(size);
    let am = a & mask;
    let bm = b & mask;
    let r = am.wrapping_sub(bm) & mask;
    let mut fl = 2u64;
    if am < bm { fl |= FLAG_CF; }
    if r == 0 { fl |= FLAG_ZF; }
    if (r & sb) != 0 { fl |= FLAG_SF; }
    if (((am ^ bm) & (am ^ r)) & sb) != 0 { fl |= FLAG_OF; }
    if ((am ^ bm ^ r) & 0x10) != 0 { fl |= FLAG_AF; }
    fl |= parity_even(r);
    fl
}

fn compute_add_flags(a: u64, b: u64, size: usize) -> u64 {
    let mask = width_mask(size);
    let sb = sign_bit(size);
    let am = a & mask;
    let bm = b & mask;
    let r = am.wrapping_add(bm) & mask;
    let mut fl = 2u64;
    if r < am { fl |= FLAG_CF; }
    if r == 0 { fl |= FLAG_ZF; }
    if (r & sb) != 0 { fl |= FLAG_SF; }
    if ((!(am ^ bm) & (am ^ r)) & sb) != 0 { fl |= FLAG_OF; }
    if ((am ^ bm ^ r) & 0x10) != 0 { fl |= FLAG_AF; }
    fl |= parity_even(r);
    fl
}

fn compute_logic_flags(r: u64, size: usize) -> u64 {
    let mask = width_mask(size);
    let sb = sign_bit(size);
    let rm = r & mask;
    let mut fl = 2u64;
    if rm == 0 { fl |= FLAG_ZF; }
    if (rm & sb) != 0 { fl |= FLAG_SF; }
    fl |= parity_even(rm);
    fl
}

/// Atomic LOCK CMPXCHG (1/2/4/8 bytes). Returns 1 if exchanged, 0 otherwise; writes old value into RAX.
/// High bit of `size` (`0x100`) indicates identity-mapped NT memory.
#[no_mangle]
pub unsafe extern "C" fn se_jit_lock_cmpxchg(
    c: *mut SeCpu,
    addr: u64,
    desired: u64,
    size_flags: u32,
) -> u32 {
    let identity = (size_flags & 0x100) != 0;
    let n = (size_flags & 0xff) as usize;
    let p = mem_ptr_flex(c, addr, n, true, identity);
    if p.is_null() {
        return 0;
    }
    let cpu = &mut *c;
    let expected = cpu.r[0];
    match n {
        1 => {
            let a = &*(p as *const core::sync::atomic::AtomicU8);
            match a.compare_exchange(expected as u8, desired as u8, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => 1,
                Err(cur) => {
                    cpu.r[0] = (cpu.r[0] & !0xff) | (cur as u64);
                    0
                }
            }
        }
        2 => {
            let a = &*(p as *const core::sync::atomic::AtomicU16);
            match a.compare_exchange(expected as u16, desired as u16, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => 1,
                Err(cur) => {
                    cpu.r[0] = (cpu.r[0] & !0xffff) | (cur as u64);
                    0
                }
            }
        }
        4 => {
            let a = &*(p as *const core::sync::atomic::AtomicU32);
            match a.compare_exchange(expected as u32, desired as u32, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => 1,
                Err(cur) => {
                    cpu.r[0] = cur as u64;
                    0
                }
            }
        }
        8 => {
            let a = &*(p as *const core::sync::atomic::AtomicU64);
            match a.compare_exchange(expected, desired, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => 1,
                Err(cur) => {
                    cpu.r[0] = cur;
                    0
                }
            }
        }
        _ => {
            cpu.error = SE_MEMORY;
            0
        }
    }
}

/// Atomic LOCK XADD (1/2/4/8 bytes). Returns the previous memory value.
#[no_mangle]
pub unsafe extern "C" fn se_jit_lock_xadd(c: *mut SeCpu, addr: u64, addend: u64, size_flags: u32) -> u64 {
    let identity = (size_flags & 0x100) != 0;
    let n = (size_flags & 0xff) as usize;
    let p = mem_ptr_flex(c, addr, n, true, identity);
    if p.is_null() {
        return 0;
    }
    match n {
        1 => (*(p as *const core::sync::atomic::AtomicU8)).fetch_add(addend as u8, Ordering::SeqCst) as u64,
        2 => (*(p as *const core::sync::atomic::AtomicU16)).fetch_add(addend as u16, Ordering::SeqCst) as u64,
        4 => (*(p as *const core::sync::atomic::AtomicU32)).fetch_add(addend as u32, Ordering::SeqCst) as u64,
        8 => (*(p as *const core::sync::atomic::AtomicU64)).fetch_add(addend, Ordering::SeqCst),
        _ => {
            (*c).error = SE_MEMORY;
            0
        }
    }
}

/// Generic atomic RMW helper for `LOCK ADD/SUB/AND/OR/XOR/INC/DEC/BTS/BTR/BTC` and `XCHG mem`.
/// `op_size`: bits 0..7 = byte size (1/2/4/8), bit 8 = identity_mem, bits 16..23 = op:
///   0=ADD, 1=SUB, 2=AND, 3=OR, 4=XOR, 5=INC, 6=DEC, 7=XCHG, 8=BTS, 9=BTR, 10=BTC.
/// Updates `c->flags` directly (for ops that modify flags) and returns the previous memory value.
#[no_mangle]
pub unsafe extern "C" fn se_jit_lock_rmw(c: *mut SeCpu, addr: u64, rhs: u64, op_size: u32) -> u64 {
    let n = (op_size & 0xff) as usize;
    let identity = (op_size & 0x100) != 0;
    let op = (op_size >> 16) & 0xff;
    let p = mem_ptr_flex(c, addr, n, true, identity);
    if p.is_null() {
        return 0;
    }
    let bit_mask = match op {
        8 | 9 | 10 => 1u64 << ((rhs as usize) & (n * 8 - 1)),
        _ => 0,
    };

    macro_rules! do_rmw {
        ($aty:ty, $uty:ty) => {{
            let a = &*(p as *const $aty);
            let old = match op {
                0 => a.fetch_add(rhs as $uty, Ordering::SeqCst) as u64,
                1 => a.fetch_sub(rhs as $uty, Ordering::SeqCst) as u64,
                2 => a.fetch_and(rhs as $uty, Ordering::SeqCst) as u64,
                3 => a.fetch_or(rhs as $uty, Ordering::SeqCst) as u64,
                4 => a.fetch_xor(rhs as $uty, Ordering::SeqCst) as u64,
                5 => a.fetch_add(1 as $uty, Ordering::SeqCst) as u64,
                6 => a.fetch_sub(1 as $uty, Ordering::SeqCst) as u64,
                7 => a.swap(rhs as $uty, Ordering::SeqCst) as u64,
                8 => a.fetch_or(bit_mask as $uty, Ordering::SeqCst) as u64,
                9 => a.fetch_and(!(bit_mask as $uty), Ordering::SeqCst) as u64,
                10 => a.fetch_xor(bit_mask as $uty, Ordering::SeqCst) as u64,
                _ => 0,
            };
            old
        }};
    }

    let old = match n {
        1 => do_rmw!(core::sync::atomic::AtomicU8, u8),
        2 => do_rmw!(core::sync::atomic::AtomicU16, u16),
        4 => do_rmw!(core::sync::atomic::AtomicU32, u32),
        8 => do_rmw!(core::sync::atomic::AtomicU64, u64),
        _ => {
            (*c).error = SE_MEMORY;
            return 0;
        }
    };

    let cpu = &mut *c;
    let keep_df = cpu.flags & FLAG_DF;
    let old_cf = cpu.flags & FLAG_CF;
    match op {
        0 => cpu.flags = compute_add_flags(old, rhs, n) | keep_df,
        1 => cpu.flags = compute_sub_flags(old, rhs, n) | keep_df,
        2 => cpu.flags = compute_logic_flags(old & rhs, n) | keep_df,
        3 => cpu.flags = compute_logic_flags(old | rhs, n) | keep_df,
        4 => cpu.flags = compute_logic_flags(old ^ rhs, n) | keep_df,
        5 => cpu.flags = (compute_add_flags(old, 1, n) & !FLAG_CF) | old_cf | keep_df,
        6 => cpu.flags = (compute_sub_flags(old, 1, n) & !FLAG_CF) | old_cf | keep_df,
        7 => {} // XCHG does not modify flags
        8 | 9 | 10 => {
            if (old & bit_mask) != 0 {
                cpu.flags |= FLAG_CF;
            } else {
                cpu.flags &= !FLAG_CF;
            }
        }
        _ => {}
    }
    old
}

static CMPXCHG16B_LOCKS: [AtomicBool; 64] = [const { AtomicBool::new(false) }; 64];

/// Atomic `LOCK CMPXCHG16B [addr]` (flags bit 1 clear) or `LOCK CMPXCHG8B [addr]` (flags bit 1 set).
#[no_mangle]
pub unsafe extern "C" fn se_jit_lock_cmpxchg16b(c: *mut SeCpu, addr: u64, flags: u32) -> u32 {
    let identity = (flags & 1) != 0;
    if (flags & 2) != 0 {
        let p = mem_ptr_flex(c, addr, 8, true, identity);
        if p.is_null() {
            return 0;
        }
        let lock = &CMPXCHG16B_LOCKS[((addr >> 3) as usize) & 63];
        while lock.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            core::hint::spin_loop();
        }
        let cur = core::ptr::read_unaligned(p as *const u64);
        let cpu = &mut *c;
        let expected = ((cpu.r[2] & 0xffff_ffff) << 32) | (cpu.r[0] & 0xffff_ffff);
        let desired = ((cpu.r[1] & 0xffff_ffff) << 32) | (cpu.r[3] & 0xffff_ffff);
        let eq = if cur == expected {
            core::ptr::write_unaligned(p as *mut u64, desired);
            cpu.flags |= FLAG_ZF;
            1u32
        } else {
            cpu.r[0] = cur & 0xffff_ffff;
            cpu.r[2] = cur >> 32;
            cpu.flags &= !FLAG_ZF;
            0u32
        };
        core::sync::atomic::fence(Ordering::SeqCst);
        lock.store(false, Ordering::Release);
        return eq;
    }
    if (addr & 15) != 0 {
        (*c).error = SE_ALIGNMENT;
        return 0;
    }
    let p = mem_ptr_flex(c, addr, 16, true, identity);
    if p.is_null() {
        return 0;
    }
    let lock = &CMPXCHG16B_LOCKS[((addr >> 4) as usize) & 63];
    while lock.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        core::hint::spin_loop();
    }
    let lo_a = &*(p as *const core::sync::atomic::AtomicU64);
    let hi_a = &*(p.add(8) as *const core::sync::atomic::AtomicU64);
    let cur_lo = lo_a.load(Ordering::SeqCst);
    let cur_hi = hi_a.load(Ordering::SeqCst);
    let cpu = &mut *c;
    let eq = if cur_lo == cpu.r[0] && cur_hi == cpu.r[2] {
        lo_a.store(cpu.r[3], Ordering::SeqCst);
        hi_a.store(cpu.r[1], Ordering::SeqCst);
        cpu.flags |= FLAG_ZF;
        1u32
    } else {
        cpu.r[0] = cur_lo;
        cpu.r[2] = cur_hi;
        cpu.flags &= !FLAG_ZF;
        0u32
    };
    lock.store(false, Ordering::Release);
    eq
}

/// Optional C++ EH landing-pad wrapper registered by `runtime/src/w64_jit.c`.
pub static EH_CALL_HOOK: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());

#[inline(always)]
pub unsafe fn invoke_jit(c: *mut SeCpu, target: u64, func: SeNtFn64, has_eh: bool) -> i32 {
    if has_eh {
        let h = EH_CALL_HOOK.load(Ordering::Acquire);
        if !h.is_null() {
            let eh_fn: extern "C" fn(*mut SeCpu, u64, SeNtFn64) -> i32 = core::mem::transmute(h);
            return eh_fn(c, target, func);
        }
    }
    func(c)
}

/// Dispatch one NT target directly (without touching the caller's stack frame).
/// Guest PE code (0x140000000..0x200000000) goes straight to JIT; HLE sentinels (0xE5E30000..)
/// and native DXVK COM vtables go through `c->dispatch(c, target)`.
#[inline(always)]
unsafe fn nt_dispatch_one(c: *mut SeCpu, target: u64, _resume: u64, _rsp_after_push: u64) -> i32 {
    if crate::is_guest_code_global(target) {
        if let Some((func, has_eh)) = crate::nt_fast_lookup_global(target) {
            return invoke_jit(c, target, func, has_eh);
        }
    }
    let Some(disp) = (*c).dispatch else {
        (*c).rip = target;
        (*c).error = SE_TARGET;
        return SE_TARGET;
    };
    disp(c, target)
}

#[cold]
#[inline(never)]
unsafe fn nt_finish_call(c: *mut SeCpu, mut rc: i32, resume: u64) -> i32 {
    let cpu = &mut *c;
    while rc == SE_TAIL_PENDING && cpu.error == SE_OK {
        let next = cpu.rip;
        rc = nt_dispatch_one(c, next, resume, cpu.r[4]);
    }
    cpu.call_depth -= 1;
    if rc != SE_OK {
        return rc;
    }
    if cpu.rip != resume {
        return SE_TAIL_PENDING;
    }
    SE_OK
}

/// Ultra-fast direct NT CALL helper for constant guest-code targets.
#[no_mangle]
pub unsafe extern "C" fn se_jit_call_nt_direct(c: *mut SeCpu, target: u64, resume: u64) -> i32 {
    let cpu = &mut *c;
    if cpu.error != SE_OK {
        return cpu.error;
    }
    if cpu.call_depth >= cpu.call_limit {
        cpu.error = SE_STEPS;
        return SE_STEPS;
    }
    let new_rsp = cpu.r[4].wrapping_sub(8);
    cpu.r[4] = new_rsp;
    core::ptr::write_unaligned(new_rsp as *mut u64, resume);
    cpu.call_depth += 1;
    let rc = if let Some((func, has_eh)) = crate::nt_table_lookup_only(target) {
        invoke_jit(c, target, func, has_eh)
    } else if let Some((func, has_eh)) = crate::nt_fast_lookup_global(target) {
        invoke_jit(c, target, func, has_eh)
    } else {
        nt_dispatch_one(c, target, resume, new_rsp)
    };
    if rc == SE_OK && cpu.rip == resume {
        cpu.call_depth -= 1;
        return SE_OK;
    }
    nt_finish_call(c, rc, resume)
}

#[cold]
#[inline(never)]
unsafe fn nt_call_guest_miss(c: *mut SeCpu, target: u64, resume: u64, new_rsp: u64) -> i32 {
    let rc = nt_dispatch_one(c, target, resume, new_rsp);
    let cpu = &mut *c;
    if rc == SE_OK && cpu.rip == resume {
        cpu.call_depth -= 1;
        return SE_OK;
    }
    nt_finish_call(c, rc, resume)
}

/// Fast parallel NT CALL helper (`identity_mem == true`) for indirect / HLE / COM calls.
#[no_mangle]
pub unsafe extern "C" fn se_jit_call_nt_guest(c: *mut SeCpu, target: u64, resume: u64) -> i32 {
    let cpu = &mut *c;
    if cpu.error != SE_OK {
        return cpu.error;
    }
    if cpu.call_depth >= cpu.call_limit {
        cpu.error = SE_STEPS;
        return SE_STEPS;
    }
    let new_rsp = cpu.r[4].wrapping_sub(8);
    cpu.r[4] = new_rsp;
    core::ptr::write_unaligned(new_rsp as *mut u64, resume);
    cpu.call_depth += 1;

    // Fast path 1: HLE sentinel range (0xE5E30000..+256 KiB) — skip CodeTable probe completely!
    if target.wrapping_sub(0xE5E3_0000) < 0x40000 {
        let rc = if let Some(disp) = cpu.dispatch {
            disp(c, target)
        } else {
            cpu.rip = target;
            cpu.error = SE_TARGET;
            SE_TARGET
        };
        if rc == SE_OK && cpu.rip == resume {
            cpu.call_depth -= 1;
            return SE_OK;
        }
        return nt_finish_call(c, rc, resume);
    }

    // Fast path 2: Compiled guest code hit in CodeTable — no is_guest_code_global() scan needed!
    if let Some((func, has_eh)) = crate::nt_table_lookup_only(target) {
        let rc = invoke_jit(c, target, func, has_eh);
        if rc == SE_OK && cpu.rip == resume {
            cpu.call_depth -= 1;
            return SE_OK;
        }
        return nt_finish_call(c, rc, resume);
    }

    nt_call_guest_miss(c, target, resume, new_rsp)
}

/// Fast parallel NT TAIL JMP helper (`identity_mem == true`).
#[no_mangle]
pub unsafe extern "C" fn se_jit_tail_nt_guest(c: *mut SeCpu, target: u64) -> i32 {
    let cpu = &mut *c;
    if cpu.error != SE_OK {
        return cpu.error;
    }
    cpu.rip = target;
    SE_TAIL_PENDING
}

/// Guest CALL helper for cold prefix (`identity_mem == false`), matching `runtime.h:se_call`.
#[no_mangle]
pub unsafe extern "C" fn se_jit_call_guest(c: *mut SeCpu, target: u64, resume: u64) -> i32 {
    let cpu = &mut *c;
    if cpu.error != SE_OK {
        return cpu.error;
    }
    let Some(disp) = cpu.dispatch else {
        cpu.error = SE_TARGET;
        cpu.rip = target;
        return SE_TARGET;
    };
    if cpu.call_depth >= cpu.call_limit {
        cpu.error = SE_STEPS;
        return SE_STEPS;
    }
    let new_rsp = cpu.r[4].wrapping_sub(8);
    cpu.r[4] = new_rsp;
    se_jit_store_u64(c, new_rsp, resume, 8);
    if cpu.error != SE_OK {
        return cpu.error;
    }
    cpu.call_depth += 1;
    let mut rc = disp(c, target);
    while rc == SE_TAIL_PENDING && cpu.error == SE_OK {
        let next = cpu.rip;
        rc = disp(c, next);
    }
    cpu.call_depth -= 1;
    if rc != SE_OK {
        return rc;
    }
    if cpu.rip != resume {
        return SE_TAIL_PENDING;
    }
    SE_OK
}

/// Guest TAIL JMP helper for cold prefix.
#[no_mangle]
pub unsafe extern "C" fn se_jit_tail_guest(c: *mut SeCpu, target: u64) -> i32 {
    let cpu = &mut *c;
    if cpu.error != SE_OK {
        return cpu.error;
    }
    cpu.rip = target;
    SE_TAIL_PENDING
}

/// Guest CPUID helper.
#[no_mangle]
pub unsafe extern "C" fn se_jit_cpuid(c: *mut SeCpu) -> i32 {
    let cpu = &mut *c;
    let Some(f) = cpu.cpuid else {
        cpu.error = SE_TARGET;
        return SE_TARGET;
    };
    let mut out = [0u32; 4];
    let ok = f(cpu.platform_context, cpu.r[0] as u32, cpu.r[1] as u32, out.as_mut_ptr());
    if ok == 0 {
        cpu.error = SE_TARGET;
        return SE_TARGET;
    }
    cpu.r[0] = out[0] as u64;
    cpu.r[3] = out[1] as u64;
    cpu.r[1] = out[2] as u64;
    cpu.r[2] = out[3] as u64;
    SE_OK
}

/// Guest XGETBV helper.
#[no_mangle]
pub unsafe extern "C" fn se_jit_xgetbv(c: *mut SeCpu) -> i32 {
    let cpu = &mut *c;
    let Some(f) = cpu.xgetbv else {
        cpu.error = SE_TARGET;
        return SE_TARGET;
    };
    let mut val = 0u64;
    let ok = f(cpu.platform_context, cpu.r[1] as u32, &mut val);
    if ok == 0 {
        cpu.error = SE_TARGET;
        return SE_TARGET;
    }
    cpu.r[0] = val & 0xffff_ffff;
    cpu.r[2] = val >> 32;
    SE_OK
}

/// Prefix safepoint / step-limit poll helper.
#[no_mangle]
pub unsafe extern "C" fn se_jit_poll(c: *mut SeCpu, add_steps: u64) -> i32 {
    let cpu = &mut *c;
    if cpu.error != SE_OK {
        return cpu.error;
    }
    cpu.steps = cpu.steps.saturating_add(add_steps);
    if cpu.steps > cpu.step_limit {
        cpu.error = SE_STEPS;
        return SE_STEPS;
    }
    if let Some(sp) = cpu.safepoint {
        let rc = sp(c);
        if rc != SE_OK {
            cpu.error = rc;
            return rc;
        }
    }
    SE_OK
}

/// Parallel NT back-edge poll: step budget + `NT_EXIT_POLL` + `NT_TURN_QUANTUM` lazy turn release.
#[no_mangle]
pub unsafe extern "C" fn se_jit_poll_nt(c: *mut SeCpu, add_steps: u64) -> i32 {
    let cpu = &mut *c;
    if cpu.error != SE_OK {
        return cpu.error;
    }
    cpu.steps = cpu.steps.saturating_add(add_steps);
    if cpu.steps > cpu.step_limit {
        cpu.error = SE_STEPS;
        return SE_STEPS;
    }
    let exit_p = NT_EXIT_POLL.load(Ordering::Acquire);
    if !exit_p.is_null() {
        let f: extern "C" fn() -> i32 = core::mem::transmute(exit_p);
        let rc = f();
        if rc != 0 {
            cpu.error = rc;
            return rc;
        }
    }
    let q_p = NT_TURN_QUANTUM.load(Ordering::Acquire);
    if !q_p.is_null() {
        let q: extern "C" fn(*mut SeCpu) -> i32 = core::mem::transmute(q_p);
        if q(c) < 0 {
            return if cpu.error != SE_OK { cpu.error } else { SE_TARGET };
        }
    }
    SE_OK
}

/// Complete string instruction helper (`MOVS`, `STOS`, `SCAS`, `CMPS`, `LODS`) for 1/2/4/8 bytes.
/// `op_flags`:
///   bits 0..3: 0=MOVS, 1=STOS, 2=SCAS, 3=CMPS, 4=LODS
///   bits 4..7: rep mode (0=single, 1=REP/REPE, 2=REPNE)
///   bit 8: identity_mem
#[no_mangle]
pub unsafe extern "C" fn se_jit_rep_string(c: *mut SeCpu, op_flags: u32, elem_size: u32) -> i32 {
    let op = op_flags & 0xf;
    let rep = (op_flags >> 4) & 0xf;
    let identity = (op_flags & 0x100) != 0;
    let sz = elem_size as usize;
    let cpu = &mut *c;
    let mut count = if rep == 0 { 1u64 } else { cpu.r[1] };
    if count == 0 {
        return SE_OK;
    }
    let dir: i64 = if (cpu.flags & FLAG_DF) != 0 { -(elem_size as i64) } else { elem_size as i64 };
    let keep_df = cpu.flags & FLAG_DF;

    let read_val = |c: *mut SeCpu, addr: u64| -> u64 {
        if identity {
            match sz {
                1 => core::ptr::read_unaligned(addr as *const u8) as u64,
                2 => core::ptr::read_unaligned(addr as *const u16) as u64,
                4 => core::ptr::read_unaligned(addr as *const u32) as u64,
                8 => core::ptr::read_unaligned(addr as *const u64),
                _ => 0,
            }
        } else {
            se_jit_load_u64(c, addr, elem_size)
        }
    };
    let write_val = |c: *mut SeCpu, addr: u64, val: u64| {
        if identity {
            match sz {
                1 => core::ptr::write_unaligned(addr as *mut u8, val as u8),
                2 => core::ptr::write_unaligned(addr as *mut u16, val as u16),
                4 => core::ptr::write_unaligned(addr as *mut u32, val as u32),
                8 => core::ptr::write_unaligned(addr as *mut u64, val),
                _ => {}
            }
        } else {
            se_jit_store_u64(c, addr, val, elem_size);
        }
    };

    match op {
        0 => {
            // MOVS [RDI] <- [RSI]
            if identity && dir > 0 && count >= 16 && (cpu.r[6].abs_diff(cpu.r[7]) >= count * (sz as u64)) {
                let bytes = (count as usize) * sz;
                core::ptr::copy_nonoverlapping(cpu.r[6] as *const u8, cpu.r[7] as *mut u8, bytes);
                cpu.r[6] = cpu.r[6].wrapping_add(bytes as u64);
                cpu.r[7] = cpu.r[7].wrapping_add(bytes as u64);
                if rep != 0 { cpu.r[1] = 0; }
                return SE_OK;
            }
            while count > 0 {
                let v = read_val(c, cpu.r[6]);
                if cpu.error != SE_OK { return cpu.error; }
                write_val(c, cpu.r[7], v);
                if cpu.error != SE_OK { return cpu.error; }
                cpu.r[6] = cpu.r[6].wrapping_add(dir as u64);
                cpu.r[7] = cpu.r[7].wrapping_add(dir as u64);
                count -= 1;
            }
            if rep != 0 { cpu.r[1] = 0; }
            SE_OK
        }
        1 => {
            // STOS [RDI] <- RAX
            let v = cpu.r[0];
            if identity && dir > 0 && sz == 1 && count >= 16 {
                core::ptr::write_bytes(cpu.r[7] as *mut u8, v as u8, count as usize);
                cpu.r[7] = cpu.r[7].wrapping_add(count);
                if rep != 0 { cpu.r[1] = 0; }
                return SE_OK;
            }
            while count > 0 {
                write_val(c, cpu.r[7], v);
                if cpu.error != SE_OK { return cpu.error; }
                cpu.r[7] = cpu.r[7].wrapping_add(dir as u64);
                count -= 1;
            }
            if rep != 0 { cpu.r[1] = 0; }
            SE_OK
        }
        2 => {
            // SCAS: cmp RAX, [RDI]
            let a = cpu.r[0];
            while count > 0 {
                let b = read_val(c, cpu.r[7]);
                if cpu.error != SE_OK { return cpu.error; }
                cpu.r[7] = cpu.r[7].wrapping_add(dir as u64);
                count -= 1;
                let fl = compute_sub_flags(a, b, sz) | keep_df;
                cpu.flags = fl;
                let zf = (fl & FLAG_ZF) != 0;
                if (rep == 1 && !zf) || (rep == 2 && zf) {
                    break;
                }
            }
            if rep != 0 { cpu.r[1] = count; }
            SE_OK
        }
        3 => {
            // CMPS: cmp [RSI], [RDI]
            while count > 0 {
                let a = read_val(c, cpu.r[6]);
                if cpu.error != SE_OK { return cpu.error; }
                let b = read_val(c, cpu.r[7]);
                if cpu.error != SE_OK { return cpu.error; }
                cpu.r[6] = cpu.r[6].wrapping_add(dir as u64);
                cpu.r[7] = cpu.r[7].wrapping_add(dir as u64);
                count -= 1;
                let fl = compute_sub_flags(a, b, sz) | keep_df;
                cpu.flags = fl;
                let zf = (fl & FLAG_ZF) != 0;
                if (rep == 1 && !zf) || (rep == 2 && zf) {
                    break;
                }
            }
            if rep != 0 { cpu.r[1] = count; }
            SE_OK
        }
        4 => {
            // LODS: RAX <- [RSI]
            while count > 0 {
                let v = read_val(c, cpu.r[6]);
                if cpu.error != SE_OK { return cpu.error; }
                match sz {
                    1 => cpu.r[0] = (cpu.r[0] & !0xff) | (v & 0xff),
                    2 => cpu.r[0] = (cpu.r[0] & !0xffff) | (v & 0xffff),
                    4 => cpu.r[0] = v & 0xffff_ffff,
                    _ => cpu.r[0] = v,
                }
                cpu.r[6] = cpu.r[6].wrapping_add(dir as u64);
                count -= 1;
            }
            if rep != 0 { cpu.r[1] = 0; }
            SE_OK
        }
        _ => {
            cpu.error = SE_TARGET;
            SE_TARGET
        }
    }
}

// ============================================================================
// Minimal thread-local x87 FPU fallback (covers legacy d3dx9_42.dll / CRT sites)
// ============================================================================

struct X87State {
    st: [f64; 8],
    top: usize,
    sw: u16,
    _cw: u16,
}

impl X87State {
    const fn new() -> Self {
        Self { st: [0.0; 8], top: 0, sw: 0, _cw: 0x037f }
    }
    #[inline]
    fn idx(&self, i: usize) -> usize {
        (self.top + i) & 7
    }
    #[inline]
    fn push(&mut self, v: f64) {
        self.top = self.top.wrapping_sub(1) & 7;
        self.st[self.top] = v;
    }
    #[inline]
    fn pop(&mut self) -> f64 {
        let v = self.st[self.top];
        self.top = (self.top + 1) & 7;
        v
    }
}

std::thread_local! {
    static X87: core::cell::RefCell<X87State> = const { core::cell::RefCell::new(X87State::new()) };
}

/// Minimal x87 FPU helper.
/// `op`:
///   1=FLD_M32, 2=FLD_M64, 3=FILD_M16, 4=FILD_M32, 5=FILD_M64, 6=FLD_STi, 7=FLDZ, 8=FLD1,
///   10=FST_M32, 11=FSTP_M32, 12=FST_M64, 13=FSTP_M64, 14=FSTP_STi,
///   15=FISTP_M16, 16=FISTP_M32, 17=FISTP_M64, 18=FISTTP_M32, 19=FISTTP_M64, 20=FIST_M32,
///   21=FADD_M32, 22=FADD_M64, 23=FSUB_M32, 24=FSUB_M64, 25=FMUL_M32, 26=FMUL_M64,
///   27=FDIV_M32, 28=FDIV_M64, 29=FIADD_M32, 30=FIMUL_M32, 31=FIDIV_M32, 32=FIDIVR_M32,
///   33=FNSTSW_AX, 34=FCOM_M64, 35=FCOMP_M64, 36=FCOMI_STi, 37=FCOMPI_STi,
///   38=FCHS, 39=FABS, 40=FSQRT, 41=FXCH_STi, 42=FADD_ST0_STi, 43=FMUL_ST0_STi,
///   44=FSUB_ST0_STi, 45=FDIV_ST0_STi, 46=FADDP_STi, 47=FMULP_STi, 48=FSUBP_STi, 49=FDIVP_STi,
///   50=FRNDINT, 51=FIST_M16, 52=FISTTP_M16.
#[no_mangle]
pub unsafe extern "C" fn se_jit_x87_op(c: *mut SeCpu, op: u32, addr_or_reg: u64, identity: u32) -> i32 {
    let id = identity != 0;
    let load_f32 = |c: *mut SeCpu, a: u64| -> f64 {
        let bits = if id { core::ptr::read_unaligned(a as *const u32) } else { se_jit_load_u64(c, a, 4) as u32 };
        f32::from_bits(bits) as f64
    };
    let load_f64 = |c: *mut SeCpu, a: u64| -> f64 {
        let bits = if id { core::ptr::read_unaligned(a as *const u64) } else { se_jit_load_u64(c, a, 8) };
        f64::from_bits(bits)
    };
    let load_i = |c: *mut SeCpu, a: u64, sz: u32| -> i64 {
        let raw = if id {
            match sz {
                2 => core::ptr::read_unaligned(a as *const u16) as u64,
                4 => core::ptr::read_unaligned(a as *const u32) as u64,
                _ => core::ptr::read_unaligned(a as *const u64),
            }
        } else {
            se_jit_load_u64(c, a, sz)
        };
        match sz {
            2 => raw as u16 as i16 as i64,
            4 => raw as u32 as i32 as i64,
            _ => raw as i64,
        }
    };
    let store_u = |c: *mut SeCpu, a: u64, val: u64, sz: u32| {
        if id {
            match sz {
                2 => core::ptr::write_unaligned(a as *mut u16, val as u16),
                4 => core::ptr::write_unaligned(a as *mut u32, val as u32),
                _ => core::ptr::write_unaligned(a as *mut u64, val),
            }
        } else {
            se_jit_store_u64(c, a, val, sz);
        }
    };

    X87.with(|cell| {
        let mut s = cell.borrow_mut();
        let i = (addr_or_reg & 7) as usize;
        match op {
            1 => { let v = load_f32(c, addr_or_reg); s.push(v); }
            2 => { let v = load_f64(c, addr_or_reg); s.push(v); }
            3 => { let v = load_i(c, addr_or_reg, 2) as f64; s.push(v); }
            4 => { let v = load_i(c, addr_or_reg, 4) as f64; s.push(v); }
            5 => { let v = load_i(c, addr_or_reg, 8) as f64; s.push(v); }
            6 => { let v = s.st[s.idx(i)]; s.push(v); }
            7 => s.push(0.0),
            8 => s.push(1.0),
            10 => { let v = s.st[s.idx(0)] as f32; store_u(c, addr_or_reg, v.to_bits() as u64, 4); }
            11 => { let v = s.pop() as f32; store_u(c, addr_or_reg, v.to_bits() as u64, 4); }
            12 => { let v = s.st[s.idx(0)]; store_u(c, addr_or_reg, v.to_bits(), 8); }
            13 => { let v = s.pop(); store_u(c, addr_or_reg, v.to_bits(), 8); }
            14 => { let v = s.pop(); let ti = s.idx(i.saturating_sub(1)); s.st[ti] = v; }
            15 => { let v = s.pop().round_ties_even() as i16 as u16; store_u(c, addr_or_reg, v as u64, 2); }
            16 => { let v = s.pop().round_ties_even() as i32 as u32; store_u(c, addr_or_reg, v as u64, 4); }
            17 => { let v = s.pop().round_ties_even() as i64 as u64; store_u(c, addr_or_reg, v, 8); }
            18 => { let v = s.pop().trunc() as i32 as u32; store_u(c, addr_or_reg, v as u64, 4); }
            19 => { let v = s.pop().trunc() as i64 as u64; store_u(c, addr_or_reg, v, 8); }
            20 => { let v = s.st[s.idx(0)].round_ties_even() as i32 as u32; store_u(c, addr_or_reg, v as u64, 4); }
            21 => { let t = s.idx(0); s.st[t] += load_f32(c, addr_or_reg); }
            22 => { let t = s.idx(0); s.st[t] += load_f64(c, addr_or_reg); }
            23 => { let t = s.idx(0); s.st[t] -= load_f32(c, addr_or_reg); }
            24 => { let t = s.idx(0); s.st[t] -= load_f64(c, addr_or_reg); }
            25 => { let t = s.idx(0); s.st[t] *= load_f32(c, addr_or_reg); }
            26 => { let t = s.idx(0); s.st[t] *= load_f64(c, addr_or_reg); }
            27 => { let t = s.idx(0); s.st[t] /= load_f32(c, addr_or_reg); }
            28 => { let t = s.idx(0); s.st[t] /= load_f64(c, addr_or_reg); }
            29 => { let t = s.idx(0); s.st[t] += load_i(c, addr_or_reg, 4) as f64; }
            30 => { let t = s.idx(0); s.st[t] *= load_i(c, addr_or_reg, 4) as f64; }
            31 => { let t = s.idx(0); s.st[t] /= load_i(c, addr_or_reg, 4) as f64; }
            32 => { let t = s.idx(0); s.st[t] = (load_i(c, addr_or_reg, 4) as f64) / s.st[t]; }
            33 => {
                let sw = (s.sw & !0x3800) | (((s.top as u16) & 7) << 11);
                (*c).r[0] = ((*c).r[0] & !0xffff) | (sw as u64);
            }
            34 | 35 => {
                let a = s.st[s.idx(0)];
                let b = load_f64(c, addr_or_reg);
                s.sw &= !0x4500;
                if a.is_nan() || b.is_nan() { s.sw |= 0x4500; }
                else if a < b { s.sw |= 0x0100; }
                else if a == b { s.sw |= 0x4000; }
                if op == 35 { let _ = s.pop(); }
            }
            36 | 37 => {
                let a = s.st[s.idx(0)];
                let b = s.st[s.idx(i)];
                (*c).flags &= !(FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_OF | FLAG_SF | FLAG_AF);
                if a.is_nan() || b.is_nan() { (*c).flags |= FLAG_CF | FLAG_PF | FLAG_ZF; }
                else if a < b { (*c).flags |= FLAG_CF; }
                else if a == b { (*c).flags |= FLAG_ZF; }
                if op == 37 { let _ = s.pop(); }
            }
            38 => { let t = s.idx(0); s.st[t] = -s.st[t]; }
            39 => { let t = s.idx(0); s.st[t] = s.st[t].abs(); }
            40 => { let t = s.idx(0); s.st[t] = s.st[t].sqrt(); }
            41 => { let a = s.idx(0); let b = s.idx(i); s.st.swap(a, b); }
            42 => { let a = s.idx(0); let b = s.idx(i); s.st[a] += s.st[b]; }
            43 => { let a = s.idx(0); let b = s.idx(i); s.st[a] *= s.st[b]; }
            44 => { let a = s.idx(0); let b = s.idx(i); s.st[a] -= s.st[b]; }
            45 => { let a = s.idx(0); let b = s.idx(i); s.st[a] /= s.st[b]; }
            46 => { let v = s.pop(); let b = s.idx(i.saturating_sub(1)); s.st[b] += v; }
            47 => { let v = s.pop(); let b = s.idx(i.saturating_sub(1)); s.st[b] *= v; }
            48 => { let v = s.pop(); let b = s.idx(i.saturating_sub(1)); s.st[b] -= v; }
            49 => { let v = s.pop(); let b = s.idx(i.saturating_sub(1)); s.st[b] /= v; }
            50 => { let t = s.idx(0); s.st[t] = s.st[t].round_ties_even(); }
            51 => { let v = s.st[s.idx(0)].round_ties_even() as i16 as u16; store_u(c, addr_or_reg, v as u64, 2); }
            52 => { let v = s.pop().trunc() as i16 as u16; store_u(c, addr_or_reg, v as u64, 2); }
            53..=60 => {
                let fl = (*c).flags;
                let cf = (fl & FLAG_CF) != 0;
                let zf = (fl & FLAG_ZF) != 0;
                let pf = (fl & FLAG_PF) != 0;
                let take = match op {
                    53 => cf,          // FCMOVB
                    54 => !cf,         // FCMOVNB
                    55 => zf,          // FCMOVE
                    56 => !zf,         // FCMOVNE
                    57 => cf || zf,    // FCMOVBE
                    58 => !cf && !zf,  // FCMOVNBE
                    59 => pf,          // FCMOVU
                    _ => !pf,          // FCMOVNU
                };
                if take {
                    let dst = s.idx(0);
                    let src = s.idx(i);
                    s.st[dst] = s.st[src];
                }
            }
            61 => { // FPREM: ST(0) = ST(0) % ST(1), clear C2 (0x0400)
                let a_i = s.idx(0);
                let b_i = s.idx(1);
                s.st[a_i] = s.st[a_i] % s.st[b_i];
                s.sw &= !0x0400;
            }
            62 => { // FPREM1: IEEE remainder
                let a_i = s.idx(0);
                let b_i = s.idx(1);
                let a = s.st[a_i]; let b = s.st[b_i];
                s.st[a_i] = a - (a / b).round_ties_even() * b;
                s.sw &= !0x0400;
            }
            63 => { let t = s.idx(0); s.st[t] = s.st[t].sin(); s.sw &= !0x0400; }
            64 => { let t = s.idx(0); s.st[t] = s.st[t].cos(); s.sw &= !0x0400; }
            65 => { // FSINCOS
                let t = s.idx(0);
                let v = s.st[t];
                s.st[t] = v.sin();
                s.push(v.cos());
                s.sw &= !0x0400;
            }
            66 => { let t = s.idx(0); s.st[t] = s.st[t].tan(); s.push(1.0); s.sw &= !0x0400; }
            67 => { let x = s.pop(); let t = s.idx(0); s.st[t] = s.st[t].atan2(x); }
            68 => s.push(core::f64::consts::PI),
            69 => s.push(core::f64::consts::LOG2_E),
            70 => s.push(core::f64::consts::LOG2_10),
            71 => s.push(core::f64::consts::LOG10_2),
            72 => s.push(core::f64::consts::LN_2),
            73 => { let a = s.idx(0); let b = s.idx(1); s.st[a] *= 2.0f64.powf(s.st[b].trunc()); }
            74 => { let t = s.idx(0); s.st[t] = 2.0f64.powf(s.st[t]) - 1.0; }
            75 => { let x = s.pop(); let t = s.idx(0); s.st[t] *= x.log2(); }
            76 => { let t = s.idx(0); s.st[t] = load_f32(c, addr_or_reg) - s.st[t]; }
            77 => { let t = s.idx(0); s.st[t] = load_f64(c, addr_or_reg) - s.st[t]; }
            78 => { let a = s.idx(0); let b = s.idx(i); s.st[a] = s.st[b] - s.st[a]; }
            79 => { let v = s.pop(); let b = s.idx(i.saturating_sub(1)); s.st[b] = v - s.st[b]; }
            80 => { let t = s.idx(0); s.st[t] = load_f32(c, addr_or_reg) / s.st[t]; }
            81 => { let t = s.idx(0); s.st[t] = load_f64(c, addr_or_reg) / s.st[t]; }
            82 => { let a = s.idx(0); let b = s.idx(i); s.st[a] = s.st[b] / s.st[a]; }
            83 => { let v = s.pop(); let b = s.idx(i.saturating_sub(1)); s.st[b] = v / s.st[b]; }
            84 => { let t = s.idx(0); s.st[t] -= load_i(c, addr_or_reg, 4) as f64; }
            85 => { let t = s.idx(0); s.st[t] = (load_i(c, addr_or_reg, 4) as f64) - s.st[t]; }
            86 | 87 | 88 => {
                let a = s.st[s.idx(0)];
                let b = s.st[s.idx(i)];
                s.sw &= !0x4500;
                if a.is_nan() || b.is_nan() { s.sw |= 0x4500; }
                else if a < b { s.sw |= 0x0100; }
                else if a == b { s.sw |= 0x4000; }
                if op >= 87 { let _ = s.pop(); }
                if op == 88 { let _ = s.pop(); }
            }
            _ => {}
        }
    });
    (*c).error
}
