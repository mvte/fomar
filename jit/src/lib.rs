//! Clean-room `libmewjit.a` entrypoint: on-device x86-64 -> ARM64/x86-64 Cranelift JIT
//! for Win64 PE images (zero copyrighted game bytes).

pub mod arena;
pub mod cache;
pub mod cpu;
pub mod decoder;
pub mod lower;
pub mod lower_ext;
pub mod memory;
pub mod sha256;

use crate::arena::{CodeTable, WxArena};
use crate::cache::{DiskCache, FLAG_EH};
use crate::cpu::*;
use crate::decoder::MappedPe;
use core::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

static LOG_HOOK: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
const MAX_CODE_RANGES: usize = 16;
static CODE_LO: [AtomicU64; MAX_CODE_RANGES] = [const { AtomicU64::new(0) }; MAX_CODE_RANGES];
static CODE_HI: [AtomicU64; MAX_CODE_RANGES] = [const { AtomicU64::new(0) }; MAX_CODE_RANGES];
static CODE_RANGE_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline(always)]
pub(crate) fn is_guest_code_global(va: u64) -> bool {
    let n = CODE_RANGE_COUNT.load(Ordering::Acquire);
    let mut i = 0;
    while i < n {
        let lo = CODE_LO[i].load(Ordering::Relaxed);
        let hi = CODE_HI[i].load(Ordering::Relaxed);
        if va >= lo && va < hi {
            return true;
        }
        i += 1;
    }
    false
}

fn push_code_range(lo: u64, hi: u64, reset: bool) {
    if reset {
        CODE_LO[0].store(lo, Ordering::Relaxed);
        CODE_HI[0].store(hi, Ordering::Relaxed);
        CODE_RANGE_COUNT.store(1, Ordering::Release);
    } else {
        let idx = CODE_RANGE_COUNT.load(Ordering::Acquire);
        if idx < MAX_CODE_RANGES {
            CODE_LO[idx].store(lo, Ordering::Relaxed);
            CODE_HI[idx].store(hi, Ordering::Relaxed);
            CODE_RANGE_COUNT.store(idx + 1, Ordering::Release);
        }
    }
}

pub(crate) fn jit_log(msg: &str) {
    let h = LOG_HOOK.load(Ordering::Acquire);
    if !h.is_null() {
        if let Ok(cs) = std::ffi::CString::new(msg) {
            let log_fn: extern "C" fn(*const c_char) = unsafe { core::mem::transmute(h) };
            log_fn(cs.as_ptr());
            return;
        }
    }
    eprintln!("{msg}");
}

struct JitEngine {
    images: RwLock<Vec<MappedPe>>,
    skip_vas: RwLock<Vec<u64>>,
    nt_table: CodeTable,
    arena: WxArena,
    compile_lock: Mutex<()>,
    cache: RwLock<Option<DiskCache>>,
    compiled_count: AtomicU64,
    cache_loaded_count: AtomicU64,
}

impl JitEngine {
    fn new() -> Self {
        Self {
            images: RwLock::new(Vec::new()),
            skip_vas: RwLock::new(Vec::new()),
            nt_table: CodeTable::new(),
            arena: WxArena::new(),
            compile_lock: Mutex::new(()),
            cache: RwLock::new(None),
            compiled_count: AtomicU64::new(0),
            cache_loaded_count: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub(crate) fn nt_fast_lookup(&self, target: u64) -> Option<(SeNtFn64, bool)> {
        if let Some(hit) = self.nt_table.get_tagged(target) {
            return Some(hit);
        }
        self.find_or_compile(target)
    }

    fn find_or_compile(&self, target: u64) -> Option<(SeNtFn64, bool)> {
        if let Some(hit) = self.nt_table.get_tagged(target) {
            return Some(hit);
        }
        if let Ok(skips) = self.skip_vas.read() {
            if skips.contains(&target) {
                return None;
            }
        }

        let _guard = self.compile_lock.lock().unwrap();
        if let Some(hit) = self.nt_table.get_tagged(target) {
            return Some(hit);
        }

        let imgs = self.images.read().unwrap();
        let pe = imgs.iter().find(|p| p.contains_code(target))?;
        let has_eh = pe.is_eh_entry(target);

        let decoded = match decoder::decode_function(pe, target, 0) {
            Ok(d) => d,
            Err(e) => {
                jit_log(&format!("[jit] decode_err target=0x{target:x} err={e}"));
                return None;
            }
        };

        let compiled = match lower::compile_function(&decoded, 0, true) {
            Ok(c) => c,
            Err(e) => {
                jit_log(&format!("[jit] compile_err target=0x{target:x} err={e}"));
                return None;
            }
        };

        // Persist unpatched template bytes + relocs to on-device cache before patching.
        if let Ok(cache_guard) = self.cache.read() {
            if let Some(ref dc) = *cache_guard {
                let flags = if has_eh { FLAG_EH } else { 0 };
                dc.append(target, flags, &compiled);
            }
        }

        let mut patched = compiled.bytes;
        if let Err(e) = lower::patch_relocs(&mut patched, &compiled.relocs) {
            jit_log(&format!("[jit] reloc_err target=0x{target:x} err={e}"));
            return None;
        }

        // Concurrent-safe W^X emit: never toggles PROT_EXEC off any page with live code.
        let ptr = match self.arena.emit_live(&patched) {
            Ok(p) => p,
            Err(e) => {
                jit_log(&format!("[jit] arena_err target=0x{target:x} err={e}"));
                return None;
            }
        };

        let func: SeNtFn64 = unsafe { core::mem::transmute(ptr) };
        self.nt_table.insert_tagged(target, func, has_eh);
        let n = self.compiled_count.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || (n & (n - 1)) == 0 {
            jit_log(&format!(
                "[jit] compiled count={n} target=0x{target:x} insns={} bytes={} eh={}",
                decoded.instructions.len(),
                patched.len(),
                has_eh as u8
            ));
        }
        Some((func, has_eh))
    }
}

static ENGINE: OnceLock<JitEngine> = OnceLock::new();

fn engine() -> &'static JitEngine {
    ENGINE.get_or_init(JitEngine::new)
}

#[inline(always)]
pub(crate) fn nt_table_lookup_only(entry: u64) -> Option<(SeNtFn64, bool)> {
    engine().nt_table.get_tagged(entry)
}

#[inline(always)]
pub(crate) fn nt_fast_lookup_global(entry: u64) -> Option<(SeNtFn64, bool)> {
    engine().nt_fast_lookup(entry)
}

// ============================================================================
// Clean-room C ABI (`runtime/src/w64_jit.h`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn w64_jit_set_eh_hook(eh_call_fn: *mut c_void) {
    memory::EH_CALL_HOOK.store(eh_call_fn, Ordering::Release);
}

#[no_mangle]
pub unsafe extern "C" fn w64_jit_set_log_hook(log_fn: *mut c_void) {
    LOG_HOOK.store(log_fn, Ordering::Release);
}

/// Returns 1 if `target` lies within the same `.pdata` RUNTIME_FUNCTION range as `func_va`.
#[no_mangle]
pub extern "C" fn w64_jit_in_same_func(func_va: u64, target: u64) -> i32 {
    let eng = engine();
    let imgs = eng.images.read().unwrap();
    for pe in imgs.iter() {
        if let Some((lo, hi)) = pe.pdata_range_for(func_va) {
            return i32::from(target >= lo && target < hi);
        }
    }
    0
}

/// Execute a single compiled chunk at `target` without pushing a new EH frame.
#[no_mangle]
pub unsafe extern "C" fn w64_jit_step_raw(c: *mut SeCpu, target: u64) -> i32 {
    if c.is_null() {
        return SE_TARGET;
    }
    let eng = engine();
    let Some((func, _)) = eng.nt_fast_lookup(target) else {
        (*c).rip = target;
        (*c).error = SE_TARGET;
        return SE_TARGET;
    };
    func(c)
}

/// Exclude a guest VA from JIT compilation so calls route to the host runtime override table.
#[no_mangle]
pub unsafe extern "C" fn w64_jit_skip_va(va: u64) {
    let eng = engine();
    let mut skips = eng.skip_vas.write().unwrap();
    if !skips.contains(&va) {
        skips.push(va);
    }
}

#[no_mangle]
pub unsafe extern "C" fn ol_jit_init_elf(
    image_base: u64,
    image_bytes: *const u8,
    image_size: usize,
    code_lo: u64,
    code_hi: u64,
    func_ranges_lo_hi: *const u64,
    func_range_count: usize,
    cache_dir: *const c_char,
) -> i32 {
    if image_bytes.is_null() || image_size == 0 || code_lo >= code_hi {
        return -1;
    }
    let eng = engine();
    let mut ranges = Vec::with_capacity(func_range_count);
    if !func_ranges_lo_hi.is_null() && func_range_count > 0 {
        let raw = core::slice::from_raw_parts(func_ranges_lo_hi, func_range_count * 2);
        for pair in raw.chunks_exact(2) {
            ranges.push((pair[0], pair[1]));
        }
    }
    let pe = MappedPe::from_elf_memory(image_base, image_bytes, image_size, code_lo, code_hi, &ranges);
    // Hash only the executable .text range so cache key is fast and content-addressed.
    let hash_off = (code_lo.saturating_sub(image_base) as usize).min(image_size);
    let hash_len = ((code_hi - code_lo) as usize).min(image_size.saturating_sub(hash_off));
    let hash_slice = core::slice::from_raw_parts(image_bytes.add(hash_off), hash_len);
    let pe_sha16 = sha256::sha256_hex_prefix(hash_slice, 8);

    push_code_range(pe.code_lo, pe.code_hi, true);

    eng.nt_table.clear();
    let cache_dir_str = if !cache_dir.is_null() {
        CStr::from_ptr(cache_dir).to_str().unwrap_or("")
    } else {
        ""
    };
    let skips = eng.skip_vas.read().unwrap();
    let (dc, loaded) = DiskCache::open_and_load(
        cache_dir_str,
        &pe_sha16,
        hash_len as u64,
        &eng.arena,
        &eng.nt_table,
        &skips,
    );
    drop(skips);
    eng.cache_loaded_count.store(loaded as u64, Ordering::Relaxed);
    *eng.cache.write().unwrap() = dc;

    jit_log(&format!(
        "[jit] init elf base=0x{:x} size=0x{:x} code=0x{:x}..0x{:x} funcs={} cached={} sha16={}",
        pe.base,
        pe.size,
        pe.code_lo,
        pe.code_hi,
        pe.pdata.len(),
        loaded,
        pe_sha16
    ));
    let mut imgs = eng.images.write().unwrap();
    imgs.clear();
    imgs.push(pe);
    0
}

#[no_mangle]
pub unsafe extern "C" fn ol_jit_add_elf(
    image_base: u64,
    image_bytes: *const u8,
    image_size: usize,
    code_lo: u64,
    code_hi: u64,
    func_ranges_lo_hi: *const u64,
    func_range_count: usize,
) -> i32 {
    if image_bytes.is_null() || image_size == 0 || code_lo >= code_hi {
        return -1;
    }
    let eng = engine();
    let mut ranges = Vec::with_capacity(func_range_count);
    if !func_ranges_lo_hi.is_null() && func_range_count > 0 {
        let raw = core::slice::from_raw_parts(func_ranges_lo_hi, func_range_count * 2);
        for pair in raw.chunks_exact(2) {
            ranges.push((pair[0], pair[1]));
        }
    }
    let pe = MappedPe::from_elf_memory(image_base, image_bytes, image_size, code_lo, code_hi, &ranges);
    push_code_range(pe.code_lo, pe.code_hi, false);
    jit_log(&format!(
        "[jit] add elf base=0x{:x} size=0x{:x} code=0x{:x}..0x{:x} funcs={}",
        pe.base,
        pe.size,
        pe.code_lo,
        pe.code_hi,
        pe.pdata.len()
    ));
    eng.images.write().unwrap().push(pe);
    0
}

#[no_mangle]
pub unsafe extern "C" fn w64_jit_init(
    image_base: u64,
    image_bytes: *const u8,
    image_size: usize,
    cache_dir: *const c_char,
) -> i32 {
    if image_bytes.is_null() || image_size == 0 {
        return -1;
    }
    let eng = engine();
    let pe = MappedPe::from_memory(image_base, image_bytes, image_size);
    let pe_slice = core::slice::from_raw_parts(image_bytes, image_size);
    let pe_sha16 = sha256::sha256_hex_prefix(pe_slice, 8);

    eng.nt_table.clear();
    let cache_dir_str = if !cache_dir.is_null() {
        CStr::from_ptr(cache_dir).to_str().unwrap_or("")
    } else {
        ""
    };
    let skips = eng.skip_vas.read().unwrap();
    let (dc, loaded) = DiskCache::open_and_load(
        cache_dir_str,
        &pe_sha16,
        image_size as u64,
        &eng.arena,
        &eng.nt_table,
        &skips,
    );
    drop(skips);
    eng.cache_loaded_count.store(loaded as u64, Ordering::Relaxed);
    *eng.cache.write().unwrap() = dc;

    jit_log(&format!(
        "[jit] init base=0x{:x} size=0x{:x} code=0x{:x}..0x{:x} pdata={} eh={} cached={} sha16={}",
        pe.base,
        pe.size,
        pe.code_lo,
        pe.code_hi,
        pe.pdata.len(),
        pe.eh_funcs.len(),
        loaded,
        pe_sha16
    ));
    let mut imgs = eng.images.write().unwrap();
    imgs.clear();
    imgs.push(pe);
    0
}

#[no_mangle]
pub unsafe extern "C" fn w64_jit_add_image(
    image_base: u64,
    image_bytes: *const u8,
    image_size: usize,
) -> i32 {
    if image_bytes.is_null() || image_size == 0 {
        return -1;
    }
    let eng = engine();
    let pe = MappedPe::from_memory(image_base, image_bytes, image_size);
    eprintln!(
        "[jit] add_image base=0x{:x} size=0x{:x} code=0x{:x}..0x{:x} pdata={} eh={}",
        pe.base,
        pe.size,
        pe.code_lo,
        pe.code_hi,
        pe.pdata.len(),
        pe.eh_funcs.len()
    );
    eng.images.write().unwrap().push(pe);
    0
}

#[no_mangle]
pub unsafe extern "C" fn w64_jit_call(c: *mut SeCpu, mut target: u64) -> i32 {
    if c.is_null() {
        return SE_TARGET;
    }
    let eng = engine();
    loop {
        let Some((func, has_eh)) = eng.nt_fast_lookup(target) else {
            if let Some(disp) = (*c).dispatch {
                return disp(c, target);
            }
            (*c).rip = target;
            (*c).error = SE_TARGET;
            return SE_TARGET;
        };
        let rc = memory::invoke_jit(c, target, func, has_eh);
        if rc == SE_TAIL_PENDING && (*c).error == SE_OK {
            target = (*c).rip;
            continue;
        }
        return rc;
    }
}

/// Direct continuation entry (skips EH push since caller's landing pad is already active).
#[no_mangle]
pub unsafe extern "C" fn w64_jit_call_raw(c: *mut SeCpu, mut target: u64) -> i32 {
    if c.is_null() {
        return SE_TARGET;
    }
    let eng = engine();
    let Some((func, _)) = eng.nt_fast_lookup(target) else {
        (*c).rip = target;
        (*c).error = SE_TARGET;
        return SE_TARGET;
    };
    let mut rc = func(c);
    while rc == SE_TAIL_PENDING && (*c).error == SE_OK {
        target = (*c).rip;
        let Some((f2, eh2)) = eng.nt_fast_lookup(target) else {
            if let Some(disp) = (*c).dispatch {
                return disp(c, target);
            }
            (*c).rip = target;
            (*c).error = SE_TARGET;
            return SE_TARGET;
        };
        rc = memory::invoke_jit(c, target, f2, eh2);
    }
    rc
}

#[no_mangle]
pub extern "C" fn w64_jit_stats(compiled_out: *mut u64, cached_out: *mut u64) {
    let eng = engine();
    if !compiled_out.is_null() {
        unsafe { *compiled_out = eng.compiled_count.load(Ordering::Relaxed); }
    }
    if !cached_out.is_null() {
        unsafe { *cached_out = eng.cache_loaded_count.load(Ordering::Relaxed); }
    }
}
