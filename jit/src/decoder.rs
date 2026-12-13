//! PE64 `.pdata` unwind-range parser & `iced-x86` CFG function decoder.
//! Operates directly on the user's mapped PE image in RAM (zero game bytes in repo).

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

#[derive(Clone, Debug)]
pub struct MappedPe {
    pub base: u64,
    pub bytes: *const u8,
    pub size: usize,
    /// Sorted non-overlapping `(lo, hi)` `.pdata` RUNTIME_FUNCTION ranges (absolute VAs).
    pub pdata: Vec<(u64, u64)>,
    /// Function start VAs whose `.pdata` unwind info carries UNW_FLAG_EHANDLER or UNW_FLAG_UHANDLER.
    pub eh_funcs: HashSet<u64>,
    pub code_lo: u64,
    pub code_hi: u64,
}
unsafe impl Send for MappedPe {}
unsafe impl Sync for MappedPe {}

impl MappedPe {
    /// Construct from an already-mapped Linux ELF64 executable with explicit `.text` range
    /// and optional sorted `(lo, hi)` function boundaries parsed from `.symtab` / `.eh_frame`.
    pub unsafe fn from_elf_memory(
        base: u64,
        bytes: *const u8,
        size: usize,
        code_lo: u64,
        code_hi: u64,
        func_ranges: &[(u64, u64)],
    ) -> Self {
        let mut pdata = Vec::with_capacity(func_ranges.len());
        for &(lo, hi) in func_ranges {
            if lo < hi && lo >= code_lo && hi <= code_hi {
                pdata.push((lo, hi));
            }
        }
        pdata.sort_unstable_by_key(|&(lo, _)| lo);
        Self {
            base,
            bytes,
            size,
            pdata,
            eh_funcs: HashSet::new(),
            code_lo,
            code_hi,
        }
    }

    /// Parse PE64 headers directly from the mapped image in memory.
    pub unsafe fn from_memory(base: u64, bytes: *const u8, size: usize) -> Self {
        let mut pdata = Vec::new();
        let mut eh_funcs = HashSet::new();
        let mut code_lo = base.saturating_add(0x1000);
        let mut code_hi = base.saturating_add(size as u64);

        let slice = core::slice::from_raw_parts(bytes, size);
        if size >= 0x40 && &slice[0..2] == b"MZ" {
            let e_lfanew = u32::from_le_bytes(slice[0x3c..0x40].try_into().unwrap()) as usize;
            if e_lfanew + 24 + 240 <= size && &slice[e_lfanew..e_lfanew + 4] == b"PE\0\0" {
                let num_sec = u16::from_le_bytes(slice[e_lfanew + 6..e_lfanew + 8].try_into().unwrap()) as usize;
                let opt_size = u16::from_le_bytes(slice[e_lfanew + 20..e_lfanew + 22].try_into().unwrap()) as usize;
                let opt = e_lfanew + 24;
                let magic = u16::from_le_bytes(slice[opt..opt + 2].try_into().unwrap());
                if magic == 0x20b && opt + 112 + 32 <= size {
                    // DataDirectory[3] = Exception Directory (.pdata)
                    let dd_off = opt + 112 + 3 * 8;
                    let exc_rva = u32::from_le_bytes(slice[dd_off..dd_off + 4].try_into().unwrap()) as usize;
                    let exc_sz = u32::from_le_bytes(slice[dd_off + 4..dd_off + 8].try_into().unwrap()) as usize;
                    if exc_rva > 0 && exc_rva + exc_sz <= size {
                        let count = exc_sz / 12;
                        pdata.reserve(count);
                        for i in 0..count {
                            let off = exc_rva + i * 12;
                            let beg = u32::from_le_bytes(slice[off..off + 4].try_into().unwrap()) as u64;
                            let end = u32::from_le_bytes(slice[off + 4..off + 8].try_into().unwrap()) as u64;
                            let unw = u32::from_le_bytes(slice[off + 8..off + 12].try_into().unwrap()) as usize;
                            if beg < end && (end as usize) <= size {
                                pdata.push((base + beg, base + end));
                                if unw > 0 && unw < size {
                                    let flags = (slice[unw] >> 3) & 0x1f;
                                    if (flags & 0x03) != 0 {
                                        eh_funcs.insert(base + beg);
                                    }
                                }
                            }
                        }
                        pdata.sort_unstable_by_key(|&(lo, _)| lo);
                    }
                    // Find executable section bounds
                    let sec_off = opt + opt_size;
                    let mut min_x = u64::MAX;
                    let mut max_x = 0u64;
                    for s in 0..num_sec {
                        let o = sec_off + s * 40;
                        if o + 40 > size {
                            break;
                        }
                        let vsize = u32::from_le_bytes(slice[o + 8..o + 12].try_into().unwrap()) as u64;
                        let rva = u32::from_le_bytes(slice[o + 12..o + 16].try_into().unwrap()) as u64;
                        let chars = u32::from_le_bytes(slice[o + 36..o + 40].try_into().unwrap());
                        if (chars & 0x2000_0000) != 0 {
                            min_x = min_x.min(base + rva);
                            max_x = max_x.max(base + rva + vsize);
                        }
                    }
                    if min_x < max_x {
                        code_lo = min_x;
                        code_hi = max_x;
                    }
                }
            }
        }

        Self {
            base,
            bytes,
            size,
            pdata,
            eh_funcs,
            code_lo,
            code_hi,
        }
    }

    #[inline]
    pub fn contains_code(&self, va: u64) -> bool {
        va >= self.code_lo && va < self.code_hi
    }

    #[inline]
    pub fn is_eh_entry(&self, va: u64) -> bool {
        self.eh_funcs.contains(&va)
    }

    /// Return the `.pdata` `[lo, hi)` span containing `va`, if any.
    pub fn pdata_range_for(&self, va: u64) -> Option<(u64, u64)> {
        let idx = self.pdata.partition_point(|&(lo, _)| lo <= va);
        if idx == 0 {
            return None;
        }
        let (lo, hi) = self.pdata[idx - 1];
        if va >= lo && va < hi {
            Some((lo, hi))
        } else {
            None
        }
    }

    #[inline]
    pub fn slice_from(&self, va: u64, max_len: usize) -> Option<&[u8]> {
        if va < self.base {
            return None;
        }
        let off = (va - self.base) as usize;
        if off >= self.size {
            return None;
        }
        let avail = (self.size - off).min(max_len);
        Some(unsafe { core::slice::from_raw_parts(self.bytes.add(off), avail) })
    }
}

#[derive(Clone, Debug)]
pub struct JumpTableInfo {
    /// PC of the `movsxd dst, dword ptr [base + idx*4]` instruction where `base` & `idx` are captured.
    pub movsxd_pc: u64,
    /// Virtual address of the read-only jump table in `.rodata`.
    pub table_va: u64,
    /// True when `lea base, [rip+disp]` is in the same basic block (no runtime base check needed).
    pub same_block_lea: bool,
    /// Resolved in-function branch targets indexed by `0..targets.len()`.
    pub targets: Vec<u64>,
}

#[derive(Debug)]
pub struct DecodedFunction {
    pub entry: u64,
    pub code_lo: u64,
    pub code_hi: u64,
    pub bound_lo: u64,
    pub bound_hi: u64,
    pub instructions: BTreeMap<u64, Instruction>,
    /// Basic-block entry PCs (entry + all internal branch targets + post-branch fallthroughs).
    pub block_starts: BTreeSet<u64>,
    /// Resolved PIC switch jump tables keyed by the `jmp *reg` instruction PC.
    pub jump_tables: HashMap<u64, JumpTableInfo>,
}

#[inline]
fn reg64_canonical(r: Register) -> Option<Register> {
    use Register::*;
    Some(match r {
        RAX | EAX | AX | AL | AH => RAX,
        RCX | ECX | CX | CL | CH => RCX,
        RDX | EDX | DX | DL | DH => RDX,
        RBX | EBX | BX | BL | BH => RBX,
        RSP | ESP | SP | SPL => RSP,
        RBP | EBP | BP | BPL => RBP,
        RSI | ESI | SI | SIL => RSI,
        RDI | EDI | DI | DIL => RDI,
        R8 | R8D | R8W | R8L => R8,
        R9 | R9D | R9W | R9L => R9,
        R10 | R10D | R10W | R10L => R10,
        R11 | R11D | R11W | R11L => R11,
        R12 | R12D | R12W | R12L => R12,
        R13 | R13D | R13W | R13L => R13,
        R14 | R14D | R14W | R14L => R14,
        R15 | R15D | R15W | R15L => R15,
        _ => return Option::None,
    })
}

/// Check whether `ins` writes canonical 64-bit register `target`.
fn ins_writes_reg(ins: &Instruction, target: Register) -> bool {
    if ins.op_count() > 0 && ins.op0_kind() == OpKind::Register {
        if reg64_canonical(ins.op0_register()) == Some(target) {
            return !matches!(ins.mnemonic(), Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Push);
        }
    }
    if ins.op_count() > 1
        && ins.op1_kind() == OpKind::Register
        && matches!(ins.mnemonic(), Mnemonic::Xchg | Mnemonic::Xadd)
        && reg64_canonical(ins.op1_register()) == Some(target)
    {
        return true;
    }
    matches!(ins.mnemonic(), Mnemonic::Call) && matches!(
        target,
        Register::RAX | Register::RCX | Register::RDX | Register::RSI | Register::RDI
            | Register::R8 | Register::R9 | Register::R10 | Register::R11
    )
}

/// Scan raw bytes in `[bound_lo, bound_hi)` for RIP-relative `lea reg, [rip+disp32]`
/// instructions pointing into `[pe.base, pe.code_lo)` (`.rodata` jump-table boundaries).
fn scan_rodata_lea_targets(pe: &MappedPe, bound_lo: u64, bound_hi: u64) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    let len = (bound_hi.saturating_sub(bound_lo)) as usize;
    let Some(bytes) = pe.slice_from(bound_lo, len) else {
        return out;
    };
    let mut i = 0usize;
    while i + 7 <= bytes.len() {
        let rex = bytes[i];
        if (rex == 0x48 || rex == 0x4c) && bytes[i + 1] == 0x8d && (bytes[i + 2] & 0xc7) == 0x05 {
            let disp = i32::from_le_bytes(bytes[i + 3..i + 7].try_into().unwrap()) as i64;
            let tgt = bound_lo.wrapping_add((i + 7) as u64).wrapping_add(disp as u64);
            if tgt >= pe.base && tgt < pe.code_lo && (tgt & 3) == 0 {
                out.insert(tgt);
            }
        }
        i += 1;
    }
    out
}

/// Attempt to recognize an LLVM/GCC x86-64 PIC jump table ending at `jmp *reg`:
///   [lea base, [rip+disp]]          (in this block or uniquely hoisted in function)
///   movsxd dst, dword ptr [base + idx*4]
///   add dst, base
///   ... (non-clobbering moves)
///   jmp *dst
fn try_match_pic_jump_table(
    pe: &MappedPe,
    blk_insns: &[(u64, Instruction)],
    rodata_leas_by_reg: &HashMap<Register, BTreeSet<u64>>,
    all_rodata_leas: &BTreeSet<u64>,
    bound_lo: u64,
    bound_hi: u64,
) -> Option<JumpTableInfo> {
    let &(_jmp_pc, jmp_ins) = blk_insns.last()?;
    if jmp_ins.mnemonic() != Mnemonic::Jmp || jmp_ins.op0_kind() != OpKind::Register {
        return None;
    }
    let jmp_reg = reg64_canonical(jmp_ins.op0_register())?;

    // 1. Find `add jmp_reg, base_reg` walking backwards in this block.
    let mut add_pos = None;
    let mut base_reg = Register::None;
    for i in (0..blk_insns.len() - 1).rev() {
        let ins = &blk_insns[i].1;
        if ins.mnemonic() == Mnemonic::Add
            && ins.op_count() == 2
            && ins.op0_kind() == OpKind::Register
            && ins.op1_kind() == OpKind::Register
            && reg64_canonical(ins.op0_register()) == Some(jmp_reg)
        {
            base_reg = reg64_canonical(ins.op1_register())?;
            if base_reg != jmp_reg {
                add_pos = Some(i);
            }
            break;
        }
        if ins_writes_reg(ins, jmp_reg) {
            return None;
        }
    }
    let add_idx = add_pos?;

    // 2. Find `movsxd jmp_reg, dword ptr [base_reg + idx_reg*4]` before `add`.
    let mut movsxd_pos = None;
    let mut idx_reg = Register::None;
    for i in (0..add_idx).rev() {
        let ins = &blk_insns[i].1;
        if ins.mnemonic() == Mnemonic::Movsxd
            && ins.op0_kind() == OpKind::Register
            && ins.op1_kind() == OpKind::Memory
            && reg64_canonical(ins.op0_register()) == Some(jmp_reg)
            && ins.memory_index_scale() == 4
            && ins.memory_displacement64() == 0
            && reg64_canonical(ins.memory_base()) == Some(base_reg)
        {
            if let Some(ir) = reg64_canonical(ins.memory_index()) {
                if ir != base_reg {
                    idx_reg = ir;
                    movsxd_pos = Some(i);
                }
            }
            break;
        }
        if ins_writes_reg(ins, jmp_reg) || ins_writes_reg(ins, base_reg) {
            return None;
        }
    }
    let movsxd_i = movsxd_pos?;
    let movsxd_pc = blk_insns[movsxd_i].0;

    // 3. Find `lea base_reg, [rip + disp]` (in same block, or uniquely hoisted to `.rodata`).
    let mut table_va = None;
    let mut same_block_lea = false;
    let mut max_entries: usize = 512;

    for i in (0..movsxd_i).rev() {
        let ins = &blk_insns[i].1;
        if table_va.is_none() {
            if ins.mnemonic() == Mnemonic::Lea
                && ins.op0_kind() == OpKind::Register
                && reg64_canonical(ins.op0_register()) == Some(base_reg)
                && ins.memory_base() == Register::RIP
            {
                let va = ins.memory_displacement64();
                if va >= pe.base && va < pe.code_lo {
                    table_va = Some(va);
                    same_block_lea = true;
                }
            } else if ins_writes_reg(ins, base_reg) {
                return None;
            }
        }
        // Optional tight upper-bound hint from `and idx, mask` or `cmp idx, N` in the same block.
        if ins.op_count() >= 2 && ins.op0_kind() == OpKind::Register && reg64_canonical(ins.op0_register()) == Some(idx_reg) {
            match ins.mnemonic() {
                Mnemonic::And if matches!(ins.op1_kind(), OpKind::Immediate8 | OpKind::Immediate8to32 | OpKind::Immediate8to64 | OpKind::Immediate32 | OpKind::Immediate32to64) => {
                    let mask = ins.immediate(1);
                    if mask < 512 && ((mask + 1) & mask) == 0 {
                        max_entries = max_entries.min((mask + 1) as usize);
                    }
                }
                Mnemonic::Cmp if matches!(ins.op1_kind(), OpKind::Immediate8 | OpKind::Immediate8to32 | OpKind::Immediate8to64 | OpKind::Immediate32 | OpKind::Immediate32to64) => {
                    let lim = ins.immediate(1);
                    if lim < 512 {
                        max_entries = max_entries.min((lim + 1) as usize);
                    }
                }
                _ => {}
            }
        }
    }

    if table_va.is_none() {
        if let Some(cands) = rodata_leas_by_reg.get(&base_reg) {
            if cands.len() == 1 {
                table_va = cands.iter().next().copied();
                same_block_lea = false;
            }
        }
    }
    let table_va = table_va?;

    // Cap table length at the next `.rodata` LEA target referenced by this function
    // so adjacent jump tables in `.rodata` never bleed into each other.
    if let Some(&next_lea) = all_rodata_leas.range((table_va + 4)..).next() {
        let gap_entries = ((next_lea - table_va) / 4) as usize;
        if gap_entries > 0 {
            max_entries = max_entries.min(gap_entries);
        }
    }

    // Read consecutive signed 32-bit offsets from `.rodata`.
    let raw = pe.slice_from(table_va, max_entries * 4)?;
    let n_avail = raw.len() / 4;
    let mut targets = Vec::new();
    for i in 0..n_avail {
        let off = i32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()) as i64;
        let tgt = table_va.wrapping_add(off as u64);
        if tgt < bound_lo || tgt >= bound_hi {
            break;
        }
        // Quick sanity check: target must decode a valid x86-64 instruction (not int3/invalid).
        let Some(tbytes) = pe.slice_from(tgt, 15) else {
            break;
        };
        let mut tdec = Decoder::with_ip(64, tbytes, tgt, DecoderOptions::NONE);
        let tins = tdec.decode();
        if tins.is_invalid() || tins.len() == 0 || tins.mnemonic() == Mnemonic::Int3 {
            break;
        }
        targets.push(tgt);
    }

    if targets.len() < 2 {
        return None;
    }

    Some(JumpTableInfo {
        movsxd_pc,
        table_va,
        same_block_lea,
        targets,
    })
}

/// Decode a bounded CFG starting at `entry` using `iced-x86`.
pub fn decode_function(pe: &MappedPe, entry: u64, stop_pc: u64) -> Result<DecodedFunction, String> {
    if !pe.contains_code(entry) {
        return Err(format!("entry 0x{entry:x} outside code range 0x{:x}..0x{:x}", pe.code_lo, pe.code_hi));
    }

    // Use `.pdata` / `.eh_frame` range if available; otherwise a bounded 64 KiB leaf window.
    let (bound_lo, bound_hi) = if let Some((lo, hi)) = pe.pdata_range_for(entry) {
        (lo, hi.min(pe.code_hi))
    } else {
        (entry, entry.saturating_add(65536).min(pe.code_hi))
    };

    // Allow large functions (e.g. GML VM/deserializer/decompressor switch functions up to ~44 KB)
    // to compile as a single cohesive unit instead of duplicating into dozens of 1024-insn chunks.
    const CHUNK_INSNS: usize = 8192;
    let mut instructions: BTreeMap<u64, Instruction> = BTreeMap::new();
    let mut block_starts: BTreeSet<u64> = BTreeSet::new();
    let mut jump_tables: HashMap<u64, JumpTableInfo> = HashMap::new();
    let mut queue: VecDeque<u64> = VecDeque::new();

    // Track `.rodata` `lea reg, [rip+disp]` across decoded blocks for hoisted jump-table bases.
    let mut rodata_leas_by_reg: HashMap<Register, BTreeSet<u64>> = HashMap::new();
    let all_rodata_leas = if bound_hi > bound_lo && (bound_hi - bound_lo) <= 131072 {
        scan_rodata_lea_targets(pe, bound_lo, bound_hi)
    } else {
        BTreeSet::new()
    };
    let mut pending_ind_blocks: Vec<Vec<(u64, Instruction)>> = Vec::new();

    block_starts.insert(entry);
    queue.push_back(entry);

    'outer: while let Some(mut pc) = queue.pop_front() {
        let mut blk_insns: Vec<(u64, Instruction)> = Vec::new();
        while !instructions.contains_key(&pc) {
            if pc < bound_lo || pc >= bound_hi {
                break;
            }
            if instructions.len() >= CHUNK_INSNS {
                break 'outer;
            }
            let Some(bytes) = pe.slice_from(pc, 15) else {
                break;
            };
            let mut dec = Decoder::with_ip(64, bytes, pc, DecoderOptions::NONE);
            let ins = dec.decode();
            if ins.is_invalid() || ins.len() == 0 {
                break;
            }
            let next_pc = ins.next_ip();
            instructions.insert(pc, ins);
            blk_insns.push((pc, ins));

            if ins.mnemonic() == Mnemonic::Lea
                && ins.op0_kind() == OpKind::Register
                && ins.memory_base() == Register::RIP
            {
                let va = ins.memory_displacement64();
                if va >= pe.base && va < pe.code_lo {
                    if let Some(r64) = reg64_canonical(ins.op0_register()) {
                        rodata_leas_by_reg.entry(r64).or_default().insert(va);
                    }
                }
            }

            // Cold-prefix checkpoint terminates this block explicitly.
            if stop_pc != 0 && pc == stop_pc {
                break;
            }

            match ins.flow_control() {
                FlowControl::Next => {
                    pc = next_pc;
                }
                FlowControl::UnconditionalBranch => {
                    if ins.op_count() == 1
                        && matches!(ins.op0_kind(), OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16)
                    {
                        let target = ins.near_branch_target();
                        if target >= bound_lo && target < bound_hi {
                            block_starts.insert(target);
                            if !instructions.contains_key(&target) {
                                queue.push_back(target);
                            }
                        }
                    }
                    break;
                }
                FlowControl::ConditionalBranch => {
                    let target = ins.near_branch_target();
                    if target >= bound_lo && target < bound_hi {
                        block_starts.insert(target);
                        if !instructions.contains_key(&target) {
                            queue.push_back(target);
                        }
                    }
                    if next_pc >= bound_lo && next_pc < bound_hi {
                        block_starts.insert(next_pc);
                        if !instructions.contains_key(&next_pc) {
                            queue.push_back(next_pc);
                        }
                    }
                    break;
                }
                FlowControl::Call | FlowControl::IndirectCall => {
                    // Calls return to next_pc (unless the callee doesn't return; safe to decode fallthrough).
                    if next_pc >= bound_lo && next_pc < bound_hi {
                        block_starts.insert(next_pc);
                        pc = next_pc;
                    } else {
                        break;
                    }
                }
                FlowControl::Interrupt => {
                    // Always stop decoding at `int3` (0xCC) / `ud2` / traps so inline
                    // jump tables or cold padding after noreturn traps are never decoded.
                    break;
                }
                FlowControl::IndirectBranch => {
                    if stop_pc == 0 && ins.mnemonic() == Mnemonic::Jmp && ins.op0_kind() == OpKind::Register {
                        if let Some(jt) = try_match_pic_jump_table(
                            pe,
                            &blk_insns,
                            &rodata_leas_by_reg,
                            &all_rodata_leas,
                            bound_lo,
                            bound_hi,
                        ) {
                            for &t in &jt.targets {
                                block_starts.insert(t);
                                if !instructions.contains_key(&t) {
                                    queue.push_back(t);
                                }
                            }
                            jump_tables.insert(pc, jt);
                        } else {
                            // Retry once more after other blocks reveal hoisted `.rodata` LEAs.
                            pending_ind_blocks.push(blk_insns);
                        }
                    }
                    break;
                }
                FlowControl::Return | FlowControl::Exception => {
                    break;
                }
                FlowControl::XbeginXabortXend => {
                    pc = next_pc;
                }
            }
        }

        // Retry deferred indirect-branch blocks once the main BFS queue drains.
        if queue.is_empty() && !pending_ind_blocks.is_empty() && instructions.len() < CHUNK_INSNS {
            let deferred = core::mem::take(&mut pending_ind_blocks);
            for dblk in deferred {
                let jmp_pc = dblk.last().map(|x| x.0).unwrap_or(0);
                if jump_tables.contains_key(&jmp_pc) {
                    continue;
                }
                if let Some(jt) = try_match_pic_jump_table(
                    pe,
                    &dblk,
                    &rodata_leas_by_reg,
                    &all_rodata_leas,
                    bound_lo,
                    bound_hi,
                ) {
                    for &t in &jt.targets {
                        block_starts.insert(t);
                        if !instructions.contains_key(&t) {
                            queue.push_back(t);
                        }
                    }
                    jump_tables.insert(jmp_pc, jt);
                }
            }
        }
    }

    // Filter out any jump-table target that wasn't decoded (e.g. CHUNK_INSNS reached) —
    // leave the table intact so `lower.rs` routes any undecoded arm to `emit_tail`.
    if !instructions.contains_key(&entry) {
        return Err(format!("failed to decode entry instruction at 0x{entry:x}"));
    }

    Ok(DecodedFunction {
        entry,
        code_lo: pe.code_lo,
        code_hi: pe.code_hi,
        bound_lo,
        bound_hi,
        instructions,
        block_starts,
        jump_tables,
    })
}
