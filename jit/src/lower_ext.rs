#![allow(deprecated)]
//! Extended post-prefix x86-64 instruction lowering (SSE/SSE2/SSSE3/SSE4.1 packed FP & int,
//! double-precision shifts, rotate-through-carry, string ops, flag ops, x87 fallback).

use crate::lower::{mf_trusted, xmm_index, Lowerer};
use crate::memory::HelperId;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{InstBuilder, MachMemFlags, Value};
use iced_x86::{Instruction, Mnemonic, OpKind, Register};

impl<'a, 'b> Lowerer<'a, 'b> {
    /// Load a 128-bit XMM operand into two `i64` values `(lo, hi)`.
    pub(crate) fn load_xmm_pair(&mut self, ins: &Instruction, op: u32) -> (Value, Value) {
        let mf = mf_trusted();
        if ins.op_kind(op) == OpKind::Register {
            let off = Self::xmm_offset(xmm_index(ins.op_register(op)).unwrap());
            (
                self.b.ins().load(types::I64, mf, self.cpu, off),
                self.b.ins().load(types::I64, mf, self.cpu, off + 8),
            )
        } else {
            let a = self.effective_addr(ins);
            let a8 = self.b.ins().iadd_imm(a, 8);
            (self.mem_load(a, 8), self.mem_load(a8, 8))
        }
    }

    /// Load a 128-bit XMM operand into 4 `f32` lanes.
    fn load_xmm_f32x4(&mut self, ins: &Instruction, op: u32) -> [Value; 4] {
        let mf = mf_trusted();
        if ins.op_kind(op) == OpKind::Register {
            let off = Self::xmm_offset(xmm_index(ins.op_register(op)).unwrap());
            core::array::from_fn(|i| self.b.ins().load(types::F32, mf, self.cpu, off + (i as i32) * 4))
        } else {
            let a = self.effective_addr(ins);
            core::array::from_fn(|i| {
                let la = if i == 0 { a } else { self.b.ins().iadd_imm(a, (i * 4) as i64) };
                let raw = self.mem_load(la, 4);
                let r32 = self.b.ins().ireduce(types::I32, raw);
                self.b.ins().bitcast(types::F32, MachMemFlags::new(), r32)
            })
        }
    }

    /// Load a 128-bit XMM operand into 2 `f64` lanes.
    fn load_xmm_f64x2(&mut self, ins: &Instruction, op: u32) -> [Value; 2] {
        let mf = mf_trusted();
        if ins.op_kind(op) == OpKind::Register {
            let off = Self::xmm_offset(xmm_index(ins.op_register(op)).unwrap());
            [
                self.b.ins().load(types::F64, mf, self.cpu, off),
                self.b.ins().load(types::F64, mf, self.cpu, off + 8),
            ]
        } else {
            let a = self.effective_addr(ins);
            let a8 = self.b.ins().iadd_imm(a, 8);
            let r0 = self.mem_load(a, 8);
            let r1 = self.mem_load(a8, 8);
            [
                self.b.ins().bitcast(types::F64, MachMemFlags::new(), r0),
                self.b.ins().bitcast(types::F64, MachMemFlags::new(), r1),
            ]
        }
    }

    /// Load an integer lane vector of `lanes` elements of `lane_sz` bytes (`1, 2, 4, 8`) from `op`.
    fn load_xmm_lanes(&mut self, ins: &Instruction, op: u32, lane_ty: types::Type, lane_sz: i32, lanes: usize) -> Vec<Value> {
        let mf = mf_trusted();
        if ins.op_kind(op) == OpKind::Register {
            let off = Self::xmm_offset(xmm_index(ins.op_register(op)).unwrap());
            (0..lanes)
                .map(|i| self.b.ins().load(lane_ty, mf, self.cpu, off + (i as i32) * lane_sz))
                .collect()
        } else {
            let a = self.effective_addr(ins);
            (0..lanes)
                .map(|i| {
                    let la = if i == 0 { a } else { self.b.ins().iadd_imm(a, (i as i64) * (lane_sz as i64)) };
                    let raw = self.mem_load(la, lane_sz as u32);
                    if lane_ty == types::I64 { raw } else { self.b.ins().ireduce(lane_ty, raw) }
                })
                .collect()
        }
    }

    /// Emit x86 `minss/minps/minsd/minpd` or `max*` semantics:
    /// On x86, `min(a, b)` returns `a < b ? a : b` (so NaN or signed-zero selects `b`, exact x86 rule!).
    fn emit_x86_fminmax(&mut self, a: Value, b: Value, is_max: bool) -> Value {
        let cc = if is_max { FloatCC::GreaterThan } else { FloatCC::LessThan };
        let cmp = self.b.ins().fcmp(cc, a, b);
        self.b.ins().select(cmp, a, b)
    }

    /// Emit x86 SSE/SSE2 `cmpps/cmppd/cmpss/cmpsd` predicate (imm8 & 7), returning all-1s or 0s mask.
    fn emit_x86_fcmp_mask(&mut self, a: Value, b: Value, pred: u8, mask_ty: types::Type) -> Value {
        let cc = match pred & 7 {
            0 => FloatCC::Equal,
            1 => FloatCC::LessThan,
            2 => FloatCC::LessThanOrEqual,
            3 => FloatCC::Unordered,
            4 => FloatCC::NotEqual,
            5 => FloatCC::UnorderedOrGreaterThanOrEqual,
            6 => FloatCC::UnorderedOrGreaterThan,
            _ => FloatCC::Ordered,
        };
        let cond = self.b.ins().fcmp(cc, a, b);
        let all1 = self.b.ins().iconst(mask_ty, -1);
        let zero = self.b.ins().iconst(mask_ty, 0);
        self.b.ins().select(cond, all1, zero)
    }

    /// Emit rounding (`roundss`/`roundsd`/`roundps`/`roundpd`) for imm8[1:0].
    fn emit_x86_fround(&mut self, v: Value, imm: u8) -> Value {
        match imm & 3 {
            0 => self.b.ins().nearest(v),
            1 => self.b.ins().floor(v),
            2 => self.b.ins().ceil(v),
            _ => self.b.ins().trunc(v),
        }
    }

    /// Lower extended post-prefix instructions.
    /// Returns `Ok(Some(terminated))` if handled, `Ok(None)` if not recognized.
    pub(crate) fn lower_ext_insn(&mut self, ins: &Instruction) -> Result<Option<bool>, String> {
        let m = ins.mnemonic();
        let pc = ins.ip();
        let next_pc = ins.next_ip();
        let mf = mf_trusted();

        match m {
            // ----------------------------------------------------------------
            // Flag / control / misc instructions
            // ----------------------------------------------------------------
            Mnemonic::Clc => {
                let z = self.b.ins().iconst(types::I8, 0);
                self.b.def_var(self.cf, z);
                return Ok(Some(false));
            }
            Mnemonic::Stc => {
                let o = self.b.ins().iconst(types::I8, 1);
                self.b.def_var(self.cf, o);
                return Ok(Some(false));
            }
            Mnemonic::Cmc => {
                let c = self.b.use_var(self.cf);
                let nc = self.b.ins().bxor_imm(c, 1);
                self.b.def_var(self.cf, nc);
                return Ok(Some(false));
            }
            Mnemonic::Lahf => {
                // AH <- SF:ZF:0:AF:0:PF:1:CF
                let mut ah = self.b.ins().iconst(types::I64, 2);
                for (var, sh) in [(self.cf, 0i64), (self.pf, 2), (self.af, 4), (self.zf, 6), (self.sf, 7)] {
                    let b = self.b.use_var(var);
                    let e = self.b.ins().uextend(types::I64, b);
                    let s = if sh == 0 { e } else { self.b.ins().ishl_imm(e, sh) };
                    ah = self.b.ins().bor(ah, s);
                }
                self.write_gpr(Register::AH, ah);
                return Ok(Some(false));
            }
            Mnemonic::Sahf => {
                let ah = self.read_gpr(Register::AH);
                for (var, mask) in [(self.cf, 1i64), (self.pf, 4), (self.af, 16), (self.zf, 64), (self.sf, 128)] {
                    let m_v = self.and_imm(ah, mask as u64);
                    let bit = self.b.ins().icmp_imm(IntCC::NotEqual, m_v, 0);
                    self.b.def_var(var, bit);
                }
                return Ok(Some(false));
            }
            Mnemonic::Leave => {
                let rbp = self.b.use_var(self.regs[5]);
                let new_rbp = self.mem_load(rbp, 8);
                let new_rsp = self.b.ins().iadd_imm(rbp, 8);
                self.b.def_var(self.regs[5], new_rbp);
                self.b.def_var(self.regs[4], new_rsp);
                return Ok(Some(false));
            }
            Mnemonic::Xlatb => {
                let rbx = self.b.use_var(self.regs[3]);
                let al = self.read_gpr(Register::AL);
                let addr = self.b.ins().iadd(rbx, al);
                let v = self.mem_load(addr, 1);
                self.write_gpr(Register::AL, v);
                return Ok(Some(false));
            }
            Mnemonic::Jrcxz | Mnemonic::Jecxz => {
                let target = ins.near_branch_target();
                let rcx = if m == Mnemonic::Jecxz {
                    self.read_gpr(Register::ECX)
                } else {
                    self.b.use_var(self.regs[1])
                };
                let taken = self.b.ins().icmp_imm(IntCC::Equal, rcx, 0);
                self.emit_cond_branch(taken, target, next_pc, pc);
                return Ok(Some(true));
            }
            Mnemonic::Loop | Mnemonic::Loope | Mnemonic::Loopne => {
                let target = ins.near_branch_target();
                let rcx = self.b.use_var(self.regs[1]);
                let nrcx = self.b.ins().iadd_imm(rcx, -1);
                self.b.def_var(self.regs[1], nrcx);
                let nz = self.b.ins().icmp_imm(IntCC::NotEqual, nrcx, 0);
                let taken = match m {
                    Mnemonic::Loop => nz,
                    Mnemonic::Loope => {
                        let z = self.b.use_var(self.zf);
                        self.b.ins().band(nz, z)
                    }
                    Mnemonic::Loopne => {
                        let z = self.b.use_var(self.zf);
                        let z0 = self.b.ins().icmp_imm(IntCC::Equal, z, 0);
                        self.b.ins().band(nz, z0)
                    }
                    _ => unreachable!(),
                };
                self.emit_cond_branch(taken, target, next_pc, pc);
                return Ok(Some(true));
            }
            Mnemonic::Wait | Mnemonic::Clflush | Mnemonic::Clflushopt
            | Mnemonic::Bndstx | Mnemonic::Bndldx | Mnemonic::Bndmov
            | Mnemonic::Bndmk | Mnemonic::Bndcl | Mnemonic::Bndcu | Mnemonic::Bndcn => {
                return Ok(Some(false));
            }
            Mnemonic::Fxsave | Mnemonic::Xsave => {
                // Save MXCSR and XMM0..15 in standard 512-byte FXSAVE layout.
                let base = self.effective_addr(ins);
                let mx = self.b.ins().load(types::I32, mf, self.cpu, 500);
                let mx64 = self.b.ins().uextend(types::I64, mx);
                let a24 = self.b.ins().iadd_imm(base, 24);
                self.mem_store(a24, mx64, 4);
                for i in 0..16i64 {
                    let xoff = Self::xmm_offset(i as usize);
                    let lo = self.b.ins().load(types::I64, mf, self.cpu, xoff);
                    let hi = self.b.ins().load(types::I64, mf, self.cpu, xoff + 8);
                    let a0 = self.b.ins().iadd_imm(base, 160 + i * 16);
                    let a8 = self.b.ins().iadd_imm(base, 168 + i * 16);
                    self.mem_store(a0, lo, 8);
                    self.mem_store(a8, hi, 8);
                }
                return Ok(Some(false));
            }
            Mnemonic::Fxrstor | Mnemonic::Xrstor => {
                let base = self.effective_addr(ins);
                let a24 = self.b.ins().iadd_imm(base, 24);
                let mx64 = self.mem_load(a24, 4);
                let mx32 = self.b.ins().ireduce(types::I32, mx64);
                self.b.ins().store(mf, mx32, self.cpu, 500);
                for i in 0..16i64 {
                    let xoff = Self::xmm_offset(i as usize);
                    let a0 = self.b.ins().iadd_imm(base, 160 + i * 16);
                    let a8 = self.b.ins().iadd_imm(base, 168 + i * 16);
                    let lo = self.mem_load(a0, 8);
                    let hi = self.mem_load(a8, 8);
                    self.b.ins().store(mf, lo, self.cpu, xoff);
                    self.b.ins().store(mf, hi, self.cpu, xoff + 8);
                }
                return Ok(Some(false));
            }

            // ----------------------------------------------------------------
            // Double-precision shifts (SHLD / SHRD) & Rotate-through-carry (RCL / RCR)
            // ----------------------------------------------------------------
            Mnemonic::Shld | Mnemonic::Shrd => {
                let w = self.op_size(ins, 0);
                let bits = (w * 8) as i64;
                let mask_c = if w == 8 { 63u64 } else { 31u64 };
                let dst_raw = self.read_op(ins, 0, w);
                let dst = self.mask_width(dst_raw, w);
                let src_raw = self.read_op(ins, 1, w);
                let src = self.mask_width(src_raw, w);
                let cnt_raw = if ins.op_kind(2) == OpKind::Immediate8 {
                    self.b.ins().iconst(types::I64, ins.immediate8() as i64)
                } else {
                    self.read_gpr(Register::CL)
                };
                let cnt = self.and_imm(cnt_raw, mask_c);
                let cnt_eff = if w == 2 {
                    // For 16-bit, count mod 32; keep simple & sound for cnt < 16
                    self.and_imm(cnt, 15)
                } else {
                    cnt
                };
                let bits_v = self.b.ins().iconst(types::I64, bits);
                let inv = self.b.ins().isub(bits_v, cnt_eff);
                let res_raw = if m == Mnemonic::Shld {
                    let lo = self.b.ins().ishl(dst, cnt_eff);
                    let hi = self.b.ins().ushr(src, inv);
                    let comb = self.b.ins().bor(lo, hi);
                    self.mask_width(comb, w)
                } else {
                    let lo = self.b.ins().ushr(dst, cnt_eff);
                    let hi = self.b.ins().ishl(src, inv);
                    let comb = self.b.ins().bor(lo, hi);
                    self.mask_width(comb, w)
                };
                let is_zero = self.b.ins().icmp_imm(IntCC::Equal, cnt_eff, 0);
                let final_res = self.b.ins().select(is_zero, dst, res_raw);
                self.write_op(ins, 0, final_res, w);
                // Update ZF/SF/PF/CF when count != 0
                let old_cf = self.b.use_var(self.cf);
                let new_cf64 = if m == Mnemonic::Shld {
                    let s = self.b.ins().ushr(dst, inv);
                    self.and_imm(s, 1)
                } else {
                    let cm1 = self.b.ins().iadd_imm(cnt_eff, -1);
                    let s = self.b.ins().ushr(dst, cm1);
                    self.and_imm(s, 1)
                };
                let new_cf = self.b.ins().ireduce(types::I8, new_cf64);
                let cf_v = self.b.ins().select(is_zero, old_cf, new_cf);
                self.b.def_var(self.cf, cf_v);
                let zf_new = self.b.ins().icmp_imm(IntCC::Equal, final_res, 0);
                let old_zf = self.b.use_var(self.zf);
                let zf_v = self.b.ins().select(is_zero, old_zf, zf_new);
                self.b.def_var(self.zf, zf_v);
                let sb = self.b.ins().ushr_imm(final_res, bits - 1);
                let sf_new = self.b.ins().ireduce(types::I8, sb);
                let old_sf = self.b.use_var(self.sf);
                let sf_v = self.b.ins().select(is_zero, old_sf, sf_new);
                self.b.def_var(self.sf, sf_v);
                return Ok(Some(false));
            }
            Mnemonic::Rcl | Mnemonic::Rcr => {
                // Rotate through carry (width 1/2/4/8): exact for count 1..bits.
                let w = self.op_size(ins, 0);
                let bits = (w * 8) as i64;
                let a_raw = self.read_op(ins, 0, w);
                let a = self.mask_width(a_raw, w);
                let cnt_raw = if ins.op_count() == 1 {
                    self.b.ins().iconst(types::I64, 1)
                } else if ins.op_kind(1) == OpKind::Immediate8 {
                    self.b.ins().iconst(types::I64, ins.immediate8() as i64)
                } else {
                    self.read_gpr(Register::CL)
                };
                let mask_c = if w == 8 { 63u64 } else { 31u64 };
                let cnt = self.and_imm(cnt_raw, mask_c);
                let modulus = self.b.ins().iconst(types::I64, bits + 1);
                let c_mod = self.b.ins().urem(cnt, modulus);
                let is_zero = self.b.ins().icmp_imm(IntCC::Equal, c_mod, 0);
                let old_cf = self.b.use_var(self.cf);
                let cf64 = self.b.ins().uextend(types::I64, old_cf);

                let (res, new_cf) = if m == Mnemonic::Rcl {
                    let shl_part = self.b.ins().ishl(a, c_mod);
                    let cf_pos = self.b.ins().iadd_imm(c_mod, -1);
                    let cf_part = self.b.ins().ishl(cf64, cf_pos);
                    let inv = self.b.ins().isub(modulus, c_mod);
                    let wrap_part = self.b.ins().ushr(a, inv);
                    let c1 = self.b.ins().bor(shl_part, cf_part);
                    let comb = self.b.ins().bor(c1, wrap_part);
                    let r = self.mask_width(comb, w);
                    let bits_v = self.b.ins().iconst(types::I64, bits);
                    let cf_sh = self.b.ins().isub(bits_v, c_mod);
                    let cf_bit = self.b.ins().ushr(a, cf_sh);
                    let cf_bit1 = self.and_imm(cf_bit, 1);
                    (r, self.b.ins().ireduce(types::I8, cf_bit1))
                } else {
                    let shr_part = self.b.ins().ushr(a, c_mod);
                    let bits_v = self.b.ins().iconst(types::I64, bits);
                    let cf_pos = self.b.ins().isub(bits_v, c_mod);
                    let cf_part = self.b.ins().ishl(cf64, cf_pos);
                    let inv = self.b.ins().isub(modulus, c_mod);
                    let wrap_part = self.b.ins().ishl(a, inv);
                    let c1 = self.b.ins().bor(shr_part, cf_part);
                    let comb = self.b.ins().bor(c1, wrap_part);
                    let r = self.mask_width(comb, w);
                    let cf_sh = self.b.ins().iadd_imm(c_mod, -1);
                    let cf_bit = self.b.ins().ushr(a, cf_sh);
                    let cf_bit1 = self.and_imm(cf_bit, 1);
                    (r, self.b.ins().ireduce(types::I8, cf_bit1))
                };
                let final_r = self.b.ins().select(is_zero, a, res);
                let final_cf = self.b.ins().select(is_zero, old_cf, new_cf);
                self.write_op(ins, 0, final_r, w);
                self.b.def_var(self.cf, final_cf);
                return Ok(Some(false));
            }

            // ----------------------------------------------------------------
            // Atomic CMPXCHG16B / CMPXCHG8B & EMMS
            // ----------------------------------------------------------------
            Mnemonic::Cmpxchg16b | Mnemonic::Cmpxchg8b => {
                let addr = self.effective_addr(ins);
                self.flush_state_to_cpu();
                let fn_addr = self.helper_ptr(HelperId::LockCmpxchg16b);
                let flags = i64::from(self.identity_mem) | if m == Mnemonic::Cmpxchg8b { 2 } else { 0 };
                let id_v = self.b.ins().iconst(types::I32, flags);
                self.b.ins().call_indirect(self.sig_x87, fn_addr, &[self.cpu, addr, id_v]);
                self.load_state_from_cpu();
                return Ok(Some(false));
            }
            Mnemonic::Emms => {
                return Ok(Some(false));
            }

            // ----------------------------------------------------------------
            // Extended string ops: SCAS*, CMPS* (non-SSE), LODS*
            // ----------------------------------------------------------------
            Mnemonic::Scasb | Mnemonic::Scasw | Mnemonic::Scasd | Mnemonic::Scasq
            | Mnemonic::Cmpsb | Mnemonic::Cmpsw | Mnemonic::Cmpsq
            | Mnemonic::Lodsb | Mnemonic::Lodsw | Mnemonic::Lodsd | Mnemonic::Lodsq
            | Mnemonic::Cmpsd if ins.op_count() != 3 => {
                let (op_id, esz) = match m {
                    Mnemonic::Scasb => (2u32, 1u32),
                    Mnemonic::Scasw => (2, 2),
                    Mnemonic::Scasd => (2, 4),
                    Mnemonic::Scasq => (2, 8),
                    Mnemonic::Cmpsb => (3, 1),
                    Mnemonic::Cmpsw => (3, 2),
                    Mnemonic::Cmpsd => (3, 4),
                    Mnemonic::Cmpsq => (3, 8),
                    Mnemonic::Lodsb => (4, 1),
                    Mnemonic::Lodsw => (4, 2),
                    Mnemonic::Lodsd => (4, 4),
                    Mnemonic::Lodsq => (4, 8),
                    _ => unreachable!(),
                };
                let rep_mode = if ins.has_repne_prefix() {
                    2u32
                } else if ins.has_repe_prefix() || ins.has_rep_prefix() {
                    1u32
                } else {
                    0u32
                };
                let flags = op_id | (rep_mode << 4) | if self.identity_mem { 0x100 } else { 0 };
                self.flush_state_to_cpu();
                let fn_addr = self.helper_ptr(HelperId::RepString);
                let f_v = self.b.ins().iconst(types::I32, flags as i64);
                let s_v = self.b.ins().iconst(types::I32, esz as i64);
                self.b.ins().call_indirect(self.sig_rep, fn_addr, &[self.cpu, f_v, s_v]);
                self.load_state_from_cpu();
                return Ok(Some(false));
            }

            // ----------------------------------------------------------------
            // Non-temporal stores (identical semantics to aligned stores)
            // ----------------------------------------------------------------
            Mnemonic::Movntps | Mnemonic::Movntpd | Mnemonic::Movntdq => {
                let (lo, hi) = self.load_xmm_pair(ins, 1);
                let a = self.effective_addr(ins);
                let a8 = self.b.ins().iadd_imm(a, 8);
                self.mem_store(a, lo, 8);
                self.mem_store(a8, hi, 8);
                return Ok(Some(false));
            }
            Mnemonic::Movnti => {
                let w = self.op_size(ins, 1);
                let v = self.read_op(ins, 1, w);
                let a = self.effective_addr(ins);
                self.mem_store(a, v, w);
                return Ok(Some(false));
            }
            Mnemonic::Lddqu => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let (lo, hi) = self.load_xmm_pair(ins, 1);
                self.b.ins().store(mf, lo, self.cpu, d_off);
                self.b.ins().store(mf, hi, self.cpu, d_off + 8);
                return Ok(Some(false));
            }
            Mnemonic::Movddup => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let lo = if ins.op1_kind() == OpKind::Register {
                    let s_off = Self::xmm_offset(xmm_index(ins.op1_register()).unwrap());
                    self.b.ins().load(types::I64, mf, self.cpu, s_off)
                } else {
                    let a = self.effective_addr(ins);
                    self.mem_load(a, 8)
                };
                self.b.ins().store(mf, lo, self.cpu, d_off);
                self.b.ins().store(mf, lo, self.cpu, d_off + 8);
                return Ok(Some(false));
            }
            Mnemonic::Movsldup => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let s = self.load_xmm_lanes(ins, 1, types::I32, 4, 4);
                self.b.ins().store(mf, s[0], self.cpu, d_off);
                self.b.ins().store(mf, s[0], self.cpu, d_off + 4);
                self.b.ins().store(mf, s[2], self.cpu, d_off + 8);
                self.b.ins().store(mf, s[2], self.cpu, d_off + 12);
                return Ok(Some(false));
            }
            Mnemonic::Movshdup => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let s = self.load_xmm_lanes(ins, 1, types::I32, 4, 4);
                self.b.ins().store(mf, s[1], self.cpu, d_off);
                self.b.ins().store(mf, s[1], self.cpu, d_off + 4);
                self.b.ins().store(mf, s[3], self.cpu, d_off + 8);
                self.b.ins().store(mf, s[3], self.cpu, d_off + 12);
                return Ok(Some(false));
            }
            Mnemonic::Addsubps => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_f32x4(ins, 0);
                let b = self.load_xmm_f32x4(ins, 1);
                let r0 = self.b.ins().fsub(a[0], b[0]);
                let r1 = self.b.ins().fadd(a[1], b[1]);
                let r2 = self.b.ins().fsub(a[2], b[2]);
                let r3 = self.b.ins().fadd(a[3], b[3]);
                for (i, r) in [r0, r1, r2, r3].into_iter().enumerate() {
                    self.b.ins().store(mf, r, self.cpu, d_off + (i as i32) * 4);
                }
                return Ok(Some(false));
            }
            Mnemonic::Addsubpd => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_f64x2(ins, 0);
                let b = self.load_xmm_f64x2(ins, 1);
                let r0 = self.b.ins().fsub(a[0], b[0]);
                let r1 = self.b.ins().fadd(a[1], b[1]);
                self.b.ins().store(mf, r0, self.cpu, d_off);
                self.b.ins().store(mf, r1, self.cpu, d_off + 8);
                return Ok(Some(false));
            }

            // ----------------------------------------------------------------
            // Packed/Scalar FP: MINPS/MAXPS/MINPD/MAXPD/RCP/RSQRT/CMP/SHUFPD/HADD/DP/ROUND/BLEND
            // ----------------------------------------------------------------
            Mnemonic::Minps | Mnemonic::Maxps => {
                let is_max = m == Mnemonic::Maxps;
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_f32x4(ins, 0);
                let b = self.load_xmm_f32x4(ins, 1);
                for i in 0..4 {
                    let r = self.emit_x86_fminmax(a[i], b[i], is_max);
                    self.b.ins().store(mf, r, self.cpu, d_off + (i as i32) * 4);
                }
                return Ok(Some(false));
            }
            Mnemonic::Minpd | Mnemonic::Maxpd => {
                let is_max = m == Mnemonic::Maxpd;
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_f64x2(ins, 0);
                let b = self.load_xmm_f64x2(ins, 1);
                for i in 0..2 {
                    let r = self.emit_x86_fminmax(a[i], b[i], is_max);
                    self.b.ins().store(mf, r, self.cpu, d_off + (i as i32) * 8);
                }
                return Ok(Some(false));
            }
            Mnemonic::Rcpss | Mnemonic::Rsqrtss => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let v = if ins.op1_kind() == OpKind::Register {
                    let s_off = Self::xmm_offset(xmm_index(ins.op1_register()).unwrap());
                    self.b.ins().load(types::F32, mf, self.cpu, s_off)
                } else {
                    let a = self.effective_addr(ins);
                    let raw = self.mem_load(a, 4);
                    let r32 = self.b.ins().ireduce(types::I32, raw);
                    self.b.ins().bitcast(types::F32, MachMemFlags::new(), r32)
                };
                let one = self.b.ins().f32const(1.0);
                let denom = if m == Mnemonic::Rsqrtss { self.b.ins().sqrt(v) } else { v };
                let res = self.b.ins().fdiv(one, denom);
                self.b.ins().store(mf, res, self.cpu, d_off);
                return Ok(Some(false));
            }
            Mnemonic::Rcpps | Mnemonic::Rsqrtps => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let b = self.load_xmm_f32x4(ins, 1);
                let one = self.b.ins().f32const(1.0);
                for i in 0..4 {
                    let denom = if m == Mnemonic::Rsqrtps { self.b.ins().sqrt(b[i]) } else { b[i] };
                    let res = self.b.ins().fdiv(one, denom);
                    self.b.ins().store(mf, res, self.cpu, d_off + (i as i32) * 4);
                }
                return Ok(Some(false));
            }
            Mnemonic::Cmpps => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let pred = ins.immediate8();
                let a = self.load_xmm_f32x4(ins, 0);
                let b = self.load_xmm_f32x4(ins, 1);
                for i in 0..4 {
                    let mask = self.emit_x86_fcmp_mask(a[i], b[i], pred, types::I32);
                    self.b.ins().store(mf, mask, self.cpu, d_off + (i as i32) * 4);
                }
                return Ok(Some(false));
            }
            Mnemonic::Cmppd => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let pred = ins.immediate8();
                let a = self.load_xmm_f64x2(ins, 0);
                let b = self.load_xmm_f64x2(ins, 1);
                for i in 0..2 {
                    let mask = self.emit_x86_fcmp_mask(a[i], b[i], pred, types::I64);
                    self.b.ins().store(mf, mask, self.cpu, d_off + (i as i32) * 8);
                }
                return Ok(Some(false));
            }
            Mnemonic::Cmpss => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let pred = ins.immediate8();
                let a = self.b.ins().load(types::F32, mf, self.cpu, d_off);
                let b = if ins.op1_kind() == OpKind::Register {
                    let s_off = Self::xmm_offset(xmm_index(ins.op1_register()).unwrap());
                    self.b.ins().load(types::F32, mf, self.cpu, s_off)
                } else {
                    let addr = self.effective_addr(ins);
                    let raw = self.mem_load(addr, 4);
                    let r32 = self.b.ins().ireduce(types::I32, raw);
                    self.b.ins().bitcast(types::F32, MachMemFlags::new(), r32)
                };
                let mask = self.emit_x86_fcmp_mask(a, b, pred, types::I32);
                self.b.ins().store(mf, mask, self.cpu, d_off);
                return Ok(Some(false));
            }
            Mnemonic::Cmpsd if ins.op_count() == 3 => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let pred = ins.immediate8();
                let a = self.b.ins().load(types::F64, mf, self.cpu, d_off);
                let b = if ins.op1_kind() == OpKind::Register {
                    let s_off = Self::xmm_offset(xmm_index(ins.op1_register()).unwrap());
                    self.b.ins().load(types::F64, mf, self.cpu, s_off)
                } else {
                    let addr = self.effective_addr(ins);
                    let raw = self.mem_load(addr, 8);
                    self.b.ins().bitcast(types::F64, MachMemFlags::new(), raw)
                };
                let mask = self.emit_x86_fcmp_mask(a, b, pred, types::I64);
                self.b.ins().store(mf, mask, self.cpu, d_off);
                return Ok(Some(false));
            }
            Mnemonic::Shufpd => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let imm = ins.immediate8();
                let (a0, a1) = self.load_xmm_pair(ins, 0);
                let (b0, b1) = self.load_xmm_pair(ins, 1);
                let r0 = if (imm & 1) == 0 { a0 } else { a1 };
                let r1 = if (imm & 2) == 0 { b0 } else { b1 };
                self.b.ins().store(mf, r0, self.cpu, d_off);
                self.b.ins().store(mf, r1, self.cpu, d_off + 8);
                return Ok(Some(false));
            }
            Mnemonic::Haddps | Mnemonic::Hsubps => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_f32x4(ins, 0);
                let b = self.load_xmm_f32x4(ins, 1);
                let pairs = [(a[0], a[1]), (a[2], a[3]), (b[0], b[1]), (b[2], b[3])];
                for (i, (x, y)) in pairs.into_iter().enumerate() {
                    let r = if m == Mnemonic::Haddps { self.b.ins().fadd(x, y) } else { self.b.ins().fsub(x, y) };
                    self.b.ins().store(mf, r, self.cpu, d_off + (i as i32) * 4);
                }
                return Ok(Some(false));
            }
            Mnemonic::Haddpd | Mnemonic::Hsubpd => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_f64x2(ins, 0);
                let b = self.load_xmm_f64x2(ins, 1);
                let r0 = if m == Mnemonic::Haddpd { self.b.ins().fadd(a[0], a[1]) } else { self.b.ins().fsub(a[0], a[1]) };
                let r1 = if m == Mnemonic::Haddpd { self.b.ins().fadd(b[0], b[1]) } else { self.b.ins().fsub(b[0], b[1]) };
                self.b.ins().store(mf, r0, self.cpu, d_off);
                self.b.ins().store(mf, r1, self.cpu, d_off + 8);
                return Ok(Some(false));
            }
            Mnemonic::Dpps => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let imm = ins.immediate8();
                let a = self.load_xmm_f32x4(ins, 0);
                let b = self.load_xmm_f32x4(ins, 1);
                let zero = self.b.ins().f32const(0.0);
                let mut sum = zero;
                for i in 0..4 {
                    if (imm & (1 << (4 + i))) != 0 {
                        let p = self.b.ins().fmul(a[i], b[i]);
                        sum = self.b.ins().fadd(sum, p);
                    }
                }
                for i in 0..4 {
                    let out = if (imm & (1 << i)) != 0 { sum } else { zero };
                    self.b.ins().store(mf, out, self.cpu, d_off + (i as i32) * 4);
                }
                return Ok(Some(false));
            }
            Mnemonic::Dppd => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let imm = ins.immediate8();
                let a = self.load_xmm_f64x2(ins, 0);
                let b = self.load_xmm_f64x2(ins, 1);
                let zero = self.b.ins().f64const(0.0);
                let mut sum = zero;
                for i in 0..2 {
                    if (imm & (1 << (4 + i))) != 0 {
                        let p = self.b.ins().fmul(a[i], b[i]);
                        sum = self.b.ins().fadd(sum, p);
                    }
                }
                for i in 0..2 {
                    let out = if (imm & (1 << i)) != 0 { sum } else { zero };
                    self.b.ins().store(mf, out, self.cpu, d_off + (i as i32) * 8);
                }
                return Ok(Some(false));
            }
            Mnemonic::Roundss => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let imm = ins.immediate8();
                let v = if ins.op1_kind() == OpKind::Register {
                    let s_off = Self::xmm_offset(xmm_index(ins.op1_register()).unwrap());
                    self.b.ins().load(types::F32, mf, self.cpu, s_off)
                } else {
                    let a = self.effective_addr(ins);
                    let raw = self.mem_load(a, 4);
                    let r32 = self.b.ins().ireduce(types::I32, raw);
                    self.b.ins().bitcast(types::F32, MachMemFlags::new(), r32)
                };
                let r = self.emit_x86_fround(v, imm);
                self.b.ins().store(mf, r, self.cpu, d_off);
                return Ok(Some(false));
            }
            Mnemonic::Roundsd => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let imm = ins.immediate8();
                let v = if ins.op1_kind() == OpKind::Register {
                    let s_off = Self::xmm_offset(xmm_index(ins.op1_register()).unwrap());
                    self.b.ins().load(types::F64, mf, self.cpu, s_off)
                } else {
                    let a = self.effective_addr(ins);
                    let raw = self.mem_load(a, 8);
                    self.b.ins().bitcast(types::F64, MachMemFlags::new(), raw)
                };
                let r = self.emit_x86_fround(v, imm);
                self.b.ins().store(mf, r, self.cpu, d_off);
                return Ok(Some(false));
            }
            Mnemonic::Roundps => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let imm = ins.immediate8();
                let b = self.load_xmm_f32x4(ins, 1);
                for i in 0..4 {
                    let r = self.emit_x86_fround(b[i], imm);
                    self.b.ins().store(mf, r, self.cpu, d_off + (i as i32) * 4);
                }
                return Ok(Some(false));
            }
            Mnemonic::Roundpd => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let imm = ins.immediate8();
                let b = self.load_xmm_f64x2(ins, 1);
                for i in 0..2 {
                    let r = self.emit_x86_fround(b[i], imm);
                    self.b.ins().store(mf, r, self.cpu, d_off + (i as i32) * 8);
                }
                return Ok(Some(false));
            }
            Mnemonic::Blendps | Mnemonic::Blendpd | Mnemonic::Pblendw => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let imm = ins.immediate8();
                let (ty, sz, lanes) = match m {
                    Mnemonic::Blendps => (types::I32, 4i32, 4usize),
                    Mnemonic::Blendpd => (types::I64, 8, 2),
                    _ => (types::I16, 2, 8),
                };
                let a = self.load_xmm_lanes(ins, 0, ty, sz, lanes);
                let b = self.load_xmm_lanes(ins, 1, ty, sz, lanes);
                for i in 0..lanes {
                    let out = if (imm & (1 << i)) != 0 { b[i] } else { a[i] };
                    self.b.ins().store(mf, out, self.cpu, d_off + (i as i32) * sz);
                }
                return Ok(Some(false));
            }
            Mnemonic::Blendvps | Mnemonic::Blendvpd | Mnemonic::Pblendvb => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let mask_off = Self::xmm_offset(0); // implicit XMM0
                let (ty, sz, lanes, shift) = match m {
                    Mnemonic::Blendvps => (types::I32, 4i32, 4usize, 31i64),
                    Mnemonic::Blendvpd => (types::I64, 8, 2, 63),
                    _ => (types::I8, 1, 16, 7),
                };
                let a = self.load_xmm_lanes(ins, 0, ty, sz, lanes);
                let b = self.load_xmm_lanes(ins, 1, ty, sz, lanes);
                for i in 0..lanes {
                    let mv = self.b.ins().load(ty, mf, self.cpu, mask_off + (i as i32) * sz);
                    let msb = self.b.ins().ushr_imm(mv, shift);
                    let cond = self.b.ins().icmp_imm(IntCC::NotEqual, msb, 0);
                    let out = self.b.ins().select(cond, b[i], a[i]);
                    self.b.ins().store(mf, out, self.cpu, d_off + (i as i32) * sz);
                }
                return Ok(Some(false));
            }

            // ----------------------------------------------------------------
            // Packed Integer SIMD: byte shifts, unpack, pack, shuffles, multiplies, sign/zero extend
            // ----------------------------------------------------------------
            Mnemonic::Psrldq | Mnemonic::Pslldq => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let shift = (ins.immediate8() as usize).min(16);
                let bytes = self.load_xmm_lanes(ins, 0, types::I8, 1, 16);
                let zero = self.b.ins().iconst(types::I8, 0);
                for i in 0..16 {
                    let v = if m == Mnemonic::Psrldq {
                        if i + shift < 16 { bytes[i + shift] } else { zero }
                    } else if i >= shift {
                        bytes[i - shift]
                    } else {
                        zero
                    };
                    self.b.ins().store(mf, v, self.cpu, d_off + i as i32);
                }
                return Ok(Some(false));
            }
            Mnemonic::Punpcklbw | Mnemonic::Punpcklwd | Mnemonic::Punpckldq | Mnemonic::Punpcklqdq
            | Mnemonic::Punpckhbw | Mnemonic::Punpckhwd | Mnemonic::Punpckhdq | Mnemonic::Punpckhqdq => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let (ty, sz, lanes, hi) = match m {
                    Mnemonic::Punpcklbw => (types::I8, 1i32, 16usize, false),
                    Mnemonic::Punpckhbw => (types::I8, 1, 16, true),
                    Mnemonic::Punpcklwd => (types::I16, 2, 8, false),
                    Mnemonic::Punpckhwd => (types::I16, 2, 8, true),
                    Mnemonic::Punpckldq => (types::I32, 4, 4, false),
                    Mnemonic::Punpckhdq => (types::I32, 4, 4, true),
                    Mnemonic::Punpcklqdq => (types::I64, 8, 2, false),
                    Mnemonic::Punpckhqdq => (types::I64, 8, 2, true),
                    _ => unreachable!(),
                };
                let a = self.load_xmm_lanes(ins, 0, ty, sz, lanes);
                let b = self.load_xmm_lanes(ins, 1, ty, sz, lanes);
                let half = lanes / 2;
                let base = if hi { half } else { 0 };
                for i in 0..half {
                    self.b.ins().store(mf, a[base + i], self.cpu, d_off + ((2 * i) as i32) * sz);
                    self.b.ins().store(mf, b[base + i], self.cpu, d_off + ((2 * i + 1) as i32) * sz);
                }
                return Ok(Some(false));
            }
            Mnemonic::Packsswb | Mnemonic::Packuswb | Mnemonic::Packssdw | Mnemonic::Packusdw => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let (in_ty, in_sz, in_lanes, out_ty, out_sz, min_v, max_v) = match m {
                    Mnemonic::Packsswb => (types::I16, 2i32, 8usize, types::I8, 1i32, -128i64, 127i64),
                    Mnemonic::Packuswb => (types::I16, 2, 8, types::I8, 1, 0, 255),
                    Mnemonic::Packssdw => (types::I32, 4, 4, types::I16, 2, -32768, 32767),
                    Mnemonic::Packusdw => (types::I32, 4, 4, types::I16, 2, 0, 65535),
                    _ => unreachable!(),
                };
                let a = self.load_xmm_lanes(ins, 0, in_ty, in_sz, in_lanes);
                let b = self.load_xmm_lanes(ins, 1, in_ty, in_sz, in_lanes);
                let lo_c = self.b.ins().iconst(types::I64, min_v);
                let hi_c = self.b.ins().iconst(types::I64, max_v);
                for (idx, val) in a.into_iter().chain(b.into_iter()).enumerate() {
                    let s64 = self.b.ins().sextend(types::I64, val);
                    let c_lo = self.b.ins().icmp(IntCC::SignedLessThan, s64, lo_c);
                    let t1 = self.b.ins().select(c_lo, lo_c, s64);
                    let c_hi = self.b.ins().icmp(IntCC::SignedGreaterThan, t1, hi_c);
                    let clamped = self.b.ins().select(c_hi, hi_c, t1);
                    let out = self.b.ins().ireduce(out_ty, clamped);
                    self.b.ins().store(mf, out, self.cpu, d_off + (idx as i32) * out_sz);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pshuflw | Mnemonic::Pshufhw => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let imm = ins.immediate8();
                let words = self.load_xmm_lanes(ins, 1, types::I16, 2, 8);
                let mut out = words.clone();
                let base = if m == Mnemonic::Pshufhw { 4 } else { 0 };
                for i in 0..4 {
                    let sel = ((imm >> (i * 2)) & 3) as usize;
                    out[base + i] = words[base + sel];
                }
                for (i, w) in out.into_iter().enumerate() {
                    self.b.ins().store(mf, w, self.cpu, d_off + (i as i32) * 2);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pshufb => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let vmf = crate::lower::mf_xmm();
                let src = self.b.ins().load(types::I8X16, vmf, self.cpu, d_off);
                let ctrl = self.load_xmm_v128(ins, 1, types::I8X16);
                // x86 PSHUFB: if ctrl[i] & 0x80 != 0 -> 0; else src[ctrl[i] & 0x0f].
                // Cranelift swizzle: idx >= 16 -> 0; so map ctrl with bit7=1 -> >=16, bit7=0 -> ctrl & 15.
                let zero = self.b.ins().iconst(types::I8, 0);
                let zv = self.b.ins().splat(types::I8X16, zero);
                let m15 = self.b.ins().iconst(types::I8, 15);
                let m15v = self.b.ins().splat(types::I8X16, m15);
                let hi_neg = self.b.ins().icmp(IntCC::SignedLessThan, ctrl, zv);
                let low_idx = self.b.ins().band(ctrl, m15v);
                let eff_idx = self.b.ins().bor(low_idx, hi_neg);
                let res = self.b.ins().swizzle(src, eff_idx);
                self.b.ins().store(vmf, res, self.cpu, d_off);
                return Ok(Some(false));
            }
            Mnemonic::Palignr => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let shift = ins.immediate8() as usize;
                let a = self.load_xmm_lanes(ins, 0, types::I8, 1, 16);
                let b = self.load_xmm_lanes(ins, 1, types::I8, 1, 16);
                let zero = self.b.ins().iconst(types::I8, 0);
                for i in 0..16 {
                    let pos = i + shift;
                    let v = if pos < 16 {
                        b[pos]
                    } else if pos < 32 {
                        a[pos - 16]
                    } else {
                        zero
                    };
                    self.b.ins().store(mf, v, self.cpu, d_off + i as i32);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pmulld | Mnemonic::Pmullw => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let (ty, sz, lanes) = if m == Mnemonic::Pmulld { (types::I32, 4i32, 4usize) } else { (types::I16, 2, 8) };
                let a = self.load_xmm_lanes(ins, 0, ty, sz, lanes);
                let b = self.load_xmm_lanes(ins, 1, ty, sz, lanes);
                for i in 0..lanes {
                    let r = self.b.ins().imul(a[i], b[i]);
                    self.b.ins().store(mf, r, self.cpu, d_off + (i as i32) * sz);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pmulhw | Mnemonic::Pmulhuw => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_lanes(ins, 0, types::I16, 2, 8);
                let b = self.load_xmm_lanes(ins, 1, types::I16, 2, 8);
                for i in 0..8 {
                    let (ea, eb) = if m == Mnemonic::Pmulhw {
                        (self.b.ins().sextend(types::I32, a[i]), self.b.ins().sextend(types::I32, b[i]))
                    } else {
                        (self.b.ins().uextend(types::I32, a[i]), self.b.ins().uextend(types::I32, b[i]))
                    };
                    let p = self.b.ins().imul(ea, eb);
                    let hi = self.b.ins().ushr_imm(p, 16);
                    let r = self.b.ins().ireduce(types::I16, hi);
                    self.b.ins().store(mf, r, self.cpu, d_off + (i as i32) * 2);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pmuludq | Mnemonic::Pmuldq => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_lanes(ins, 0, types::I32, 4, 4);
                let b = self.load_xmm_lanes(ins, 1, types::I32, 4, 4);
                for lane in 0..2 {
                    let (ea, eb) = if m == Mnemonic::Pmuldq {
                        (self.b.ins().sextend(types::I64, a[lane * 2]), self.b.ins().sextend(types::I64, b[lane * 2]))
                    } else {
                        (self.b.ins().uextend(types::I64, a[lane * 2]), self.b.ins().uextend(types::I64, b[lane * 2]))
                    };
                    let r = self.b.ins().imul(ea, eb);
                    self.b.ins().store(mf, r, self.cpu, d_off + (lane as i32) * 8);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pmaddwd => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_lanes(ins, 0, types::I16, 2, 8);
                let b = self.load_xmm_lanes(ins, 1, types::I16, 2, 8);
                for lane in 0..4 {
                    let a0 = self.b.ins().sextend(types::I32, a[lane * 2]);
                    let b0 = self.b.ins().sextend(types::I32, b[lane * 2]);
                    let a1 = self.b.ins().sextend(types::I32, a[lane * 2 + 1]);
                    let b1 = self.b.ins().sextend(types::I32, b[lane * 2 + 1]);
                    let p0 = self.b.ins().imul(a0, b0);
                    let p1 = self.b.ins().imul(a1, b1);
                    let sum = self.b.ins().iadd(p0, p1);
                    self.b.ins().store(mf, sum, self.cpu, d_off + (lane as i32) * 4);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pmaddubsw => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_lanes(ins, 0, types::I8, 1, 16);
                let b = self.load_xmm_lanes(ins, 1, types::I8, 1, 16);
                let lo = self.b.ins().iconst(types::I32, -32768);
                let hi = self.b.ins().iconst(types::I32, 32767);
                for lane in 0..8 {
                    let a0 = self.b.ins().uextend(types::I32, a[lane * 2]);
                    let b0 = self.b.ins().sextend(types::I32, b[lane * 2]);
                    let a1 = self.b.ins().uextend(types::I32, a[lane * 2 + 1]);
                    let b1 = self.b.ins().sextend(types::I32, b[lane * 2 + 1]);
                    let p0 = self.b.ins().imul(a0, b0);
                    let p1 = self.b.ins().imul(a1, b1);
                    let sum = self.b.ins().iadd(p0, p1);
                    let clamped_hi = self.b.ins().smin(sum, hi);
                    let clamped = self.b.ins().smax(clamped_hi, lo);
                    let res = self.b.ins().ireduce(types::I16, clamped);
                    self.b.ins().store(mf, res, self.cpu, d_off + (lane as i32) * 2);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pmulhrsw => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_lanes(ins, 0, types::I16, 2, 8);
                let b = self.load_xmm_lanes(ins, 1, types::I16, 2, 8);
                for lane in 0..8 {
                    let ea = self.b.ins().sextend(types::I32, a[lane]);
                    let eb = self.b.ins().sextend(types::I32, b[lane]);
                    let prod = self.b.ins().imul(ea, eb);
                    let shifted = self.b.ins().sshr_imm(prod, 14);
                    let rounded = self.b.ins().iadd_imm(shifted, 1);
                    let out = self.b.ins().sshr_imm(rounded, 1);
                    let res = self.b.ins().ireduce(types::I16, out);
                    self.b.ins().store(mf, res, self.cpu, d_off + (lane as i32) * 2);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pmovzxbw | Mnemonic::Pmovzxbd | Mnemonic::Pmovzxbq
            | Mnemonic::Pmovzxwd | Mnemonic::Pmovzxwq | Mnemonic::Pmovzxdq
            | Mnemonic::Pmovsxbw | Mnemonic::Pmovsxbd | Mnemonic::Pmovsxbq
            | Mnemonic::Pmovsxwd | Mnemonic::Pmovsxwq | Mnemonic::Pmovsxdq => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let (signed, in_ty, in_sz, out_ty, out_sz, lanes) = match m {
                    Mnemonic::Pmovzxbw => (false, types::I8, 1i32, types::I16, 2i32, 8usize),
                    Mnemonic::Pmovzxbd => (false, types::I8, 1, types::I32, 4, 4),
                    Mnemonic::Pmovzxbq => (false, types::I8, 1, types::I64, 8, 2),
                    Mnemonic::Pmovzxwd => (false, types::I16, 2, types::I32, 4, 4),
                    Mnemonic::Pmovzxwq => (false, types::I16, 2, types::I64, 8, 2),
                    Mnemonic::Pmovzxdq => (false, types::I32, 4, types::I64, 8, 2),
                    Mnemonic::Pmovsxbw => (true, types::I8, 1, types::I16, 2, 8),
                    Mnemonic::Pmovsxbd => (true, types::I8, 1, types::I32, 4, 4),
                    Mnemonic::Pmovsxbq => (true, types::I8, 1, types::I64, 8, 2),
                    Mnemonic::Pmovsxwd => (true, types::I16, 2, types::I32, 4, 4),
                    Mnemonic::Pmovsxwq => (true, types::I16, 2, types::I64, 8, 2),
                    Mnemonic::Pmovsxdq => (true, types::I32, 4, types::I64, 8, 2),
                    _ => unreachable!(),
                };
                let src = self.load_xmm_lanes(ins, 1, in_ty, in_sz, lanes);
                for i in 0..lanes {
                    let ext = if signed {
                        self.b.ins().sextend(out_ty, src[i])
                    } else {
                        self.b.ins().uextend(out_ty, src[i])
                    };
                    self.b.ins().store(mf, ext, self.cpu, d_off + (i as i32) * out_sz);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pminub | Mnemonic::Pmaxub | Mnemonic::Pminsb | Mnemonic::Pmaxsb
            | Mnemonic::Pminuw | Mnemonic::Pmaxuw | Mnemonic::Pminsw | Mnemonic::Pmaxsw
            | Mnemonic::Pminud | Mnemonic::Pmaxud | Mnemonic::Pminsd | Mnemonic::Pmaxsd => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let (ty, sz, lanes, cc) = match m {
                    Mnemonic::Pminub => (types::I8, 1i32, 16usize, IntCC::UnsignedLessThan),
                    Mnemonic::Pmaxub => (types::I8, 1, 16, IntCC::UnsignedGreaterThan),
                    Mnemonic::Pminsb => (types::I8, 1, 16, IntCC::SignedLessThan),
                    Mnemonic::Pmaxsb => (types::I8, 1, 16, IntCC::SignedGreaterThan),
                    Mnemonic::Pminuw => (types::I16, 2, 8, IntCC::UnsignedLessThan),
                    Mnemonic::Pmaxuw => (types::I16, 2, 8, IntCC::UnsignedGreaterThan),
                    Mnemonic::Pminsw => (types::I16, 2, 8, IntCC::SignedLessThan),
                    Mnemonic::Pmaxsw => (types::I16, 2, 8, IntCC::SignedGreaterThan),
                    Mnemonic::Pminud => (types::I32, 4, 4, IntCC::UnsignedLessThan),
                    Mnemonic::Pmaxud => (types::I32, 4, 4, IntCC::UnsignedGreaterThan),
                    Mnemonic::Pminsd => (types::I32, 4, 4, IntCC::SignedLessThan),
                    Mnemonic::Pmaxsd => (types::I32, 4, 4, IntCC::SignedGreaterThan),
                    _ => unreachable!(),
                };
                let a = self.load_xmm_lanes(ins, 0, ty, sz, lanes);
                let b = self.load_xmm_lanes(ins, 1, ty, sz, lanes);
                for i in 0..lanes {
                    let c = self.b.ins().icmp(cc, a[i], b[i]);
                    let r = self.b.ins().select(c, a[i], b[i]);
                    self.b.ins().store(mf, r, self.cpu, d_off + (i as i32) * sz);
                }
                return Ok(Some(false));
            }
            Mnemonic::Paddsb | Mnemonic::Paddsw | Mnemonic::Paddusb | Mnemonic::Paddusw
            | Mnemonic::Psubsb | Mnemonic::Psubsw | Mnemonic::Psubusb | Mnemonic::Psubusw => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let (ty, sz, lanes, is_sub, signed, lo_v, hi_v) = match m {
                    Mnemonic::Paddsb => (types::I8, 1i32, 16usize, false, true, -128i64, 127i64),
                    Mnemonic::Paddsw => (types::I16, 2, 8, false, true, -32768, 32767),
                    Mnemonic::Paddusb => (types::I8, 1, 16, false, false, 0, 255),
                    Mnemonic::Paddusw => (types::I16, 2, 8, false, false, 0, 65535),
                    Mnemonic::Psubsb => (types::I8, 1, 16, true, true, -128, 127),
                    Mnemonic::Psubsw => (types::I16, 2, 8, true, true, -32768, 32767),
                    Mnemonic::Psubusb => (types::I8, 1, 16, true, false, 0, 255),
                    Mnemonic::Psubusw => (types::I16, 2, 8, true, false, 0, 65535),
                    _ => unreachable!(),
                };
                let a = self.load_xmm_lanes(ins, 0, ty, sz, lanes);
                let b = self.load_xmm_lanes(ins, 1, ty, sz, lanes);
                let lo_c = self.b.ins().iconst(types::I32, lo_v);
                let hi_c = self.b.ins().iconst(types::I32, hi_v);
                for i in 0..lanes {
                    let (ea, eb) = if signed {
                        (self.b.ins().sextend(types::I32, a[i]), self.b.ins().sextend(types::I32, b[i]))
                    } else {
                        (self.b.ins().uextend(types::I32, a[i]), self.b.ins().uextend(types::I32, b[i]))
                    };
                    let sum = if is_sub { self.b.ins().isub(ea, eb) } else { self.b.ins().iadd(ea, eb) };
                    let c_lo = self.b.ins().icmp(IntCC::SignedLessThan, sum, lo_c);
                    let t1 = self.b.ins().select(c_lo, lo_c, sum);
                    let c_hi = self.b.ins().icmp(IntCC::SignedGreaterThan, t1, hi_c);
                    let clamped = self.b.ins().select(c_hi, hi_c, t1);
                    let out = self.b.ins().ireduce(ty, clamped);
                    self.b.ins().store(mf, out, self.cpu, d_off + (i as i32) * sz);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pavgb | Mnemonic::Pavgw => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let (ty, sz, lanes) = if m == Mnemonic::Pavgb { (types::I8, 1i32, 16usize) } else { (types::I16, 2, 8) };
                let a = self.load_xmm_lanes(ins, 0, ty, sz, lanes);
                let b = self.load_xmm_lanes(ins, 1, ty, sz, lanes);
                for i in 0..lanes {
                    let ea = self.b.ins().uextend(types::I32, a[i]);
                    let eb = self.b.ins().uextend(types::I32, b[i]);
                    let s = self.b.ins().iadd(ea, eb);
                    let s1 = self.b.ins().iadd_imm(s, 1);
                    let avg = self.b.ins().ushr_imm(s1, 1);
                    let out = self.b.ins().ireduce(ty, avg);
                    self.b.ins().store(mf, out, self.cpu, d_off + (i as i32) * sz);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pabsb | Mnemonic::Pabsw | Mnemonic::Pabsd => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let (ty, sz, lanes) = match m {
                    Mnemonic::Pabsb => (types::I8, 1i32, 16usize),
                    Mnemonic::Pabsw => (types::I16, 2, 8),
                    _ => (types::I32, 4, 4),
                };
                let b = self.load_xmm_lanes(ins, 1, ty, sz, lanes);
                for i in 0..lanes {
                    let r = self.b.ins().iabs(b[i]);
                    self.b.ins().store(mf, r, self.cpu, d_off + (i as i32) * sz);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pcmpeqq | Mnemonic::Pcmpgtq => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_lanes(ins, 0, types::I64, 8, 2);
                let b = self.load_xmm_lanes(ins, 1, types::I64, 8, 2);
                let cc = if m == Mnemonic::Pcmpeqq { IntCC::Equal } else { IntCC::SignedGreaterThan };
                let all1 = self.b.ins().iconst(types::I64, -1);
                let zero = self.b.ins().iconst(types::I64, 0);
                for i in 0..2 {
                    let c = self.b.ins().icmp(cc, a[i], b[i]);
                    let r = self.b.ins().select(c, all1, zero);
                    self.b.ins().store(mf, r, self.cpu, d_off + (i as i32) * 8);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pinsrb | Mnemonic::Pinsrq => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let is_q = m == Mnemonic::Pinsrq;
                let imm = (ins.immediate8() & if is_q { 1 } else { 15 }) as i32;
                let val = self.read_op(ins, 1, if is_q { 8 } else { 1 });
                if is_q {
                    self.b.ins().store(mf, val, self.cpu, d_off + imm * 8);
                } else {
                    let v8 = self.b.ins().ireduce(types::I8, val);
                    self.b.ins().store(mf, v8, self.cpu, d_off + imm);
                }
                return Ok(Some(false));
            }
            Mnemonic::Pextrb | Mnemonic::Pextrq | Mnemonic::Extractps => {
                let s_off = Self::xmm_offset(xmm_index(ins.op1_register()).unwrap());
                let val = match m {
                    Mnemonic::Pextrb => {
                        let imm = (ins.immediate8() & 15) as i32;
                        let v8 = self.b.ins().load(types::I8, mf, self.cpu, s_off + imm);
                        self.b.ins().uextend(types::I64, v8)
                    }
                    Mnemonic::Extractps => {
                        let imm = (ins.immediate8() & 3) as i32;
                        let v32 = self.b.ins().load(types::I32, mf, self.cpu, s_off + imm * 4);
                        self.b.ins().uextend(types::I64, v32)
                    }
                    _ => {
                        let imm = (ins.immediate8() & 1) as i32;
                        self.b.ins().load(types::I64, mf, self.cpu, s_off + imm * 8)
                    }
                };
                self.write_op(ins, 0, val, self.op_size(ins, 0));
                return Ok(Some(false));
            }
            Mnemonic::Insertps => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let imm = ins.immediate8();
                let dst_lane = ((imm >> 4) & 3) as i32;
                let src_lane = ((imm >> 6) & 3) as i32;
                let src_val = if ins.op1_kind() == OpKind::Register {
                    let s_off = Self::xmm_offset(xmm_index(ins.op1_register()).unwrap());
                    self.b.ins().load(types::I32, mf, self.cpu, s_off + src_lane * 4)
                } else {
                    let a = self.effective_addr(ins);
                    let raw = self.mem_load(a, 4);
                    self.b.ins().ireduce(types::I32, raw)
                };
                self.b.ins().store(mf, src_val, self.cpu, d_off + dst_lane * 4);
                let z = self.b.ins().iconst(types::I32, 0);
                for lane in 0..4 {
                    if (imm & (1 << lane)) != 0 {
                        self.b.ins().store(mf, z, self.cpu, d_off + lane * 4);
                    }
                }
                return Ok(Some(false));
            }
            Mnemonic::Ptest => {
                let (a0, a1) = self.load_xmm_pair(ins, 0);
                let (b0, b1) = self.load_xmm_pair(ins, 1);
                let and0 = self.b.ins().band(a0, b0);
                let and1 = self.b.ins().band(a1, b1);
                let and_or = self.b.ins().bor(and0, and1);
                let zf_v = self.b.ins().icmp_imm(IntCC::Equal, and_or, 0);
                let na0 = self.b.ins().bnot(a0);
                let na1 = self.b.ins().bnot(a1);
                let anc0 = self.b.ins().band(na0, b0);
                let anc1 = self.b.ins().band(na1, b1);
                let anc_or = self.b.ins().bor(anc0, anc1);
                let cf_v = self.b.ins().icmp_imm(IntCC::Equal, anc_or, 0);
                let z8 = self.b.ins().iconst(types::I8, 0);
                self.b.def_var(self.zf, zf_v);
                self.b.def_var(self.cf, cf_v);
                self.b.def_var(self.of, z8);
                self.b.def_var(self.sf, z8);
                self.b.def_var(self.pf, z8);
                self.b.def_var(self.af, z8);
                return Ok(Some(false));
            }
            Mnemonic::Psadbw => {
                let d_off = Self::xmm_offset(xmm_index(ins.op0_register()).unwrap());
                let a = self.load_xmm_lanes(ins, 0, types::I8, 1, 16);
                let b = self.load_xmm_lanes(ins, 1, types::I8, 1, 16);
                for half in 0..2 {
                    let mut sum = self.b.ins().iconst(types::I64, 0);
                    for i in 0..8 {
                        let ea = self.b.ins().uextend(types::I64, a[half * 8 + i]);
                        let eb = self.b.ins().uextend(types::I64, b[half * 8 + i]);
                        let diff = self.b.ins().isub(ea, eb);
                        let ad = self.b.ins().iabs(diff);
                        sum = self.b.ins().iadd(sum, ad);
                    }
                    self.b.ins().store(mf, sum, self.cpu, d_off + (half as i32) * 8);
                }
                return Ok(Some(false));
            }

            // ----------------------------------------------------------------
            // Legacy x87 FPU instructions (delegated to clean thread-local helper)
            // ----------------------------------------------------------------
            Mnemonic::Fld | Mnemonic::Fild | Mnemonic::Fldz | Mnemonic::Fld1
            | Mnemonic::Fldpi | Mnemonic::Fldl2e | Mnemonic::Fldl2t | Mnemonic::Fldlg2 | Mnemonic::Fldln2
            | Mnemonic::Fst | Mnemonic::Fstp | Mnemonic::Fist | Mnemonic::Fistp | Mnemonic::Fisttp
            | Mnemonic::Fadd | Mnemonic::Fsub | Mnemonic::Fsubr | Mnemonic::Fmul | Mnemonic::Fdiv | Mnemonic::Fdivr
            | Mnemonic::Faddp | Mnemonic::Fsubp | Mnemonic::Fsubrp | Mnemonic::Fmulp | Mnemonic::Fdivp | Mnemonic::Fdivrp
            | Mnemonic::Fiadd | Mnemonic::Fisub | Mnemonic::Fisubr | Mnemonic::Fimul | Mnemonic::Fidiv | Mnemonic::Fidivr
            | Mnemonic::Fnstsw | Mnemonic::Fstsw | Mnemonic::Fcom | Mnemonic::Fcomp | Mnemonic::Fcomi | Mnemonic::Fcomip
            | Mnemonic::Fucomi | Mnemonic::Fucomip | Mnemonic::Fucom | Mnemonic::Fucomp | Mnemonic::Fucompp
            | Mnemonic::Fprem | Mnemonic::Fprem1 | Mnemonic::Fsin | Mnemonic::Fcos | Mnemonic::Fsincos
            | Mnemonic::Fptan | Mnemonic::Fpatan | Mnemonic::Fscale | Mnemonic::F2xm1 | Mnemonic::Fyl2x
            | Mnemonic::Fchs | Mnemonic::Fabs | Mnemonic::Fsqrt | Mnemonic::Fxch | Mnemonic::Frndint
            | Mnemonic::Fcmovb | Mnemonic::Fcmovnb | Mnemonic::Fcmove | Mnemonic::Fcmovne
            | Mnemonic::Fcmovbe | Mnemonic::Fcmovnbe | Mnemonic::Fcmovu | Mnemonic::Fcmovnu => {
                let op_code: Option<(u32, bool)> = match m {
                    Mnemonic::Fld if ins.op0_kind() == OpKind::Memory => {
                        Some((if ins.memory_size().size() == 4 { 1 } else { 2 }, true))
                    }
                    Mnemonic::Fld => Some((6, false)),
                    Mnemonic::Fild => Some((
                        match ins.memory_size().size() { 2 => 3, 4 => 4, _ => 5 },
                        true,
                    )),
                    Mnemonic::Fldz => Some((7, false)),
                    Mnemonic::Fld1 => Some((8, false)),
                    Mnemonic::Fst if ins.op0_kind() == OpKind::Memory => {
                        Some((if ins.memory_size().size() == 4 { 10 } else { 12 }, true))
                    }
                    Mnemonic::Fstp if ins.op0_kind() == OpKind::Memory => {
                        Some((if ins.memory_size().size() == 4 { 11 } else { 13 }, true))
                    }
                    Mnemonic::Fstp => Some((14, false)),
                    Mnemonic::Fistp => Some((
                        match ins.memory_size().size() { 2 => 15, 4 => 16, _ => 17 },
                        true,
                    )),
                    Mnemonic::Fisttp => Some((
                        match ins.memory_size().size() { 2 => 52, 4 => 18, _ => 19 },
                        true,
                    )),
                    Mnemonic::Fist => Some((if ins.memory_size().size() == 2 { 51 } else { 20 }, true)),
                    Mnemonic::Fadd if ins.op0_kind() == OpKind::Memory => {
                        Some((if ins.memory_size().size() == 4 { 21 } else { 22 }, true))
                    }
                    Mnemonic::Fadd => Some((42, false)),
                    Mnemonic::Fsub if ins.op0_kind() == OpKind::Memory => {
                        Some((if ins.memory_size().size() == 4 { 23 } else { 24 }, true))
                    }
                    Mnemonic::Fsub => Some((44, false)),
                    Mnemonic::Fmul if ins.op0_kind() == OpKind::Memory => {
                        Some((if ins.memory_size().size() == 4 { 25 } else { 26 }, true))
                    }
                    Mnemonic::Fmul => Some((43, false)),
                    Mnemonic::Fdiv if ins.op0_kind() == OpKind::Memory => {
                        Some((if ins.memory_size().size() == 4 { 27 } else { 28 }, true))
                    }
                    Mnemonic::Fdiv => Some((45, false)),
                    Mnemonic::Faddp => Some((46, false)),
                    Mnemonic::Fmulp => Some((47, false)),
                    Mnemonic::Fsubp => Some((48, false)),
                    Mnemonic::Fdivp => Some((49, false)),
                    Mnemonic::Fiadd => Some((29, true)),
                    Mnemonic::Fimul => Some((30, true)),
                    Mnemonic::Fidiv => Some((31, true)),
                    Mnemonic::Fidivr => Some((32, true)),
                    Mnemonic::Fnstsw | Mnemonic::Fstsw => Some((33, false)),
                    Mnemonic::Fcom => Some((34, true)),
                    Mnemonic::Fcomp => Some((35, true)),
                    Mnemonic::Fcomi | Mnemonic::Fucomi => Some((36, false)),
                    Mnemonic::Fcomip | Mnemonic::Fucomip => Some((37, false)),
                    Mnemonic::Fchs => Some((38, false)),
                    Mnemonic::Fabs => Some((39, false)),
                    Mnemonic::Fsqrt => Some((40, false)),
                    Mnemonic::Fxch => Some((41, false)),
                    Mnemonic::Frndint => Some((50, false)),
                    Mnemonic::Fcmovb => Some((53, false)),
                    Mnemonic::Fcmovnb => Some((54, false)),
                    Mnemonic::Fcmove => Some((55, false)),
                    Mnemonic::Fcmovne => Some((56, false)),
                    Mnemonic::Fcmovbe => Some((57, false)),
                    Mnemonic::Fcmovnbe => Some((58, false)),
                    Mnemonic::Fcmovu => Some((59, false)),
                    Mnemonic::Fcmovnu => Some((60, false)),
                    Mnemonic::Fprem => Some((61, false)),
                    Mnemonic::Fprem1 => Some((62, false)),
                    Mnemonic::Fsin => Some((63, false)),
                    Mnemonic::Fcos => Some((64, false)),
                    Mnemonic::Fsincos => Some((65, false)),
                    Mnemonic::Fptan => Some((66, false)),
                    Mnemonic::Fpatan => Some((67, false)),
                    Mnemonic::Fldpi => Some((68, false)),
                    Mnemonic::Fldl2e => Some((69, false)),
                    Mnemonic::Fldl2t => Some((70, false)),
                    Mnemonic::Fldlg2 => Some((71, false)),
                    Mnemonic::Fldln2 => Some((72, false)),
                    Mnemonic::Fscale => Some((73, false)),
                    Mnemonic::F2xm1 => Some((74, false)),
                    Mnemonic::Fyl2x => Some((75, false)),
                    Mnemonic::Fsubr if ins.op0_kind() == OpKind::Memory => {
                        Some((if ins.memory_size().size() == 4 { 76 } else { 77 }, true))
                    }
                    Mnemonic::Fsubr => Some((78, false)),
                    Mnemonic::Fsubrp => Some((79, false)),
                    Mnemonic::Fdivr if ins.op0_kind() == OpKind::Memory => {
                        Some((if ins.memory_size().size() == 4 { 80 } else { 81 }, true))
                    }
                    Mnemonic::Fdivr => Some((82, false)),
                    Mnemonic::Fdivrp => Some((83, false)),
                    Mnemonic::Fisub => Some((84, true)),
                    Mnemonic::Fisubr => Some((85, true)),
                    Mnemonic::Fucom => Some((86, false)),
                    Mnemonic::Fucomp => Some((87, false)),
                    Mnemonic::Fucompp => Some((88, false)),
                    _ => None,
                };
                if let Some((code, uses_mem)) = op_code {
                    let arg = if uses_mem {
                        self.effective_addr(ins)
                    } else if ins.op_count() > 0 && ins.op0_kind() == OpKind::Register {
                        let r0 = ins.op0_register();
                        let st_idx = if r0 == Register::ST0
                            && ins.op_count() > 1
                            && ins.op1_kind() == OpKind::Register
                            && ins.op1_register() >= Register::ST0
                            && ins.op1_register() <= Register::ST7
                        {
                            (ins.op1_register() as u32 - Register::ST0 as u32) as i64
                        } else if r0 >= Register::ST0 && r0 <= Register::ST7 {
                            (r0 as u32 - Register::ST0 as u32) as i64
                        } else if ins.op_count() > 1 && ins.op1_kind() == OpKind::Register {
                            let r1 = ins.op1_register();
                            if r1 >= Register::ST0 && r1 <= Register::ST7 {
                                (r1 as u32 - Register::ST0 as u32) as i64
                            } else { 1 }
                        } else { 0 };
                        self.b.ins().iconst(types::I64, st_idx)
                    } else {
                        self.b.ins().iconst(types::I64, 1)
                    };
                    self.flush_state_to_cpu();
                    let fn_addr = self.helper_ptr(HelperId::X87Op);
                    let op_v = self.b.ins().iconst(types::I32, code as i64);
                    let id_v = self.b.ins().iconst(types::I32, i64::from(self.identity_mem));
                    self.b.ins().call_indirect(self.sig_x87_4, fn_addr, &[self.cpu, op_v, arg, id_v]);
                    self.load_state_from_cpu();
                    return Ok(Some(false));
                }
                return Ok(None);
            }

            _ => Ok(None),
        }
    }
}
