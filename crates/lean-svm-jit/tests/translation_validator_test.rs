//! End-to-End Lean 4 Verified Translation Validator Integration & Negative Mutation Tests.
//!
//! Compiles real sBPF programs (synthetic + real mainnet `pinocchio_token_program.so` +
//! real mainnet Pump.fun & Jupiter v6 ELFs) with the ACTUAL Rust `sbpf_jit.rs` compiler
//! in BOTH `Eager` and `LazyArena` modes, exports their raw emitted x86-64 bytes +
//! `block_entries` + `pc_offsets`, and validates them through the kernel-verified Lean 4
//! binary `lean-jit-validate`.
//!
//! Also runs 5 REQUIRED Negative Mutation Tests injecting each of the P0 consensus bugs
//! fixed in `b29f95b` (Bug #1 wrong fallthrough, Bug #3 header OOB & wrong CU header,
//! Bug #4 unresolved `rel32 == 0` fixup, Bug #5 clobbered guest register, Bug #6
//! misclassified sBPF v3 `0x9d` return), asserting `lean-jit-validate` rejects ALL 5
//! with specific machine-readable error diagnostics.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use lean_svm_jit::sbpf::{parse_elf, Version};
use lean_svm_jit::sbpf_jit::{
    tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
};

fn cfg_for(version: Version) -> SbpfCompileConfig {
    SbpfCompileConfig {
        version,
        text_vaddr: 0x1_0000_0000,
        stack_frame_size: 4096,
        max_call_depth: 64,
        validate_on_compile: false,
    }
}

fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0f) | ((src & 0x0f) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&(imm as u32).to_le_bytes());
    b
}

fn assemble(words: &[[u8; 8]]) -> Vec<u8> {
    let mut v = Vec::with_capacity(words.len() * 8);
    for w in words {
        v.extend_from_slice(w);
    }
    v
}

unsafe extern "C" fn dummy_trampoline(_ctx_ptr: u64) -> u32 {
    0
}

fn find_validator_bin() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root");
    let bin = repo_root.join(".lake/build/bin/lean-jit-validate");
    if bin.exists() {
        return bin;
    }
    // Build automatically if missing.
    let lake = Path::new("/home/ubuntu/.elan/bin/lake");
    let lake_cmd = if lake.exists() {
        lake.as_os_str()
    } else {
        std::ffi::OsStr::new("lake")
    };
    let status = Command::new(lake_cmd)
        .args(["build", "lean-jit-validate"])
        .current_dir(repo_root)
        .status()
        .expect("invoke lake build lean-jit-validate");
    assert!(status.success(), "lake build lean-jit-validate failed");
    assert!(bin.exists(), "missing validator binary at {}", bin.display());
    bin
}

fn run_lean_validator(artifact: &str) -> (bool, String, String) {
    let bin = find_validator_bin();
    let mut child = Command::new(&bin)
        .arg("--stdin")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn lean-jit-validate");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        stdin
            .write_all(artifact.as_bytes())
            .expect("write artifact to validator stdin");
    }
    let out = child.wait_with_output().expect("wait lean-jit-validate");
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    (out.status.success(), stdout, stderr)
}

fn run_program(prog: &SbpfCompiledProgram, text: &[u8], entry_pc: usize, r1: u64, r2: u64) -> SbpfExitCode {
    let mut stack = vec![0u8; 4096 * 64];
    let mut input = vec![0u8; 4096];
    for (i, b) in input.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(3).wrapping_add(1);
    }
    let mut regs = [0u64; 11];
    regs[1] = r1;
    regs[2] = r2;
    regs[10] = 0x2_0000_0000 + 4096;
    let mut ctx = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: 0x2_0000_0000,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
    ctx.tlb[tlb_bucket(0x4_0000_0000)] = TlbEntry {
        vaddr: 0x4_0000_0000,
        read_len: input.len() as u64,
        write_len: input.len() as u64,
        host_ptr: input.as_mut_ptr() as u64,
    };
    unsafe {
        prog.run_with_text_resolved_syscalls(
            &mut ctx,
            entry_pc,
            text,
            &|_| None,
            &|_| None,
            dummy_trampoline,
        )
        .expect("execute compiled program")
    }
}

fn hex_to_bytes(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    assert_eq!(bytes.len() % 2, 0);
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for i in (0..bytes.len()).step_by(2) {
        let hi = (bytes[i] as char).to_digit(16).unwrap() as u8;
        let lo = (bytes[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
    }
    out
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn parse_artifact_field<'a>(art: &'a str, key: &str) -> &'a str {
    let prefix = format!("{key}=");
    art.lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("missing field {key} in artifact"))
}

fn parse_artifact_blocks(art: &str) -> Vec<(usize, usize, usize)> {
    art.lines()
        .filter_map(|l| l.strip_prefix("block="))
        .map(|v| {
            let parts: Vec<usize> = v.split(',').map(|x| x.parse().unwrap()).collect();
            (parts[0], parts[1], parts[2])
        })
        .collect()
}

// ============================================================================
// 1. Positive Tests: Real Rust `sbpf_jit.rs` Output (Eager & LazyArena)
// ============================================================================

#[test]
fn validator_accepts_real_eager_and_lazy_alu_lea_branches_and_loops() {
    // Program A: Pure ALU + LEA fusion (`mov r0, r1; add r0, 16`) + `mov r3, 0` (`xor`) + shifts + exit.
    let prog_alu = assemble(&[
        // Block 0 (pc 0..6): pure ALU + LEA fusion + zero-mov + shift + exit
        insn(0xbf, 0, 1, 0, 0),    // mov64 r0, r1
        insn(0x07, 0, 0, 0, 16),   // add64 r0, 16  (fuses to `lea r8, [rdi+16]`)
        insn(0xb7, 3, 0, 0, 0),    // mov64 r3, 0   (peephole `xor r9d, r9d`)
        insn(0x0f, 0, 2, 0, 0),    // add64 r0, r2
        insn(0x67, 0, 0, 0, 1),    // lsh64 r0, 1   (peephole `add r8, r8` or `shl r8, 1`)
        insn(0x95, 0, 0, 0, 0),    // exit
    ]);

    for &lazy in &[false, true] {
        let cfg = cfg_for(Version::V0);
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &prog_alu,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .expect("compile prog_alu");
        let ec = run_program(&prog, &prog_alu, 0, 10, 20);
        assert_eq!(ec, SbpfExitCode::Ok);
        let art = prog
            .export_validation_artifact(&prog_alu)
            .expect("export artifact");
        let (ok, stdout, stderr) = run_lean_validator(&art);
        assert!(ok, "validator rejected valid prog_alu (lazy={lazy}): {stderr}");
        println!("[prog_alu lazy={lazy}] {stdout}");
        assert!(
            stdout.contains("pure_alu=1/1(100%)"),
            "expected semantic verification of pure ALU block, got: {stdout}"
        );
    }

    // Program B: 2-block hoisted early-exit memory loop (exact shape of P0 Bug #1 & #4!)
    // r1 = src ptr (0x4_0000_0000), r2 = len (32), r0 = sum
    let prog_loop = assemble(&[
        insn(0xb7, 0, 0, 0, 0),     // pc 0: mov r0, 0
        insn(0xb7, 3, 0, 0, 0),     // pc 1: mov r3, 0 (idx)
        // Loop header block 1 (pc 2..5): load byte, early-exit if byte == 0xFF
        insn(0xbf, 4, 1, 0, 0),     // pc 2: mov r4, r1
        insn(0x0f, 4, 3, 0, 0),     // pc 3: add r4, r3
        insn(0x71, 5, 4, 0, 0),     // pc 4: ldxb r5, [r4+0]
        insn(0x15, 5, 0, 3, 0xFF),  // pc 5: jeq r5, 0xFF, +3 (pc 9 exit)
        // Loop block 2 (pc 6..9): accumulate, increment, backedge to pc 2
        insn(0x0f, 0, 5, 0, 0),     // pc 6: add r0, r5
        insn(0x07, 3, 0, 0, 1),     // pc 7: add r3, 1
        insn(0xad, 3, 2, -7, 0),    // pc 8: jlt r3, r2, -7 (pc 2)
        // Post-loop exit (pc 9..11)
        insn(0x07, 0, 0, 0, 7),     // pc 9: add r0, 7
        insn(0x95, 0, 0, 0, 0),     // pc 10: exit
    ]);

    for &lazy in &[false, true] {
        let cfg = cfg_for(Version::V0);
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &prog_loop,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .expect("compile prog_loop");
        let ec = run_program(&prog, &prog_loop, 0, 0x4_0000_0000, 32);
        assert_eq!(ec, SbpfExitCode::Ok);
        let art = prog
            .export_validation_artifact(&prog_loop)
            .expect("export loop artifact");
        let (ok, stdout, stderr) = run_lean_validator(&art);
        assert!(ok, "validator rejected valid 2-block loop (lazy={lazy}): {stderr}");
        println!("[prog_loop lazy={lazy}] {stdout}");
    }

    // Program C: sBPF v3 program with `0x9d` RETURN opcode (exact shape of P0 Bug #6!)
    let prog_v3 = assemble(&[
        insn(0xb7, 0, 0, 0, 123),   // pc 0: mov64 r0, 123
        insn(0x15, 1, 0, 1, 0),     // pc 1: jeq r1, 0, +1 (pc 3)
        insn(0x9d, 0, 0, 0, 0),     // pc 2: v3 RETURN (0x9d)
        insn(0x07, 0, 0, 0, 1),     // pc 3: add64 r0, 1
        insn(0x9d, 0, 0, 0, 0),     // pc 4: v3 RETURN (0x9d)
    ]);

    for &lazy in &[false, true] {
        let cfg = cfg_for(Version::V3);
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &prog_v3,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .expect("compile prog_v3");
        let ec = run_program(&prog, &prog_v3, 0, 0, 0);
        assert_eq!(ec, SbpfExitCode::Ok);
        let art = prog
            .export_validation_artifact(&prog_v3)
            .expect("export v3 artifact");
        let (ok, stdout, stderr) = run_lean_validator(&art);
        assert!(ok, "validator rejected valid sBPF v3 0x9d program (lazy={lazy}): {stderr}");
        println!("[prog_v3 lazy={lazy}] {stdout}");
    }
}

#[test]
fn validator_accepts_real_mainnet_pinocchio_token_and_pump_jup_elfs() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    // 1. Real mainnet `pinocchio_token_program.so` (Eager)
    let ptoken_path = manifest_dir.join("programs/pinocchio_token_program.so");
    if ptoken_path.exists() {
        let elf_bytes = std::fs::read(&ptoken_path).expect("read pinocchio_token_program.so");
        let loaded = parse_elf(&elf_bytes).expect("parse pinocchio_token_program.so");
        let cfg = cfg_for(loaded.version);
        let prog = SbpfCompiledProgram::compile_borrowed_tagged_calls(
            cfg,
            &loaded.text,
            loaded.entry_pc,
            false,
            &|_| true,
        )
        .expect("compile pinocchio_token_program.so eager");
        let art = prog
            .export_validation_artifact(&loaded.text)
            .expect("export pinocchio artifact");
        let (ok, stdout, stderr) = run_lean_validator(&art);
        assert!(ok, "validator rejected pinocchio_token_program.so: {stderr}");
        println!("[mainnet pinocchio_token_program.so eager] {stdout}");
    }

    // 2. Real mainnet Pump.fun & Jupiter v6 ELFs from bundled fixtures (Eager)
    let mut mainnet_elfs_validated = 0usize;
    for fixture_name in &["pump", "jup6"] {
        let gz_path = manifest_dir.join(format!("tests/fixtures/{fixture_name}.bin.gz"));
        assert!(gz_path.exists(), "missing bundled mainnet fixture {}", gz_path.display());
        let out = Command::new("gzip")
            .args(["-dc", gz_path.to_str().unwrap()])
            .output()
            .expect("gzip -dc fixture");
        assert!(out.status.success(), "gzip -dc failed for {fixture_name}");
        let buf = out.stdout;
        // Skip header: slot(8) + block_time(8) + mainnet_cu(8) + payer(32) = 56 bytes
        let mut off = 56usize;
        let n_progs = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        for pi in 0..n_progs {
            off += 32; // program pubkey
            let elf_len = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            let elf_bytes = &buf[off..off + elf_len];
            off += elf_len;
            if elf_len < 64 || &elf_bytes[0..4] != b"\x7fELF" {
                continue;
            }
            let Ok(loaded) = parse_elf(elf_bytes) else {
                continue;
            };
            let cfg = SbpfCompileConfig {
                version: loaded.version,
                text_vaddr: loaded.text_vaddr,
                stack_frame_size: 4096,
                max_call_depth: 64,
                validate_on_compile: false,
            };
            let prog = SbpfCompiledProgram::compile_borrowed_tagged_calls(
                cfg,
                &loaded.text,
                loaded.entry_pc,
                false,
                &|_| true,
            )
            .expect("compile mainnet ELF");
            let art = prog
                .export_validation_artifact(&loaded.text)
                .expect("export mainnet ELF artifact");
            let (ok, stdout, stderr) = run_lean_validator(&art);
            assert!(
                ok,
                "validator rejected mainnet ELF {fixture_name}[{pi}]: {stderr}"
            );
            println!("[mainnet {fixture_name} elf#{pi} eager] {stdout}");
            mainnet_elfs_validated += 1;
        }
    }
    assert!(
        mainnet_elfs_validated >= 5,
        "expected >= 5 real mainnet ELFs from pump + jup6 fixtures, got {mainnet_elfs_validated}"
    );
}

#[test]
fn validator_accepts_real_mainnet_lazy_arena_execution() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ptoken_path = manifest_dir.join("programs/pinocchio_token_program.so");
    assert!(ptoken_path.exists(), "missing pinocchio_token_program.so");

    let run_lazy_elf = |label: &str, elf_bytes: &[u8]| {
        let loaded = parse_elf(elf_bytes).expect("parse mainnet ELF");
        let cfg = SbpfCompileConfig {
            version: loaded.version,
            text_vaddr: loaded.text_vaddr,
            stack_frame_size: 4096,
            max_call_depth: 64,
            validate_on_compile: false,
        };
        let prog = SbpfCompiledProgram::compile_borrowed_tagged_calls(
            cfg,
            &loaded.text,
            loaded.entry_pc,
            true, // LazyArena mode!
            &|_| true,
        )
        .expect("compile mainnet ELF lazy");
        // Execute once with mapped rodata/stack/heap/input so `lazy_compile_cb` compiles
        // real mainnet entry batches on the fly into `DualMappedLazyArena`.
        let mut rodata = loaded.rodata.clone();
        let mut stack = vec![0u8; 4096 * 64];
        let mut heap = vec![0u8; 32 * 1024];
        let mut input = vec![0u8; 4096];
        let mut regs = [0u64; 11];
        regs[1] = 0x4_0000_0000;
        regs[10] = 0x2_0000_0000 + 4096;
        let mut ctx = SbpfJitContext::new_for_invoke(50_000, 0, &regs);
        ctx.fixed_regions[1] = TlbEntry {
            vaddr: loaded.rodata_vaddr,
            read_len: rodata.len() as u64,
            write_len: 0,
            host_ptr: rodata.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: 0x2_0000_0000,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: 0x3_0000_0000,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
        ctx.tlb[tlb_bucket(0x4_0000_0000)] = TlbEntry {
            vaddr: 0x4_0000_0000,
            read_len: input.len() as u64,
            write_len: input.len() as u64,
            host_ptr: input.as_mut_ptr() as u64,
        };
        let _ec = unsafe {
            prog.run_with_text_resolved_syscalls(
                &mut ctx,
                loaded.entry_pc,
                &loaded.text,
                &|_| None,
                &|_| None,
                dummy_trampoline,
            )
        };
        let art = prog
            .export_validation_artifact(&loaded.text)
            .expect("export mainnet LazyArena artifact");
        let (ok, stdout, stderr) = run_lean_validator(&art);
        assert!(ok, "validator rejected mainnet LazyArena {label}: {stderr}");
        println!("[mainnet {label} lazy] {stdout}");
    };

    let ptoken_bytes = std::fs::read(&ptoken_path).expect("read pinocchio_token_program.so");
    run_lazy_elf("pinocchio_token_program.so", &ptoken_bytes);

    for fixture_name in &["pump", "jup6"] {
        let gz_path = manifest_dir.join(format!("tests/fixtures/{fixture_name}.bin.gz"));
        let out = Command::new("gzip")
            .args(["-dc", gz_path.to_str().unwrap()])
            .output()
            .expect("gzip -dc fixture");
        assert!(out.status.success());
        let buf = out.stdout;
        let off = 56 + 4 + 32;
        let elf_len = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        let elf0 = &buf[off + 4..off + 4 + elf_len];
        run_lazy_elf(&format!("{fixture_name} elf#0"), elf0);
    }
}

// ============================================================================
// 2. FIVE REQUIRED NEGATIVE MUTATION TESTS (Reproducing P0 Bugs #1, #3, #4, #5, #6!)
// ============================================================================

#[test]
fn negative_mutation_1_catches_p0_bug1_wrong_fallthrough() {
    // Build a real 2-block straight-line program where block 0 (pc 0..2) falls through to block 1 (pc 2..4).
    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 10),   // pc 0: mov r0, 10
        insn(0x15, 1, 0, 2, 0),    // pc 1: jeq r1, 0, +2 (pc 4)  -- falls through to pc 2!
        insn(0x07, 0, 0, 0, 5),    // pc 2: add r0, 5
        insn(0x05, 0, 0, 1, 0),    // pc 3: ja +1 (pc 5)
        insn(0xb7, 0, 0, 0, 99),   // pc 4: mov r0, 99
        insn(0x95, 0, 0, 0, 0),    // pc 5: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None)
        .expect("compile lazy");
    assert_eq!(run_program(&prog, &text, 0, 1, 0), SbpfExitCode::Ok);
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, _, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline must pass: {err0}");

    // Mutate block[1]'s `start_pc` from `2` to `1` (exact P0 Bug #1 shape: block 0 falls through
    // into a block whose `start_pc` is `leaders[idx + 1]` instead of `expectedFtPc`!).
    let blocks = parse_artifact_blocks(&art);
    assert!(blocks.len() >= 2);
    let (b1_off, b1_sp, b1_ic) = blocks[1];
    let old_line = format!("block={b1_off},{b1_sp},{b1_ic}");
    let bad_sp = if b1_sp == 1 { 4 } else { 1 };
    let bad_line = format!("block={b1_off},{bad_sp},{b1_ic}");
    let mutated = art.replacen(&old_line, &bad_line, 1);

    let (ok, stdout, stderr) = run_lean_validator(&mutated);
    assert!(
        !ok && stderr.contains("ERR_CFG_FALLTHROUGH"),
        "expected ERR_CFG_FALLTHROUGH for P0 Bug #1 mutation, got ok={ok} stdout='{stdout}' stderr='{stderr}'"
    );
    println!("[Mutation 1 / P0 Bug #1 CAUGHT] {stderr}");
}

#[test]
fn negative_mutation_2_catches_p0_bug3_header_oob_and_cu_mismatch() {
    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 7),
        insn(0x07, 0, 0, 0, 3),
        insn(0x95, 0, 0, 0, 0),
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None)
        .expect("compile lazy");
    assert_eq!(run_program(&prog, &text, 0, 0, 0), SbpfExitCode::Ok);
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, _, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline must pass: {err0}");

    // Sub-mutation 2a: `bo + 8 > used_bytes` (exact P0 Bug #3 where `detect_header_mode` used
    // `code_bytes()` instead of `used_bytes()`!).
    let blocks = parse_artifact_blocks(&art);
    let (b0_off, _, _) = blocks[0];
    let old_used = format!("used_bytes={}", parse_artifact_field(&art, "used_bytes"));
    let bad_used = format!("used_bytes={}", b0_off + 4);
    let mutated_oob = art.replacen(&old_used, &bad_used, 1);
    let (ok_oob, _, stderr_oob) = run_lean_validator(&mutated_oob);
    assert!(
        !ok_oob && stderr_oob.contains("ERR_HEADER_BOUNDS"),
        "expected ERR_HEADER_BOUNDS for P0 Bug #3a mutation, got ok={ok_oob} stderr='{stderr_oob}'"
    );
    println!("[Mutation 2a / P0 Bug #3 OOB CAUGHT] {stderr_oob}");

    // Sub-mutation 2b: Corrupt CU immediate byte in block 0's `sub qword [r15], k` header (`49 83 2F k` or `49 81 2F k32`).
    let mut x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    assert!(x64[b0_off] == 0x49 && (x64[b0_off + 1] == 0x83 || x64[b0_off + 1] == 0x81) && x64[b0_off + 2] == 0x2F);
    x64[b0_off + 3] = x64[b0_off + 3].wrapping_add(1); // wrong CU count!
    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));
    let bad_hex = format!("x64_hex={}", bytes_to_hex(&x64));
    let mutated_cu = art.replacen(&old_hex, &bad_hex, 1);
    let (ok_cu, _, stderr_cu) = run_lean_validator(&mutated_cu);
    assert!(
        !ok_cu && stderr_cu.contains("ERR_HEADER_CU"),
        "expected ERR_HEADER_CU for P0 Bug #3b mutation, got ok={ok_cu} stderr='{stderr_cu}'"
    );
    println!("[Mutation 2b / P0 Bug #3 CU Mismatch CAUGHT] {stderr_cu}");
}

#[test]
fn negative_mutation_3_catches_p0_bug4_unresolved_rel32_zero_fixup() {
    // Pad block 1 past 127 bytes so Pass 46A keeps `jeq r1, 0, +32` as a 6-byte `0F 84 rel32`!
    let mut prog_insns = vec![insn(0x15, 1, 0, 32, 0)]; // pc 0: jeq r1, 0, +32 (pc 33)
    for k in 1..=32 {
        prog_insns.push(insn(0x07, 0, 0, 0, k * 1000)); // add64 r0, imm32 (7 bytes each -> >220B)
    }
    prog_insns.push(insn(0x95, 0, 0, 0, 0)); // pc 33: exit
    let text = assemble(&prog_insns);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("compile eager");
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, _, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline must pass: {err0}");

    // Find the `0F 8x rel32` conditional jump inside block 0 and zero its `rel32` displacement
    // (reproducing P0 Bug #4 where `e.fixups_hot` left `jb +0` / `je +0` unpatched!).
    let blocks = parse_artifact_blocks(&art);
    let (b0_off, _, _) = blocks[0];
    let mut x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    // Skip CU header (`49 83 2F k 0F 88 rel32` = 10B) and zero the first `0F 8x` inside the body!
    let mut patched = false;
    for pos in (b0_off + 10)..x64.len().saturating_sub(6) {
        if x64[pos] == 0x0F && (0x80..=0x8F).contains(&x64[pos + 1]) {
            x64[pos + 2..pos + 6].copy_from_slice(&0u32.to_le_bytes());
            patched = true;
            break;
        }
    }
    assert!(patched, "failed to locate body 0F 8x branch to mutate");

    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));
    let bad_hex = format!("x64_hex={}", bytes_to_hex(&x64));
    let mutated = art.replacen(&old_hex, &bad_hex, 1);

    let (ok, stdout, stderr) = run_lean_validator(&mutated);
    assert!(
        !ok && stderr.contains("ERR_UNRESOLVED_FIXUP"),
        "expected ERR_UNRESOLVED_FIXUP for P0 Bug #4 mutation, got ok={ok} stdout='{stdout}' stderr='{stderr}'"
    );
    println!("[Mutation 3 / P0 Bug #4 Unresolved Fixup CAUGHT] {stderr}");
}

#[test]
fn negative_mutation_4_catches_p0_bug5_clobbered_guest_register() {
    // Pure ALU + exit block starting at pc 0 modifying ONLY `r0` (never touches `r2` = `rsi`!).
    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 42),   // pc 0: mov r0, 42
        insn(0x07, 0, 0, 0, 100),  // pc 1: add r0, 100
        insn(0x95, 0, 0, 0, 0),    // pc 2: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("compile eager");
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, stdout0, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline must pass: {err0}");
    assert!(
        stdout0.contains("pure_alu=1/1(100%)"),
        "expected block 0 to be semantically verified before mutation, got: {stdout0}"
    );

    // Locate Block 0 (start_pc == 0) and mutate `mov r8d, 42` (`41 B8 2A 00 00 00`) into
    // `mov esi, 42` (`40 BE 2A 00 00 00`), clobbering untouched guest `r2` (`rsi`)!
    let blocks = parse_artifact_blocks(&art);
    let &(b0_off, _, _) = blocks.iter().find(|&&(_, sp, _)| sp == 0).expect("block sp=0");
    let mut x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    let body_off = b0_off + 10; // after 10B mode1 CU header
    assert_eq!(x64[body_off], 0x41, "expected REX.B mov r8d");
    assert_eq!(x64[body_off + 1], 0xB8, "expected mov imm32 opcode");
    x64[body_off] = 0x40;     // REX (B=0)
    x64[body_off + 1] = 0xBE; // opcode B8 + 6 (`rsi` = guest `r2`!)

    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));
    let bad_hex = format!("x64_hex={}", bytes_to_hex(&x64));
    let mutated = art.replacen(&old_hex, &bad_hex, 1);

    let (ok, stdout, stderr) = run_lean_validator(&mutated);
    assert!(
        !ok && stderr.contains("ERR_SEMANTIC_BLOCK"),
        "expected ERR_SEMANTIC_BLOCK for P0 Bug #5 register-clobber mutation, got ok={ok} stdout='{stdout}' stderr='{stderr}'"
    );
    println!("[Mutation 4 / P0 Bug #5 Guest Register Clobber CAUGHT] {stderr}");
}

#[test]
fn negative_mutation_5_catches_p0_bug6_v3_return_0x9d_misclassification() {
    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 5),     // pc 0: mov r0, 5
        insn(0x9d, 0, 0, 0, 0),     // pc 1: v3 RETURN (0x9d)
        insn(0xb7, 0, 0, 0, 9),     // pc 2: mov r0, 9
        insn(0x9d, 0, 0, 0, 0),     // pc 3: v3 RETURN (0x9d)
    ]);
    let cfg = cfg_for(Version::V3);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("compile eager v3");
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, _, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline must pass: {err0}");

    // Mutate block 0 (sp=0, ic=2) to pretend `0x9d` at pc 1 did NOT terminate the block
    // (claiming ic=3 spanning across `0x9d` AND matching CU header k=3 — reproducing P0 Bug #6!).
    let blocks = parse_artifact_blocks(&art);
    let &(b0_off, b0_sp, b0_ic) = blocks.iter().find(|&&(_, sp, _)| sp == 0).expect("block sp=0");
    assert_eq!(b0_ic, 2);
    let mut x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    x64[b0_off + 3] = 3; // match mutated ic=3 in CU header so it reaches the v3 `0x9d` check!

    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));
    let bad_hex = format!("x64_hex={}", bytes_to_hex(&x64));
    let old_blk = format!("block={b0_off},{b0_sp},{b0_ic}");
    let bad_blk = format!("block={b0_off},{b0_sp},3");
    let mutated = art
        .replacen(&old_hex, &bad_hex, 1)
        .replacen(&old_blk, &bad_blk, 1);

    let (ok, stdout, stderr) = run_lean_validator(&mutated);
    assert!(
        !ok && stderr.contains("ERR_V3_RETURN_CLASSIFICATION"),
        "expected ERR_V3_RETURN_CLASSIFICATION for P0 Bug #6 mutation, got ok={ok} stdout='{stdout}' stderr='{stderr}'"
    );
    println!("[Mutation 5 / P0 Bug #6 V3 0x9d Return Misclassification CAUGHT] {stderr}");
}

// ============================================================================
// 3. TIER 1 / TIER 2 / TIER 3 NEGATIVE MUTATION TESTS
// ============================================================================

#[test]
fn negative_mutation_6_tier1_memory_wrong_width_offset_and_clobber() {
    // Stack-fast + direct-mapped memory block:
    //   pc 0: stxdw [r10 - 16], r1
    //   pc 1: ldxw  r0, [r10 - 16]   (4-byte load -> `mov r11d, [rcx - 16]`)
    //   pc 2: ldxw  r3, [r2 + 0]     (direct-mapped 4B load -> `call LBL_MEM_R4; mov r8d, [rax]`)
    //   pc 3: add64 r0, r3
    //   pc 4: exit
    let text = assemble(&[
        insn(0x7b, 10, 1, -16, 0),  // pc 0: stxdw [r10-16], r1
        insn(0x61, 0, 10, -16, 0),  // pc 1: ldxw  r0, [r10-16]
        insn(0x61, 3, 2, 0, 0),     // pc 2: ldxw  r3, [r2+0]
        insn(0x0f, 0, 3, 0, 0),     // pc 3: add64 r0, r3
        insn(0x95, 0, 0, 0, 0),     // pc 4: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("compile tier1 mem");
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, stdout0, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline tier1 mem must pass: {err0}");
    assert!(
        stdout0.contains("t1_mem_br=1/1"),
        "expected baseline tier1 mem block verified, got: {stdout0}"
    );

    let blocks = parse_artifact_blocks(&art);
    let &(b0_off, _, _) = blocks.iter().find(|&&(_, sp, _)| sp == 0).expect("block sp=0");
    let orig_x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));

    // 6a. Mutate stack-fast 4B load `mov r8d, [rcx - 16]` (`r0` = `r8`: `44 8B 41 F0` or `44 8B 81 F0 FF FF FF`)
    //     offset `-16` (`0xF0`) -> `-24` (`0xE8`)!
    let mut x64_off = orig_x64.clone();
    let mut load_pos = None;
    let mut is_disp32 = false;
    for pos in (b0_off + 10)..x64_off.len().saturating_sub(7) {
        if x64_off[pos] == 0x44
            && x64_off[pos + 1] == 0x8B
            && x64_off[pos + 2] == 0x41
            && (x64_off[pos + 3] == 0x70 || x64_off[pos + 3] == 0xF0)
        {
            load_pos = Some(pos);
            is_disp32 = false;
            break;
        }
        if x64_off[pos] == 0x44 && x64_off[pos + 1] == 0x8B && x64_off[pos + 2] == 0x81
            && (&x64_off[pos + 3..pos + 7] == &(-16i32).to_le_bytes()
                || &x64_off[pos + 3..pos + 7] == &(112i32).to_le_bytes())
        {
            load_pos = Some(pos);
            is_disp32 = true;
            break;
        }
    }
    let lpos = load_pos.expect("failed to find stack-fast load [rcx+112]/[rcx-16] to mutate");
    if is_disp32 {
        x64_off[lpos + 3..lpos + 7].copy_from_slice(&(-24i32).to_le_bytes());
    } else {
        x64_off[lpos + 3] = x64_off[lpos + 3].wrapping_sub(8);
    }
    let mut_off = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64_off)), 1);
    let (ok_a, _, err_a) = run_lean_validator(&mut_off);
    assert!(!ok_a && err_a.contains("ERR_TIER1_MEM"), "expected ERR_TIER1_MEM for wrong stack offset, got ok={ok_a} err='{err_a}'");
    println!("[Mutation 6a / Tier 1 Wrong Stack Offset CAUGHT] {err_a}");

    // 6b. Mutate direct-mapped 4B load after `call LBL_MEM_R4` (`r3` = `r9`: `44 8B 48 FD` = `load32 r9, [rax-3]`
    //     or `44 8B 08` = `load32 r9, [rax]`) into 8B load (`REX.W=1`) — wrong width!
    let mut x64_w = orig_x64.clone();
    let mut patched_w = false;
    for pos in (b0_off + 10)..x64_w.len().saturating_sub(4) {
        if x64_w[pos] == 0x44
            && x64_w[pos + 1] == 0x8B
            && (x64_w[pos + 2] == 0x08 || (x64_w[pos + 2] == 0x48 && x64_w[pos + 3] == 0xFD))
        {
            x64_w[pos] = 0x4C; // REX.W=1 -> 8B load instead of 4B load after LBL_MEM_R4!
            patched_w = true;
            break;
        }
    }
    assert!(patched_w, "failed to find direct-mapped load32 [rax] to mutate");
    let mut_w = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64_w)), 1);
    let (ok_b, _, err_b) = run_lean_validator(&mut_w);
    assert!(!ok_b && err_b.contains("ERR_TIER1_MEM"), "expected ERR_TIER1_MEM for wrong load width, got ok={ok_b} err='{err_b}'");
    println!("[Mutation 6b / Tier 1 Wrong Load Width CAUGHT] {err_b}");

    // 6c. Mutate destination register of stack-fast load (`mov r8d, [rcx-16]` -> `mov r13d, [rcx-16]`),
    //     clobbering untouched guest `r8` (`r13`) inside a memory block!
    let mut x64_clob = orig_x64;
    x64_clob[lpos + 2] = if is_disp32 { 0xA9 } else { 0x69 }; // reg=r13 (untouched guest r8!)
    let mut_clob = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64_clob)), 1);
    let (ok_c, _, err_c) = run_lean_validator(&mut_clob);
    assert!(!ok_c && err_c.contains("ERR_SEMANTIC_BLOCK"), "expected ERR_SEMANTIC_BLOCK for mem-block clobber, got ok={ok_c} err='{err_c}'");
    println!("[Mutation 6c / Tier 1 Mem-Block Guest Reg Clobber CAUGHT] {err_c}");
}

#[test]
fn negative_mutation_7_tier1_branch_weakened_and_signed_cond() {
    // Unsigned `jgt r1, 10, +1` at `pc 1` falling through to join block `pc 2` (2 preds -> block[0]
    // terminates right at `pc 1: jgt r1, 10, +1`, NOT coalesced past `pc 2`!):
    let text = assemble(&[
        insn(0x15, 2, 0, 1, 0),     // pc 0: jeq r2, 0, +1 (pc 2)
        insn(0x25, 1, 0, 1, 10),    // pc 1: jgt r1, 10, +1 (pc 3) -- block-terminating Jcc!
        insn(0xb7, 0, 0, 0, 1),     // pc 2: mov r0, 1
        insn(0x95, 0, 0, 0, 0),     // pc 3: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("compile tier1 branch");
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, _, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline branch must pass: {err0}");

    let blocks = parse_artifact_blocks(&art);
    let &(b0_off, _, _) = blocks.iter().find(|&&(_, sp, _)| sp == 0).expect("block sp=0");
    let b0_end = blocks
        .iter()
        .filter(|&&(bo, _, _)| bo > b0_off)
        .map(|&(bo, _, _)| bo)
        .min()
        .unwrap_or(usize::MAX);
    let orig_x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));

    // Locate `ja` strictly inside block `sp == 0` — either 6-byte `0F 87 rel32` or Pass 46A
    // compacted 2-byte `77 rel8` at the tail of block 0!
    let block_end = b0_end.min(orig_x64.len());
    let mut jcc_loc: Option<(usize, bool)> = None; // (cc_byte_offset, is_rel8)
    if block_end >= b0_off + 12 && orig_x64[block_end - 2] == 0x77 {
        jcc_loc = Some((block_end - 2, true));
    } else if block_end >= b0_off + 16 {
        for pos in (b0_off + 10)..=(block_end - 6) {
            if orig_x64[pos] == 0x0F && orig_x64[pos + 1] == 0x87 {
                jcc_loc = Some((pos + 1, false));
                break;
            }
        }
    }
    let (cc_pos, is_rel8) = jcc_loc.expect("failed to locate `0F 87` or `77` (ja) in block sp=0");

    // 7a. Weaken `ja` (`0F 87`/`77`) -> `jae` (`0F 83`/`73`, strict -> non-strict!)
    let mut x64_ae = orig_x64.clone();
    x64_ae[cc_pos] = if is_rel8 { 0x73 } else { 0x83 };
    let mut_ae = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64_ae)), 1);
    let (ok_ae, _, err_ae) = run_lean_validator(&mut_ae);
    assert!(!ok_ae && err_ae.contains("ERR_TIER1_BRANCH"), "expected ERR_TIER1_BRANCH for ja->jae, got ok={ok_ae} err='{err_ae}'");
    println!("[Mutation 7a / Tier 1 Weakened ja->jae CAUGHT] {err_ae}");

    // 7b. Signedness bug: `ja` (`0F 87`/`77`, unsigned) -> `jg` (`0F 8F`/`7F`, signed!)
    let mut x64_g = orig_x64;
    x64_g[cc_pos] = if is_rel8 { 0x7F } else { 0x8F };
    let mut_g = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64_g)), 1);
    let (ok_g, _, err_g) = run_lean_validator(&mut_g);
    assert!(!ok_g && err_g.contains("ERR_TIER1_BRANCH"), "expected ERR_TIER1_BRANCH for ja->jg, got ok={ok_g} err='{err_g}'");
    println!("[Mutation 7b / Tier 1 Unsigned->Signed ja->jg CAUGHT] {err_g}");
}

#[test]
fn negative_mutation_8_tier2_rce_oob_span_and_missing_write_check() {
    let parse_named_helper = |art: &str, name: &str| -> i64 {
        let pat = format!("helper={name},");
        art.lines()
            .find_map(|l| l.strip_prefix(&pat))
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(0)
    };

    // Part A: Pass 20A specialized `LBL_RCE_W_15` (`[r1+0]` load + `[r1+8]` store, span = 16):
    let text_spec = assemble(&[
        insn(0x79, 0, 1, 0, 0),     // pc 0: ldxdw r0, [r1+0]
        insn(0x7b, 1, 2, 8, 0),     // pc 1: stxdw [r1+8], r2
        insn(0x0f, 0, 2, 0, 0),     // pc 2: add64 r0, r2
        insn(0x95, 0, 0, 0, 0),     // pc 3: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog_spec = SbpfCompiledProgram::compile_with_mode(cfg, &text_spec, 0, false, &|_| false, &|_| None)
        .expect("compile tier2 spec rce");
    let art_spec = prog_spec.export_validation_artifact(&text_spec).expect("export spec");
    let (ok0, stdout0, err0) = run_lean_validator(&art_spec);
    assert!(ok0, "baseline spec RCE must pass: {err0}");
    assert!(stdout0.contains("t2_rce=1/1"), "expected spec RCE verified, got: {stdout0}");

    let blocks_s = parse_artifact_blocks(&art_spec);
    let &(b0_off_s, _, _) = blocks_s.iter().find(|&&(_, sp, _)| sp == 0).expect("block sp=0");
    let orig_x64_s = hex_to_bytes(parse_artifact_field(&art_spec, "x64_hex"));
    let old_hex_s = format!("x64_hex={}", parse_artifact_field(&art_spec, "x64_hex"));
    let rce_w_15 = parse_named_helper(&art_spec, "rce_w_15");
    let rce_w_7 = parse_named_helper(&art_spec, "rce_w_7");
    let rce_r_15 = parse_named_helper(&art_spec, "rce_r_15");
    assert!(rce_w_15 > 0 && rce_w_7 > 0 && rce_r_15 > 0);

    // 8a-spec: redirect `call LBL_RCE_W_15` -> `call LBL_RCE_W_7` (too-small span 8 < 16!)
    let mut x64_small = orig_x64_s.clone();
    let mut patched_small = false;
    for pos in (b0_off_s + 10)..x64_small.len().saturating_sub(5) {
        if x64_small[pos] == 0xE8 {
            let rel = i32::from_le_bytes(x64_small[pos + 1..pos + 5].try_into().unwrap()) as i64;
            if (pos as i64) + 5 + rel == rce_w_15 {
                let bad_rel = (rce_w_7 - ((pos as i64) + 5)) as i32;
                x64_small[pos + 1..pos + 5].copy_from_slice(&bad_rel.to_le_bytes());
                patched_small = true;
                break;
            }
        }
    }
    assert!(patched_small, "failed to locate `call LBL_RCE_W_15`");
    let mut_small = art_spec.replacen(&old_hex_s, &format!("x64_hex={}", bytes_to_hex(&x64_small)), 1);
    let (ok_sm, _, err_sm) = run_lean_validator(&mut_small);
    assert!(!ok_sm && err_sm.contains("ERR_TIER2_RCE"), "expected ERR_TIER2_RCE for spec span 16->8, got ok={ok_sm} err='{err_sm}'");
    println!("[Mutation 8a-spec / Tier 2 Spec RCE Span Too Small CAUGHT] {err_sm}");

    // 8b-spec: redirect `call LBL_RCE_W_15` -> `call LBL_RCE_R_15` (missing CoW write check!)
    let mut x64_scow = orig_x64_s;
    let mut patched_scow = false;
    for pos in (b0_off_s + 10)..x64_scow.len().saturating_sub(5) {
        if x64_scow[pos] == 0xE8 {
            let rel = i32::from_le_bytes(x64_scow[pos + 1..pos + 5].try_into().unwrap()) as i64;
            if (pos as i64) + 5 + rel == rce_w_15 {
                let bad_rel = (rce_r_15 - ((pos as i64) + 5)) as i32;
                x64_scow[pos + 1..pos + 5].copy_from_slice(&bad_rel.to_le_bytes());
                patched_scow = true;
                break;
            }
        }
    }
    assert!(patched_scow, "failed to locate `call LBL_RCE_W_15` for CoW mutation");
    let mut_scow = art_spec.replacen(&old_hex_s, &format!("x64_hex={}", bytes_to_hex(&x64_scow)), 1);
    let (ok_sc, _, err_sc) = run_lean_validator(&mut_scow);
    assert!(!ok_sc && err_sc.contains("ERR_TIER2_RCE"), "expected ERR_TIER2_RCE for spec RCE missing write check, got ok={ok_sc} err='{err_sc}'");
    println!("[Mutation 8b-spec / Tier 2 Spec RCE Missing Write/CoW Check CAUGHT] {err_sc}");

    // Part B: Pass 31B `LBL_RCE_RESOLVE_CONST_W` on v0 (`global_rcx_r10 = true`, `[r1+0]` load + `[r1+12]` store, span = 20, span-1 = 19):
    let text = assemble(&[
        insn(0x79, 0, 1, 0, 0),     // pc 0: ldxdw r0, [r1+0]
        insn(0x7b, 1, 2, 12, 0),    // pc 1: stxdw [r1+12], r2
        insn(0x0f, 0, 2, 0, 0),     // pc 2: add64 r0, r2
        insn(0x95, 0, 0, 0, 0),     // pc 3: exit
    ]);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("compile tier2 const rce");
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok1, stdout1, err1) = run_lean_validator(&art);
    assert!(ok1, "baseline const RCE must pass: {err1}");
    assert!(stdout1.contains("t2_rce=1/1"), "expected const RCE window verified, got: {stdout1}");

    let blocks = parse_artifact_blocks(&art);
    let &(b0_off, _, _) = blocks.iter().find(|&&(_, sp, _)| sp == 0).expect("block sp=0");
    let orig_x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));

    // 8a-const: Off-by-one RCE span mutation: `mov qword [rbp-48], 19` (disp8 or disp32) -> `18`!
    let mut x64_span = orig_x64.clone();
    let mut patched_span = false;
    for pos in (b0_off + 10)..x64_span.len().saturating_sub(8) {
        if x64_span[pos..pos + 4] == [0x48, 0xC7, 0x45, 0xD0]
            && &x64_span[pos + 4..pos + 8] == &19u32.to_le_bytes()
        {
            x64_span[pos + 4..pos + 8].copy_from_slice(&18u32.to_le_bytes());
            patched_span = true;
            break;
        }
        if pos + 11 <= x64_span.len()
            && x64_span[pos..pos + 7] == [0x48, 0xC7, 0x85, 0xD0, 0xFF, 0xFF, 0xFF]
            && &x64_span[pos + 7..pos + 11] == &19u32.to_le_bytes()
        {
            x64_span[pos + 7..pos + 11].copy_from_slice(&18u32.to_le_bytes());
            patched_span = true;
            break;
        }
    }
    assert!(patched_span, "failed to locate `mov qword [rbp-48], 19` (span-1) RCE immediate");
    let mut_span = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64_span)), 1);
    let (ok_s, _, err_s) = run_lean_validator(&mut_span);
    assert!(!ok_s && err_s.contains("ERR_TIER2_RCE"), "expected ERR_TIER2_RCE for off-by-one const span, got ok={ok_s} err='{err_s}'");
    println!("[Mutation 8a / Tier 2 Const RCE Off-By-One Span CAUGHT] {err_s}");

    // 8b-const: Missing CoW write check mutation: redirect `call LBL_RCE_RESOLVE_CONST_W` -> `call LBL_RCE_RESOLVE_CONST_R`!
    let rce_const_r = parse_named_helper(&art, "rce_const_r");
    let rce_const_w = parse_named_helper(&art, "rce_const_w");
    assert!(rce_const_r > 0 && rce_const_w > 0 && rce_const_r != rce_const_w);
    let mut x64_cow = orig_x64;
    let mut patched_cow = false;
    for pos in (b0_off + 10)..x64_cow.len().saturating_sub(5) {
        if x64_cow[pos] == 0xE8 {
            let rel = i32::from_le_bytes(x64_cow[pos + 1..pos + 5].try_into().unwrap()) as i64;
            if (pos as i64) + 5 + rel == rce_const_w {
                let bad_rel = (rce_const_r - ((pos as i64) + 5)) as i32;
                x64_cow[pos + 1..pos + 5].copy_from_slice(&bad_rel.to_le_bytes());
                patched_cow = true;
                break;
            }
        }
    }
    assert!(patched_cow, "failed to locate `call LBL_RCE_RESOLVE_CONST_W`");
    let mut_cow = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64_cow)), 1);
    let (ok_c, _, err_c) = run_lean_validator(&mut_cow);
    assert!(!ok_c && err_c.contains("ERR_TIER2_RCE"), "expected ERR_TIER2_RCE for const RCE missing write check, got ok={ok_c} err='{err_c}'");
    println!("[Mutation 8b / Tier 2 Const RCE Missing Write/CoW Check CAUGHT] {err_c}");

    // Part C: Generic `LBL_RCE_RESOLVE_W` on v2 (`!host_r10`, `[r1+0]` load + `[r1+12]` store, span = 20, span-1 = 19):
    let text_v2 = assemble(&[
        insn(0x3c, 0, 1, 0, 0),     // pc 0: ldxdw r0, [r1+0] (v2 move_mem_classes)
        insn(0x9f, 1, 2, 12, 0),    // pc 1: stxdw [r1+12], r2 (v2 move_mem_classes)
        insn(0x0f, 0, 2, 0, 0),     // pc 2: add64 r0, r2
        insn(0x95, 0, 0, 0, 0),     // pc 3: exit
    ]);
    let prog_v2 = SbpfCompiledProgram::compile_with_mode(cfg_for(Version::V2), &text_v2, 0, false, &|_| false, &|_| None)
        .expect("compile tier2 generic v2 rce");
    let art_v2 = prog_v2.export_validation_artifact(&text_v2).expect("export v2");
    let (ok_v2, stdout_v2, err_v2) = run_lean_validator(&art_v2);
    assert!(ok_v2, "baseline v2 generic RCE must pass: {err_v2}");
    assert!(stdout_v2.contains("t2_rce=1/1"), "expected v2 generic RCE window verified, got: {stdout_v2}");
    let blocks_v2 = parse_artifact_blocks(&art_v2);
    let &(b0_off_v2, _, _) = blocks_v2.iter().find(|&&(_, sp, _)| sp == 0).expect("v2 block sp=0");
    let orig_v2 = hex_to_bytes(parse_artifact_field(&art_v2, "x64_hex"));
    let old_hex_v2 = format!("x64_hex={}", parse_artifact_field(&art_v2, "x64_hex"));
    let mut x64_v2_span = orig_v2.clone();
    let mut patched_v2_span = false;
    for pos in (b0_off_v2 + 10)..x64_v2_span.len().saturating_sub(5) {
        if x64_v2_span[pos] == 0xBA && &x64_v2_span[pos + 1..pos + 5] == &19u32.to_le_bytes() {
            x64_v2_span[pos + 1..pos + 5].copy_from_slice(&18u32.to_le_bytes());
            patched_v2_span = true;
            break;
        }
    }
    assert!(patched_v2_span, "failed to locate `mov edx, 19` (span-1) in v2 generic RCE");
    let mut_v2_span = art_v2.replacen(&old_hex_v2, &format!("x64_hex={}", bytes_to_hex(&x64_v2_span)), 1);
    let (ok_v2s, _, err_v2s) = run_lean_validator(&mut_v2_span);
    assert!(!ok_v2s && err_v2s.contains("ERR_TIER2_RCE"), "expected ERR_TIER2_RCE for v2 off-by-one span, got ok={ok_v2s} err='{err_v2s}'");
    println!("[Mutation 8a-v2 / Tier 2 Generic RCE Off-By-One Span CAUGHT] {err_v2s}");
}

#[test]
fn negative_mutation_9_tier2_pure_leaf_superblock_wrong_cu() {
    // Use real mainnet Jupiter v6 ELF #3 (sBPF v3, which emits 3 real `PureLeafSuperblock`s!)
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let gz_path = manifest_dir.join("tests/fixtures/jup6.bin.gz");
    let out = Command::new("gzip")
        .args(["-dc", gz_path.to_str().unwrap()])
        .output()
        .expect("gzip -dc jup6");
    assert!(out.status.success());
    let buf = out.stdout;
    let mut off = 56usize;
    let n_progs = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
    off += 4;
    let mut elf3 = None;
    for pi in 0..n_progs {
        off += 32;
        let elf_len = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if pi == 3 {
            elf3 = Some(&buf[off..off + elf_len]);
            break;
        }
        off += elf_len;
    }
    let loaded = parse_elf(elf3.expect("jup6 elf#3")).expect("parse jup6 elf#3");
    let cfg = SbpfCompileConfig {
        version: loaded.version,
        text_vaddr: loaded.text_vaddr,
        stack_frame_size: 4096,
        max_call_depth: 64,
        validate_on_compile: false,
    };
    let prog = SbpfCompiledProgram::compile_borrowed_tagged_calls(cfg, &loaded.text, loaded.entry_pc, false, &|_| true)
        .expect("compile jup6 elf#3");
    let art = prog.export_validation_artifact(&loaded.text).expect("export");
    let (ok0, stdout0, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline jup6[3] must pass: {err0}");
    assert!(
        stdout0.contains("t2_leaf=3/3"),
        "expected 3 PureLeafSuperblocks verified on jup6[3], got: {stdout0}"
    );

    // Find the first `PureLeafSuperblock` / zero-push wrapper block (`mov rdx, [r15+3376]` 7-insn
    // header with `sub [r15], sb_k` at +23, OR 5-insn `lea rcx, [r15+lim]; cmp [r15+3376], rcx`
    // header with `sub [r15], sb_k` at +20) and corrupt `sb_k` by +1!
    let blocks = parse_artifact_blocks(&art);
    let mut x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    let mut patched = false;
    for &(bo, _, _) in &blocks {
        if bo + 27 < x64.len()
            && x64[bo] == 0x49
            && x64[bo + 1] == 0x8B
            && x64[bo + 2] == 0x97
            && x64[bo + 23] == 0x49
            && x64[bo + 24] == 0x83
            && x64[bo + 25] == 0x2F
        {
            x64[bo + 26] = x64[bo + 26].wrapping_add(1); // wrong sb_k!
            patched = true;
            break;
        }
        if bo + 18 < x64.len()
            && x64[bo] == 0x49
            && x64[bo + 1] == 0x83
            && x64[bo + 2] == 0xBF
            && x64[bo + 14] == 0x49
            && x64[bo + 15] == 0x83
            && x64[bo + 16] == 0x2F
        {
            x64[bo + 17] = x64[bo + 17].wrapping_add(1); // wrong sb_k!
            patched = true;
            break;
        }
        if bo + 20 < x64.len()
            && x64[bo] == 0x49
            && x64[bo + 1] == 0x8B
            && x64[bo + 2] == 0x97
            && x64[bo + 7] == 0x48
            && x64[bo + 8] == 0x85
            && x64[bo + 9] == 0xD2
            && x64[bo + 16] == 0x49
            && x64[bo + 17] == 0x83
            && x64[bo + 18] == 0x2F
        {
            x64[bo + 19] = x64[bo + 19].wrapping_add(1); // wrong sb_k!
            patched = true;
            break;
        }
        if bo + 24 < x64.len()
            && x64[bo] == 0x49
            && x64[bo + 1] == 0x8D
            && x64[bo + 2] == 0x8F
            && x64[bo + 7] == 0x49
            && x64[bo + 8] == 0x39
            && x64[bo + 9] == 0x8F
            && x64[bo + 20] == 0x49
            && x64[bo + 21] == 0x83
            && x64[bo + 22] == 0x2F
        {
            x64[bo + 23] = x64[bo + 23].wrapping_add(1); // wrong sb_k!
            patched = true;
            break;
        }
    }
    assert!(patched, "failed to locate PureLeafSuperblock `sub [r15], sb_k`");
    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));
    let mutated = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64)), 1);
    let (ok, _, err) = run_lean_validator(&mutated);
    assert!(!ok && err.contains("ERR_TIER2_PURE_LEAF"), "expected ERR_TIER2_PURE_LEAF for wrong sb_k, got ok={ok} err='{err}'");
    println!("[Mutation 9 / Tier 2 PureLeafSuperblock Wrong sb_k CAUGHT] {err}");
}

#[test]
fn negative_mutation_10_tier3_bytecopy_weakened_overlap_guard() {
    // 1-byte forward `memcpy` loop that triggers `ByteCopyPlan` (8-byte QWORD + overlap guard!):
    //   r1 = src, r2 = dst, r3 = len
    let text = assemble(&[
        insn(0xb7, 4, 0, 0, 0),     // pc 0: mov r4, 0 (idx)
        // Loop header (pc 1..7):
        insn(0xbf, 5, 1, 0, 0),     // pc 1: mov r5, r1
        insn(0x0f, 5, 4, 0, 0),     // pc 2: add r5, r4
        insn(0x71, 0, 5, 0, 0),     // pc 3: ldxb r0, [r5+0]
        insn(0xbf, 6, 2, 0, 0),     // pc 4: mov r6, r2
        insn(0x0f, 6, 4, 0, 0),     // pc 5: add r6, r4
        insn(0x73, 6, 0, 0, 0),     // pc 6: stxb [r6+0], r0
        insn(0x07, 4, 0, 0, 1),     // pc 7: add r4, 1
        insn(0xad, 4, 3, -8, 0),    // pc 8: jlt r4, r3, -8 (pc 1)
        insn(0x95, 0, 0, 0, 0),     // pc 9: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("compile bytecopy loop");
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, stdout0, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline ByteCopyPlan must pass: {err0}");
    assert!(
        stdout0.contains("t3_loops=1/1 t3_bytecopy=1"),
        "expected ByteCopyPlan loop verified, got: {stdout0}"
    );

    // Mutate the exact overlap guard `sub r8, 1; cmp r8, 7` (`r0` = `r8`:
    // Pass 38B compact imm8 `49 83 E8 01; 49 83 F8 07` or imm32 `49 81 E8 01..; 49 81 F8 07..`)
    // -> `cmp r8, 3` (allowing 4..7B overlaps!).
    let mut x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    let mut patched = false;
    for pos in 0..x64.len().saturating_sub(8) {
        if x64[pos..pos + 8] == [0x49, 0x83, 0xE8, 0x01, 0x49, 0x83, 0xF8, 0x07] {
            x64[pos + 7] = 0x03;
            patched = true;
            break;
        }
        if pos + 14 <= x64.len()
            && x64[pos] == 0x49
            && x64[pos + 1] == 0x81
            && x64[pos + 2] == 0xE8
            && &x64[pos + 3..pos + 7] == &1u32.to_le_bytes()
            && x64[pos + 7] == 0x49
            && x64[pos + 8] == 0x81
            && x64[pos + 9] == 0xF8
            && &x64[pos + 10..pos + 14] == &7u32.to_le_bytes()
        {
            x64[pos + 10..pos + 14].copy_from_slice(&3u32.to_le_bytes());
            patched = true;
            break;
        }
    }
    assert!(patched, "failed to locate ByteCopyPlan overlap guard `sub r8, 1; cmp r8, 7`");
    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));
    let mutated = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64)), 1);
    let (ok, _, err) = run_lean_validator(&mutated);
    assert!(
        !ok && err.contains("ERR_BYTECOPY_OVERLAP_GUARD"),
        "expected ERR_BYTECOPY_OVERLAP_GUARD for weakened overlap guard, got ok={ok} err='{err}'"
    );
    println!("[Mutation 10 / Tier 3 ByteCopyPlan Weakened Overlap Guard CAUGHT] {err}");
}

#[test]
fn negative_mutation_11_tier3_hoisted_loop_wrong_exit_target() {
    // 1-block hoisted sum loop (`pc 2..7`, exit `pc 8`), verifying that redirecting the hoisted
    // loop's exit target to a wrong block (`pc 0` instead of `pc 8`) is caught with `ERR_LOOP_EXIT`!
    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 0),     // pc 0: mov r0, 0
        insn(0xb7, 3, 0, 0, 0),     // pc 1: mov r3, 0
        insn(0xbf, 4, 1, 0, 0),     // pc 2: mov r4, r1
        insn(0x0f, 4, 3, 0, 0),     // pc 3: add r4, r3
        insn(0x71, 5, 4, 0, 0),     // pc 4: ldxb r5, [r4+0]
        insn(0x0f, 0, 5, 0, 0),     // pc 5: add r0, r5
        insn(0x07, 3, 0, 0, 1),     // pc 6: add r3, 1
        insn(0xad, 3, 2, -6, 0),    // pc 7: jlt r3, r2, -6 (pc 2)
        insn(0x95, 0, 0, 0, 0),     // pc 8: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("compile hoisted loop");
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, stdout0, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline hoisted loop must pass: {err0}");
    assert!(
        stdout0.contains("t3_loops=1/1"),
        "expected hoisted loop verified, got: {stdout0}"
    );

    // Find the hoisted loop preheader (`pc_off=2,<off>`) and its immediate exit block (`sp == 8`)
    // right at `loop_end`. Mutate the exit block's `start_pc` in `block_entries` + `pc_off` to
    // point to wrong PC `1` (simulating a hoisted loop falling through into the wrong successor block!).
    let blocks = parse_artifact_blocks(&art);
    let &(exit_off, exit_sp, exit_ic) = blocks.iter().find(|&&(_, sp, _)| sp == 8).expect("block sp=8");
    let old_blk = format!("block={exit_off},{exit_sp},{exit_ic}");
    let bad_blk = format!("block={exit_off},1,{exit_ic}");
    let old_pc = format!("pc_off=8,{exit_off}");
    let bad_pc = format!("pc_off=1,{exit_off}");
    let mutated = art
        .replacen(&old_blk, &bad_blk, 1)
        .replacen(&old_pc, &bad_pc, 1);
    let (ok, _, err) = run_lean_validator(&mutated);
    assert!(
        !ok && err.contains("ERR_LOOP_EXIT"),
        "expected ERR_LOOP_EXIT for wrong loop exit target, got ok={ok} err='{err}'"
    );
    println!("[Mutation 11 / Tier 3 Hoisted Loop Wrong Exit Target CAUGHT] {err}");
}

#[test]
fn negative_mutation_12_divmod_missing_zero_and_overflow_guards() {
    // Program A: 64-bit unsigned DIV64 reg (`0x3f` in V0) — verify baseline passes with `divmod=1`,
    // then corrupt the `#DE` divide-by-zero `jne +5` (`75 05` -> `75 00` or `74 05`) guard!
    let text_udiv = assemble(&[
        insn(0xbf, 0, 1, 0, 0), // pc 0: mov r0, r1
        insn(0x3f, 0, 2, 0, 0), // pc 1: div64 r0, r2
        insn(0x95, 0, 0, 0, 0), // pc 2: exit
    ]);
    let prog_u = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V0),
        &text_udiv,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("compile udiv64");
    let art_u = prog_u.export_validation_artifact(&text_udiv).expect("export udiv64");
    let (ok0, stdout0, err0) = run_lean_validator(&art_u);
    assert!(ok0, "baseline udiv64 must pass: {err0}");
    assert!(stdout0.contains("divmod=1"), "expected divmod=1, got: {stdout0}");

    // Locate `test rcx, rcx; jne +5` (`48 85 C9 75 05`) inside block[0] and invert `jne` -> `je` (`74 05`).
    let blocks_u = parse_artifact_blocks(&art_u);
    let bo_u = blocks_u[0].0;
    let mut x64_u = hex_to_bytes(parse_artifact_field(&art_u, "x64_hex"));
    let mut patched_u = false;
    for p in bo_u..x64_u.len().saturating_sub(5) {
        if x64_u[p..p + 5] == [0x48, 0x85, 0xC9, 0x75, 0x05] {
            x64_u[p + 3] = 0x74; // invert jne -> je (breaks #DE div-by-zero guard!)
            patched_u = true;
            break;
        }
    }
    assert!(patched_u, "failed to locate `test rcx, rcx; jne +5` in udiv64");
    let old_hex_u = format!("x64_hex={}", parse_artifact_field(&art_u, "x64_hex"));
    let mutated_u = art_u.replacen(&old_hex_u, &format!("x64_hex={}", bytes_to_hex(&x64_u)), 1);
    let (ok_u, _, err_u) = run_lean_validator(&mutated_u);
    assert!(
        !ok_u && err_u.contains("ERR_DIVMOD"),
        "expected ERR_DIVMOD for broken div-by-zero guard, got ok={ok_u} err='{err_u}'"
    );
    println!("[Mutation 12a / Div-By-Zero Guard CAUGHT] {err_u}");

    // Program B: 64-bit signed SDIV64 reg (`0xde` in V2 PQR) — corrupt the `cmp rcx, -1` (`48 83 F9 FF`)
    // INT64_MIN/-1 overflow guard to `cmp rcx, -2` (`48 83 F9 FE`)!
    let text_sdiv = assemble(&[
        insn(0xbf, 0, 1, 0, 0), // pc 0: mov r0, r1
        insn(0xde, 0, 2, 0, 0), // pc 1: sdiv64 r0, r2 (PQR V2)
        insn(0x95, 0, 0, 0, 0), // pc 2: exit
    ]);
    let prog_s = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V2),
        &text_sdiv,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("compile sdiv64");
    let art_s = prog_s.export_validation_artifact(&text_sdiv).expect("export sdiv64");
    let (ok0s, stdout0s, err0s) = run_lean_validator(&art_s);
    assert!(ok0s, "baseline sdiv64 must pass: {err0s}");
    assert!(stdout0s.contains("divmod=1"), "expected divmod=1 on sdiv64, got: {stdout0s}");

    let blocks_s = parse_artifact_blocks(&art_s);
    let bo_s = blocks_s[0].0;
    let mut x64_s = hex_to_bytes(parse_artifact_field(&art_s, "x64_hex"));
    let mut patched_s = false;
    for p in bo_s..x64_s.len().saturating_sub(4) {
        if x64_s[p..p + 4] == [0x48, 0x83, 0xF9, 0xFF] {
            x64_s[p + 3] = 0xFE; // cmp rcx, -2 (misses INT64_MIN / -1 #DE!)
            patched_s = true;
            break;
        }
    }
    assert!(patched_s, "failed to locate `cmp rcx, -1` in sdiv64");
    let old_hex_s = format!("x64_hex={}", parse_artifact_field(&art_s, "x64_hex"));
    let mutated_s = art_s.replacen(&old_hex_s, &format!("x64_hex={}", bytes_to_hex(&x64_s)), 1);
    let (ok_s, _, err_s) = run_lean_validator(&mutated_s);
    assert!(
        !ok_s && err_s.contains("ERR_DIVMOD"),
        "expected ERR_DIVMOD for broken INT64_MIN/-1 guard, got ok={ok_s} err='{err_s}'"
    );
    println!("[Mutation 12b / SDIV64 Overflow Guard CAUGHT] {err_s}");
}

#[test]
fn negative_mutation_13_internal_call_wrong_retpc_and_target() {
    // sBPF v3 internal call (`0x85 src=1 imm=+2` -> calls pc 3; pc 3 does work and returns via `0x9d`).
    let text = assemble(&[
        insn(0x85, 0, 1, 0, 2),  // pc 0: call pc 3 (return_pc = 1)
        insn(0x07, 0, 0, 0, 1),  // pc 1: add64 r0, 1
        insn(0x9d, 0, 0, 0, 0),  // pc 2: v3 return
        insn(0xb7, 0, 0, 0, 41), // pc 3: mov64 r0, 41
        insn(0x0f, 0, 1, 0, 0),  // pc 4: add64 r0, r1
        insn(0x9d, 0, 0, 0, 0),  // pc 5: v3 return
    ]);
    let prog = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V3),
        &text,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("compile v3 internal call");
    let art = prog.export_validation_artifact(&text).expect("export v3 call");
    let (ok0, stdout0, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline v3 internal call must pass: {err0}");
    assert!(stdout0.contains("calls=1"), "expected calls=1, got: {stdout0}");

    // 13a: Corrupt `mov eax, 1` (`B8 01 00 00 00`) -> `mov eax, 2` (wrong return_pc!)
    let blocks = parse_artifact_blocks(&art);
    let bo0 = blocks.iter().find(|&&(_, sp, _)| sp == 0).expect("block sp=0").0;
    let mut x64_a = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    let mut patched_a = false;
    for p in bo0..bo0 + 40 {
        if p + 5 <= x64_a.len() && x64_a[p..p + 5] == [0xB8, 0x01, 0x00, 0x00, 0x00] {
            x64_a[p + 1] = 0x02; // return_pc = 2 instead of 1!
            patched_a = true;
            break;
        }
    }
    assert!(patched_a, "failed to locate `mov eax, 1` in internal call block");
    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));
    let mutated_a = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64_a)), 1);
    let (ok_a, _, err_a) = run_lean_validator(&mutated_a);
    assert!(
        !ok_a && err_a.contains("ERR_CALL_RETPC"),
        "expected ERR_CALL_RETPC for wrong call return_pc, got ok={ok_a} err='{err_a}'"
    );
    println!("[Mutation 13a / Internal Call Wrong Return PC CAUGHT] {err_a}");

    // 13b: Redirect `call target_pc` (pc 3) to point at `pc 0` (non-zero rel32 to wrong valid block)!
    let bo3 = blocks.iter().find(|&&(_, sp, _)| sp == 3).expect("block sp=3").0;
    let mut x64_b = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    let mut patched_b = false;
    for p in bo0..bo0 + 40 {
        if p + 5 <= x64_b.len() && x64_b[p] == 0xE8 {
            let rel = i32::from_le_bytes(x64_b[p + 1..p + 5].try_into().unwrap());
            let tgt = (p as isize + 5 + rel as isize) as usize;
            if tgt == bo3 {
                let bad_rel = (bo0 as isize - (p as isize + 5)) as i32;
                assert_ne!(bad_rel, 0);
                x64_b[p + 1..p + 5].copy_from_slice(&bad_rel.to_le_bytes());
                patched_b = true;
                break;
            }
        }
    }
    assert!(patched_b, "failed to locate `call pc3` in internal call block");
    let mutated_b = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64_b)), 1);
    let (ok_b, _, err_b) = run_lean_validator(&mutated_b);
    assert!(
        !ok_b && err_b.contains("ERR_CALL_TARGET"),
        "expected ERR_CALL_TARGET for redirected call target, got ok={ok_b} err='{err_b}'"
    );
    println!("[Mutation 13b / Internal Call Wrong Target CAUGHT] {err_b}");
}

#[test]
fn negative_mutation_14_syscall_wrong_pc_and_wrong_helper_target() {
    // sBPF v3 syscall at pc 1 (`0x85 src=0 imm=0x12345678`).
    let text = assemble(&[
        insn(0xb7, 1, 0, 0, 7),            // pc 0: mov r1, 7
        insn(0x85, 0, 0, 0, 0x1234_5678),  // pc 1: syscall 0x12345678
        insn(0x9d, 0, 0, 0, 0),            // pc 2: v3 return
    ]);
    let prog = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V3),
        &text,
        0,
        false,
        &|_| true,
        &|_| None,
    )
    .expect("compile v3 syscall");
    let art = prog.export_validation_artifact(&text).expect("export v3 syscall");
    let (ok0, stdout0, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline v3 syscall must pass: {err0}");
    assert!(stdout0.contains("syscalls=1"), "expected syscalls=1, got: {stdout0}");

    let blocks = parse_artifact_blocks(&art);
    let bo0 = blocks.iter().find(|&&(_, sp, _)| sp == 0).expect("block sp=0").0;
    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));

    // 14a: Corrupt `mov edx, 1` (`BA 01 00 00 00`, Pass 31A) or `mov ecx, 1` (`B9 01 00 00 00`) -> `9` (wrong CU-flush / faulting PC!)
    let mut x64_a = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    let mut patched_a = false;
    for p in bo0..bo0 + 48 {
        if p + 5 <= x64_a.len()
            && (x64_a[p..p + 5] == [0xBA, 0x01, 0x00, 0x00, 0x00]
                || x64_a[p..p + 5] == [0xB9, 0x01, 0x00, 0x00, 0x00])
        {
            x64_a[p + 1] = 0x09;
            patched_a = true;
            break;
        }
    }
    assert!(patched_a, "failed to locate `mov edx/ecx, 1` in syscall block");
    let mutated_a = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64_a)), 1);
    let (ok_a, _, err_a) = run_lean_validator(&mutated_a);
    assert!(
        !ok_a && err_a.contains("ERR_SYSCALL_ABI"),
        "expected ERR_SYSCALL_ABI for corrupted syscall pc, got ok={ok_a} err='{err_a}'"
    );
    println!("[Mutation 14a / Syscall Wrong PC CAUGHT] {err_a}");

    // 14b: Corrupt `call LBL_SYSCALL_HELPER` (`E8 rel32`) to target `rel32 + 4` (wrong helper!).
    let mut x64_b = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    let mut patched_b = false;
    for p in bo0..bo0 + 48 {
        if p + 5 <= x64_b.len() && x64_b[p] == 0xE8 {
            let rel = i32::from_le_bytes(x64_b[p + 1..p + 5].try_into().unwrap());
            x64_b[p + 1..p + 5].copy_from_slice(&(rel + 4).to_le_bytes());
            patched_b = true;
            break;
        }
    }
    assert!(patched_b, "failed to locate `call LBL_SYSCALL_HELPER` in syscall block");
    let mutated_b = art.replacen(&old_hex, &format!("x64_hex={}", bytes_to_hex(&x64_b)), 1);
    let (ok_b, _, err_b) = run_lean_validator(&mutated_b);
    assert!(
        !ok_b && err_b.contains("ERR_SYSCALL_ABI"),
        "expected ERR_SYSCALL_ABI for corrupted syscall helper target, got ok={ok_b} err='{err_b}'"
    );
    println!("[Mutation 14b / Syscall Wrong Helper Target CAUGHT] {err_b}");
}

#[test]
fn negative_mutation_15_exit_epilogue_and_cfg_edge_target() {
    // 15a: Corrupt `mov eax, 1` before `jmp LBL_EXIT_HELPER` -> `mov eax, 7` (wrong exit PC).
    let text_exit = assemble(&[
        insn(0xb7, 0, 0, 0, 42), // pc 0: mov r0, 42
        insn(0x95, 0, 0, 0, 0),  // pc 1: exit
    ]);
    let prog_e = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V0),
        &text_exit,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("compile exit prog");
    let art_e = prog_e.export_validation_artifact(&text_exit).expect("export exit prog");
    let (ok0e, _, err0e) = run_lean_validator(&art_e);
    assert!(ok0e, "baseline exit prog must pass: {err0e}");

    let blocks_e = parse_artifact_blocks(&art_e);
    let bo_e = blocks_e[0].0;
    let old_hex_e = format!("x64_hex={}", parse_artifact_field(&art_e, "x64_hex"));
    let mut x64_e = hex_to_bytes(parse_artifact_field(&art_e, "x64_hex"));
    let mut patched_e = false;
    for p in bo_e..x64_e.len().saturating_sub(5) {
        if x64_e[p..p + 5] == [0xB8, 0x01, 0x00, 0x00, 0x00] {
            x64_e[p + 1] = 0x07;
            patched_e = true;
            break;
        }
    }
    assert!(patched_e, "failed to locate `mov eax, 1` before jmp LBL_EXIT_HELPER");
    let mutated_e = art_e.replacen(&old_hex_e, &format!("x64_hex={}", bytes_to_hex(&x64_e)), 1);
    let (ok_e, _, err_e) = run_lean_validator(&mutated_e);
    assert!(
        !ok_e && err_e.contains("ERR_EXIT_EPILOGUE"),
        "expected ERR_EXIT_EPILOGUE for wrong exit pc, got ok={ok_e} err='{err_e}'"
    );
    println!("[Mutation 15a / Exit Epilogue Wrong PC CAUGHT] {err_e}");

    // 15b: Corrupt an intra-arena `jmpRel32` target outside `[0, x64Code.size]` -> `ERR_CFG_TARGET`.
    let text_ja = assemble(&[
        insn(0x05, 0, 0, 1, 0),  // pc 0: ja +1 (pc 2)
        insn(0xb7, 0, 0, 0, 1),  // pc 1: mov r0, 1
        insn(0x95, 0, 0, 0, 0),  // pc 2: exit
    ]);
    let prog_j = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V0),
        &text_ja,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("compile ja prog");
    let art_j = prog_j.export_validation_artifact(&text_ja).expect("export ja prog");
    let (ok0j, _, err0j) = run_lean_validator(&art_j);
    assert!(ok0j, "baseline ja prog must pass: {err0j}");

    let blocks_j = parse_artifact_blocks(&art_j);
    let bo_j = blocks_j[0].0;
    let old_hex_j = format!("x64_hex={}", parse_artifact_field(&art_j, "x64_hex"));
    let mut x64_j = hex_to_bytes(parse_artifact_field(&art_j, "x64_hex"));
    let mut patched_j = false;
    for p in bo_j..bo_j + 30 {
        if p + 5 <= x64_j.len() && x64_j[p] == 0xE9 {
            x64_j[p + 1..p + 5].copy_from_slice(&0x00FF_FFFFi32.to_le_bytes()); // OOB CFG target!
            patched_j = true;
            break;
        }
    }
    assert!(patched_j, "failed to locate `jmp rel32` in ja block");
    let mutated_j = art_j.replacen(&old_hex_j, &format!("x64_hex={}", bytes_to_hex(&x64_j)), 1);
    let (ok_j, _, err_j) = run_lean_validator(&mutated_j);
    assert!(
        !ok_j && err_j.contains("ERR_CFG_TARGET"),
        "expected ERR_CFG_TARGET for OOB CFG edge target, got ok={ok_j} err='{err_j}'"
    );
    println!("[Mutation 15b / CFG Out-Of-Bounds Edge Target CAUGHT] {err_j}");
}

// ============================================================================
// Runtime Compile-Time Validation Integration & Fail-Closed Negative Tests
// (Eager + LazyArena + Ad-Hoc + Live Mainnet Pump.fun / Jup6 / Pinocchio)
// ============================================================================

#[test]
fn runtime_validator_eager_synthetic_and_mainnet_pump_jup() {
    // 1. Synthetic programs (ALU, loop, div/mod, v3 internal call/return) compiled WITH
    //    `validate_on_compile: true` (in-process runtime validator enforced fail-closed).
    let synth_v0 = assemble(&[
        insn(0xbf, 0, 1, 0, 0),  // mov r0, r1
        insn(0x3f, 0, 2, 0, 0),  // div64 r0, r2
        insn(0x07, 0, 0, 0, 7),  // add64 r0, 7
        insn(0x95, 0, 0, 0, 0),  // exit
    ]);
    let prog_v0 = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V0).with_validation(true),
        &synth_v0,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("eager V0 divmod with validate_on_compile=true");
    let rep_v0 = prog_v0
        .validate_eager_report(&synth_v0)
        .expect("eager report")
        .expect("eager V0 report ok");
    assert_eq!(rep_v0.mode, "eager");
    assert!(rep_v0.blocks_checked >= 1 && rep_v0.divmod_guards_verified >= 1 && rep_v0.exits_verified >= 1);

    let synth_v3 = assemble(&[
        insn(0x85, 0, 1, 0, 2),  // pc 0: call pc 3
        insn(0x07, 0, 0, 0, 1),  // pc 1: add64 r0, 1
        insn(0x9d, 0, 0, 0, 0),  // pc 2: v3 return
        insn(0xb7, 0, 0, 0, 41), // pc 3: mov64 r0, 41
        insn(0x9d, 0, 0, 0, 0),  // pc 4: v3 return
    ]);
    let prog_v3 = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V3).with_validation(true),
        &synth_v3,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("eager V3 internal call with validate_on_compile=true");
    let rep_v3 = prog_v3
        .validate_eager_report(&synth_v3)
        .expect("eager v3 report")
        .expect("eager v3 report ok");
    assert!(rep_v3.blocks_checked >= 3 && rep_v3.exits_verified >= 2);

    // 2. Real mainnet ELFs: Pinocchio Token + ALL Pump.fun & Jupiter v6 ELFs with `validate_on_compile: true`!
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ptoken_bytes = std::fs::read(manifest_dir.join("programs/pinocchio_token_program.so"))
        .expect("read pinocchio_token_program.so");
    let loaded_pt = parse_elf(&ptoken_bytes).expect("parse pinocchio");
    let cfg_pt = SbpfCompileConfig {
        version: loaded_pt.version,
        text_vaddr: loaded_pt.text_vaddr,
        stack_frame_size: 4096,
        max_call_depth: 64,
        validate_on_compile: true,
    };
    let prog_pt = SbpfCompiledProgram::compile_borrowed_tagged_calls(
        cfg_pt,
        &loaded_pt.text,
        loaded_pt.entry_pc,
        false,
        &|_| true,
    )
    .expect("eager compile pinocchio with runtime validation");
    let rep_pt = prog_pt
        .validate_eager_report(&loaded_pt.text)
        .expect("report")
        .expect("pinocchio runtime validation ok");
    println!("[runtime-val eager pinocchio] {rep_pt:?}");

    let mut total_blocks = rep_pt.blocks_checked;
    let mut total_insns = rep_pt.insns_decoded;
    let mut elf_count = 1usize;

    for fixture_name in &["pump", "jup6"] {
        let gz_path = manifest_dir.join(format!("tests/fixtures/{fixture_name}.bin.gz"));
        let out = Command::new("gzip")
            .args(["-dc", gz_path.to_str().unwrap()])
            .output()
            .expect("gzip -dc fixture");
        assert!(out.status.success());
        let buf = out.stdout;
        let mut off = 56usize;
        let n_progs = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        for pi in 0..n_progs {
            off += 32;
            let elf_len = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            let elf_bytes = &buf[off..off + elf_len];
            off += elf_len;
            if elf_len < 64 || &elf_bytes[0..4] != b"\x7fELF" {
                continue;
            }
            let Ok(loaded) = parse_elf(elf_bytes) else {
                continue;
            };
            let cfg = SbpfCompileConfig {
                version: loaded.version,
                text_vaddr: loaded.text_vaddr,
                stack_frame_size: 4096,
                max_call_depth: 64,
                validate_on_compile: true,
            };
            let prog = SbpfCompiledProgram::compile_borrowed_tagged_calls(
                cfg,
                &loaded.text,
                loaded.entry_pc,
                false,
                &|_| true,
            )
            .unwrap_or_else(|e| panic!("runtime validator rejected {fixture_name}#{pi}: {e:?}"));
            let rep = prog
                .validate_eager_report(&loaded.text)
                .unwrap()
                .unwrap();
            total_blocks += rep.blocks_checked;
            total_insns += rep.insns_decoded;
            elf_count += 1;
            println!("[runtime-val eager {fixture_name}#{pi}] blocks={} insns={} cu={} divmod={} calls={} exits={}",
                rep.blocks_checked, rep.insns_decoded, rep.cu_headers_verified,
                rep.divmod_guards_verified, rep.call_targets_verified, rep.exits_verified);
        }
    }
    assert_eq!(elf_count, 10, "expected all 10 mainnet ELFs validated in-process");
    // Pass 39A eliminates ~27K unreachable dead `lddw_second_slots` trap blocks across the 10 ELFs
    // (120,881 -> 93,509 live reachable blocks).
    assert!(total_blocks > 85_000, "expected >85k live mainnet blocks validated, got {total_blocks}");
    println!("[runtime-val eager mainnet TOTAL] elfs={elf_count} blocks={total_blocks} x64_insns={total_insns}");
}

#[test]
fn runtime_validator_lazy_synthetic_and_mainnet_pump_jup() {
    // 1. Live Lazy execution of a synthetic multi-block loop + internal call WITH `validate_on_compile: true`.
    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 0),  // pc 0: mov r0, 0
        insn(0xb7, 1, 0, 0, 10), // pc 1: mov r1, 10
        insn(0x0f, 0, 1, 0, 0),  // pc 2: add r0, r1
        insn(0x17, 1, 0, 0, 1),  // pc 3: sub r1, 1
        insn(0x55, 1, 0, -3, 0), // pc 4: jne r1, 0, pc 2
        insn(0x95, 0, 0, 0, 0),  // pc 5: exit
    ]);
    let prog = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V0).with_validation(true),
        &text,
        0,
        true, // LazyArena mode!
        &|_| false,
        &|_| None,
    )
    .expect("lazy compile with validate_on_compile=true");
    let regs = [0u64; 11];
    let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
    extern "C" fn noop_tramp(_ctx: u64) -> u32 {
        0
    }
    let exit = unsafe { prog.run(&mut ctx, 0, noop_tramp) }.expect("run lazy validated loop");
    assert_eq!(exit, SbpfExitCode::Ok);
    assert_eq!(ctx.regs[0], 55, "sum 1..=10 == 55 under validated LazyArena");

    // 2. Live LazyArena execution of real mainnet Pinocchio, Pump.fun, and Jupiter v6 ELFs
    //    with `validate_on_compile: true` (enforced inside `compile_region_batch` BEFORE publish!).
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let run_lazy_validated = |label: &str, elf_bytes: &[u8]| {
        let loaded = parse_elf(elf_bytes).expect("parse ELF");
        let cfg = SbpfCompileConfig {
            version: loaded.version,
            text_vaddr: loaded.text_vaddr,
            stack_frame_size: 4096,
            max_call_depth: 64,
            validate_on_compile: true,
        };
        let prog = SbpfCompiledProgram::compile_borrowed_tagged_calls(
            cfg,
            &loaded.text,
            loaded.entry_pc,
            true,
            &|_| true,
        )
        .expect("compile lazy mainnet ELF");
        let mut rodata = loaded.rodata.clone();
        let mut stack = vec![0u8; 4096 * 64];
        let mut heap = vec![0u8; 32 * 1024];
        let mut input = vec![0u8; 4096];
        let mut regs = [0u64; 11];
        regs[1] = 0x4_0000_0000;
        regs[10] = 0x2_0000_0000 + 4096;
        let mut ctx = SbpfJitContext::new_for_invoke(50_000, 0, &regs);
        ctx.fixed_regions[1] = TlbEntry {
            vaddr: loaded.rodata_vaddr,
            read_len: rodata.len() as u64,
            write_len: 0,
            host_ptr: rodata.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: 0x2_0000_0000,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: 0x3_0000_0000,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
        ctx.tlb[tlb_bucket(0x4_0000_0000)] = TlbEntry {
            vaddr: 0x4_0000_0000,
            read_len: input.len() as u64,
            write_len: input.len() as u64,
            host_ptr: input.as_mut_ptr() as u64,
        };
        let res = unsafe {
            prog.run_with_text(
                &mut ctx,
                loaded.entry_pc,
                &loaded.text,
                &|_| true,
                &|_| None,
                noop_tramp,
            )
        };
        assert!(res.is_ok(), "lazy validated run failed on {label}: {res:?}");
        assert!(
            prog.machine_code_length() > 0,
            "expected lazy batches compiled & validated for {label}"
        );
        println!(
            "[runtime-val lazy {label}] code_bytes={} exit={:?}",
            prog.machine_code_length(),
            res.unwrap()
        );
    };

    let ptoken = std::fs::read(manifest_dir.join("programs/pinocchio_token_program.so")).unwrap();
    run_lazy_validated("pinocchio", &ptoken);

    for fixture_name in &["pump", "jup6"] {
        let gz_path = manifest_dir.join(format!("tests/fixtures/{fixture_name}.bin.gz"));
        let out = Command::new("gzip")
            .args(["-dc", gz_path.to_str().unwrap()])
            .output()
            .unwrap();
        let buf = out.stdout;
        let mut off = 56usize;
        let _n_progs = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        off += 4 + 32;
        let elf_len = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        run_lazy_validated(&format!("{fixture_name}#0"), &buf[off..off + elf_len]);
    }
}

#[test]
fn runtime_validator_rejects_corrupted_x64_bytes_fail_closed() {
    use lean_svm_jit::runtime_validator::{validate_eager_code, validate_lazy_batch};

    // Baseline valid program with div64 + ja + exit so we can inject targeted corruptions
    // directly into the emitted x86-64 machine code buffer!
    let text = assemble(&[
        insn(0xbf, 0, 1, 0, 0), // pc 0: mov r0, r1
        insn(0x3f, 0, 2, 0, 0), // pc 1: div64 r0, r2
        insn(0x05, 0, 0, 1, 0), // pc 2: ja +1 (pc 4)
        insn(0xb7, 0, 0, 0, 1), // pc 3: mov r0, 1 (skipped)
        insn(0x95, 0, 0, 0, 0), // pc 4: exit
    ]);
    let prog = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V0).with_validation(true),
        &text,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("compile baseline");
    let art = prog.export_validation_artifact(&text).expect("export");
    let raw_blocks = parse_artifact_blocks(&art);
    let block_entries: Vec<(u32, u32, u32)> = raw_blocks
        .iter()
        .map(|&(bo, sp, ic)| (bo as u32, sp as u32, ic as u32))
        .collect();
    let hot_len: usize = parse_artifact_field(&art, "hot_len").parse().unwrap();
    let base_code = prog.machine_code_bytes().to_vec();
    let mut pc_offs = vec![0u32; 5];
    for &(bo, sp, _) in &block_entries {
        if (sp as usize) < pc_offs.len() {
            pc_offs[sp as usize] = bo;
        }
    }
    let bo0 = block_entries[0].0 as usize;

    // Sanity: uncorrupted buffer passes both eager and lazy batch validators.
    validate_eager_code(Version::V0, 5, &text, &base_code, hot_len, &block_entries, &pc_offs)
        .expect("baseline eager passes");
    let batch_pc_pairs: Vec<(u32, u32)> = block_entries.iter().map(|&(bo, sp, _)| (sp, bo)).collect();
    validate_lazy_batch(
        Version::V0,
        5,
        &text,
        &base_code[..hot_len],
        &base_code[hot_len..],
        0,
        &block_entries,
        &batch_pc_pairs,
    )
    .expect("baseline lazy batch passes");

    // 1. Corrupt emitted x86-64 byte to invalid opcode (`0xFF 0xFF` -> #UD) -> ERR_X64_DECODE.
    let mut bad_ud = base_code.clone();
    bad_ud[bo0 + 4] = 0xFF;
    bad_ud[bo0 + 5] = 0xFF;
    let err_ud = validate_eager_code(Version::V0, 5, &text, &bad_ud, hot_len, &block_entries, &pc_offs)
        .expect_err("must reject #UD");
    assert_eq!(err_ud.code, "ERR_X64_DECODE", "got {err_ud}");
    let err_ud_lazy = validate_lazy_batch(
        Version::V0,
        5,
        &text,
        &bad_ud[..hot_len],
        &bad_ud[hot_len..],
        0,
        &block_entries,
        &batch_pc_pairs,
    )
    .expect_err("lazy batch must reject #UD");
    assert_eq!(err_ud_lazy.code, "ERR_X64_DECODE");

    // 2. Corrupt CU header immediate (`sub qword [r15], ic` -> `ic + 1`) -> ERR_HEADER_CU.
    let mut bad_cu = base_code.clone();
    assert_eq!(&bad_cu[bo0..bo0 + 3], &[0x49, 0x83, 0x2F]);
    bad_cu[bo0 + 3] = bad_cu[bo0 + 3].wrapping_add(1);
    let err_cu = validate_eager_code(Version::V0, 5, &text, &bad_cu, hot_len, &block_entries, &pc_offs)
        .expect_err("must reject wrong CU cost");
    assert_eq!(err_cu.code, "ERR_HEADER_CU", "got {err_cu}");

    // 3. Inject `mov rbp, rax` (`48 89 C5`) into block body -> ERR_RBP_CLOBBER.
    let mut bad_rbp = base_code.clone();
    let mut injected_rbp = false;
    for p in bo0 + 4..hot_len.saturating_sub(3) {
        if bad_rbp[p..p + 3] == [0x49, 0x89, 0xF8] || bad_rbp[p..p + 3] == [0x4C, 0x89, 0xC0] {
            bad_rbp[p..p + 3].copy_from_slice(&[0x48, 0x89, 0xC5]); // mov rbp, rax
            injected_rbp = true;
            break;
        }
    }
    assert!(injected_rbp, "expected 3-byte mov in block[0]");
    let err_rbp = validate_eager_code(Version::V0, 5, &text, &bad_rbp, hot_len, &block_entries, &pc_offs)
        .expect_err("must reject rbp clobber");
    assert_eq!(err_rbp.code, "ERR_RBP_CLOBBER", "got {err_rbp}");

    // 4. Corrupt a `call rel32` to `rel32 == 0` -> ERR_UNRESOLVED_FIXUP.
    let mut bad_fix = base_code.clone();
    let mut patched_call = false;
    for p in bo0..hot_len.saturating_sub(5) {
        if bad_fix[p] == 0xE8 {
            bad_fix[p + 1..p + 5].copy_from_slice(&0i32.to_le_bytes());
            patched_call = true;
            break;
        }
    }
    assert!(patched_call, "expected E8 call in block[0]");
    let err_fix = validate_eager_code(Version::V0, 5, &text, &bad_fix, hot_len, &block_entries, &pc_offs)
        .expect_err("must reject rel32==0 fixup");
    assert_eq!(err_fix.code, "ERR_UNRESOLVED_FIXUP", "got {err_fix}");

    // 5. Corrupt a `jmp rel32` target outside `[0, code.len()]` -> ERR_CFG_TARGET.
    let mut bad_cfg = base_code.clone();
    let mut patched_jmp = false;
    for p in bo0..hot_len.saturating_sub(5) {
        if bad_cfg[p] == 0xE9 {
            bad_cfg[p + 1..p + 5].copy_from_slice(&0x00FF_FFFFi32.to_le_bytes());
            patched_jmp = true;
            break;
        }
    }
    assert!(patched_jmp, "expected E9 jmp in block[0]");
    let err_cfg = validate_eager_code(Version::V0, 5, &text, &bad_cfg, hot_len, &block_entries, &pc_offs)
        .expect_err("must reject OOB jmp target");
    assert_eq!(err_cfg.code, "ERR_CFG_TARGET", "got {err_cfg}");

    // 6. Strip div-by-zero guard (`test rcx, rcx; jne +5; call div_zero` = 10B) -> valid non-branching
    //    `mov rcx, rcx; mov rcx, rcx; push rax; pop rax; push rax; pop rax` leaving unguarded `div rcx` -> ERR_DIVMOD!
    let mut bad_div = base_code.clone();
    let mut stripped_div_guard = false;
    for p in bo0..hot_len.saturating_sub(10) {
        if bad_div[p..p + 5] == [0x48, 0x85, 0xC9, 0x75, 0x05] {
            bad_div[p..p + 10].copy_from_slice(&[0x48, 0x89, 0xC9, 0x48, 0x89, 0xC9, 0x50, 0x58, 0x50, 0x58]);
            stripped_div_guard = true;
            break;
        }
    }
    assert!(stripped_div_guard, "expected div-by-zero guard in block[0]");
    let err_div = validate_eager_code(Version::V0, 5, &text, &bad_div, hot_len, &block_entries, &pc_offs)
        .expect_err("must reject unguarded div64");
    assert_eq!(err_div.code, "ERR_DIVMOD", "got {err_div}");
    println!("[runtime-val negative tests] ALL 6 fail-closed rejections verified: UD, CU, RBP, FIXUP, CFG, DIVMOD");
}

#[test]
fn runtime_validator_live_lean_cli_bridge() {
    use lean_svm_jit::runtime_validator::validate_with_lean_cli;

    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 42),
        insn(0x07, 0, 0, 0, 1),
        insn(0x95, 0, 0, 0, 0),
    ]);
    let prog = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V0).with_validation(true),
        &text,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("compile");
    let art = prog.export_validation_artifact(&text).expect("export");
    let ok_msg = validate_with_lean_cli(&art).expect("live Lean CLI bridge accepts valid artifact");
    assert!(ok_msg.starts_with("OK"));

    let bad_art = art.replacen("version=0", "version=99", 1);
    let err = validate_with_lean_cli(&bad_art).expect_err("live Lean CLI bridge rejects invalid artifact");
    assert_eq!(err.code, "ERR_LEAN_VALIDATOR");
    println!("[runtime-val Lean CLI bridge] accept + fail-closed reject verified!");
}

#[test]
fn strict_mode_fail_closed_and_div_polarity_guards() {
    use lean_svm_jit::runtime_validator::validate_eager_code;

    // 1. Lean CLI `--strict` accepts 100%-semantically-validated pure-ALU artifact (`struct_only=0`)
    //    and rejects fail-closed with `ERR_STRICT_UNMODELED_BLOCK` when `struct_only > 0`.
    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 7),
        insn(0x67, 0, 0, 0, 32), // lsh64 r0, 32
        insn(0x77, 0, 0, 0, 32), // rsh64 r0, 32 (fused mov32 r0, r0 — now kernel-verified!)
        insn(0x95, 0, 0, 0, 0),
    ]);
    let prog = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V0),
        &text,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("compile pure alu");
    let art = prog.export_validation_artifact(&text).expect("export");
    let bin = find_validator_bin();
    let mut child = Command::new(&bin)
        .args(["--strict", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --strict");
    child.stdin.take().unwrap().write_all(art.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "--strict must accept 100%-semantic pure-ALU artifact: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout_s = String::from_utf8_lossy(&out.stdout);
    assert!(stdout_s.contains("struct_only=0"), "got: {stdout_s}");

    // Pinocchio mainnet ELF has struct_only > 0 -> `--strict` MUST reject fail-closed!
    let pin_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("programs/pinocchio_token_program.so");
    let elf_bytes = std::fs::read(&pin_path).expect("read pinocchio_token_program.so");
    let parsed = lean_svm_jit::sbpf::parse_elf(&elf_bytes).expect("parse pinocchio");
    let pin_prog = SbpfCompiledProgram::compile_with_mode(
        cfg_for(parsed.version),
        &parsed.text,
        parsed.entry_pc,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("compile pinocchio");
    let pin_art = pin_prog.export_validation_artifact(&parsed.text).expect("export pinocchio");
    let mut child2 = Command::new(&bin)
        .args(["--strict", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --strict pinocchio");
    child2.stdin.take().unwrap().write_all(pin_art.as_bytes()).unwrap();
    let out2 = child2.wait_with_output().unwrap();
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        !out2.status.success() && stderr2.contains("ERR_STRICT_SEMANTIC"),
        "--strict must reject fail-closed on unmodeled/struct-only blocks: status={:?} stderr={stderr2}",
        out2.status
    );
    println!("[--strict fail-closed verified] {stderr2}");

    // 2. Runtime validator `verify_div_safety` rejects inverted polarity (`jne +5` -> `je +5`)
    //    AND wrong-register test (`test rcx, rcx` -> `test rax, rax`) before `div rcx`!
    let div_text = assemble(&[
        insn(0xb7, 0, 0, 0, 100),
        insn(0xb7, 2, 0, 0, 5),
        insn(0x3f, 0, 2, 0, 0), // div64 r0, r2
        insn(0x95, 0, 0, 0, 0),
    ]);
    let div_prog = SbpfCompiledProgram::compile_with_mode(
        cfg_for(Version::V0).with_validation(true),
        &div_text,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .expect("compile div");
    let div_art = div_prog.export_validation_artifact(&div_text).expect("export div");
    let base_code = hex_to_bytes(parse_artifact_field(&div_art, "x64_hex"));
    let hot_len: usize = parse_artifact_field(&div_art, "hot_len").parse().unwrap();
    let block_entries: Vec<(u32, u32, u32)> = parse_artifact_blocks(&div_art)
        .into_iter()
        .map(|(bo, sp, ic)| (bo as u32, sp as u32, ic as u32))
        .collect();
    let mut pc_offs = vec![0u32; 4];
    for &(bo, sp, _) in &block_entries {
        if (sp as usize) < pc_offs.len() {
            pc_offs[sp as usize] = bo;
        }
    }
    let bo0 = block_entries[0].0 as usize;

    // 2a. Flip `jne +5` (0x75 0x05) -> `je +5` (0x74 0x05): wrong branch polarity!
    let mut bad_pol = base_code.clone();
    let mut found_pol = false;
    for p in bo0..hot_len.saturating_sub(5) {
        if bad_pol[p..p + 5] == [0x48, 0x85, 0xC9, 0x75, 0x05] {
            bad_pol[p + 3] = 0x74;
            found_pol = true;
            break;
        }
    }
    assert!(found_pol, "expected test rcx, rcx; jne +5");
    let err_pol = validate_eager_code(Version::V0, 4, &div_text, &bad_pol, hot_len, &block_entries, &pc_offs)
        .expect_err("must reject inverted div-guard branch polarity");
    assert_eq!(err_pol.code, "ERR_DIVMOD", "got {err_pol}");

    // 2b. Change `test rcx, rcx` (48 85 C9) -> `test rax, rax` (48 85 C0): wrong register!
    let mut bad_reg = base_code;
    let mut found_reg = false;
    for p in bo0..hot_len.saturating_sub(5) {
        if bad_reg[p..p + 5] == [0x48, 0x85, 0xC9, 0x75, 0x05] {
            bad_reg[p + 2] = 0xC0;
            found_reg = true;
            break;
        }
    }
    assert!(found_reg, "expected test rcx, rcx; jne +5");
    let err_reg = validate_eager_code(Version::V0, 4, &div_text, &bad_reg, hot_len, &block_entries, &pc_offs)
        .expect_err("must reject wrong-register div guard");
    assert_eq!(err_reg.code, "ERR_DIVMOD", "got {err_reg}");
    println!("[runtime-val div polarity + wrong-reg guards verified]");
}

/// Whether strict mode accepts the code of `compiled` for the program `claimed`.
fn strict_accepts(compiled: &[[u8; 8]], claimed: &[[u8; 8]]) -> bool {
    strict_accepts_in(Version::V0, compiled, claimed)
}

/// `strict_accepts` for a version of sBPF. The system calls are 0, 1 and 2.
fn strict_accepts_in(version: Version, compiled: &[[u8; 8]], claimed: &[[u8; 8]]) -> bool {
    let hex = |text: &[u8]| text.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let text = assemble(compiled);
    let program = SbpfCompiledProgram::compile_borrowed_tagged_calls(cfg_for(version), &text, 0, false, &|hash| hash <= 2).unwrap();
    let artifact = program.export_validation_artifact(&text).unwrap();
    assert!(artifact.contains(&hex(&text)));
    let mut child = Command::new(find_validator_bin())
        .args(["--strict", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --strict");
    let given = artifact.replace(&hex(&text), &hex(&assemble(claimed)));
    child.stdin.take().unwrap().write_all(given.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    println!("{claimed:x?}: {}", String::from_utf8_lossy(&out.stderr).trim());
    out.status.success()
}

/// Strict mode is given the code of a program that does nothing, as if it came from one that does something before the
/// same ending. That the ending matches must not be enough.
#[test]
fn strict_mode_refuses_a_block_with_a_part_missing() {
    let nothing = insn(0xbf, 1, 1, 0, 0); // mov64 r1, r1: no code comes from it
    let exit = insn(0x95, 0, 0, 0, 0);
    for ending in [vec![exit], vec![insn(0x1d, 3, 0, -2, 0), exit], vec![insn(0x55, 4, 0, -2, 5), exit]] {
        let program = |first| [&[first][..], &ending].concat();
        assert!(strict_accepts(&program(nothing), &program(nothing)));
        for (what, first) in [
            ("a store of a register", insn(0x7b, 1, 2, 0, 0)),
            ("a store of a number", insn(0x7a, 1, 0, 0, 7)),
            ("a store to the stack", insn(0x7b, 10, 2, -8, 0)),
            ("a load", insn(0x79, 3, 1, 0, 0)),
            ("a division", insn(0x37, 3, 0, 0, 7)),
            ("an addition", insn(0x07, 3, 0, 0, 7)),
        ] {
            assert!(!strict_accepts(&program(nothing), &program(first)), "{what} is missing, and strict mode accepts the code");
        }
    }
}

/// The same with code that does a little different thing: another address, another register, another place to go.
#[test]
fn strict_mode_refuses_code_for_another_address_register_or_target() {
    let exit = insn(0x95, 0, 0, 0, 0);
    let add = insn(0x07, 1, 0, 0, 1);
    let cases = [
        (vec![insn(0x79, 3, 1, 8, 0), exit], vec![insn(0x79, 3, 1, 16, 0), insn(0x79, 3, 2, 8, 0), insn(0x79, 4, 1, 8, 0), insn(0x61, 3, 1, 8, 0)]),
        (vec![insn(0x7b, 1, 3, 8, 0), exit], vec![insn(0x7b, 1, 3, 0, 0), insn(0x7b, 2, 3, 8, 0), insn(0x7b, 1, 4, 8, 0), insn(0x63, 1, 3, 8, 0)]),
        (vec![insn(0x7a, 1, 0, 8, 7), exit], vec![insn(0x7a, 1, 0, 9, 7), insn(0x7a, 2, 0, 8, 7), insn(0x7a, 1, 0, 8, 6)]),
        (vec![insn(0x55, 3, 0, -1, 5), exit], vec![insn(0x55, 0, 0, -1, 5), insn(0x55, 4, 0, -1, 5), insn(0x55, 3, 0, -1, 6), insn(0x15, 3, 0, -1, 5), insn(0x55, 3, 0, -2, 5)]),
        (vec![insn(0x5d, 3, 4, -1, 0), exit], vec![insn(0x5d, 0, 4, -1, 0), insn(0x5d, 3, 5, -1, 0), insn(0xad, 3, 4, -1, 0)]),
    ];
    for (program, others) in cases {
        let program = [&[add][..], &program].concat();
        assert!(strict_accepts(&program, &program), "{program:x?}");
        for other in others {
            let mut claimed = program.clone();
            claimed[1] = other;
            assert!(!strict_accepts(&program, &claimed), "{program:x?} is accepted for {claimed:x?}");
        }
    }
}

/// The same with calls: of another function, of a function that does nothing, of a system call, of another system call.
#[test]
fn strict_mode_refuses_code_that_calls_something_else() {
    for (version, exit) in [(Version::V0, insn(0x95, 0, 0, 0, 0)), (Version::V3, insn(0x9d, 0, 0, 0, 0))] {
        let call = |pc: i32, to: i32| insn(0x85, 0, 1, 0, to - pc - 1);
        let system = |number| insn(0x85, 0, 0, 0, number);
        let store = |offset| insn(0x7b, 1, 2, offset, 0);
        let add = |register| insn(0x07, register, 0, 0, 1);
        let program = |first| {
            let functions = [
                &[add(3), first, call(2, 7), call(3, 9), call(4, 11), call(5, 12), exit][..],
                &[store(0), exit], // 7
                &[store(8), exit], // 9
                &[exit],           // 11: does nothing
                &[call(12, 11), exit], // 12: calls it
            ];
            functions.concat()
        };
        let calls = [call(1, 7), call(1, 9), call(1, 11), call(1, 12), system(0), system(1), system(2)];
        for made in calls {
            for claimed in calls {
                let accepted = strict_accepts_in(version, &program(made), &program(claimed));
                assert_eq!(accepted, made == claimed, "{version:?}: the code does {made:x?}, the program says {claimed:x?}");
            }
        }
    }
}
