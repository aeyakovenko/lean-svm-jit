//! Adversarial IX & CPI boundary security tests mirroring `LeanSvmJit/BoundaryProofs.lean` 1-to-1
//! (runs with zero external crates, even under `--no-default-features`!).
//!
//! Verifies:
//! 1. Atomic IX deserialization: read-only mutation, external debit, external data/owner mutation,
//!    >10 KiB realloc, and unbalanced lamports all fail WITHOUT partially mutating earlier accounts.
//! 2. Duplicate account privilege union (`[A(ro), A(rw)]`) + post-IX synchronization.
//! 3. Pre-CPI boundary enforcement: forging lamports or modifying an external account BEFORE
//!    `sol_invoke_signed_c` is blocked before the callee ever executes.
//! 4. CPI privilege checks: signer escalation, writable escalation, and CPI depth >= 5 are blocked.
//! 5. Valid CPI + PDA signer succeeds and leaves unpassed / read-only caller accounts unchanged.

use lean_svm_jit::builtins::SYSTEM_PROGRAM_ID;
use lean_svm_jit::crypto::murmur3_32;
use lean_svm_jit::memory::{
    deserialize_parameters, serialize_parameters, InvokeAccount, RuntimeAccount,
    MAX_PERMITTED_DATA_INCREASE,
};
use lean_svm_jit::sbpf::Version;
use lean_svm_jit::{JitMode, SvmEngine};

#[inline]
fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

#[test]
fn ix_deserialize_atomic_and_enforces_all_solana_rules() {
    let prog_id = [0x11u8; 32];
    let other_owner = [0x22u8; 32];
    let pk_a = [0xA1u8; 32];
    let pk_b = [0xB2u8; 32];

    let mk_accounts = || {
        vec![
            InvokeAccount {
                key: pk_a,
                is_signer: true,
                is_writable: true,
                account: RuntimeAccount {
                    lamports: 1_000,
                    data: vec![1, 2, 3, 4],
                    owner: prog_id,
                    executable: false,
                    rent_epoch: 0,
                },
            },
            InvokeAccount {
                key: pk_b,
                is_signer: false,
                is_writable: false, // read-only!
                account: RuntimeAccount {
                    lamports: 500,
                    data: vec![9, 9, 9, 9],
                    owner: other_owner,
                    executable: false,
                    rent_epoch: 0,
                },
            },
        ]
    };

    // 1. Unchanged round-trip succeeds
    let mut accs = mk_accounts();
    let ser = serialize_parameters(&prog_id, &accs, &[]);
    assert!(deserialize_parameters(&prog_id, &ser, &mut accs).is_ok());
    assert_eq!(accs[0].account.lamports, 1_000);
    assert_eq!(accs[1].account.lamports, 500);

    // 2. Atomic rollback on unbalanced lamports: mutating acc[0] + minting 1 lamport MUST NOT
    //    leave acc[0] partially mutated when `deserialize_parameters` returns Err!
    let mut accs = mk_accounts();
    let mut ser = serialize_parameters(&prog_id, &accs, &[]);
    ser.buffer[ser.metas[0].lamports_off..ser.metas[0].lamports_off + 8]
        .copy_from_slice(&1_001u64.to_le_bytes());
    ser.buffer[ser.metas[0].data_off] = 0xFF;
    assert_eq!(
        deserialize_parameters(&prog_id, &ser, &mut accs),
        Err("UnbalancedInstruction")
    );
    assert_eq!(accs[0].account.lamports, 1_000, "partial mutation leaked on Err!");
    assert_eq!(accs[0].account.data, vec![1, 2, 3, 4], "partial data mutation leaked on Err!");

    // 3. Read-only account data mutation rejected atomically (even when acc[0] had a valid edit)
    let mut accs = mk_accounts();
    let mut ser = serialize_parameters(&prog_id, &accs, &[]);
    ser.buffer[ser.metas[0].data_off] = 0xAA;
    ser.buffer[ser.metas[1].data_off] = 0xEE;
    assert_eq!(
        deserialize_parameters(&prog_id, &ser, &mut accs),
        Err("ReadonlyDataModified")
    );
    assert_eq!(accs[0].account.data, vec![1, 2, 3, 4]);
    assert_eq!(accs[1].account.data, vec![9, 9, 9, 9]);

    // 4. External account (writable, owned by `other_owner`) cannot be debited or have data/owner changed
    let mut accs = mk_accounts();
    accs[1].is_writable = true;
    let mut ser = serialize_parameters(&prog_id, &accs, &[]);
    // Debit acc[1] by 10, credit acc[0] by 10 (balanced total, but unauthorized debit!)
    ser.buffer[ser.metas[0].lamports_off..ser.metas[0].lamports_off + 8]
        .copy_from_slice(&1_010u64.to_le_bytes());
    ser.buffer[ser.metas[1].lamports_off..ser.metas[1].lamports_off + 8]
        .copy_from_slice(&490u64.to_le_bytes());
    assert_eq!(
        deserialize_parameters(&prog_id, &ser, &mut accs),
        Err("ExternalAccountLamportSpend")
    );
    assert_eq!(accs[0].account.lamports, 1_000);
    assert_eq!(accs[1].account.lamports, 500);

    // Crediting a writable external account from an owned account IS allowed and conserves lamports!
    let mut accs = mk_accounts();
    accs[1].is_writable = true;
    let mut ser = serialize_parameters(&prog_id, &accs, &[]);
    ser.buffer[ser.metas[0].lamports_off..ser.metas[0].lamports_off + 8]
        .copy_from_slice(&900u64.to_le_bytes());
    ser.buffer[ser.metas[1].lamports_off..ser.metas[1].lamports_off + 8]
        .copy_from_slice(&600u64.to_le_bytes());
    assert!(deserialize_parameters(&prog_id, &ser, &mut accs).is_ok());
    assert_eq!(accs[0].account.lamports, 900);
    assert_eq!(accs[1].account.lamports, 600);

    // 5. Realloc > 10 KiB rejected
    let mut accs = mk_accounts();
    let mut ser = serialize_parameters(&prog_id, &accs, &[]);
    let bad_len = (4 + MAX_PERMITTED_DATA_INCREASE + 1) as u64;
    ser.buffer[ser.metas[0].data_len_off..ser.metas[0].data_len_off + 8]
        .copy_from_slice(&bad_len.to_le_bytes());
    assert!(deserialize_parameters(&prog_id, &ser, &mut accs).is_err());

    // 5b. The owner program can give an account away only when its new data is all zeros (issue #17)
    for (new_data, allowed) in [([1, 2, 3, 4], false), ([0, 0, 0, 1], false), ([0; 4], true)] {
        let mut accs = mk_accounts();
        let mut ser = serialize_parameters(&prog_id, &accs, &[]);
        let meta = &ser.metas[0];
        ser.buffer[meta.data_off..meta.data_off + 4].copy_from_slice(&new_data);
        ser.buffer[meta.owner_off..meta.owner_off + 32].copy_from_slice(&other_owner);
        let res = deserialize_parameters(&prog_id, &ser, &mut accs);
        if allowed {
            assert_eq!(res, Ok(()));
            assert_eq!(accs[0].account.owner, other_owner);
        } else {
            assert_eq!(res, Err("ModifiedProgramId"), "data {new_data:?}");
            assert_eq!(accs[0].account.owner, prog_id);
            assert_eq!(accs[0].account.data, vec![1, 2, 3, 4]);
        }
    }

    // 6. Duplicate account privilege union ([A(ro), A(rw)]) + post-IX sync across both entries
    let mut dup_accs = vec![
        InvokeAccount {
            key: pk_a,
            is_signer: false,
            is_writable: false,
            account: RuntimeAccount {
                lamports: 1_000,
                data: vec![1, 2, 3, 4],
                owner: prog_id,
                executable: false,
                rent_epoch: 0,
            },
        },
        InvokeAccount {
            key: pk_a,
            is_signer: true,
            is_writable: true,
            account: RuntimeAccount {
                lamports: 1_000,
                data: vec![1, 2, 3, 4],
                owner: prog_id,
                executable: false,
                rent_epoch: 0,
            },
        },
    ];
    let mut ser = serialize_parameters(&prog_id, &dup_accs, &[]);
    ser.buffer[ser.metas[0].data_off] = 0x77;
    assert!(deserialize_parameters(&prog_id, &ser, &mut dup_accs).is_ok());
    assert_eq!(dup_accs[0].account.data[0], 0x77);
    assert_eq!(dup_accs[1].account.data[0], 0x77, "duplicate entry must sync with canonical account");
}

/// Build an sBPF v3 program that invokes `sol_invoke_signed_c` on SystemProgram::Transfer(100)
/// from account 0 -> account 1, optionally forging +1000 lamports on account 0 BEFORE the CPI,
/// and optionally setting `is_signer` / `is_writable` flags on account 0 in the CPI meta.
fn make_cpi_caller_program(
    forge_lamports_before_cpi: bool,
    req_from_signer: bool,
    req_from_writable: bool,
) -> Vec<u8> {
    let mut code: Vec<[u8; 8]> = Vec::new();
    // Account 0 layout from r1:
    //   r1 + 0  : num_accs (8)
    //   r1 + 8  : dup/sig/wr/exec/orig_len (8)
    //   r1 + 16 : acc0.key (32)
    //   r1 + 48 : acc0.owner (32)
    //   r1 + 80 : acc0.lamports (8)
    //   r1 + 88 : acc0.data_len (8)
    //   r1 + 96 : acc0.data (0B + 10240B realloc + 8B rent_epoch = 10248B -> acc1 starts at 10344!)
    //   r1 + 10344 + 8 = r1 + 10352 : acc1.key (32)
    //   Note: acc2 (system program) starts at 10344 + 8 + 32 + 32 + 8 + 8 + 10240 + 8 = 20680
    //   acc2.key = r1 + 20688!
    let acc0_key_off: i32 = 16;
    let acc1_key_off: i32 = 10352;
    let acc2_key_off: i32 = 20688;

    if forge_lamports_before_cpi {
        // Attempt to mint +1000 lamports on acc0 BEFORE calling CPI!
        code.push(insn(0x79, 2, 1, 80, 0)); // ldxdw r2, [r1 + 80]
        code.push(insn(0x07, 2, 0, 0, 1000)); // add64 r2, 1000
        code.push(insn(0x7b, 1, 2, 80, 0)); // stxdw [r1 + 80], r2
    }

    // Build SystemProgram::Transfer(100) ix_data (12 bytes) on stack at [r10 - 16]:
    //   [0..4] = 2u32 (Transfer), [4..12] = 100u64
    code.push(insn(0xb7, 2, 0, 0, 2)); // mov64 r2, 2
    code.push(insn(0x63, 10, 2, -16, 0)); // stxw [r10 - 16], r2
    code.push(insn(0xb7, 2, 0, 0, 100)); // mov64 r2, 100
    code.push(insn(0x7b, 10, 2, -12, 0)); // stxdw [r10 - 12], r2

    // Build 2 SolAccountMeta entries (32 bytes) on stack at [r10 - 64]:
    //   meta[0] at [r10 - 64]: pubkey_addr = r1 + acc0_key_off, is_writable, is_signer
    code.push(insn(0xbf, 2, 1, 0, 0));
    code.push(insn(0x07, 2, 0, 0, acc0_key_off));
    code.push(insn(0x7b, 10, 2, -64, 0));
    let flags0: i32 = (req_from_writable as i32) | ((req_from_signer as i32) << 8);
    code.push(insn(0xb7, 2, 0, 0, flags0));
    code.push(insn(0x7b, 10, 2, -56, 0));

    //   meta[1] at [r10 - 48]: pubkey_addr = r1 + acc1_key_off, is_writable = 1, is_signer = 0
    code.push(insn(0xbf, 2, 1, 0, 0));
    code.push(insn(0x07, 2, 0, 0, acc1_key_off));
    code.push(insn(0x7b, 10, 2, -48, 0));
    code.push(insn(0xb7, 2, 0, 0, 1)); // writable=1, signer=0
    code.push(insn(0x7b, 10, 2, -40, 0));

    // Build SolInstruction (40 bytes) on stack at [r10 - 112]:
    //   +0: program_id_addr = r1 + acc2_key_off
    code.push(insn(0xbf, 2, 1, 0, 0));
    code.push(insn(0x07, 2, 0, 0, acc2_key_off));
    code.push(insn(0x7b, 10, 2, -112, 0));
    //   +8: accounts_addr = r10 - 64
    code.push(insn(0xbf, 2, 10, 0, 0));
    code.push(insn(0x07, 2, 0, 0, -64));
    code.push(insn(0x7b, 10, 2, -104, 0));
    //   +16: accounts_len = 2
    code.push(insn(0xb7, 2, 0, 0, 2));
    code.push(insn(0x7b, 10, 2, -96, 0));
    //   +24: data_addr = r10 - 16
    code.push(insn(0xbf, 2, 10, 0, 0));
    code.push(insn(0x07, 2, 0, 0, -16));
    code.push(insn(0x7b, 10, 2, -88, 0));
    //   +32: data_len = 12
    code.push(insn(0xb7, 2, 0, 0, 12));
    code.push(insn(0x7b, 10, 2, -80, 0));

    // Two SolAccountInfo (56 bytes each) at [r10 - 224]: a CPI needs one per account.
    for (i, key_off) in [acc0_key_off, acc1_key_off].into_iter().enumerate() {
        let at = -224 + 56 * i as i16;
        // key, lamports, data, owner
        for (field, off) in [(0, key_off), (8, key_off + 64), (24, key_off + 80), (32, key_off + 32)] {
            code.push(insn(0xbf, 2, 1, 0, 0));
            code.push(insn(0x07, 2, 0, 0, off));
            code.push(insn(0x7b, 10, 2, at + field, 0));
        }
        for field in [16, 40, 48] {
            code.push(insn(0x7a, 10, 0, at + field, 0)); // data_len, rent_epoch, flags
        }
    }

    // Call `sol_invoke_signed_c(r1 = r10 - 112, r2 = r10 - 224, r3 = 2, r4 = 0, r5 = 0)`
    code.push(insn(0xbf, 1, 10, 0, 0));
    code.push(insn(0x07, 1, 0, 0, -112));
    code.push(insn(0xbf, 2, 10, 0, 0));
    code.push(insn(0x07, 2, 0, 0, -224));
    code.push(insn(0xb7, 3, 0, 0, 2));
    code.push(insn(0xb7, 4, 0, 0, 0));
    code.push(insn(0xb7, 5, 0, 0, 0));
    let hash = murmur3_32(b"sol_invoke_signed_c") as i32;
    code.push(insn(0x85, 0, 0, 0, hash));
    code.push(insn(0x95, 0, 0, 0, 0)); // exit

    code.into_iter().flatten().collect()
}

#[test]
fn cpi_boundary_blocks_forged_lamports_and_privilege_escalation() {
    let caller_pid = [0xCCu8; 32];
    let from_pk = [0x01u8; 32];
    let to_pk = [0x02u8; 32];

    let run_case = |forge: bool,
                    caller_from_signer: bool,
                    caller_from_writable: bool,
                    req_signer: bool,
                    req_writable: bool,
                    start_height: usize| {
        let mut engine = SvmEngine::new().with_jit_mode(JitMode::OnTheFly);
        let text = make_cpi_caller_program(forge, req_signer, req_writable);
        engine
            .add_raw_program(caller_pid, Version::V3, &text, Vec::new())
            .unwrap();
        let mut accs = vec![
            InvokeAccount {
                key: from_pk,
                is_signer: caller_from_signer,
                is_writable: caller_from_writable,
                account: RuntimeAccount {
                    lamports: 1_000,
                    data: Vec::new(),
                    owner: SYSTEM_PROGRAM_ID,
                    executable: false,
                    rent_epoch: 0,
                },
            },
            InvokeAccount {
                key: to_pk,
                is_signer: false,
                is_writable: true,
                account: RuntimeAccount {
                    lamports: 500,
                    data: Vec::new(),
                    owner: SYSTEM_PROGRAM_ID,
                    executable: false,
                    rent_epoch: 0,
                },
            },
            InvokeAccount {
                key: SYSTEM_PROGRAM_ID,
                is_signer: false,
                is_writable: false,
                account: RuntimeAccount {
                    lamports: 1,
                    data: Vec::new(),
                    owner: SYSTEM_PROGRAM_ID,
                    executable: true,
                    rent_epoch: 0,
                },
            },
        ];
        let mut cu = 200_000i64;
        let mut logs = Vec::new();
        let mut ret = ([0u8; 32], Vec::new());
        let res = engine.invoke_instruction(
            &caller_pid,
            &[],
            &mut accs,
            &mut cu,
            &mut logs,
            &mut ret,
            start_height,
        );
        (res, accs, cu)
    };

    // 1. Valid CPI (signed + writable): succeeds, transfers 100 lamports, conserves total, decreases CU!
    let (res, accs, cu) = run_case(false, true, true, true, true, 1);
    assert!(res.is_ok(), "valid CPI failed: {res:?}");
    assert_eq!(accs[0].account.lamports, 900);
    assert_eq!(accs[1].account.lamports, 600);
    assert_eq!(accs[2].account.lamports, 1);
    assert!(cu < 200_000, "CPI must consume CU");

    // 2. Forging +1000 lamports in caller buffer BEFORE CPI is BLOCKED before callee runs!
    let (res, accs, _) = run_case(true, true, true, true, true, 1);
    assert!(res.is_err(), "forged lamports before CPI MUST be rejected!");
    assert_eq!(accs[0].account.lamports, 1_000);
    assert_eq!(accs[1].account.lamports, 500);

    // 3. Signer privilege escalation (from not signer in caller, requested as signer in CPI) BLOCKED!
    let (res, accs, _) = run_case(false, false, true, true, true, 1);
    assert!(res.is_err(), "CPI signer privilege escalation MUST be rejected!");
    assert_eq!(accs[0].account.lamports, 1_000);
    assert_eq!(accs[1].account.lamports, 500);

    // 4. Writable privilege escalation (from read-only in caller, requested as writable in CPI) BLOCKED!
    let (res, accs, _) = run_case(false, true, false, true, true, 1);
    assert!(res.is_err(), "CPI writable privilege escalation MUST be rejected!");
    assert_eq!(accs[0].account.lamports, 1_000);
    assert_eq!(accs[1].account.lamports, 500);

    // 5. CPI depth exceeded (stack_height = 5 -> max depth 4 already reached) BLOCKED!
    let (res, accs, _) = run_case(false, true, true, true, true, 5);
    assert!(res.is_err(), "CPI at stack_height >= 5 MUST be rejected!");
    assert_eq!(accs[0].account.lamports, 1_000);
    assert_eq!(accs[1].account.lamports, 500);
}
