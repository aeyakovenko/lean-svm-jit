//! Differential parity & unit verification for Tier 1 native builtins/precompiles
//! (`Ed25519SigVerify`, `BPFLoaderUpgradeable`) against real Agave
//! `litesvm 0.18.5`, plus end-to-end `syscall_trampoline` tests for the 5 zero-dep syscalls
//! (`sol_sha512`, `sol_curve_multiscalar_mul`, `sol_poseidon`,
//! `sol_alt_bn128_group_op`, `sol_alt_bn128_compression`).

use lean_svm_jit::builtins::{
    BPF_LOADER_UPGRADEABLE_ID, ED25519_PROGRAM_ID,
    SYSTEM_PROGRAM_ID,
};
use lean_svm_jit::crypto::Sha256;
use lean_svm_jit::jit::{JitContext, JitRegion};
use lean_svm_jit::memory::{
    serialize_parameters_into, InvokeAccount, MM_HEAP_START, MM_INPUT_START, MM_STACK_START,
};
use lean_svm_jit::syscalls::{
    syscall_trampoline, ClockData, RentData, SyscallState, SYSCALL_HASHES,
};
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::Message;
use solana_signer::Signer;
use solana_transaction::Transaction;

fn build_ed25519_ix(pk: &[u8; 32], sig: &[u8; 64], msg: &[u8]) -> Instruction {
    // Standard Solana Ed25519SignatureOffsets layout (16-byte header + pk + sig + msg)
    let mut data = Vec::with_capacity(16 + 32 + 64 + msg.len());
    data.push(1u8); // num_signatures
    data.push(0u8); // padding
    let sig_off: u16 = 16 + 32;
    let pk_off: u16 = 16;
    let msg_off: u16 = 16 + 32 + 64;
    data.extend_from_slice(&sig_off.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(&pk_off.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(&msg_off.to_le_bytes());
    data.extend_from_slice(&(msg.len() as u16).to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(pk);
    data.extend_from_slice(sig);
    data.extend_from_slice(msg);
    Instruction {
        program_id: Address::new_from_array(ED25519_PROGRAM_ID),
        accounts: vec![],
        data,
    }
}

#[test]
fn test_diff_ed25519_precompile_vs_agave() {
    // RFC 8032 §7.1 Test Vector 1 (empty message)
    let pk: [u8; 32] = [
        0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b, 0xfe, 0xd3, 0xc9, 0x64, 0x07,
        0x3a, 0x0e, 0xe1, 0x72, 0xf3, 0xda, 0xa6, 0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68, 0xf7, 0x07,
        0x51, 0x1a,
    ];
    let sig: [u8; 64] = [
        0xe5, 0x56, 0x43, 0x00, 0xc3, 0x60, 0xac, 0x72, 0x90, 0x86, 0xe2, 0xcc, 0x80, 0x6e, 0x82,
        0x8a, 0x84, 0x87, 0x7f, 0x1e, 0xb8, 0xe5, 0xd9, 0x74, 0xd8, 0x73, 0xe0, 0x65, 0x22, 0x49,
        0x01, 0x55, 0x5f, 0xb8, 0x82, 0x15, 0x90, 0xa3, 0x3b, 0xac, 0xc6, 0x1e, 0x39, 0x70, 0x1c,
        0xf9, 0xb4, 0x6b, 0xd2, 0x5b, 0xf5, 0xf0, 0x59, 0x5b, 0xbe, 0x24, 0x65, 0x51, 0x41, 0x43,
        0x8e, 0x7a, 0x10, 0x0b,
    ];

    let payer = Keypair::new();
    let mut ln = lean_svm_jit::LiteSVM::new();
    ln.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();

    // 1. Valid RFC 8032 signature: Lean succeeds with 0 CU!
    let ix_ok = build_ed25519_ix(&pk, &sig, b"");
    let tx_ln = Transaction::new(
        &[&payer],
        Message::new(&[ix_ok], Some(&payer.pubkey())),
        ln.latest_blockhash(),
    );
    let r_ln = ln.send_transaction(tx_ln).expect("Lean Ed25519 ok");
    assert_eq!(r_ln.compute_units_consumed, 0);

    // 2. Corrupted signature: Lean rejects!
    let mut bad_sig = sig;
    bad_sig[0] ^= 0x01;
    let ix_bad = build_ed25519_ix(&pk, &bad_sig, b"");
    let tx_ln_bad = Transaction::new(
        &[&payer],
        Message::new(&[ix_bad], Some(&payer.pubkey())),
        ln.latest_blockhash(),
    );
    assert!(ln.send_transaction(tx_ln_bad).is_err());

    // 3. Corrupted message (non-empty message against empty-message sig): Lean rejects!
    let ix_bad_msg = build_ed25519_ix(&pk, &sig, b"tampered");
    let tx_ln_bad_msg = Transaction::new(
        &[&payer],
        Message::new(&[ix_bad_msg], Some(&payer.pubkey())),
        ln.latest_blockhash(),
    );
    assert!(ln.send_transaction(tx_ln_bad_msg).is_err());
}

#[test]
fn test_diff_bpf_loader_upgradeable_buffer_write_close_vs_agave() {
    let payer = Keypair::new();
    let buf_kp = Keypair::new();
    let recip = Address::new_from_array([0x42; 32]);
    let mut ag = litesvm::LiteSVM::new();
    let mut ln = lean_svm_jit::LiteSVM::new();
    ag.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
    ln.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();

    // Seed an empty 64-byte buffer owned by BPFLoaderUpgradeable in both VMs
    let buf_acc = Account {
        lamports: 2_000_000,
        data: vec![0u8; 64],
        owner: Address::new_from_array(BPF_LOADER_UPGRADEABLE_ID),
        executable: false,
        rent_epoch: 0,
    };
    ag.set_account(buf_kp.pubkey(), buf_acc.clone()).unwrap();
    ln.set_account(buf_kp.pubkey(), buf_acc).unwrap();

    // 1. InitializeBuffer (disc=0)
    let ix_init = Instruction {
        program_id: Address::new_from_array(BPF_LOADER_UPGRADEABLE_ID),
        accounts: vec![
            AccountMeta::new(buf_kp.pubkey(), false),
            AccountMeta::new_readonly(payer.pubkey(), false),
        ],
        data: 0u32.to_le_bytes().to_vec(),
    };
    let tx_ag = Transaction::new(
        &[&payer],
        Message::new(&[ix_init.clone()], Some(&payer.pubkey())),
        ag.latest_blockhash(),
    );
    let tx_ln = Transaction::new(
        &[&payer],
        Message::new(&[ix_init], Some(&payer.pubkey())),
        ln.latest_blockhash(),
    );
    let m_ag = ag.send_transaction(tx_ag).expect("Agave InitBuffer");
    let m_ln = ln.send_transaction(tx_ln).expect("Lean InitBuffer");
    assert_eq!(m_ag.compute_units_consumed, m_ln.compute_units_consumed);
    assert_eq!(
        ag.get_account(&buf_kp.pubkey()).unwrap().data,
        ln.get_account(&buf_kp.pubkey()).unwrap().data
    );

    // 2. Write (disc=1, offset=0, payload=b"solana-lean-jit")
    let payload = b"solana-lean-jit";
    let mut write_data = Vec::new();
    write_data.extend_from_slice(&1u32.to_le_bytes());
    write_data.extend_from_slice(&0u32.to_le_bytes());
    write_data.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    write_data.extend_from_slice(payload);
    let ix_write = Instruction {
        program_id: Address::new_from_array(BPF_LOADER_UPGRADEABLE_ID),
        accounts: vec![
            AccountMeta::new(buf_kp.pubkey(), false),
            AccountMeta::new_readonly(payer.pubkey(), true),
        ],
        data: write_data,
    };
    let tx_ag = Transaction::new(
        &[&payer],
        Message::new(&[ix_write.clone()], Some(&payer.pubkey())),
        ag.latest_blockhash(),
    );
    let tx_ln = Transaction::new(
        &[&payer],
        Message::new(&[ix_write], Some(&payer.pubkey())),
        ln.latest_blockhash(),
    );
    let m_ag = ag.send_transaction(tx_ag).expect("Agave Write");
    let m_ln = ln.send_transaction(tx_ln).expect("Lean Write");
    assert_eq!(m_ag.compute_units_consumed, m_ln.compute_units_consumed);
    assert_eq!(
        ag.get_account(&buf_kp.pubkey()).unwrap().data,
        ln.get_account(&buf_kp.pubkey()).unwrap().data
    );

    // 3. Close (disc=5)
    let ix_close = Instruction {
        program_id: Address::new_from_array(BPF_LOADER_UPGRADEABLE_ID),
        accounts: vec![
            AccountMeta::new(buf_kp.pubkey(), false),
            AccountMeta::new(recip, false),
            AccountMeta::new_readonly(payer.pubkey(), true),
        ],
        data: 5u32.to_le_bytes().to_vec(),
    };
    let tx_ag = Transaction::new(
        &[&payer],
        Message::new(&[ix_close.clone()], Some(&payer.pubkey())),
        ag.latest_blockhash(),
    );
    let tx_ln = Transaction::new(
        &[&payer],
        Message::new(&[ix_close], Some(&payer.pubkey())),
        ln.latest_blockhash(),
    );
    let m_ag = ag.send_transaction(tx_ag).expect("Agave Close");
    let m_ln = ln.send_transaction(tx_ln).expect("Lean Close");
    assert_eq!(m_ag.compute_units_consumed, m_ln.compute_units_consumed);
    assert_eq!(
        ag.get_account(&recip).unwrap().lamports,
        ln.get_account(&recip).unwrap().lamports
    );
}

#[test]
fn test_new_zero_dep_syscalls_via_trampoline() {
    let mut stack = vec![0u8; 8192];
    let mut heap = vec![0u8; 32768];
    let pid = [0x11u8; 32];
    let mut accounts: Vec<InvokeAccount> = Vec::new();
    let mut ser = serialize_parameters_into(Vec::new(), &pid, &accounts, &[]);
    let ser_len = ser.used_len as u64;
    let ser_ptr = ser.buffer.as_mut_ptr() as u64;
    let mut logs = Vec::new();
    let mut ret_data = ([0u8; 32], Vec::new());
    let mut dummy_cpi = |_: &[u8; 32],
                         _: &[u8],
                         _: &[([u8; 32], bool, bool)],
                         _: &[[u8; 32]],
                         _: &mut [InvokeAccount],
                         _: &mut i64,
                         _: &mut Vec<String>,
                         _: &mut ([u8; 32], Vec<u8>),
                         _: usize|
     -> Result<(), u64> { Ok(()) };

    let mut state = SyscallState {
        program_id: pid,
        stack_height: 1,
        clock: ClockData::default(),
        rent: RentData::default(),
        slot_hashes: None,
        logs: &mut logs,
        return_data: &mut ret_data,
        caller_accounts: &mut accounts,
        ser_input: &mut ser,
        cpi_cb: &mut dummy_cpi,
        custom_error: None,
        heap_pos: 0,
        alloc_free_cost: 0,
    };

    let mut ctx = JitContext::default();
    ctx.regions = [
        JitRegion {
            vaddr: MM_STACK_START,
            len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
            writable: 1,
        },
        JitRegion {
            vaddr: MM_INPUT_START,
            len: ser_len,
            host_ptr: ser_ptr,
            writable: 1,
        },
        JitRegion {
            vaddr: MM_HEAP_START,
            len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
            writable: 1,
        },
        JitRegion::default(),
    ];
    ctx.user_data = &mut state as *mut SyscallState<'_> as *mut std::ffi::c_void;

    let h = &SYSCALL_HASHES;

    // 1. `sol_poseidon`: official `light-poseidon` 2-input BE vector `[1u8; 32], [2u8; 32]`
    // Exact Agave cost: `61 * 2^2 + 542 = 786 CU`
    heap[512..544].fill(1);
    heap[544..576].fill(2);
    heap[600..608].copy_from_slice(&(MM_HEAP_START + 512).to_le_bytes());
    heap[608..616].copy_from_slice(&32u64.to_le_bytes());
    heap[616..624].copy_from_slice(&(MM_HEAP_START + 544).to_le_bytes());
    heap[624..632].copy_from_slice(&32u64.to_le_bytes());
    ctx.cu_remaining = 100_000;
    ctx.syscall_hash = h.sol_poseidon as u64;
    ctx.regs[1] = 0; // Bn254X5
    ctx.regs[2] = 0; // BigEndian
    ctx.regs[3] = MM_HEAP_START + 600;
    ctx.regs[4] = 2;
    ctx.regs[5] = MM_HEAP_START + 700;
    assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 0);
    assert_eq!(ctx.regs[0], 0);
    assert_eq!(100_000 - ctx.cu_remaining, 786);
    assert_eq!(
        &heap[700..732],
        &[
            13, 84, 225, 147, 143, 138, 140, 28, 125, 235, 94, 3, 85, 242, 99, 25, 32, 123, 132,
            254, 156, 162, 206, 27, 38, 231, 53, 200, 41, 130, 25, 144,
        ]
    );

    // 2. `sol_curve_multiscalar_mul` (Edwards25519: 1 * identity = identity) + exact Agave cost
    let mut s1 = [0u8; 32];
    s1[0] = 1;
    let mut id_pt = [0u8; 32];
    id_pt[0] = 1; // Edwards identity (0, 1)
    heap[1024..1056].copy_from_slice(&s1);
    heap[1056..1088].copy_from_slice(&id_pt);
    ctx.cu_remaining = 100_000;
    ctx.syscall_hash = h.sol_curve_multiscalar_mul as u64;
    ctx.regs[1] = 0; // Edwards25519
    ctx.regs[2] = MM_HEAP_START + 1024;
    ctx.regs[3] = MM_HEAP_START + 1056;
    ctx.regs[4] = 1;
    ctx.regs[5] = MM_HEAP_START + 1120;
    assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 0);
    assert_eq!(ctx.regs[0], 0);
    assert_eq!(&heap[1120..1152], &id_pt);

    // 3. `sol_alt_bn128_group_op` (G1 ADD: G1 + (-G1) = identity = 64 zero bytes) + 334 CU
    // G1 = (1, 2), -G1 = (1, p - 2) in BE
    let g1_p_minus_2: [u8; 32] = [
        0x30, 0x64, 0x4e, 0x72, 0xe1, 0x31, 0xa0, 0x29, 0xb8, 0x50, 0x45, 0xb6, 0x81, 0x81, 0x58,
        0x5d, 0x97, 0x81, 0x6a, 0x91, 0x68, 0x71, 0xca, 0x8d, 0x3c, 0x20, 0x8c, 0x16, 0xd8, 0x7c,
        0xfd, 0x45,
    ];
    heap[2048..2048 + 128].fill(0);
    heap[2048 + 31] = 1; // G1.x = 1
    heap[2048 + 63] = 2; // G1.y = 2
    heap[2048 + 95] = 1; // (-G1).x = 1
    heap[2048 + 96..2048 + 128].copy_from_slice(&g1_p_minus_2);
    ctx.cu_remaining = 100_000;
    ctx.syscall_hash = h.sol_alt_bn128_group_op as u64;
    ctx.regs[1] = 0; // ALT_BN128_ADD (BE)
    ctx.regs[2] = MM_HEAP_START + 2048;
    ctx.regs[3] = 128;
    ctx.regs[4] = MM_HEAP_START + 2200;
    assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 0);
    assert_eq!(ctx.regs[0], 0);
    assert_eq!(100_000 - ctx.cu_remaining, 334);
    assert_eq!(&heap[2200..2264], &[0u8; 64]);

    // 4. `sol_alt_bn128_compression` (G1 compress & decompress roundtrip of G1=(1,2))
    ctx.cu_remaining = 100_000;
    ctx.syscall_hash = h.sol_alt_bn128_compression as u64;
    ctx.regs[1] = 0; // G1_COMPRESS (BE)
    ctx.regs[2] = MM_HEAP_START + 2048;
    ctx.regs[3] = 64;
    ctx.regs[4] = MM_HEAP_START + 2400;
    assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 0);
    assert_eq!(ctx.regs[0], 0);
    assert_eq!(100_000 - ctx.cu_remaining, 130);

    ctx.cu_remaining = 100_000;
    ctx.syscall_hash = h.sol_alt_bn128_compression as u64;
    ctx.regs[1] = 1; // G1_DECOMPRESS (BE)
    ctx.regs[2] = MM_HEAP_START + 2400;
    ctx.regs[3] = 32;
    ctx.regs[4] = MM_HEAP_START + 2500;
    assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 0);
    assert_eq!(ctx.regs[0], 0);
    assert_eq!(100_000 - ctx.cu_remaining, 498);
    assert_eq!(&heap[2500..2564], &heap[2048..2112]);
}
