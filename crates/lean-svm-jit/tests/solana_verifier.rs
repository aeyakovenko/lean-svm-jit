//! Our program check against Solana's own (`solana_sbpf::verifier::RequisiteVerifier`): every opcode with every
//! register field, for a few immediates and offsets. What Solana refuses to deploy we refuse, and the other way
//! round. Left out is what Solana's loader checks elsewhere: where a `call` goes, and which system call it names.

use lean_svm_jit::sbpf::{verify_program, Version};
use solana_sbpf::{program::SBPFVersion, verifier::{RequisiteVerifier, Verifier}, vm::Config};

const VERSIONS: [(Version, SBPFVersion); 5] = [
    (Version::V0, SBPFVersion::V0),
    (Version::V1, SBPFVersion::V1),
    (Version::V2, SBPFVersion::V2),
    (Version::V3, SBPFVersion::V3),
    (Version::V4, SBPFVersion::V4),
];
const IMMS: [i32; 13] = [0, 1, 9, 10, 16, 31, 32, 63, 64, 65, 0x100, -1, i32::MIN];
const EXIT: [u8; 8] = [0x95, 0, 0, 0, 0, 0, 0, 0];

fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let (o, i) = (off.to_le_bytes(), imm.to_le_bytes());
    [opc, src << 4 | dst, o[0], o[1], i[0], i[1], i[2], i[3]]
}

#[test]
fn every_instruction_is_judged_as_solana_judges_it() {
    let config = Config::default();
    let mut differ = std::collections::BTreeMap::<String, (usize, String)>::new();
    for (ours, theirs) in VERSIONS {
        for opc in 0..=255u8 {
            for regs in 0..=255u8 {
                let (dst, src) = (regs & 15, regs >> 4);
                // A `call` is checked for its registers only: one that stays in the program, or a system call.
                let call = opc == 0x85;
                if call && src > 1 && src <= 10 {
                    continue;
                }
                for imm in if call { &IMMS[..1] } else { &IMMS[..] } {
                    for off in [0i16, 1, 2, -1, -2] {
                        for second in [EXIT, [0; 8]] {
                            let text = [insn(opc, dst, src, off, *imm), second, EXIT].concat();
                            let a = verify_program(ours, &text, 0);
                            let b = RequisiteVerifier::verify(&text, &config, theirs);
                            if a.is_ok() != b.is_ok() {
                                let e = differ.entry(format!("{ours:?} {opc:#04x} we: {}", a.is_ok())).or_default();
                                e.0 += 1;
                                e.1 = format!("dst {dst} src {src} off {off} imm {imm:#x} then {:#x}: {:?} / {b:?}", second[0], a.err());
                            }
                        }
                    }
                }
            }
        }
    }
    for (k, v) in &differ {
        println!("{k}: {} times, e.g. {}", v.0, v.1);
    }
    assert!(differ.is_empty(), "{} kinds of instruction are judged differently", differ.len());
}
