//! Our reading of a program file against Solana's own (`solana_sbpf::elf::Executable`). Every field of every table in
//! real files and in a small one is set to values that do not fit, one at a time. What Solana refuses we refuse, and
//! a file that both take gives the same read-only data, code and entry point.

use lean_svm_jit::builtins::{ADDRESS_LOOKUP_TABLE_PROGRAM_ELF, PINOCCHIO_TOKEN_PROGRAM_ELF, SPL_ATA_PROGRAM_ELF, SPL_TOKEN_2022_PROGRAM_ELF};
use lean_svm_jit::sbpf::parse_elf;
use solana_sbpf::{ebpf, elf::Executable, program::BuiltinProgram, vm::{Config, ContextObject}};
use std::collections::BTreeMap;
use std::sync::Arc;

struct Ctx;
impl ContextObject for Ctx {
    fn consume(&mut self, _: u64) {}
    fn get_remaining(&self) -> u64 {
        0
    }
    fn active_mapping_ptr(&mut self) -> std::ptr::NonNull<solana_sbpf::memory_region::MemoryMapping> {
        unreachable!("nothing is run")
    }
}

/// Image address, image, code address, code, entry. In the code a call is the instruction it goes to, or the name's hash.
type Loaded = (u64, Vec<u8>, u64, Vec<u8>, usize);

/// Solana's loader takes one thing that it then cannot run: code above all addresses for it. That is a refusal as well.
fn solana(file: &[u8]) -> Result<Loaded, String> {
    std::panic::catch_unwind(|| solana_loads(file)).unwrap_or_else(|_| Err("Solana panics".into()))
}

fn solana_loads(file: &[u8]) -> Result<Loaded, String> {
    let exe = Executable::<Ctx>::load(file, Arc::new(BuiltinProgram::new_loader(Config::default()))).map_err(|e| format!("{e:?}"))?;
    let (text_at, text) = exe.get_text_bytes();
    let mut text = text.to_vec();
    if text.is_empty() || text.len() % 8 != 0 || exe.get_entrypoint_instruction_offset() >= text.len() / 8 {
        return Err("refused by the verifier".into());
    }
    if file[48] < 3 {
        for pc in 0..text.len() / 8 {
            let insn = &mut text[pc * 8..][..8];
            let key = u32::from_le_bytes(insn[4..].try_into().unwrap());
            if insn[0] == ebpf::CALL_IMM && insn[1] >> 4 <= 10 {
                let target = exe.get_function_registry().lookup_by_key(key);
                insn[1] = insn[1] & 15 | (target.is_some() as u8) << 4;
                if let Some((_, to)) = target {
                    insn[4..].copy_from_slice(&(to as i32 - pc as i32 - 1).to_le_bytes());
                }
            }
        }
    }
    Ok((exe.get_ro_region().vm_addr_range().start, exe.get_ro_section().to_vec(), text_at, text, exe.get_entrypoint_instruction_offset()))
}

fn ours(file: &[u8]) -> Result<Loaded, String> {
    let e = std::panic::catch_unwind(|| parse_elf(file)).map_err(|_| "PANIC".to_string())?.map_err(|e| format!("{e:?}"))?;
    Ok((e.rodata_vaddr, e.rodata, e.text_vaddr, e.text, e.entry_pc))
}

/// What is different, if anything is.
fn compare(file: &[u8]) -> Option<String> {
    match (solana(file), ours(file)) {
        (_, Err(e)) if e == "PANIC" => Some("we panic".into()),
        (Err(e), Ok(_)) => Some(format!("only Solana refuses: {e}")),
        (Ok(_), Err(e)) => Some(format!("only we refuse: {e}")),
        (Ok(mut a), Ok(mut b)) => {
            // The image has the code too, where calls are written differently.
            for (at, image, text_at, text, _) in [&mut a, &mut b] {
                if let Some(image) = text_at.checked_sub(*at).and_then(|i| image.get_mut(i as usize..)?.get_mut(..text.len())) {
                    image.fill(0);
                }
            }
            let parts = [("image address", a.0 != b.0), ("image", a.1 != b.1), ("code address", a.2 != b.2), ("code", a.3 != b.3), ("entry", a.4 != b.4)];
            let differ: Vec<_> = parts.iter().filter(|p| p.1).map(|p| p.0).collect();
            (!differ.is_empty()).then(|| format!("other {}", differ.join(", ")))
        }
        _ => None,
    }
}

fn read(file: &[u8], at: usize, n: usize) -> u64 {
    let mut v = [0; 8];
    v[..n].copy_from_slice(&file[at..][..n]);
    u64::from_le_bytes(v)
}

/// Name, place and width of every number in the tables of a file; of long tables the first and last few lines.
fn fields(file: &[u8]) -> Vec<(String, usize, usize)> {
    let mut all = vec![];
    let mut table = |name: &str, at: usize, lines: usize, line: usize, columns: &[(&str, usize, usize)]| {
        for i in (0..lines).filter(|i| *i < 24 || i + 2 > lines) {
            for (column, off, n) in columns {
                let at = at + i * line + off;
                if at + n <= file.len() {
                    all.push((format!("{name}.{column}"), at, *n));
                }
            }
        }
    };
    let header: Vec<(&str, usize, usize)> = [("class", 4, 1), ("data", 5, 1), ("version", 6, 1), ("abi", 7, 1), ("abi version", 8, 1),
        ("pad", 9, 1), ("pad", 15, 1), ("type", 16, 2), ("machine", 18, 2), ("version4", 20, 4), ("entry", 24, 8), ("phoff", 32, 8),
        ("shoff", 40, 8), ("flags", 48, 4), ("ehsize", 52, 2), ("phentsize", 54, 2), ("phnum", 56, 2), ("shentsize", 58, 2),
        ("shnum", 60, 2), ("shstrndx", 62, 2)].into();
    table("header", 0, 1, 64, &header);
    let segment = [("type", 0, 4), ("flags", 4, 4), ("offset", 8, 8), ("vaddr", 16, 8), ("paddr", 24, 8), ("filesz", 32, 8), ("memsz", 40, 8), ("align", 48, 8)];
    table("segment", read(file, 32, 8) as usize, read(file, 56, 2) as usize, 56, &segment);
    let section = [("name", 0, 4), ("type", 4, 4), ("flags", 8, 8), ("addr", 16, 8), ("offset", 24, 8), ("size", 32, 8), ("link", 40, 4), ("align", 48, 8), ("entsize", 56, 8)];
    let (sections, count) = (read(file, 40, 8) as usize, read(file, 60, 2) as usize);
    table("section", sections, count, 64, &section);
    for i in 0..count {
        let at = sections + i * 64;
        let (kind, offset, size) = (read(file, at + 4, 4), read(file, at + 24, 8) as usize, read(file, at + 32, 8) as usize);
        match kind {
            6 => table("dynamic", offset, size / 16, 16, &[("tag", 0, 8), ("value", 8, 8)]),
            9 => table("relocation", offset, size / 16, 16, &[("offset", 0, 8), ("type", 8, 4), ("symbol", 12, 4)]),
            11 => table("symbol", offset, size / 24, 24, &[("name", 0, 4), ("info", 4, 1), ("value", 8, 8)]),
            _ => {}
        }
    }
    all
}

/// What to write where in which file.
type Case = (usize, Vec<(String, usize, usize, u64)>);

/// Every field of every file alone, and `pairs` times two of them together.
fn check(files: &[(&str, Vec<u8>)], pairs: usize) {
    std::panic::set_hook(Box::new(|_| {}));
    let mut cases: Vec<Case> = vec![];
    let mut seed = 1u64;
    for (f, (name, file)) in files.iter().enumerate() {
        assert!(solana(file).is_ok(), "{name}: {:?}", solana(file).err());
        let first = cases.len();
        cases.push((f, vec![]));
        let len = file.len() as u64;
        for (what, at, n) in fields(file) {
            let old = read(file, at, n);
            let mut values = vec![0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 17, 247, 263, len - 8, len, len + 1, len + 1000, 1 << 20, 1 << 31, u32::MAX as u64, 1 << 32,
                (1 << 32) + 8, 1 << 33, 1 << 56, 1 << 63, u64::MAX - 7, u64::MAX, old ^ 1, old ^ 2];
            values.extend([1u64, 4, 8, 16, 24, 64, 1000, 4096].iter().flat_map(|d| [old.wrapping_add(*d), old.wrapping_sub(*d)]));
            let mask = u64::MAX >> (64 - 8 * n);
            values.iter_mut().for_each(|v| *v &= mask);
            values.sort();
            values.dedup();
            cases.extend(values.into_iter().filter(|v| *v != old).map(|v| (f, vec![(what.clone(), at, n, v)])));
        }
        let singles = cases.len() - first - 1;
        let mut any = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            first + 1 + (seed >> 33) as usize % singles
        };
        for _ in 0..pairs {
            let both = [any(), any()].map(|i| cases[i].1[0].clone());
            cases.push((f, both.to_vec()));
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let differ = std::sync::Mutex::new(BTreeMap::<String, (usize, String)>::new());
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| while let Some((f, changes)) = cases.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                let mut file = files[*f].1.clone();
                for (_, at, n, v) in changes {
                    file[*at..][..*n].copy_from_slice(&v.to_le_bytes()[..*n]);
                }
                if let Some(how) = compare(&file) {
                    let mut differ = differ.lock().unwrap();
                    let what: Vec<_> = changes.iter().map(|c| c.0.as_str()).collect();
                    let e = differ.entry(format!("{}: {how}", what.join(" and "))).or_default();
                    e.0 += 1;
                    e.1 = format!("{}: {:x?}", files[*f].0, changes.iter().map(|c| (c.1, c.3)).collect::<Vec<_>>());
                }
            });
        }
    });
    let _ = std::panic::take_hook();
    let differ = differ.into_inner().unwrap();
    for (what, (n, example)) in &differ {
        println!("{n:5} {what}; {example}");
    }
    println!("{} files changed", cases.len());
    assert!(differ.is_empty(), "{} kinds of change are judged differently", differ.len());
}

fn put(file: &mut [u8], values: &[(usize, u64, usize)]) {
    for &(at, v, n) in values {
        file[at..at + n].copy_from_slice(&v.to_le_bytes()[..n]);
    }
}

fn insn(opc: u8, regs: u8, imm: i32) -> [u8; 8] {
    let i = imm.to_le_bytes();
    [opc, regs, 0, 0, i[0], i[1], i[2], i[3]]
}

/// A file with read-only data on both sides of the code, every kind of relocation, and calls with and without one.
/// `between` puts a section that is not read-only data between those that are, so that the image is put together.
fn old_format(version: u32, between: bool) -> Vec<u8> {
    let code = [insn(0x18, 1, 8), insn(0, 0, 0), insn(0x18, 2, 0xe8), insn(0, 0, 0), insn(0x85, 0x10, 1), insn(0x85, 0x10, -1),
        insn(0x85, 0x10, -1), insn(0x95, 0, 0)].concat();
    let data: Vec<u8> = (1..=24).collect();
    let mut file = vec![0u8; 64];
    let mut sections = vec![[0u64; 6]]; // name, type, flags, place, size, entry size
    let names = b"\0.rodata\0.text\0.data.rel.ro\0.other\0.dynamic\0.dynsym\0.dynstr\0.rel.dyn\0.shstrtab\0";
    let name = |s: &[u8]| names.windows(s.len() + 1).position(|w| w[..s.len()] == *s && w[s.len()] == 0).unwrap() as u64;
    let mut add = |file: &mut Vec<u8>, s: &[u8], kind: u64, bytes: &[u8], line: u64| {
        let at = file.len() as u64;
        sections.push([name(s), kind, 2, at, bytes.len() as u64, line]);
        file.extend(bytes);
        file.resize(file.len().next_multiple_of(8), 0);
        at
    };
    add(&mut file, b".rodata", 1, &data[..21], 0);
    let text = add(&mut file, b".text", 1, &code, 0);
    if between {
        add(&mut file, b".other", 1, &data, 0);
    }
    let relro = add(&mut file, b".data.rel.ro", 1, &data, 0);
    let symbol = |name: u32, info: u8, value: u64| [&name.to_le_bytes()[..], &[info, 0, 0, 0], &value.to_le_bytes(), &[0; 8]].concat();
    let symbols = [symbol(0, 0, 0), symbol(1, 0x10, 0), symbol(6, 0x12, text + 56), symbol(9, 0x11, relro)].concat();
    let dynsym = add(&mut file, b".dynsym", 11, &symbols, 24);
    let dynstr = add(&mut file, b".dynstr", 3, b"\0sol_\0fn\0data\0", 0);
    let rel = |at: u64, kind: u64, symbol: u64| [at, kind | symbol << 32].map(u64::to_le_bytes).concat();
    let relocations = [rel(text, 1, 3), rel(text + 16, 8, 0), rel(text + 40, 10, 1), rel(text + 48, 10, 2), rel(relro + 8, 8, 0)].concat();
    let reldyn = add(&mut file, b".rel.dyn", 9, &relocations, 16);
    let dynamic = [[17, reldyn], [18, relocations.len() as u64], [19, 16], [6, dynsym], [11, 24], [5, dynstr], [0, 0]].concat();
    add(&mut file, b".dynamic", 6, &dynamic.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>(), 16);
    add(&mut file, b".shstrtab", 3, names, 0);
    let table = file.len();
    for [name, kind, flags, at, size, line] in &sections {
        file.extend([name | kind << 32, *flags, *at, *at, *size, 0, 8, *line].into_iter().flat_map(u64::to_le_bytes));
    }
    file[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    put(&mut file, &[(16, 3, 2), (18, 247, 2), (20, 1, 4), (24, text, 8), (40, table as u64, 8), (48, version as u64, 4), (52, 64, 2),
        (54, 56, 2), (58, 64, 2), (60, sections.len() as u64, 2), (62, sections.len() as u64 - 1, 2)]);
    file
}

/// Read-only data and code, as two segments; without `data` only code.
fn new_format(version: u32, data: bool) -> Vec<u8> {
    let code = [insn(0xb7, 0, 0), insn(0x95, 0, 0)].concat();
    let mut file = vec![0u8; 64];
    let count = 1 + data as u64;
    let start = 64 + 56 * count;
    let segment = |flags: u64, at: u64, to: u64, len: u64| [1 | flags << 32, at, to, to, len, len, 8].map(u64::to_le_bytes).concat();
    if data {
        file.extend(segment(4, start, 0, 24));
    }
    file.extend(segment(1, start + 24 * data as u64, 1 << 32, 16));
    file.extend(&(1..=24).collect::<Vec<u8>>()[..24 * data as usize]);
    file.extend(code);
    file[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    put(&mut file, &[(16, 3, 2), (18, 247, 2), (20, 1, 4), (24, 1 << 32, 8), (32, 64, 8), (48, version as u64, 4), (52, 64, 2), (54, 56, 2),
        (56, count, 2)]);
    file
}

#[test]
fn small_files_are_judged_as_solana_judges_them() {
    check(&[("v0", old_format(0, false)), ("v0 with a gap", old_format(0, true)), ("v1", old_format(1, false)), ("v2", old_format(2, true)),
        ("v3", new_format(3, true)), ("v3, code only", new_format(3, false)), ("v4", new_format(4, true))], 40_000);
}

#[test]
fn real_programs_are_judged_as_solana_judges_them() {
    check(&[("token", PINOCCHIO_TOKEN_PROGRAM_ELF.to_vec()), ("token 2022", SPL_TOKEN_2022_PROGRAM_ELF.to_vec()),
        ("associated token account", SPL_ATA_PROGRAM_ELF.to_vec()), ("lookup table", ADDRESS_LOOKUP_TABLE_PROGRAM_ELF.to_vec())], 0);
}
