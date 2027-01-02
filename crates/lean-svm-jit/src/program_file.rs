//! Reads a program file (ELF) by the rules of Solana's loader (`solana_sbpf::elf::Executable::load`, 0.23.0): it takes
//! the same files and makes the same read-only data, code and entry point of them. `tests/solana_elf_loader.rs` compares.
//!
//! Every number in the file is the submitter's. Nothing is allocated, indexed or added up from one before it is checked.

use crate::crypto::murmur3_32;
use crate::sbpf::{LoadedElfShared, VerifyError, Version};
use std::collections::hash_map::{Entry, HashMap};
use std::ops::Range;

/// Where read-only data starts (the code, from sBPF v3 on), and the end of the addresses for it.
const REGION: u64 = 1 << 32;
const HEADER: usize = 64;
const SEGMENT: usize = 56;
const SECTION: usize = 64;
const RELOCATION: usize = 16;
const SYMBOL: usize = 24;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const SHT_NULL: u32 = 0;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_DYNAMIC: u32 = 6;
const SHT_NOBITS: u32 = 8;
const SHT_DYNSYM: u32 = 11;
const CALL_IMM: u8 = 0x85;

type Result<T> = std::result::Result<T, VerifyError>;

fn refused<T>(why: &str) -> Result<T> {
    Err(VerifyError::InvalidElf(why.into()))
}

/// The bytes `at..at + len`, if the file has them.
fn part(file: &[u8], at: u64, len: u64) -> Result<&[u8]> {
    match at.checked_add(len).and_then(|end| file.get(at as usize..end as usize)) {
        Some(bytes) => Ok(bytes),
        None => refused("out of the file's bounds"),
    }
}

/// The same for a table with lines of `line` bytes. Solana maps it to structs, so it has to be aligned.
fn table(file: &[u8], at: u64, len: u64, line: usize) -> Result<&[u8]> {
    if len % line as u64 != 0 || at % 8 != 0 {
        return refused("a table with a part of a line, or not aligned");
    }
    part(file, at, len)
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap())
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

/// The first 64 bytes.
struct Header {
    entry: u64,
    segments_at: u64,
    sections_at: u64,
    segment_count: u16,
    section_count: u16,
    names_index: u16,
}

impl Header {
    /// What both formats ask for.
    fn read(file: &[u8]) -> Result<Self> {
        let h = part(file, 0, HEADER as u64)?;
        // The magic, 64 bits, little endian, version 1, no particular system.
        if h[..8] != *b"\x7fELF\x02\x01\x01\0" || u32_at(h, 20) != 1 {
            return refused("not a 64-bit little-endian ELF file");
        }
        if u16_at(h, 52) as usize != HEADER || u16_at(h, 54) as usize != SEGMENT {
            return refused("other header sizes");
        }
        Ok(Self {
            entry: u64_at(h, 24),
            segments_at: u64_at(h, 32),
            sections_at: u64_at(h, 40),
            segment_count: u16_at(h, 56),
            section_count: u16_at(h, 60),
            names_index: u16_at(h, 62),
        })
    }
}

struct Segment {
    kind: u32,
    flags: u32,
    at: u64,
    addr: u64,
    physical: u64,
    len: u64,
    memory: u64,
}

fn segments(bytes: &[u8]) -> Vec<Segment> {
    let segment = |s: &[u8]| Segment {
        kind: u32_at(s, 0),
        flags: u32_at(s, 4),
        at: u64_at(s, 8),
        addr: u64_at(s, 16),
        physical: u64_at(s, 24),
        len: u64_at(s, 32),
        memory: u64_at(s, 40),
    };
    bytes.chunks_exact(SEGMENT).map(segment).collect()
}

#[derive(Clone, Copy)]
struct Section<'a> {
    name: &'a [u8],
    kind: u32,
    flags: u64,
    addr: u64,
    at: u64,
    len: u64,
}

impl<'a> Section<'a> {
    fn bytes<'b>(&self, file: &'b [u8]) -> Result<&'b [u8]> {
        if self.kind == SHT_NOBITS { Ok(&[]) } else { part(file, self.at, self.len) }
    }

    /// The text at `offset`, which has to end within `max` bytes.
    fn string(&self, file: &'a [u8], offset: u32, max: u64) -> Result<&'a [u8]> {
        let Some(len) = self.len.checked_sub(offset.into()).filter(|_| self.kind == SHT_STRTAB) else {
            return refused("no such name");
        };
        let Some(at) = self.at.checked_add(offset.into()) else { return refused("no such name") };
        let bytes = part(file, at, len.min(max))?;
        match bytes.iter().position(|b| *b == 0) {
            Some(end) => Ok(&bytes[..end]),
            None => refused("a name without an end"),
        }
    }

    /// Whether it is part of the read-only data of a program.
    fn is_read_only_data(&self) -> bool {
        matches!(self.name, b".text" | b".rodata" | b".data.rel.ro" | b".eh_frame")
    }

    fn holds(&self, addr: u64) -> bool {
        (self.addr..self.addr.saturating_add(self.len)).contains(&addr)
    }
}

pub(crate) fn load(file: &[u8]) -> Result<LoadedElfShared> {
    let flags = part(file, 48, 4)?;
    let Some(version) = Version::of_flags(u32_at(flags, 0)) else { return refused("unknown sBPF version") };
    if version.enable_stricter_elf_headers() { load_segments(file, version) } else { load_sections(file, version) }
}

/// From sBPF v3 on (SIMD-0189): the read-only data, if any, then the code, each a segment at a fixed place.
fn load_segments(file: &[u8], version: Version) -> Result<LoadedElfShared> {
    let header = Header::read(file)?;
    if file[8..16] != [0; 8] || u16_at(file, 18) != 247 || header.segments_at != HEADER as u64 {
        return refused("a header that sBPF v3 does not allow");
    }
    let count = header.segment_count as usize;
    let segments = segments(table(file, HEADER as u64, (count * SEGMENT) as u64, SEGMENT)?);
    let expected: &[(u32, u64)] = match segments.first() {
        Some(first) if first.flags != 4 => &[(1, REGION)],
        Some(_) if count >= 2 => &[(4, 0), (1, REGION)],
        _ => return refused("too few segments"),
    };
    let mut next = (HEADER + count * SEGMENT) as u64;
    for (s, (flags, addr)) in segments.iter().zip(expected) {
        if s.kind != PT_LOAD
            || s.flags != *flags
            || s.at != next
            || s.at >= file.len() as u64
            || s.at % 8 != 0
            || s.addr != *addr
            || s.physical != *addr
            || s.len != s.memory
            || s.len % 8 != 0
            || s.len >= REGION
        {
            return refused("a segment that sBPF v3 does not allow");
        }
        part(file, s.at, s.len)?;
        next = s.at + s.len;
    }
    let code = &segments[expected.len() - 1];
    let entry = header.entry.wrapping_sub(REGION);
    if header.entry < REGION || entry % 8 != 0 || entry >= code.len {
        return refused("the entry point is not in the code");
    }
    let rodata = if expected.len() == 2 { part(file, segments[0].at, segments[0].len)?.to_vec() } else { Vec::new() };
    Ok(LoadedElfShared {
        version,
        rodata,
        rodata_vaddr: 0,
        text_range: None,
        separate_text: part(file, code.at, code.len)?.to_vec(),
        text_vaddr: REGION,
        entry_pc: (entry / 8) as usize,
    })
}

/// Up to sBPF v2: sections by name, with relocations.
fn load_sections(file: &[u8], version: Version) -> Result<LoadedElfShared> {
    let header = Header::read(file)?;
    let (segments, sections) = tables(file, &header)?;
    let (relocations, symbols) = dynamic_tables(file, &segments, &sections)?;
    let text = check_sections(file, &header, &sections)?;
    let code = text.at as usize..(text.at + text.len) as usize;

    let mut bytes = file.to_vec();
    let mut functions = Functions::default();
    functions.add_calls(&mut bytes[code.clone()])?;
    let names = sections.iter().find(|s| s.name == b".dynstr");
    for relocation in relocations.chunks_exact(RELOCATION) {
        relocate(file, &mut bytes, relocation, symbols, names, &text, &mut functions)?;
    }
    let entry = header.entry - text.addr;
    if entry % 8 != 0 {
        return refused("the entry point is inside an instruction");
    }
    let entry_pc = (entry / 8) as usize;
    functions.0.insert(murmur3_32(b"entrypoint"), entry_pc);

    // The code that runs is the one in the image, also if another section is at the same address.
    let mut image = read_only_image(&sections, &bytes)?;
    let start = text.addr as usize - image.lowest;
    let code = start..start + code.len();
    functions.resolve_calls(&mut image.bytes[code.clone()]);
    Ok(LoadedElfShared {
        version,
        rodata: image.bytes,
        rodata_vaddr: REGION + image.lowest as u64,
        text_range: Some((code.start, code.end)),
        separate_text: Vec::new(),
        text_vaddr: REGION + text.addr,
        entry_pc,
    })
}

/// The segments and the sections, which may not overlap each other's tables and come in the order of the file.
fn tables<'a>(file: &'a [u8], header: &Header) -> Result<(Vec<Segment>, Vec<Section<'a>>)> {
    if u16_at(file, 58) as usize != SECTION || header.names_index >= header.section_count {
        return refused("invalid section header table");
    }
    let (segments_len, sections_len) =
        (header.segment_count as u64 * SEGMENT as u64, header.section_count as u64 * SECTION as u64);
    let segment_table = table(file, header.segments_at, segments_len, SEGMENT)?;
    let section_table = table(file, header.sections_at, sections_len, SECTION)?;
    let tables = [
        0..HEADER as u64,
        header.segments_at..header.segments_at + segments_len,
        header.sections_at..header.sections_at + sections_len,
    ];
    let apart = |a: &Range<u64>, b: &Range<u64>| a.end <= b.start || b.end <= a.start;
    if !apart(&tables[0], &tables[1]) || !apart(&tables[0], &tables[2]) || !apart(&tables[1], &tables[2]) {
        return refused("tables overlap");
    }

    let segments = segments(segment_table);
    let loaded = || segments.iter().filter(|s| s.kind == PT_LOAD);
    if !loaded().is_sorted_by_key(|s| s.addr) {
        return refused("segments not in order");
    }
    for s in loaded() {
        part(file, s.at, s.len)?;
    }

    let section = |s: &[u8]| Section {
        name: &[],
        kind: u32_at(s, 4),
        flags: u64_at(s, 8),
        addr: u64_at(s, 16),
        at: u64_at(s, 24),
        len: u64_at(s, 32),
    };
    let names = section(&section_table[header.names_index as usize * SECTION..][..SECTION]);
    if header.names_index == 0 || u32_at(section_table, 4) != SHT_NULL {
        return refused("no section names, or a first section that is one");
    }
    let mut sections = Vec::with_capacity(header.section_count.into());
    let mut end = 0;
    for line in section_table.chunks_exact(SECTION) {
        let mut s = section(line);
        part(file, s.at, s.len)?;
        if s.kind != SHT_NOBITS {
            let range = s.at..s.at + s.len;
            if s.at < end || !tables.iter().all(|t| apart(&range, t)) {
                return refused("sections not in order, or over a table");
            }
            end = range.end;
        }
        s.name = names.string(file, u32_at(line, 0), 16)?;
        sections.push(s);
    }
    Ok((segments, sections))
}

/// The relocations and the symbols that the dynamic table names.
fn dynamic_tables<'a>(file: &'a [u8], segments: &[Segment], sections: &[Section]) -> Result<(&'a [u8], &'a [u8])> {
    const NONE: &[u8] = &[];
    let in_segment = segments.iter().find(|s| s.kind == PT_DYNAMIC).and_then(|s| table(file, s.at, s.len, 16).ok());
    let dynamic = match (in_segment, sections.iter().find(|s| s.kind == SHT_DYNAMIC)) {
        (Some(bytes), _) => bytes,
        (None, Some(s)) => table(file, s.at, s.len, 16)?,
        (None, None) => return Ok((NONE, NONE)),
    };
    let (mut symbols_addr, mut addr, mut len, mut line) = (0, 0, 0, 0);
    for entry in dynamic.chunks_exact(16) {
        let value = u64_at(entry, 8);
        match u64_at(entry, 0) {
            0 => break,
            6 => symbols_addr = value,
            17 => addr = value,
            18 => len = value,
            19 => line = value,
            _ => {}
        }
    }

    let mut relocations = NONE;
    if addr != 0 {
        if line != RELOCATION as u64 || len == 0 {
            return refused("invalid relocation table");
        }
        let mut at = None;
        for s in segments {
            let Some(end) = s.addr.checked_add(s.memory) else { return refused("a segment past the last address") };
            if (s.addr..end).contains(&addr) {
                at = Some((addr - s.addr).checked_add(s.at));
                break;
            }
        }
        // Old tools put the table outside of every segment.
        let at = at.unwrap_or_else(|| sections.iter().find(|s| s.addr == addr).map(|s| s.at));
        let Some(at) = at else { return refused("no relocation table at its address") };
        relocations = table(file, at, len, RELOCATION)?;
    }
    let mut symbols = NONE;
    if symbols_addr != 0 {
        match sections.iter().find(|s| s.addr == symbols_addr) {
            Some(s) if matches!(s.kind, SHT_SYMTAB | SHT_DYNSYM) => symbols = table(file, s.at, s.len, SYMBOL)?,
            _ => return refused("no symbol table at its address"),
        }
    }
    Ok((relocations, symbols))
}

/// What a program may consist of. Returns its code.
fn check_sections<'a>(file: &[u8], header: &Header, sections: &[Section<'a>]) -> Result<Section<'a>> {
    if u16_at(file, 16) != 3 || !matches!(u16_at(file, 18), 247 | 263) {
        return refused("not a program for this machine");
    }
    for name in [&b".symtab"[..], b".strtab", b".dynstr"] {
        if sections.iter().filter(|s| s.name == name).count() > 1 {
            return refused("two sections of a kind");
        }
    }
    for s in sections {
        let data = s.flags & 3 == 3 && s.name.starts_with(b".data") && !s.name.starts_with(b".data.rel");
        if s.name.starts_with(b".bss") || data {
            return refused("a writable section");
        }
        // The stack is above. At exactly `REGION` Solana's loader takes a section, but cannot place code there.
        if s.is_read_only_data() && s.addr >= REGION {
            return refused("a section past the addresses for read-only data");
        }
    }
    let mut code = sections.iter().filter(|s| s.name == b".text");
    let (Some(text), None) = (code.next(), code.next()) else { return refused("not one .text section") };
    if text.kind == SHT_NOBITS || text.len == 0 || text.len % 8 != 0 {
        return refused("invalid .text section size");
    }
    if !text.holds(header.entry) {
        return refused("the entry point is not in the code");
    }
    Ok(*text)
}

/// The functions that are called, by the key that Solana's loader writes into the calls.
#[derive(Default)]
struct Functions(HashMap<u32, usize>);

impl Functions {
    fn add(&mut self, key: u32, pc: usize) -> Result<u32> {
        match self.0.entry(key) {
            Entry::Occupied(e) if *e.get() != pc => refused("two functions with one key"),
            Entry::Occupied(_) => Ok(key),
            Entry::Vacant(e) => {
                e.insert(pc);
                Ok(key)
            }
        }
    }

    /// Calls that say how far away the function is.
    fn add_calls(&mut self, code: &mut [u8]) -> Result<()> {
        let count = code.len() / 8;
        for (pc, insn) in code.chunks_exact_mut(8).enumerate() {
            let distance = u32_at(insn, 4) as i32;
            if insn[0] != CALL_IMM || distance == -1 {
                continue;
            }
            let to = pc as isize + 1 + distance as isize;
            if to < 0 || to >= count as isize {
                return Err(VerifyError::CallOutOfBounds(pc, to));
            }
            let key = self.add(murmur3_32(&to.to_le_bytes()), to as usize)?;
            insn[4..].copy_from_slice(&key.to_le_bytes());
        }
        Ok(())
    }

    /// Writes calls as this engine reads them: source register 1 and the distance for a function of the program, 0 and
    /// the key for a system call. A register that does not exist stays, for the verifier to refuse.
    fn resolve_calls(&self, code: &mut [u8]) {
        for (pc, insn) in code.chunks_exact_mut(8).enumerate() {
            if insn[0] != CALL_IMM || insn[1] >> 4 > 10 {
                continue;
            }
            insn[1] &= 15;
            if let Some(to) = self.0.get(&u32_at(insn, 4)) {
                insn[1] |= 1 << 4;
                insn[4..].copy_from_slice(&((*to as i64 - pc as i64 - 1) as i32).to_le_bytes());
            }
        }
    }
}

/// Applies one relocation to `bytes`, the copy of `file` that is made ready.
fn relocate(
    file: &[u8],
    bytes: &mut [u8],
    relocation: &[u8],
    symbols: &[u8],
    names: Option<&Section>,
    text: &Section,
    functions: &mut Functions,
) -> Result<()> {
    let (at, kind, symbol) = (u64_at(relocation, 0), u32_at(relocation, 8), u32_at(relocation, 12) as usize);
    // The symbol's name, whether it is a function, and its value.
    let symbol = || match symbols.chunks_exact(SYMBOL).nth(symbol) {
        Some(s) => Ok((u32_at(s, 0), s[4] & 15 == 2, u64_at(s, 8))),
        None => refused("no such symbol"),
    };
    // The numbers of an instruction at `at`, and of the second half of one that takes two.
    let (low, high) = (at.saturating_add(4), at.saturating_add(12));
    let number = |bytes: &[u8], at: u64| part(bytes, at, 4).map(|b| u32_at(b, 0));
    fn write(bytes: &mut [u8], at: u64, value: &[u8]) -> Result<()> {
        part(bytes, at, value.len() as u64)?;
        bytes[at as usize..][..value.len()].copy_from_slice(value);
        Ok(())
    }
    let write_address = |bytes: &mut [u8], addr: u64| {
        let addr = if addr < REGION { addr + REGION } else { addr };
        write(bytes, low, &(addr as u32).to_le_bytes())?;
        write(bytes, high, &((addr >> 32) as u32).to_le_bytes())
    };
    match kind {
        // The address of a symbol, plus what the instruction has.
        1 => {
            let plus = number(bytes, low)?;
            write_address(bytes, symbol()?.2.saturating_add(plus.into()))
        }
        // An address in the program, in an instruction or in data.
        8 if (text.at..text.at + text.len).contains(&at) => {
            let addr = u64::from(number(bytes, high)?) << 32 | u64::from(number(bytes, low)?);
            if addr == 0 {
                return refused("a relocation without an address");
            }
            write_address(bytes, addr)
        }
        // Old tools wrote only the low half of it, where the high one belongs.
        8 => {
            let addr = REGION + u64::from(number(bytes, low)?);
            write(bytes, at, &addr.to_le_bytes())
        }
        // A call, to a function of the program or to a system call.
        10 => {
            let (name, is_function, addr) = symbol()?;
            let Some(names) = names else { return refused("no names of symbols") };
            let name = names.string(file, name, 64)?;
            let key = if is_function && addr != 0 {
                if !text.holds(addr) {
                    return refused("a function that is not in the code");
                }
                let pc = ((addr - text.addr) / 8) as usize;
                let hashed = if name == b"entrypoint" { murmur3_32(name) } else { murmur3_32(&pc.to_le_bytes()) };
                functions.add(hashed, pc)?
            } else {
                murmur3_32(name)
            };
            write(bytes, low, &key.to_le_bytes())
        }
        _ => refused("unknown kind of relocation"),
    }
}

struct Image {
    bytes: Vec<u8>,
    /// The address of the first byte, as the file has it.
    lowest: usize,
}

/// The read-only data of the program, from the lowest to the highest address of its sections.
fn read_only_image(sections: &[Section], bytes: &[u8]) -> Result<Image> {
    let (mut lowest, mut highest) = (usize::MAX, 0);
    let mut parts = Vec::new();
    for (i, s) in sections.iter().enumerate().filter(|(_, s)| s.is_read_only_data()) {
        let data = s.bytes(bytes)?;
        let addr = s.addr as usize; // `check_sections` has limited it
        lowest = lowest.min(addr);
        highest = highest.max(addr + data.len());
        parts.push((i, s, addr, data));
    }
    // Sections in a row that are where the file has them are taken as one, with what is between them.
    let in_a_row = parts.windows(2).all(|p| p[1].0 == p[0].0 + 1);
    if in_a_row && parts.iter().all(|p| p.1.addr == p.1.at) {
        return Ok(Image { bytes: part(bytes, lowest as u64, (highest - lowest) as u64)?.to_vec(), lowest });
    }
    // Otherwise they are put together, which may not take more memory than the file.
    if highest - lowest > bytes.len() {
        return refused("sections too far apart");
    }
    let mut image = vec![0; highest - lowest];
    for (_, _, addr, data) in parts {
        image[addr - lowest..][..data.len()].copy_from_slice(data);
    }
    Ok(Image { bytes: image, lowest })
}
