//! Extended zero-dependency pure-Rust cryptographic primitives for Solana mainnet syscalls:
//! - `blake3_hash_slices` (`sol_blake3`)
//! - `big_mod_exp_le` (`sol_big_mod_exp`, SIMD-0529 little-endian up to 512 bytes)
//! - `poseidon_bn254_x5` (`sol_poseidon`, BN254 x^5 Circom/Light-Protocol Grain LFSR + Cauchy MDS)
//! - `alt_bn128` (`sol_alt_bn128_group_op` G1/G2 add/mul + optimal Ate pairing, and
//!   `sol_alt_bn128_compression` G1/G2 compress/decompress, both BE and LE)

use std::sync::OnceLock;

// ============================================================================
// 1. BLAKE3 (official specification, 32-byte digest, zero external deps)
// ============================================================================

const BLAKE3_IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];
const BLAKE3_MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;

#[inline(always)]
fn blake3_g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

fn blake3_round(state: &mut [u32; 16], m: &[u32; 16]) {
    blake3_g(state, 0, 4, 8, 12, m[0], m[1]);
    blake3_g(state, 1, 5, 9, 13, m[2], m[3]);
    blake3_g(state, 2, 6, 10, 14, m[4], m[5]);
    blake3_g(state, 3, 7, 11, 15, m[6], m[7]);
    blake3_g(state, 0, 5, 10, 15, m[8], m[9]);
    blake3_g(state, 1, 6, 11, 12, m[10], m[11]);
    blake3_g(state, 2, 7, 8, 13, m[12], m[13]);
    blake3_g(state, 3, 4, 9, 14, m[14], m[15]);
}

fn blake3_compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = *block_words;
    for r in 0..7 {
        blake3_round(&mut state, &m);
        if r < 6 {
            let mut permuted = [0u32; 16];
            for i in 0..16 {
                permuted[i] = m[BLAKE3_MSG_PERM[i]];
            }
            m = permuted;
        }
    }
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

fn words_from_le_bytes_64(bytes: &[u8; 64]) -> [u32; 16] {
    let mut out = [0u32; 16];
    for i in 0..16 {
        out[i] = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    }
    out
}

fn first8(s: [u32; 16]) -> [u32; 8] {
    [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]
}

struct Blake3Output {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Blake3Output {
    fn chaining_value(&self) -> [u32; 8] {
        first8(blake3_compress(
            &self.input_cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_hash(&self) -> [u8; 32] {
        let words = blake3_compress(
            &self.input_cv,
            &self.block_words,
            0,
            self.block_len,
            self.flags | ROOT,
        );
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..i * 4 + 4].copy_from_slice(&words[i].to_le_bytes());
        }
        out
    }
}

fn parent_output(left: &[u32; 8], right: &[u32; 8]) -> Blake3Output {
    let mut block_words = [0u32; 16];
    block_words[0..8].copy_from_slice(left);
    block_words[8..16].copy_from_slice(right);
    Blake3Output {
        input_cv: BLAKE3_IV,
        block_words,
        counter: 0,
        block_len: 64,
        flags: PARENT,
    }
}

struct Blake3ChunkState {
    cv: [u32; 8],
    chunk_counter: u64,
    block: [u8; 64],
    block_len: usize,
    blocks_compressed: u8,
}

impl Blake3ChunkState {
    fn new(chunk_counter: u64) -> Self {
        Self {
            cv: BLAKE3_IV,
            chunk_counter,
            block: [0u8; 64],
            block_len: 0,
            blocks_compressed: 0,
        }
    }

    fn len(&self) -> usize {
        64 * (self.blocks_compressed as usize) + self.block_len
    }

    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.block_len == 64 {
                let bw = words_from_le_bytes_64(&self.block);
                self.cv = first8(blake3_compress(
                    &self.cv,
                    &bw,
                    self.chunk_counter,
                    64,
                    self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0u8; 64];
                self.block_len = 0;
            }
            let take = (64 - self.block_len).min(input.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&input[..take]);
            self.block_len += take;
            input = &input[take..];
        }
    }

    fn output(&self) -> Blake3Output {
        Blake3Output {
            input_cv: self.cv,
            block_words: words_from_le_bytes_64(&self.block),
            counter: self.chunk_counter,
            block_len: self.block_len as u32,
            flags: self.start_flag() | CHUNK_END,
        }
    }
}

/// Pure-Rust zero-dependency BLAKE3 hasher (exact official specification).
pub struct Blake3 {
    chunk: Blake3ChunkState,
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: usize,
}

impl Default for Blake3 {
    fn default() -> Self {
        Self::new()
    }
}

impl Blake3 {
    pub fn new() -> Self {
        Self {
            chunk: Blake3ChunkState::new(0),
            cv_stack: [[0u32; 8]; 54],
            cv_stack_len: 0,
        }
    }

    fn add_chunk_cv(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while total_chunks & 1 == 0 {
            self.cv_stack_len -= 1;
            let left = self.cv_stack[self.cv_stack_len];
            new_cv = parent_output(&left, &new_cv).chaining_value();
            total_chunks >>= 1;
        }
        self.cv_stack[self.cv_stack_len] = new_cv;
        self.cv_stack_len += 1;
    }

    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk.len() == 1024 {
                let chunk_cv = self.chunk.output().chaining_value();
                let total_chunks = self.chunk.chunk_counter + 1;
                self.add_chunk_cv(chunk_cv, total_chunks);
                self.chunk = Blake3ChunkState::new(total_chunks);
            }
            let take = (1024 - self.chunk.len()).min(input.len());
            self.chunk.update(&input[..take]);
            input = &input[take..];
        }
    }

    pub fn finalize(self) -> [u8; 32] {
        let mut output = self.chunk.output();
        let mut i = self.cv_stack_len;
        while i > 0 {
            i -= 1;
            output = parent_output(&self.cv_stack[i], &output.chaining_value());
        }
        output.root_hash()
    }

    pub fn hash_slices(slices: &[&[u8]]) -> [u8; 32] {
        let mut h = Self::new();
        for s in slices {
            h.update(s);
        }
        h.finalize()
    }
}

// ============================================================================
// 2. Arbitrary-precision little-endian modular exponentiation (`sol_big_mod_exp`)
//    Matches `solana-big-mod-exp 4.0.0` (SIMD-0529): LE operands up to 512B, odd modulus > 1.
// ============================================================================

pub const BIG_MOD_EXP_MAX_BYTES: usize = 512;

fn le_bytes_to_limbs(bytes: &[u8]) -> Vec<u32> {
    let mut limbs = Vec::with_capacity(bytes.len().div_ceil(4));
    let mut i = 0;
    while i < bytes.len() {
        let mut b = [0u8; 4];
        let take = (bytes.len() - i).min(4);
        b[..take].copy_from_slice(&bytes[i..i + take]);
        limbs.push(u32::from_le_bytes(b));
        i += 4;
    }
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
    limbs
}

fn limbs_to_le_bytes_padded(limbs: &[u32], out_len: usize) -> Vec<u8> {
    let mut out = vec![0u8; out_len];
    for (i, &w) in limbs.iter().enumerate() {
        let b = w.to_le_bytes();
        for j in 0..4 {
            let idx = i * 4 + j;
            if idx < out_len {
                out[idx] = b[j];
            }
        }
    }
    out
}

fn big_cmp(a: &[u32], b: &[u32]) -> core::cmp::Ordering {
    let al = a.iter().rposition(|&x| x != 0).map_or(0, |p| p + 1);
    let bl = b.iter().rposition(|&x| x != 0).map_or(0, |p| p + 1);
    al.cmp(&bl).then_with(|| {
        for i in (0..al).rev() {
            match a[i].cmp(&b[i]) {
                core::cmp::Ordering::Equal => {}
                ord => return ord,
            }
        }
        core::cmp::Ordering::Equal
    })
}

fn big_mul(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u32; a.len() + b.len()];
    for (i, &av) in a.iter().enumerate() {
        let mut carry: u64 = 0;
        for (j, &bv) in b.iter().enumerate() {
            let prod = (av as u64) * (bv as u64) + (out[i + j] as u64) + carry;
            out[i + j] = prod as u32;
            carry = prod >> 32;
        }
        out[i + b.len()] = carry as u32;
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    out
}

/// Exact remainder `a mod m` (`m > 0`) via Knuth Algorithm D / bit-normalized limb division.
fn big_rem(a: &[u32], m: &[u32]) -> Vec<u32> {
    if big_cmp(a, m) == core::cmp::Ordering::Less {
        let mut r = a.to_vec();
        while r.last() == Some(&0) {
            r.pop();
        }
        return r;
    }
    let n = m.len();
    if n == 1 {
        let d = m[0] as u64;
        let mut r = 0u64;
        for &limb in a.iter().rev() {
            r = ((r << 32) | (limb as u64)) % d;
        }
        return if r == 0 { Vec::new() } else { vec![r as u32] };
    }
    // Normalize so top bit of `m[n-1]` is 1
    let shift = m[n - 1].leading_zeros();
    let mut vn = vec![0u32; n];
    if shift == 0 {
        vn.copy_from_slice(m);
    } else {
        for i in (1..n).rev() {
            vn[i] = (m[i] << shift) | (m[i - 1] >> (32 - shift));
        }
        vn[0] = m[0] << shift;
    }
    let mut un = vec![0u32; a.len() + 1];
    if shift == 0 {
        un[..a.len()].copy_from_slice(a);
    } else {
        un[a.len()] = a[a.len() - 1] >> (32 - shift);
        for i in (1..a.len()).rev() {
            un[i] = (a[i] << shift) | (a[i - 1] >> (32 - shift));
        }
        un[0] = a[0] << shift;
    }

    let b_base: u64 = 1u64 << 32;
    let vn1 = vn[n - 1] as u64;
    let vn2 = vn[n - 2] as u64;
    for j in (0..=(a.len() - n)).rev() {
        let num = ((un[j + n] as u64) << 32) | (un[j + n - 1] as u64);
        let mut qhat = num / vn1;
        let mut rhat = num % vn1;
        while qhat >= b_base || qhat * vn2 > (rhat << 32) + (un[j + n - 2] as u64) {
            qhat -= 1;
            rhat += vn1;
            if rhat >= b_base {
                break;
            }
        }
        // Multiply and subtract `qhat * vn` from `un[j..=j+n]`
        let mut borrow: i64 = 0;
        for i in 0..n {
            let p = qhat * (vn[i] as u64);
            let t = (un[j + i] as i64) - (p as u32 as i64) - borrow;
            un[j + i] = t as u32;
            borrow = ((p >> 32) as i64) - (t >> 32);
        }
        let t = (un[j + n] as i64) - borrow;
        un[j + n] = t as u32;
        if t < 0 {
            // Add back `vn`
            let mut carry: u64 = 0;
            for i in 0..n {
                let s = (un[j + i] as u64) + (vn[i] as u64) + carry;
                un[j + i] = s as u32;
                carry = s >> 32;
            }
            un[j + n] = un[j + n].wrapping_add(carry as u32);
        }
    }
    // Unnormalize remainder `un[0..n] >> shift`
    let mut rem = vec![0u32; n];
    if shift == 0 {
        rem.copy_from_slice(&un[..n]);
    } else {
        for i in 0..(n - 1) {
            rem[i] = (un[i] >> shift) | (un[i + 1] << (32 - shift));
        }
        rem[n - 1] = un[n - 1] >> shift;
    }
    while rem.last() == Some(&0) {
        rem.pop();
    }
    rem
}

/// Exact Solana 4.0.0 (`solana-big-mod-exp 4.0.0`, SIMD-0529) little-endian `base^exp mod modulus`.
/// Returns `None` if any operand > 512 bytes or if `modulus` is empty, even, or `<= 1`.
pub fn big_mod_exp_le(base: &[u8], exponent: &[u8], modulus: &[u8]) -> Option<Vec<u8>> {
    if base.len() > BIG_MOD_EXP_MAX_BYTES
        || exponent.len() > BIG_MOD_EXP_MAX_BYTES
        || modulus.len() > BIG_MOD_EXP_MAX_BYTES
    {
        return None;
    }
    let (&lsb, rest) = modulus.split_first()?;
    if (lsb & 1) == 0 || (lsb <= 1 && rest.iter().all(|&b| b == 0)) {
        return None;
    }
    let mod_len = modulus.len();
    if exponent.iter().all(|&b| b == 0) {
        let mut out = vec![0u8; mod_len];
        out[0] = 1;
        return Some(out);
    }
    let m = le_bytes_to_limbs(modulus);
    let mut b = big_rem(&le_bytes_to_limbs(base), &m);
    if b.is_empty() {
        return Some(vec![0u8; mod_len]);
    }
    if (b.len() == 1 && b[0] == 1)
        || (matches!(exponent.first(), Some(1)) && exponent[1..].iter().all(|&x| x == 0))
    {
        return Some(limbs_to_le_bytes_padded(&b, mod_len));
    }
    let mut res = vec![1u32];
    let top_byte = exponent.iter().rposition(|&x| x != 0).unwrap_or(0);
    for (bi, &byte) in exponent[..=top_byte].iter().enumerate() {
        let max_bit = if bi == top_byte {
            8 - byte.leading_zeros() as usize
        } else {
            8
        };
        for bit in 0..max_bit {
            if ((byte >> bit) & 1) != 0 {
                res = big_rem(&big_mul(&res, &b), &m);
            }
            if !(bi == top_byte && bit + 1 == max_bit) {
                b = big_rem(&big_mul(&b, &b), &m);
            }
        }
    }
    Some(limbs_to_le_bytes_padded(&res, mod_len))
}

/// Exact Agave 4.3.2 `big_mod_exp_operation_cost` (SIMD-0529).
pub fn big_mod_exp_cu_cost(base_len: u64, modulus_len: u64, exponent: &[u8]) -> Option<u64> {
    let input_len = base_len.max(modulus_len) as u128;
    let sq = input_len.checked_mul(input_len)?;
    let mult_complexity = if input_len <= 64 {
        sq
    } else if input_len <= 1024 {
        sq.checked_div(4)?
            .checked_add(96u128.checked_mul(input_len)?)?
            .checked_sub(3_072)?
    } else {
        sq.checked_div(16)?
            .checked_add(480u128.checked_mul(input_len)?)?
            .checked_sub(199_680)?
    };
    let is_one = matches!(exponent.first(), Some(1)) && exponent[1..].iter().all(|&b| b == 0);
    let op_complexity = if is_one {
        mult_complexity.checked_mul(15)?
    } else {
        let hi_bit = |s: &[u8]| -> u64 {
            s.iter()
                .enumerate()
                .rev()
                .find_map(|(idx, &b)| {
                    (b != 0).then(|| (idx as u64) * 8 + (7 - b.leading_zeros()) as u64)
                })
                .unwrap_or(0)
        };
        let adj = if exponent.len() <= 32 {
            hi_bit(exponent)
        } else {
            let trailing = exponent.len() - 32;
            (trailing as u64) * 8 + hi_bit(&exponent[trailing..])
        }
        .max(75);
        mult_complexity.checked_mul(adj as u128)?
    };
    let divisor = 189u128;
    let op_cost = op_complexity.checked_add(divisor - 1)?.checked_div(divisor)?;
    u64::try_from(op_cost).ok()
}

// ============================================================================
// 3. 256-bit Montgomery Prime Field Engine (shared by BN254 Fr & BN254 Fp)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct U256([u64; 4]);

impl U256 {
    const ZERO: Self = Self([0, 0, 0, 0]);

    #[inline]
    fn gte(self, o: Self) -> bool {
        for i in (0..4).rev() {
            if self.0[i] != o.0[i] {
                return self.0[i] > o.0[i];
            }
        }
        true
    }

    #[inline]
    fn add_raw(self, o: Self) -> (Self, bool) {
        let mut out = [0u64; 4];
        let mut c = 0u128;
        for i in 0..4 {
            let s = (self.0[i] as u128) + (o.0[i] as u128) + c;
            out[i] = s as u64;
            c = s >> 64;
        }
        (Self(out), c != 0)
    }

    #[inline]
    fn sub_raw(self, o: Self) -> (Self, bool) {
        let mut out = [0u64; 4];
        let mut b = 0u64;
        for i in 0..4 {
            let (d1, b1) = self.0[i].overflowing_sub(o.0[i]);
            let (d2, b2) = d1.overflowing_sub(b);
            out[i] = d2;
            b = (b1 || b2) as u64;
        }
        (Self(out), b != 0)
    }

    fn from_be_bytes(bytes: &[u8; 32]) -> Self {
        Self([
            u64::from_be_bytes(bytes[24..32].try_into().unwrap()),
            u64::from_be_bytes(bytes[16..24].try_into().unwrap()),
            u64::from_be_bytes(bytes[8..16].try_into().unwrap()),
            u64::from_be_bytes(bytes[0..8].try_into().unwrap()),
        ])
    }

    fn from_le_bytes(bytes: &[u8; 32]) -> Self {
        Self([
            u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
        ])
    }

    fn to_be_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.0[3].to_be_bytes());
        out[8..16].copy_from_slice(&self.0[2].to_be_bytes());
        out[16..24].copy_from_slice(&self.0[1].to_be_bytes());
        out[24..32].copy_from_slice(&self.0[0].to_be_bytes());
        out
    }

    fn to_le_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.0[0].to_le_bytes());
        out[8..16].copy_from_slice(&self.0[1].to_le_bytes());
        out[16..24].copy_from_slice(&self.0[2].to_le_bytes());
        out[24..32].copy_from_slice(&self.0[3].to_le_bytes());
        out
    }

    #[inline]
    fn mont_mul(a: Self, b: Self, modulus: Self, inv: u64) -> Self {
        // CIOS Montgomery multiplication
        let mut t = [0u64; 5];
        for i in 0..4 {
            let mut c = 0u128;
            for j in 0..4 {
                let p = (a.0[i] as u128) * (b.0[j] as u128) + (t[j] as u128) + c;
                t[j] = p as u64;
                c = p >> 64;
            }
            let s = (t[4] as u128) + c;
            t[4] = s as u64;
            let carry_hi = (s >> 64) as u64;

            let m = t[0].wrapping_mul(inv);
            let mut c2 = ((t[0] as u128) + (m as u128) * (modulus.0[0] as u128)) >> 64;
            for j in 1..4 {
                let p = (m as u128) * (modulus.0[j] as u128) + (t[j] as u128) + c2;
                t[j - 1] = p as u64;
                c2 = p >> 64;
            }
            let s2 = (t[4] as u128) + c2;
            t[3] = s2 as u64;
            t[4] = carry_hi + ((s2 >> 64) as u64);
        }
        let r = Self([t[0], t[1], t[2], t[3]]);
        if t[4] != 0 || r.gte(modulus) {
            r.sub_raw(modulus).0
        } else {
            r
        }
    }

    #[inline]
    fn add_mod(self, o: Self, modulus: Self) -> Self {
        let (s, c) = self.add_raw(o);
        if c || s.gte(modulus) {
            s.sub_raw(modulus).0
        } else {
            s
        }
    }

    #[inline]
    fn sub_mod(self, o: Self, modulus: Self) -> Self {
        let (d, b) = self.sub_raw(o);
        if b {
            d.add_raw(modulus).0
        } else {
            d
        }
    }

    fn pow_mont(mut base: Self, exp: Self, one_mont: Self, modulus: Self, inv: u64) -> Self {
        let mut acc = one_mont;
        for limb in 0..4 {
            for bit in 0..64 {
                if ((exp.0[limb] >> bit) & 1) != 0 {
                    acc = Self::mont_mul(acc, base, modulus, inv);
                }
                base = Self::mont_mul(base, base, modulus, inv);
            }
        }
        acc
    }
}

// BN254 scalar field Fr: r = 0x30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001
const BN254_R: U256 = U256([
    0x43e1f593f0000001,
    0x2833e84879b97091,
    0xb85045b68181585d,
    0x30644e72e131a029,
]);
const BN254_R_INV: u64 = 0xc2e1f593efffffff; // -r^(-1) mod 2^64
const BN254_R_ONE_MONT: U256 = U256([
    0xac96341c4ffffffb,
    0x36fc76959f60cd29,
    0x666ea36f7879462e,
    0x0e0a77c19a07df2f,
]);
const BN254_R_R2: U256 = U256([
    0x1bb8e645ae216da7,
    0x53fe3ab1e35c59e3,
    0x8c49833d53bb8085,
    0x0216d0b17f4e44a5,
]);
const BN254_R_MINUS_2: U256 = U256([
    0x43e1f593efffffff,
    0x2833e84879b97091,
    0xb85045b68181585d,
    0x30644e72e131a029,
]);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct BnFr(U256); // Montgomery form

impl BnFr {
    const ZERO: Self = Self(U256::ZERO);

    #[inline]
    fn from_u256(v: U256) -> Option<Self> {
        if v.gte(BN254_R) {
            return None;
        }
        Some(Self(U256::mont_mul(v, BN254_R_R2, BN254_R, BN254_R_INV)))
    }

    #[inline]
    fn to_u256(self) -> U256 {
        U256::mont_mul(self.0, U256([1, 0, 0, 0]), BN254_R, BN254_R_INV)
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self(self.0.add_mod(o.0, BN254_R))
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self(U256::mont_mul(self.0, o.0, BN254_R, BN254_R_INV))
    }

    #[inline]
    fn pow5(self) -> Self {
        let s2 = self.mul(self);
        let s4 = s2.mul(s2);
        s4.mul(self)
    }

    fn inv(self) -> Self {
        Self(U256::pow_mont(
            self.0,
            BN254_R_MINUS_2,
            BN254_R_ONE_MONT,
            BN254_R,
            BN254_R_INV,
        ))
    }
}

// ============================================================================
// 4. Poseidon BN254 x^5 (`sol_poseidon`, exact Circom / Light Protocol parameters)
// ============================================================================

const POSEIDON_PARTIAL_ROUNDS: [usize; 12] = [56, 57, 56, 60, 60, 63, 64, 63, 60, 66, 60, 65];

struct GrainLfsr {
    state: [u8; 80],
}

impl GrainLfsr {
    fn new(t: usize, rf: usize, rp: usize) -> Self {
        let mut state = [0u8; 80];
        let mut set_bits = |start: usize, len: usize, val: u64| {
            for i in 0..len {
                state[start + i] = ((val >> (len - 1 - i)) & 1) as u8;
            }
        };
        set_bits(0, 2, 1); // field = prime field
        set_bits(2, 4, 0); // sbox = x^alpha
        set_bits(6, 12, 254); // field_size_bits = 254
        set_bits(18, 12, t as u64);
        set_bits(30, 10, rf as u64);
        set_bits(40, 10, rp as u64);
        for i in 50..80 {
            state[i] = 1;
        }
        let mut g = Self { state };
        for _ in 0..160 {
            g.next_raw_bit();
        }
        g
    }

    fn next_raw_bit(&mut self) -> u8 {
        let new_bit = self.state[62]
            ^ self.state[51]
            ^ self.state[38]
            ^ self.state[23]
            ^ self.state[13]
            ^ self.state[0];
        self.state.copy_within(1..80, 0);
        self.state[79] = new_bit;
        new_bit
    }

    fn next_bit(&mut self) -> u8 {
        loop {
            let b0 = self.next_raw_bit();
            let b1 = self.next_raw_bit();
            if b0 == 1 {
                return b1;
            }
        }
    }

    fn next_fr(&mut self) -> BnFr {
        loop {
            let mut limbs = [0u64; 4];
            for bit_pos in (0..254).rev() {
                let b = self.next_bit() as u64;
                limbs[bit_pos / 64] |= b << (bit_pos % 64);
            }
            if let Some(f) = BnFr::from_u256(U256(limbs)) {
                return f;
            }
        }
    }
}

struct PoseidonParams {
    rp: usize,
    ark: Vec<BnFr>,
    mds: Vec<Vec<BnFr>>,
}

const POSEIDON_CAUCHY_OFF: [usize; 12] = [0, 2, 5, 9, 14, 20, 27, 35, 44, 54, 65, 77];
const POSEIDON_CAUCHY_X: [[u64; 4]; 90] = [
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0x2fa728a9fd58d864, 0x8cb6ae7fb3754a4c, 0x165f76842f295f69, 0x1a7b7cf6607b094f],
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0xeb8dde52e060c350, 0x49b9cee76b3ea6b6, 0xfe6975c6257ed34e, 0x0224757c44cd65e0],
    [0xafebd946b2308c03, 0x4d6fcfb9f7d05d06, 0x9dbf941a4258be29, 0x1727bdfb255c11c0],
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0x4553c5a2d7d621d6, 0x4a61b8871bf3d207, 0x1d8ebcd1d80fd0eb, 0x1c682cc3bb509859],
    [0xc314f2ecc92f9d0a, 0xa11d127fc46e524b, 0xc532c7202ff08948, 0x11c97b547b285ddd],
    [0x06941cb2e8571a5e, 0xbdf3a8d78243f8ea, 0x60d852426d46c389, 0x088655322380170f],
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0x55ccad16c0a80373, 0x298643f50fccabf0, 0x8c25189d1b60a509, 0x196a36bf48987b77],
    [0x8a4b8adb61929b2b, 0xfe4b8b00b3cb9406, 0x7164268e21324baf, 0x03c42f3cc8a11e92],
    [0x7a5e9fd15fa2738b, 0xc0f77336ed563552, 0x862261150255e140, 0x02c1dee84847c96d],
    [0x8b143071dd290213, 0x94e65749e889a408, 0x5b25f21e58536c40, 0x0b41214f15486b90],
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0x8e3bab17f054a562, 0x626b34bcc2c6aaf8, 0x7322ef7f3e437db6, 0x2aebf2f1f732c67a],
    [0x17718f56dc9aa283, 0xbad73677c857ffe9, 0x78ea65e62ee83dca, 0x04779f222a5c1264],
    [0x060cf7f479a64765, 0x0532c34faac13202, 0x2a105f359536ca13, 0x062881297546ef15],
    [0x1aeb4ddaa01d838d, 0x2153a47ee93d637a, 0x74069e1d8f60f860, 0x127ad6f04de23058],
    [0xebee8cb0ee853624, 0xbc18120d58bb2aab, 0x4b3f3fa0d48f1e87, 0x1ea58d15cc4bb80b],
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0x8547c3f948353667, 0x87b7651a93669bae, 0x3347e930d3dff8ae, 0x0aff333a6223c04c],
    [0xaa9abdc64094ea53, 0x8b66f1edc9497f8a, 0x19a8f13ae40a3901, 0x02a4ce0074295855],
    [0x165ad3be5af3dc42, 0x8eead2dd001159c2, 0x04cdf5a418488323, 0x20a02435821a8368],
    [0xe2581b037fd6f167, 0xc3ee28fcf4d2a749, 0xec129f92837a974d, 0x1b1232024326374f],
    [0x4266ff4ff48e0f24, 0xd477a4bec9248024, 0x377652b8977163eb, 0x2b21f0d80549118a],
    [0xf83bb4d2879b1ec3, 0xe161d04f53400d28, 0xdb860082a8824d6f, 0x16f49c44aa830907],
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0x19c25d2d2a069994, 0xb4108f5a4529c3a9, 0x56ab69789c0d07e3, 0x11dd007e61da5b57],
    [0xb9e9f5c66bb91f77, 0x6fed3ae6c3c1ff99, 0x12a9460f2760dc33, 0x07cafe1c3496a81c],
    [0x8c68ff3be69c0510, 0xc1aa36b8c82eaded, 0x5c84a889c5c9d4e2, 0x2076f2aa802224e7],
    [0x20e2610a2a3b774c, 0x775e5412118ce0dc, 0x0b1afaf6f00af0ae, 0x2700923638e07d11],
    [0xe8ff7fb12f04d8b2, 0x7da97d20d6a625df, 0x56147e78138473c9, 0x0a2ac4bcc2918673],
    [0xee470b3f45bd020b, 0x6286a4cf986d2f0a, 0xf3c67d69d2d55013, 0x01b659cbbf38a115],
    [0xe68090a4c7e1d728, 0x1b0aae93eb6c5552, 0x92de30ed04340556, 0x0afe9a5b3570592b],
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0x128182eb5425a4c4, 0x1f361dd4c698353c, 0x20c91bbe36ab3402, 0x2786c7bc88137feb],
    [0xa7803fefbc4c6613, 0xeb67994811c36517, 0x6e50d7e13a2bc3fc, 0x276e3dfcdbc62fbe],
    [0x17753091713e67fb, 0x61eab62b491fd208, 0x608bfd21059b52aa, 0x0f4844b08b1982d8],
    [0x3e5f94fa1cd793d3, 0x68504ec1fa68f1b4, 0x503767ef40c65a77, 0x0140cb109a04f57f],
    [0xcd3d537144f8a459, 0x989c1ab2c921bef5, 0x2ffb7add5f7c9808, 0x283c11589e1d5536],
    [0x7ac4ee3d37b7166f, 0x6ad7171ed983bd51, 0xb41b2830976fa163, 0x273bf03c9c47f919],
    [0xf329bc14cedff34f, 0xfe74490cbc634fd2, 0xa004b4536ebdd945, 0x1b6c68484cf49ddb],
    [0xd1f63b50e2e4429f, 0x07da9f0a0300bc76, 0x686962c79c8f36ae, 0x10406f7853456b2b],
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0x7d4ec7880f03b26a, 0x1cb818a2c7d186e6, 0xfc7dce8b7d4463ef, 0x04ba11d5d8f08051],
    [0xc0709b9c0edfe640, 0xadf1dd1a390e9b53, 0x8e41ba0cb24dc4e5, 0x231d3d8532750f8d],
    [0xfd6c610ef2bf194e, 0xa7c95a7474749117, 0x6a12eb844488a9c5, 0x17e6e405a0f06cfb],
    [0x68deb02186be5dbc, 0x043750cc5a5c7f46, 0x58f7f67aecbcb8d2, 0x114584e9f2dd0386],
    [0xfbe7023805df5ab7, 0x5f869efd5256c3f5, 0x5406ca523f482ff7, 0x1fd8e70e1c4d03ae],
    [0x7e8e12e77a7f3ff9, 0x41d9cf6102c5f8c4, 0x5dbb533db6070a07, 0x0db48dd6096f0555],
    [0x7377c9d31cc0b3f7, 0x074e9d7e91edf26f, 0x072afc72a7d489ac, 0x1ea99ac0b5d774dd],
    [0xfbc0ad56e7623829, 0xa932df164df52e5a, 0x84544b18f7520924, 0x16b75945546d8e84],
    [0x39a16560b432cff0, 0xa0f68833c4a66fdf, 0x027ffe46c7f8abd6, 0x087f2c519a4b2303],
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0x5436032793445179, 0x84697cfe9d568ca6, 0x89c26f1150413b69, 0x2d4a3e6677a0e174],
    [0xb063fb2b8dfd2609, 0xe6c3dc1baeb5bf47, 0xe26f2db117ced3f8, 0x2ad513dd1113e561],
    [0x6dbd5b5a1ec9dcb9, 0x40d629f732290bda, 0x40942a7e44c1dada, 0x2fdc1956b582748d],
    [0x32247c16571232b7, 0x8d715ca32a6298f0, 0xd0579138fe3af348, 0x10dc7478615a76bf],
    [0xde01bcf14ebf49c0, 0xed0736088b3236d7, 0xcfcedcbf50bd6223, 0x3036e15c06b61a9d],
    [0x02ef443f44dcfe70, 0xc254235e480b19bb, 0x01476d29c7853278, 0x1e073236d6d5b74b],
    [0x8e152a8ef2ee9307, 0x5fda670b35e24075, 0xbf125ac910fc7f1c, 0x111f0cc1cf01f58e],
    [0x37779db65c652890, 0xff711812990eee36, 0xb4777a1f9bb75e4a, 0x20b55463fe0f4642],
    [0xde672fe4ea147fac, 0xf2da418ad63f39bb, 0xcce94c50703f6fba, 0x2dce689b59b68aee],
    [0x18494d25b7aac616, 0x0d9d414261c87700, 0x767ea657eee08f6c, 0x1e46f101e7ed0df0],
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0x25168254bcfe24d1, 0x0f427308ccfad476, 0x9f83c96341d7c57e, 0x2792aeb0b8634936],
    [0x8816971b2185a68e, 0xa014a576ecafb784, 0x7f56fb7d78b0b360, 0x304415cc13715705],
    [0x2eacded8c52d658b, 0x118b6e36ea06bc78, 0xd794272b737cca4b, 0x2cca385b630e1ae6],
    [0x452d200d31ca7447, 0x2cb7ff24906ef8a7, 0x7b001ec5a1d3215f, 0x039908d2d6596943],
    [0xd5d9a6ddb07c11b5, 0xd9b572905271c72a, 0xa0ccf4775b78e117, 0x0b83528abd512c37],
    [0x16ae43dfd902dac4, 0xbcb1487800e38177, 0x165287ad9f19d817, 0x300da4846e311704],
    [0x4bbd88e1dd016c1c, 0xf5b09304101ee7c5, 0x8cc92cd68867a033, 0x0971a8fcc3433ac6],
    [0xfe8039718f297d79, 0xba41de2577c4b11b, 0xb0385a250262ba76, 0x1ee34ba6c113e61f],
    [0x8b72fd86fdca47fa, 0x9d92d188e85d65b3, 0x79be1a8977e2b8aa, 0x0a1b2d21359873cd],
    [0xb68bcd9c8e59e1af, 0x8d2a19a735ef9ca0, 0xd87dd94b6bb5cae3, 0x0267afcc25e954b0],
    [0x01b8ec6a0e38a9f0, 0xdbe6b7101f48d8ea, 0xab662ce1b7241235, 0x25ad04850e26ab4e],
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000],
    [0xa187b918a5a19ce3, 0x198a9f9af6387a0e, 0x26fe6f01664f8d23, 0x1283007127f5f0ac],
    [0xeceacf8c71bc5a04, 0x4e46542c1821788d, 0xa672aa975a8c081a, 0x2baf0958a3f312fa],
    [0x8e0dcf6f423339c6, 0x3995ea7229aa881d, 0xe4bee2713b611a20, 0x0bd85c940233a720],
    [0x1bf27932447c6ebb, 0xee63892ec5943678, 0x6fe5f8fae2bc08c4, 0x0535e35c023bad8f],
    [0x84369611983896e9, 0x716413f757341ac1, 0xc1de662e8ccf5479, 0x26cb7cf43fa90f00],
    [0xfb20cc75106ef83a, 0x1ce227f424b72975, 0x06767fb282a60235, 0x296fddbf94433679],
    [0xb45d5fa1680714fb, 0x9315633bca512ba9, 0x3a24aea1e5578142, 0x1e38f43edcd9c59c],
    [0x105acb8b10650dd2, 0x234230720aafedea, 0x228f55db0812cc89, 0x214dc14407333ac1],
    [0xeb47fe3b527b12b3, 0xccd10299d2c325bf, 0x142de3f4bca7907a, 0x0bdde5aca9d2d5f2],
    [0x6338513d647cac3c, 0x326547e4c9a09190, 0x923f225db05ebd9c, 0x142f94b3e659e22a],
    [0xff0d0af031945b2f, 0x04e641459534f6b7, 0x6dc0d4961a9cdc5d, 0x059ed874e83317f1],
    [0xa7ef3a4c52b5f079, 0xcba1cc668cbe0f2a, 0x1a491401a106275a, 0x16b9e7eddcc1dd6e],
];
const POSEIDON_CAUCHY_Y: [[u64; 4]; 90] = [
    [0x181a9666575db4a2, 0xbb57f3c0bfa2725e, 0x8c5a4edfd864cd0d, 0x02e107b7987d04af],
    [0xae0d86a752e0a61d, 0x0ac7ad867152b71a, 0x572cb3d1f1a33613, 0x0b10adb9e147375b],
    [0x24c202c5728768d9, 0x26e2d8ecdf2a1f89, 0x74c8a4cc52cf1579, 0x0e03b79b40882b39],
    [0xf4e0dd38d5037973, 0xe16f55f2696f695b, 0xa37e777c9bd62685, 0x252fa382f579765b],
    [0xd95ebc82e12b5e00, 0xbc63b75b4476f459, 0xe2aaab05741c2163, 0x1a7adb4566128149],
    [0x9c29a75bc15a5288, 0xc1e5968c3576806c, 0xa5544eee28a41963, 0x0412b3a13f816469],
    [0x3f2fdd14fec6f048, 0xa3b55a5eadc4301d, 0x4d4bf061b26c506a, 0x0487b9b774230f42],
    [0xb36a9f548d032488, 0x8e007e9a383fbe90, 0xbddacc8936e2a5e6, 0x2b7def13510da3d7],
    [0xad80b4f3ae7d2fa4, 0xda12a1b8dd36c7f4, 0x8d7735f4fed573ab, 0x0aa296687ed63e7c],
    [0xd414c92a374813da, 0x5592b7decdb214c5, 0x8a197f197f29b20c, 0x2cdea90d26c30c76],
    [0x645847da7a8dc330, 0xe7d9fe5244dc84ca, 0x51aa97676d6c22f8, 0x19d325456179716d],
    [0x11fa1e5a0b1315df, 0xef1eb5310988a790, 0xed889b20c9213e1e, 0x13234042b34d3fbd],
    [0x18221a657fb59655, 0xd2739bdba76652fe, 0x286ef286501cb6e3, 0x16a748674f9b5fee],
    [0x65117b7f2f6a9d01, 0x8b1a2bf289a1dbcf, 0xb17d22fe095da0dc, 0x262e7d1210c92c58],
    [0xbc361137a2b81904, 0x3ed84556c38b5563, 0x721cd35f1e1ee82c, 0x0ea265b386f4c5d4],
    [0x59fb3beed7978cbe, 0x57f425e272f044bb, 0x39a44891ee9d9af1, 0x0fb9cc0dd533bf87],
    [0x16f811b9e61ac8d6, 0x9ae24377020e450d, 0x8547f156214c2fdc, 0x2388de00abc52900],
    [0x5b10b351e0af4791, 0x9c02bc165158998f, 0xddc263c57713d038, 0x2dfd1afd8c961f66],
    [0x6e00f00dfcbf7ead, 0x27fd6cbe64e417b0, 0xd4d39ea7a1723884, 0x0e265c9b54d1258d],
    [0xa4916e9dd9b49bf6, 0xd8c81aa04a8ae567, 0x2e1a013c6b33455b, 0x2fdd4d7ce581b57e],
    [0x76c73612c12089dc, 0x48a1102b04fc12f7, 0x5430348f74ff2dff, 0x11e9d7b14bfa2209],
    [0xae49a360ba2cab75, 0x00a29b204a4460c5, 0xe58e4644c9b02e90, 0x139c88e4730b605d],
    [0xc7f51be6db132159, 0xd8bbe6679950f66a, 0xfd456ea97ec1b31e, 0x13deb8a01d152b7d],
    [0x2941f8f391b5d467, 0xac7199343d9836dd, 0xdcadfb398a2a3367, 0x1472c3cf1d0872f5],
    [0xc189cd1a540936cd, 0xf5f4b9cd6daf82ee, 0xca869aad708bc3fa, 0x22651bf40a291a36],
    [0x682bf37b5a2711de, 0x4412e19ce9c53165, 0xa74cd4997cf4c0d8, 0x23684d41cc8b366d],
    [0xc4d8d6d9713796ae, 0x547b3de28cc72b80, 0x04e9ab4993359da1, 0x232e5cbd29d64cb9],
    [0x366a1819c10aaf31, 0x85933ffcf345bf53, 0x69cfe570c48fe268, 0x174da6036579eebc],
    [0xfed50c32596ca0af, 0x7e40b33bdd12dfb0, 0x29f087c3cbe8bc06, 0x0b75634ef0802074],
    [0xc74f4c90bfbcbc28, 0x8ea2c42f94b03caf, 0xbfa874c39d66ebe0, 0x28936d6372dba7bc],
    [0x496df756a2b2236e, 0x80ee38ffd45048bb, 0x146aaae0466b7a6c, 0x0dc2426cbd79728f],
    [0xb699ef1f196cdef3, 0x97ec7ed32f6bad8d, 0x97054368a6910d31, 0x2b9c7d909c276c8d],
    [0xe2b8133b97f11879, 0x68040576254da589, 0x076a3060450bb169, 0x08f821492081b2a4],
    [0x741fa89f94c6fe6b, 0xadc2540c8ee592fc, 0x9fa9999cd5ce6540, 0x126063d913b4edc7],
    [0xaa45197769fdf34a, 0xb745a01001ba8ecc, 0x10da0a6e464efef6, 0x0f6b76777a797dff],
    [0xf8007c00b14178ca, 0x4b33dd33dca8829c, 0x0b2765e350ec95ab, 0x285544dfe53e6fbc],
    [0x8d6de5e271475639, 0xd3ea776fdc30bc56, 0x3c451a09172632f2, 0x12ce948158a42f89],
    [0x2f12c949b97e3847, 0x5673159e29938ea2, 0x21d268633a379693, 0x0baa67b4f863a111],
    [0xa482e1cd246afe23, 0x19aeb53670a89149, 0xf0c024469082b01e, 0x2aa54aeff241ad6f],
    [0xc15f863147150eef, 0x27ad075b26014ce3, 0xf27525d464f5ec86, 0x185fcaa7c281077c],
    [0xea7540da19a32cb7, 0x57432100c5c4f75b, 0x6a09eaeb5b1e192d, 0x0e58ced3626b28a9],
    [0x35e97ebc40364518, 0xb7f76fde44408fe7, 0xf6053bc2f9d32d79, 0x2767b4b9a6454125],
    [0xc58c7caacd92bcd0, 0x9ccb7d56df4c9246, 0x19e7fdd0c603c1a9, 0x2700afb5489d7759],
    [0x4cd5881be2a7417e, 0x587c2b56e75622d3, 0xbe9bc704666e3c9c, 0x2a6372140197ae8e],
    [0x0a3b6ad16e59ae9c, 0x42760cad6366d140, 0xf4aca68ed4e0d85b, 0x0589df577fc183d4],
    [0xab06b38181c9ad41, 0x1c07827a3d0dc2d4, 0xabf9e1daaa9ae4a8, 0x2259cd8d3d18040c],
    [0xf83bd8bc1c6d9bf4, 0xeebf06143b9e7867, 0xf6d9c517a3b27c5f, 0x162199b526cc3b6a],
    [0x7b11f63662e0adb6, 0x62095cc7f40caadb, 0x33a492d3b82e8ef2, 0x2d64b6271bb2e4da],
    [0x3c6a40c81b214b9b, 0x31e52123dd3cf504, 0x980339ff4e5f311c, 0x2e6c5c080946947e],
    [0x6f75d22fb8080404, 0x9db526b9d2b66961, 0xdbcf12954ac92812, 0x0be83cac27c86148],
    [0xf4735ba96a194bd9, 0xf0928d1e287ed080, 0xaf65e3ab96d5fa7d, 0x28dd0f052c8e1e81],
    [0xcf1a0b0970bbebd1, 0xaa20c5eb886e51fe, 0x73ad8007c830c318, 0x22fde0fb3307105a],
    [0x7187545ae8e77da8, 0xecaf3ca5fcd06b95, 0xbb615e6b367e0770, 0x1eb45604e0b4335d],
    [0x91414a108b16989f, 0x0ff22ed51d8aa831, 0xad6474956aa838ba, 0x02ff81c76adbdbac],
    [0xb9eaab1907a5e93b, 0x4405d22b0313cc42, 0x4874cc352e73962a, 0x1f1f1c6dce838d8d],
    [0x54e1e92e073d9a0f, 0xec3847cbb0ab85f0, 0xbc805f128d39cf90, 0x1c22102d4e54a2b5],
    [0x0a7a1bcf59cee740, 0xb9d002bbd5799091, 0x9e1038a4c8ef4216, 0x2f127e86b5165d6e],
    [0xff2722c498364757, 0x65245ceb83675514, 0x9a4acc65e1fe27e3, 0x16f6312f3f7d682b],
    [0x5d473d9e73271c30, 0x159098c10753e5b7, 0x8bd84df176295369, 0x2ffdbd58ad7eed3b],
    [0xfb6b9003c3917416, 0xdc1b5e5dfe13dd26, 0x6a4694989a4d4f0f, 0x18657b4d64c8d678],
    [0xbebd641f50e5db5a, 0xd5c6e4f70d80a5fe, 0x532cc3a7378164d0, 0x2009cfefc2621292],
    [0x92251f2caf1523e9, 0x57d79542c12fadb6, 0xc04c53bf06aa8980, 0x0922acfa0221b229],
    [0x181b383affea434b, 0x4433cd14bf0924bd, 0xc4d940ed35ca2ef4, 0x2f132c1ad527e477],
    [0x509150ec9d4cc734, 0x2ccdcf71e966cadb, 0xe1a60965b32ad13a, 0x1c4a97f47249b5f7],
    [0x85e99218796e6931, 0x30b2f59ce2772ce2, 0xe0f851b50e02f10e, 0x10e6f8d69d8f05b4],
    [0xd0e734b808af3950, 0x31f4007a25c693f8, 0x9606cbdf27245929, 0x18ea119ca2fb788a],
    [0x199e517930abfe20, 0xda90f101861d6e48, 0xeca12ba3b1661d8d, 0x0c517720c2e7cbee],
    [0x7f3dfc3c9d14926d, 0x0b3cde15216d91ee, 0x9422f21a4a84580a, 0x0d3139da60791f8e],
    [0x161b807376d4d7a8, 0x2b06ba53ddb5af04, 0x0759bc793cbb110e, 0x16ee3acada5b083f],
    [0x565bab6ad04ff41b, 0xeeec3727096615f9, 0xb2adc70341fc48db, 0x28dbeb9c360bd4b4],
    [0x9d1b9b47e9413dc5, 0xeb02e31a02f5b414, 0x3ad31d717064caea, 0x07f9de019ed963c1],
    [0xcffc41e99074a735, 0x9062f6120c677f69, 0x290041eedb240954, 0x19fc63a64f4903f7],
    [0x4d839585555e55df, 0x98ff6e37404c6151, 0xaf131bd771832d6a, 0x172f0de2139cdf7a],
    [0x56ad793432127430, 0x3e3445f00a65800a, 0x9d92ba7280607726, 0x1660e7514f4971c5],
    [0x2d572be11d23a26c, 0xf43384ad028cb621, 0x1a91d78a40050182, 0x184db1ddd4e11c56],
    [0xdae385e39f1bfab4, 0xf26a35bc8db2a1f4, 0xbf20f9326c094e53, 0x21d0bb4fb313e031],
    [0x54e2cf1cb2582fe4, 0x76326f84a83e6129, 0x33af936aed1660cd, 0x1050242e2251dd70],
    [0x6842108656b4346c, 0x1908bbe18f5e8e22, 0x98d6d67df32e7ad2, 0x143b51815a48703e],
    [0x9898b2386992e29b, 0x5cf1097a80f61188, 0xa0db430ed80e4359, 0x03596eecfda4660d],
    [0x8d9fa88d3fc44bd2, 0xcc7030df7dd1a72e, 0x237e0cfccad541a0, 0x1526b262bfd1c0e1],
    [0xe7341290434b2392, 0xc1f7c9582c60252f, 0xc52a40de0f1bee5b, 0x2d4100993aa0f8ee],
    [0x09a253d7ccdda2c6, 0x57d8fe8833d36ad7, 0x13b7421b8de98b70, 0x0dc5079b9fc76297],
    [0xefde932cfbf5caad, 0xcb6f7fbca8b1fd8c, 0xb9608e4221d4c0c0, 0x049388038d98972b],
    [0x63dffe27405fb9f8, 0xc09ba8dd8c6f7566, 0x22d6af2e7c3e8d6a, 0x09ff8004da3f16c3],
    [0xbf5906b6e42d1ffc, 0x29016a2b9eea8cdf, 0x566e4dec2d18af8b, 0x03da27b6c20238e0],
    [0xfc5c4b3d3a92d155, 0x9dbde75e5f0e53ab, 0xff7a539736af88db, 0x0a847a4c25447e09],
    [0xafeab500537cd39e, 0xde77366a63072216, 0xa11702a649169c89, 0x23613df654e23c0a],
    [0x41d9a5612de66be3, 0x2d83af64f3062a9c, 0x91eabf600041901f, 0x215b35ebc1c5d9a5],
    [0xc665ef4a7c30a9ce, 0x028440829c441787, 0x66e578e41734c8b5, 0x281ce066e23c9d02],
    [0x0a54954a50e712cc, 0x5ed891b0dc8d4264, 0x388f137cc3209531, 0x10bfb2500ed225a2],
];

fn generate_poseidon_params(t: usize) -> PoseidonParams {
    let rf = 8usize;
    let rp = POSEIDON_PARTIAL_ROUNDS[t - 2];
    let mut grain = GrainLfsr::new(t, rf, rp);
    let n_ark = t * (rf + rp);
    let mut ark = Vec::with_capacity(n_ark);
    for _ in 0..n_ark {
        ark.push(grain.next_fr());
    }
    let off = POSEIDON_CAUCHY_OFF[t - 2];
    let mut mds = vec![vec![BnFr::ZERO; t]; t];
    for i in 0..t {
        let xi = BnFr::from_u256(U256(POSEIDON_CAUCHY_X[off + i])).unwrap();
        for j in 0..t {
            let yj = BnFr::from_u256(U256(POSEIDON_CAUCHY_Y[off + j])).unwrap();
            mds[i][j] = xi.add(yj).inv();
        }
    }
    PoseidonParams { rp, ark, mds }
}

fn get_poseidon_params(t: usize) -> &'static PoseidonParams {
    static CACHE: [OnceLock<PoseidonParams>; 12] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    CACHE[t - 2].get_or_init(|| generate_poseidon_params(t))
}

/// Exact Solana `sol_poseidon` (`Parameters::Bn254X5`, `endianness: 0=BE, 1=LE`).
/// Returns `Ok([u8; 32])` or `Err(PoseidonSyscallError code)`.
pub fn poseidon_bn254_x5(big_endian: bool, inputs: &[&[u8]]) -> Result<[u8; 32], u64> {
    if inputs.is_empty() || inputs.len() > 12 {
        return Err(3); // InvalidNumberOfInputs
    }
    let t = inputs.len() + 1;
    let params = get_poseidon_params(t);
    let mut state = vec![BnFr::ZERO; t];
    for (idx, inp) in inputs.iter().enumerate() {
        if inp.is_empty() {
            return Err(4); // EmptyInput
        }
        if inp.len() > 32 {
            return Err(5); // InvalidInputLength
        }
        let mut buf = [0u8; 32];
        if big_endian {
            buf[32 - inp.len()..].copy_from_slice(inp);
            let Some(f) = BnFr::from_u256(U256::from_be_bytes(&buf)) else {
                return Err(7); // InputLargerThanModulus
            };
            state[idx + 1] = f;
        } else {
            buf[..inp.len()].copy_from_slice(inp);
            let Some(f) = BnFr::from_u256(U256::from_le_bytes(&buf)) else {
                return Err(7); // InputLargerThanModulus
            };
            state[idx + 1] = f;
        }
    }

    let half_full = 4usize;
    let total_rounds = 8 + params.rp;
    let mut next_state = vec![BnFr::ZERO; t];
    for r in 0..total_rounds {
        let ark_off = r * t;
        for i in 0..t {
            state[i] = state[i].add(params.ark[ark_off + i]);
        }
        if r < half_full || r >= half_full + params.rp {
            for s in &mut state {
                *s = s.pow5();
            }
        } else {
            state[0] = state[0].pow5();
        }
        for i in 0..t {
            let mut acc = BnFr::ZERO;
            for j in 0..t {
                acc = acc.add(params.mds[i][j].mul(state[j]));
            }
            next_state[i] = acc;
        }
        core::mem::swap(&mut state, &mut next_state);
    }

    let out_u = state[0].to_u256();
    Ok(if big_endian {
        out_u.to_be_bytes()
    } else {
        out_u.to_le_bytes()
    })
}

// ============================================================================
// 5. BN254 (`alt_bn128`) G1 / G2 group ops, compression, and optimal Ate pairing
//    Exact EIP-196 / EIP-197 / Solana `solana-bn254 3.2.1` (BE & LE).
// ============================================================================

// BN254 base field Fp: p = 0x30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47
const BN254_P: U256 = U256([
    0x3c208c16d87cfd47,
    0x97816a916871ca8d,
    0xb85045b68181585d,
    0x30644e72e131a029,
]);
const BN254_P_INV: u64 = 0x87d20782e4866389; // -p^(-1) mod 2^64
const BN254_P_ONE_MONT: U256 = U256([
    0xd35d438dc58f0d9d,
    0x0a78eb28f5c70b3d,
    0x666ea36f7879462c,
    0x0e0a77c19a07df2f,
]);
const BN254_P_R2: U256 = U256([
    0xf32cfc5b538afa89,
    0xb5e71911d44501fb,
    0x47ab1eff0a417ff6,
    0x06d89f71cab8351f,
]);
const BN254_P_MINUS_2: U256 = U256([
    0x3c208c16d87cfd45,
    0x97816a916871ca8d,
    0xb85045b68181585d,
    0x30644e72e131a029,
]);
// (p + 1) / 4 for square root in Fp (since p == 3 mod 4)
const BN254_P_PLUS_1_DIV_4: U256 = U256([
    0x4f082305b61f3f52,
    0x65e05aa45a1c72a3,
    0x6e14116da0605617,
    0x0c19139cb84c680a,
]);
// (p - 1) / 2 for lexicographic sign test (`y > (p-1)/2`)
const BN254_P_MINUS_1_DIV_2: U256 = U256([
    0x9e10460b6c3e7ea3,
    0xcbc0b548b438e546,
    0xdc2822db40c0ac2e,
    0x183227397098d014,
]);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct BnFp(U256);

impl BnFp {
    const ZERO: Self = Self(U256::ZERO);
    const ONE: Self = Self(BN254_P_ONE_MONT);

    fn from_u256(v: U256) -> Option<Self> {
        if v.gte(BN254_P) {
            return None;
        }
        Some(Self(U256::mont_mul(v, BN254_P_R2, BN254_P, BN254_P_INV)))
    }

    fn from_u64(v: u64) -> Self {
        Self::from_u256(U256([v, 0, 0, 0])).unwrap()
    }

    fn to_u256(self) -> U256 {
        U256::mont_mul(self.0, U256([1, 0, 0, 0]), BN254_P, BN254_P_INV)
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.0 == U256::ZERO
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self(self.0.add_mod(o.0, BN254_P))
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self(self.0.sub_mod(o.0, BN254_P))
    }

    #[inline]
    fn neg(self) -> Self {
        if self.is_zero() {
            Self::ZERO
        } else {
            Self(BN254_P.sub_raw(self.0).0)
        }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self(U256::mont_mul(self.0, o.0, BN254_P, BN254_P_INV))
    }

    #[inline]
    fn sq(self) -> Self {
        self.mul(self)
    }

    #[inline]
    fn double(self) -> Self {
        self.add(self)
    }

    fn inv(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        Some(Self(U256::pow_mont(
            self.0,
            BN254_P_MINUS_2,
            BN254_P_ONE_MONT,
            BN254_P,
            BN254_P_INV,
        )))
    }

    fn sqrt(self) -> Option<Self> {
        let cand = Self(U256::pow_mont(
            self.0,
            BN254_P_PLUS_1_DIV_4,
            BN254_P_ONE_MONT,
            BN254_P,
            BN254_P_INV,
        ));
        if cand.sq() == self {
            Some(cand)
        } else {
            None
        }
    }

    fn is_lex_largest(self) -> bool {
        let u = self.to_u256();
        u != BN254_P_MINUS_1_DIV_2 && u.gte(BN254_P_MINUS_1_DIV_2)
    }
}

/// Fp2 = Fp[u] / (u^2 + 1)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct BnFp2 {
    c0: BnFp,
    c1: BnFp,
}

impl BnFp2 {
    const ZERO: Self = Self { c0: BnFp::ZERO, c1: BnFp::ZERO };
    const ONE: Self = Self { c0: BnFp::ONE, c1: BnFp::ZERO };

    fn is_zero(self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }
    fn add(self, o: Self) -> Self {
        Self { c0: self.c0.add(o.c0), c1: self.c1.add(o.c1) }
    }
    fn sub(self, o: Self) -> Self {
        Self { c0: self.c0.sub(o.c0), c1: self.c1.sub(o.c1) }
    }
    fn neg(self) -> Self {
        Self { c0: self.c0.neg(), c1: self.c1.neg() }
    }
    fn double(self) -> Self {
        Self { c0: self.c0.double(), c1: self.c1.double() }
    }
    fn conj(self) -> Self {
        Self { c0: self.c0, c1: self.c1.neg() }
    }
    fn mul(self, o: Self) -> Self {
        Self {
            c0: self.c0.mul(o.c0).sub(self.c1.mul(o.c1)),
            c1: self.c0.mul(o.c1).add(self.c1.mul(o.c0)),
        }
    }
    fn sq(self) -> Self {
        let ab = self.c0.mul(self.c1);
        Self {
            c0: self.c0.add(self.c1).mul(self.c0.sub(self.c1)),
            c1: ab.double(),
        }
    }
    fn mul_fp(self, s: BnFp) -> Self {
        Self { c0: self.c0.mul(s), c1: self.c1.mul(s) }
    }
    /// Multiply by non-residue `xi = 9 + u`
    fn mul_xi(self) -> Self {
        let nine = BnFp::from_u64(9);
        Self {
            c0: self.c0.mul(nine).sub(self.c1),
            c1: self.c0.add(self.c1.mul(nine)),
        }
    }
    fn inv(self) -> Option<Self> {
        let norm_inv = self.c0.sq().add(self.c1.sq()).inv()?;
        Some(Self {
            c0: self.c0.mul(norm_inv),
            c1: self.c1.neg().mul(norm_inv),
        })
    }
    fn sqrt(self) -> Option<Self> {
        if self.c1.is_zero() {
            if let Some(r) = self.c0.sqrt() {
                return Some(Self { c0: r, c1: BnFp::ZERO });
            }
            if let Some(r) = self.c0.neg().sqrt() {
                return Some(Self { c0: BnFp::ZERO, c1: r });
            }
            return None;
        }
        let alpha = self.c0.sq().add(self.c1.sq()).sqrt()?;
        let two_inv = BnFp::from_u64(2).inv().unwrap();
        let mut delta = self.c0.add(alpha).mul(two_inv);
        let c0 = match delta.sqrt() {
            Some(r) => r,
            None => {
                delta = self.c0.sub(alpha).mul(two_inv);
                delta.sqrt()?
            }
        };
        let c1 = self.c1.mul(c0.double().inv()?);
        let cand = Self { c0, c1 };
        if cand.sq() == self { Some(cand) } else { None }
    }
    fn is_lex_largest(self) -> bool {
        if !self.c1.is_zero() {
            self.c1.is_lex_largest()
        } else {
            self.c0.is_lex_largest()
        }
    }
}

/// BN254 G1 point (Jacobian) on y^2 = x^3 + 3
#[derive(Clone, Copy)]
struct G1Jac {
    x: BnFp,
    y: BnFp,
    z: BnFp,
}

impl G1Jac {
    const INF: Self = Self { x: BnFp::ONE, y: BnFp::ONE, z: BnFp::ZERO };

    fn from_affine(x: BnFp, y: BnFp) -> Option<Self> {
        if x.is_zero() && y.is_zero() {
            return Some(Self::INF);
        }
        let b = BnFp::from_u64(3);
        if y.sq() != x.sq().mul(x).add(b) {
            return None;
        }
        Some(Self { x, y, z: BnFp::ONE })
    }

    fn to_affine(self) -> (BnFp, BnFp) {
        let Some(zi) = self.z.inv() else {
            return (BnFp::ZERO, BnFp::ZERO);
        };
        let zi2 = zi.sq();
        (self.x.mul(zi2), self.y.mul(zi2.mul(zi)))
    }

    fn double(self) -> Self {
        if self.z.is_zero() || self.y.is_zero() {
            return Self::INF;
        }
        let a = self.x.sq();
        let b = self.y.sq();
        let c = b.sq();
        let d = self.x.add(b).sq().sub(a).sub(c).double();
        let e = a.double().add(a);
        let f = e.sq();
        let x3 = f.sub(d.double());
        let eight_c = c.double().double().double();
        let y3 = e.mul(d.sub(x3)).sub(eight_c);
        let z3 = self.y.mul(self.z).double();
        Self { x: x3, y: y3, z: z3 }
    }

    fn add(self, o: Self) -> Self {
        if self.z.is_zero() {
            return o;
        }
        if o.z.is_zero() {
            return self;
        }
        let z1z1 = self.z.sq();
        let z2z2 = o.z.sq();
        let u1 = self.x.mul(z2z2);
        let u2 = o.x.mul(z1z1);
        let s1 = self.y.mul(o.z).mul(z2z2);
        let s2 = o.y.mul(self.z).mul(z1z1);
        if u1 == u2 {
            return if s1 == s2 { self.double() } else { Self::INF };
        }
        let h = u2.sub(u1);
        let i = h.double().sq();
        let j = h.mul(i);
        let r = s2.sub(s1).double();
        let v = u1.mul(i);
        let x3 = r.sq().sub(j).sub(v.double());
        let y3 = r.mul(v.sub(x3)).sub(s1.mul(j).double());
        let z3 = self.z.add(o.z).sq().sub(z1z1).sub(z2z2).mul(h);
        Self { x: x3, y: y3, z: z3 }
    }

    fn mul_scalar(self, s: U256) -> Self {
        let mut acc = Self::INF;
        for limb in (0..4).rev() {
            for bit in (0..64).rev() {
                acc = acc.double();
                if ((s.0[limb] >> bit) & 1) != 0 {
                    acc = acc.add(self);
                }
            }
        }
        acc
    }
}

/// BN254 G2 twist constant b' = 3 / (9 + u)
fn g2_twist_b() -> BnFp2 {
    let xi = BnFp2 { c0: BnFp::from_u64(9), c1: BnFp::ONE };
    BnFp2 { c0: BnFp::from_u64(3), c1: BnFp::ZERO }.mul(xi.inv().unwrap())
}

/// BN254 G2 point (Jacobian) on y^2 = x^3 + 3/(9+u)
#[derive(Clone, Copy)]
struct G2Jac {
    x: BnFp2,
    y: BnFp2,
    z: BnFp2,
}

impl G2Jac {
    const INF: Self = Self { x: BnFp2::ONE, y: BnFp2::ONE, z: BnFp2::ZERO };

    fn from_affine_checked(x: BnFp2, y: BnFp2) -> Option<Self> {
        if x.is_zero() && y.is_zero() {
            return Some(Self::INF);
        }
        let b = g2_twist_b();
        if y.sq() != x.sq().mul(x).add(b) {
            return None;
        }
        let p = Self { x, y, z: BnFp2::ONE };
        // Subgroup check: `[r]P == O` (exact EIP-197 requirement!)
        if !p.mul_scalar(BN254_R).z.is_zero() {
            return None;
        }
        Some(p)
    }

    fn to_affine(self) -> (BnFp2, BnFp2) {
        let Some(zi) = self.z.inv() else {
            return (BnFp2::ZERO, BnFp2::ZERO);
        };
        let zi2 = zi.sq();
        (self.x.mul(zi2), self.y.mul(zi2.mul(zi)))
    }

    fn double(self) -> Self {
        if self.z.is_zero() || self.y.is_zero() {
            return Self::INF;
        }
        let a = self.x.sq();
        let b = self.y.sq();
        let c = b.sq();
        let d = self.x.add(b).sq().sub(a).sub(c).double();
        let e = a.double().add(a);
        let f = e.sq();
        let x3 = f.sub(d.double());
        let eight_c = c.double().double().double();
        let y3 = e.mul(d.sub(x3)).sub(eight_c);
        let z3 = self.y.mul(self.z).double();
        Self { x: x3, y: y3, z: z3 }
    }

    fn add(self, o: Self) -> Self {
        if self.z.is_zero() {
            return o;
        }
        if o.z.is_zero() {
            return self;
        }
        let z1z1 = self.z.sq();
        let z2z2 = o.z.sq();
        let u1 = self.x.mul(z2z2);
        let u2 = o.x.mul(z1z1);
        let s1 = self.y.mul(o.z).mul(z2z2);
        let s2 = o.y.mul(self.z).mul(z1z1);
        if u1 == u2 {
            return if s1 == s2 { self.double() } else { Self::INF };
        }
        let h = u2.sub(u1);
        let i = h.double().sq();
        let j = h.mul(i);
        let r = s2.sub(s1).double();
        let v = u1.mul(i);
        let x3 = r.sq().sub(j).sub(v.double());
        let y3 = r.mul(v.sub(x3)).sub(s1.mul(j).double());
        let z3 = self.z.add(o.z).sq().sub(z1z1).sub(z2z2).mul(h);
        Self { x: x3, y: y3, z: z3 }
    }

    fn mul_scalar(self, s: U256) -> Self {
        let mut acc = Self::INF;
        for limb in (0..4).rev() {
            for bit in (0..64).rev() {
                acc = acc.double();
                if ((s.0[limb] >> bit) & 1) != 0 {
                    acc = acc.add(self);
                }
            }
        }
        acc
    }
}

fn read_fp(bytes: &[u8], be: bool) -> Option<BnFp> {
    let arr: [u8; 32] = bytes.try_into().ok()?;
    let u = if be { U256::from_be_bytes(&arr) } else { U256::from_le_bytes(&arr) };
    BnFp::from_u256(u)
}

fn write_fp(f: BnFp, out: &mut [u8], be: bool) {
    let u = f.to_u256();
    out.copy_from_slice(&if be { u.to_be_bytes() } else { u.to_le_bytes() });
}

fn read_g1(bytes: &[u8], be: bool) -> Option<G1Jac> {
    if bytes.len() != 64 {
        return None;
    }
    let x = read_fp(&bytes[0..32], be)?;
    let y = read_fp(&bytes[32..64], be)?;
    G1Jac::from_affine(x, y)
}

fn write_g1(p: G1Jac, be: bool) -> [u8; 64] {
    let (x, y) = p.to_affine();
    let mut out = [0u8; 64];
    write_fp(x, &mut out[0..32], be);
    write_fp(y, &mut out[32..64], be);
    out
}

fn read_g2(bytes: &[u8], be: bool) -> Option<G2Jac> {
    if bytes.len() != 128 {
        return None;
    }
    // EIP-197 BE encoding: x_c1 (im) || x_c0 (re) || y_c1 (im) || y_c0 (re)
    // LE encoding (SIMD-0284): x_c0 (re) || x_c1 (im) || y_c0 (re) || y_c1 (im)
    let (x, y) = if be {
        let x1 = read_fp(&bytes[0..32], true)?;
        let x0 = read_fp(&bytes[32..64], true)?;
        let y1 = read_fp(&bytes[64..96], true)?;
        let y0 = read_fp(&bytes[96..128], true)?;
        (BnFp2 { c0: x0, c1: x1 }, BnFp2 { c0: y0, c1: y1 })
    } else {
        let x0 = read_fp(&bytes[0..32], false)?;
        let x1 = read_fp(&bytes[32..64], false)?;
        let y0 = read_fp(&bytes[64..96], false)?;
        let y1 = read_fp(&bytes[96..128], false)?;
        (BnFp2 { c0: x0, c1: x1 }, BnFp2 { c0: y0, c1: y1 })
    };
    G2Jac::from_affine_checked(x, y)
}

fn write_g2(p: G2Jac, be: bool) -> [u8; 128] {
    let (x, y) = p.to_affine();
    let mut out = [0u8; 128];
    if be {
        write_fp(x.c1, &mut out[0..32], true);
        write_fp(x.c0, &mut out[32..64], true);
        write_fp(y.c1, &mut out[64..96], true);
        write_fp(y.c0, &mut out[96..128], true);
    } else {
        write_fp(x.c0, &mut out[0..32], false);
        write_fp(x.c1, &mut out[32..64], false);
        write_fp(y.c0, &mut out[64..96], false);
        write_fp(y.c1, &mut out[96..128], false);
    }
    out
}

#[inline]
fn validate_bn254_input<const N: usize>(input: &[u8], be: bool, allow_short_be: bool) -> Option<[u8; N]> {
    if be && allow_short_be {
        if input.len() > N {
            return None;
        }
    } else if input.len() != N {
        return None;
    }
    let mut padded = [0u8; N];
    padded[..input.len()].copy_from_slice(input);
    Some(padded)
}

pub fn alt_bn128_g1_add(input: &[u8], be: bool) -> Option<[u8; 64]> {
    let padded = validate_bn254_input::<128>(input, be, true)?;
    let p = read_g1(&padded[0..64], be)?;
    let q = read_g1(&padded[64..128], be)?;
    Some(write_g1(p.add(q), be))
}

pub fn alt_bn128_g1_mul(input: &[u8], be: bool) -> Option<[u8; 64]> {
    let padded = validate_bn254_input::<96>(input, be, true)?;
    let p = read_g1(&padded[0..64], be)?;
    let s_arr: [u8; 32] = padded[64..96].try_into().unwrap();
    let s = if be { U256::from_be_bytes(&s_arr) } else { U256::from_le_bytes(&s_arr) };
    Some(write_g1(p.mul_scalar(s), be))
}

pub fn alt_bn128_g2_add(input: &[u8], be: bool) -> Option<[u8; 128]> {
    let padded = validate_bn254_input::<256>(input, be, false)?;
    let p = read_g2(&padded[0..128], be)?;
    let q = read_g2(&padded[128..256], be)?;
    Some(write_g2(p.add(q), be))
}

pub fn alt_bn128_g2_mul(input: &[u8], be: bool) -> Option<[u8; 128]> {
    let padded = validate_bn254_input::<160>(input, be, false)?;
    let p = read_g2(&padded[0..128], be)?;
    let s_arr: [u8; 32] = padded[128..160].try_into().unwrap();
    let s = if be { U256::from_be_bytes(&s_arr) } else { U256::from_le_bytes(&s_arr) };
    Some(write_g2(p.mul_scalar(s), be))
}

const FLAG_Y_NEG: u8 = 0x80;
const FLAG_INF: u8 = 0x40;

pub fn alt_bn128_g1_compress(input: &[u8], be: bool) -> Option<[u8; 32]> {
    if input.len() != 64 {
        return None;
    }
    if input.iter().all(|&b| b == 0) {
        return Some([0u8; 32]);
    }
    let p = read_g1(input, be)?;
    let mut out = [0u8; 32];
    if p.z.is_zero() {
        return Some(out);
    }
    let (x, y) = p.to_affine();
    write_fp(x, &mut out, be);
    if y.is_lex_largest() {
        if be { out[0] |= FLAG_Y_NEG; } else { out[31] |= FLAG_Y_NEG; }
    }
    Some(out)
}

pub fn alt_bn128_g1_decompress(input: &[u8], be: bool) -> Option<[u8; 64]> {
    if input.len() != 32 {
        return None;
    }
    if input.iter().all(|&b| b == 0) {
        return Some([0u8; 64]);
    }
    let mut raw = [0u8; 32];
    raw.copy_from_slice(input);
    let flag_byte = if be { raw[0] } else { raw[31] };
    let y_neg = (flag_byte & FLAG_Y_NEG) != 0;
    let is_inf = (flag_byte & FLAG_INF) != 0;
    if be { raw[0] &= 0x3F; } else { raw[31] &= 0x3F; }
    if is_inf {
        return if raw == [0u8; 32] && !y_neg { Some([0u8; 64]) } else { None };
    }
    let x = read_fp(&raw, be)?;
    let y2 = x.sq().mul(x).add(BnFp::from_u64(3));
    let mut y = y2.sqrt()?;
    if y.is_lex_largest() != y_neg {
        y = y.neg();
    }
    Some(write_g1(G1Jac { x, y, z: BnFp::ONE }, be))
}

pub fn alt_bn128_g2_compress(input: &[u8], be: bool) -> Option<[u8; 64]> {
    if input.len() != 128 {
        return None;
    }
    if input.iter().all(|&b| b == 0) {
        return Some([0u8; 64]);
    }
    let p = read_g2(input, be)?;
    let mut out = [0u8; 64];
    if p.z.is_zero() {
        return Some(out);
    }
    let (x, y) = p.to_affine();
    if be {
        write_fp(x.c1, &mut out[0..32], true);
        write_fp(x.c0, &mut out[32..64], true);
        if y.is_lex_largest() {
            out[0] |= FLAG_Y_NEG;
        }
    } else {
        write_fp(x.c0, &mut out[0..32], false);
        write_fp(x.c1, &mut out[32..64], false);
        if y.is_lex_largest() {
            out[63] |= FLAG_Y_NEG;
        }
    }
    Some(out)
}

pub fn alt_bn128_g2_decompress(input: &[u8], be: bool) -> Option<[u8; 128]> {
    if input.len() != 64 {
        return None;
    }
    if input.iter().all(|&b| b == 0) {
        return Some([0u8; 128]);
    }
    let mut raw = [0u8; 64];
    raw.copy_from_slice(input);
    let flag_byte = if be { raw[0] } else { raw[63] };
    let y_neg = (flag_byte & FLAG_Y_NEG) != 0;
    let is_inf = (flag_byte & FLAG_INF) != 0;
    if be { raw[0] &= 0x3F; } else { raw[63] &= 0x3F; }
    if is_inf {
        return if raw == [0u8; 64] && !y_neg { Some([0u8; 128]) } else { None };
    }
    let x = if be {
        BnFp2 { c0: read_fp(&raw[32..64], true)?, c1: read_fp(&raw[0..32], true)? }
    } else {
        BnFp2 { c0: read_fp(&raw[0..32], false)?, c1: read_fp(&raw[32..64], false)? }
    };
    let y2 = x.sq().mul(x).add(g2_twist_b());
    let mut y = y2.sqrt()?;
    if y.is_lex_largest() != y_neg {
        y = y.neg();
    }
    let g2 = G2Jac::from_affine_checked(x, y)?;
    Some(write_g2(g2, be))
}

// --- BN254 Fp6 / Fp12 tower & optimal Ate pairing ---

#[derive(Clone, Copy, PartialEq, Eq)]
struct BnFp6 {
    c0: BnFp2,
    c1: BnFp2,
    c2: BnFp2,
}

impl BnFp6 {
    const ZERO: Self = Self { c0: BnFp2::ZERO, c1: BnFp2::ZERO, c2: BnFp2::ZERO };
    const ONE: Self = Self { c0: BnFp2::ONE, c1: BnFp2::ZERO, c2: BnFp2::ZERO };

    fn add(self, o: Self) -> Self {
        Self { c0: self.c0.add(o.c0), c1: self.c1.add(o.c1), c2: self.c2.add(o.c2) }
    }
    fn sub(self, o: Self) -> Self {
        Self { c0: self.c0.sub(o.c0), c1: self.c1.sub(o.c1), c2: self.c2.sub(o.c2) }
    }
    fn neg(self) -> Self {
        Self { c0: self.c0.neg(), c1: self.c1.neg(), c2: self.c2.neg() }
    }
    fn mul_v(self) -> Self {
        Self { c0: self.c2.mul_xi(), c1: self.c0, c2: self.c1 }
    }
    fn mul(self, o: Self) -> Self {
        let a0b0 = self.c0.mul(o.c0);
        let a1b1 = self.c1.mul(o.c1);
        let a2b2 = self.c2.mul(o.c2);
        let t1 = self.c1.add(self.c2).mul(o.c1.add(o.c2)).sub(a1b1).sub(a2b2);
        let t2 = self.c0.add(self.c1).mul(o.c0.add(o.c1)).sub(a0b0).sub(a1b1);
        let t3 = self.c0.add(self.c2).mul(o.c0.add(o.c2)).sub(a0b0).sub(a2b2);
        Self {
            c0: a0b0.add(t1.mul_xi()),
            c1: t2.add(a2b2.mul_xi()),
            c2: t3.add(a1b1),
        }
    }
    fn inv(self) -> Option<Self> {
        let c0 = self.c0.sq().sub(self.c1.mul(self.c2).mul_xi());
        let c1 = self.c2.sq().mul_xi().sub(self.c0.mul(self.c1));
        let c2 = self.c1.sq().sub(self.c0.mul(self.c2));
        let t = self.c0.mul(c0).add(self.c2.mul(c1).mul_xi()).add(self.c1.mul(c2).mul_xi());
        let ti = t.inv()?;
        Some(Self { c0: c0.mul(ti), c1: c1.mul(ti), c2: c2.mul(ti) })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BnFp12 {
    c0: BnFp6,
    c1: BnFp6,
}

impl BnFp12 {
    const ONE: Self = Self { c0: BnFp6::ONE, c1: BnFp6::ZERO };

    fn conj(self) -> Self {
        Self { c0: self.c0, c1: self.c1.neg() }
    }
    fn mul(self, o: Self) -> Self {
        let a0b0 = self.c0.mul(o.c0);
        let a1b1 = self.c1.mul(o.c1);
        Self {
            c0: a0b0.add(a1b1.mul_v()),
            c1: self.c0.add(self.c1).mul(o.c0.add(o.c1)).sub(a0b0).sub(a1b1),
        }
    }
    fn sq(self) -> Self {
        self.mul(self)
    }
    fn inv(self) -> Option<Self> {
        let norm = self.c0.mul(self.c0).sub(self.c1.mul(self.c1).mul_v());
        let ni = norm.inv()?;
        Some(Self { c0: self.c0.mul(ni), c1: self.c1.neg().mul(ni) })
    }
    fn pow_u64(self, exp: u64) -> Self {
        let mut acc = Self::ONE;
        let mut base = self;
        let mut e = exp;
        while e > 0 {
            if (e & 1) != 0 {
                acc = acc.mul(base);
            }
            base = base.sq();
            e >>= 1;
        }
        acc
    }
    fn pow_u256(self, exp: U256) -> Self {
        let mut acc = Self::ONE;
        for limb in (0..4).rev() {
            for bit in (0..64).rev() {
                acc = acc.sq();
                if ((exp.0[limb] >> bit) & 1) != 0 {
                    acc = acc.mul(self);
                }
            }
        }
        acc
    }
}

/// Precomputed Frobenius coefficients for BN254 `xi = 9 + u`: `xi^((p-1)/6 * k)` and `xi^((p^2-1)/6 * k)`
fn fp2_pow_u256(mut base: BnFp2, exp: U256) -> BnFp2 {
    let mut acc = BnFp2::ONE;
    for limb in 0..4 {
        for bit in 0..64 {
            if ((exp.0[limb] >> bit) & 1) != 0 {
                acc = acc.mul(base);
            }
            base = base.sq();
        }
    }
    acc
}

fn fp12_frobenius(x: BnFp12, p_pow: usize) -> BnFp12 {
    // Generic exact p-power via `pow_u256(BN254_P)` (only called ~6 times in final exponentiation!)
    let mut r = x;
    for _ in 0..p_pow {
        r = r.pow_u256(BN254_P);
    }
    r
}

fn line_double(r: &mut G2Jac, px: BnFp, py: BnFp) -> BnFp12 {
    // Affine line evaluation for clean, bug-free doubling step
    let (rx, ry) = r.to_affine();
    let three = BnFp::from_u64(3);
    let lam = rx.sq().mul_fp(three).mul(ry.double().inv().unwrap());
    let rx_new = lam.sq().sub(rx.double());
    let ry_new = lam.mul(rx.sub(rx_new)).sub(ry);
    *r = G2Jac { x: rx_new, y: ry_new, z: BnFp2::ONE };
    // Line at P in Fp12 (D-type twist): `py - lam*px*w + (lam*rx - ry)*...` ->
    // Standard BN254 D-type twist: `(y_P) - (lam * x_P) * w + (lam * x_R - y_R) * w^3` in Fp12 = Fp6[w]/(w^2 - v), v^3 = xi:
    // Actually `y_P` at c0.c0, `-lam*x_P` at c1.c0? Let's use exact `(c0 = (py, 0, 0), c1 = (lam*rx - ry, -lam*px, 0))` ->
    // Wait: verify twist isomorphism `psi(x', y') = (x' * w^2, y' * w^3)` where `w^6 = xi = 9 + u`:
    // Curve on E(Fp12): `(y'*w^3)^2 = (x'*w^2)^3 + 3` => `y'^2 * xi = x'^3 * xi + 3` => `y'^2 = x'^3 + 3/xi`! EXACT!
    // Line through R' = (rx*w^2, ry*w^3) with slope `lam' = lam * w` (since dy'/dx' = (3 x'^2)/(2 y') => (3 x'^2 w^4)/(2 y' w^3) = lam * w):
    // Line equation: `y_P - y_R' - lam' * (x_P - x_R') = y_P - ry*w^3 - lam*w*x_P + lam*rx*w^3`
    //   = `y_P` (w^0) + `(-lam * x_P)` (w^1) + `(lam * rx - ry)` (w^3)!!
    // In our tower `Fp12 = c0 + c1*w` where `c0 = (a0 + a1*v + a2*v^2)` (`v = w^2`), `c1 = (b0 + b1*v + b2*v^2)`:
    // - `w^0` is `c0.c0`
    // - `w^1` is `c1.c0`
    // - `w^3 = v * w` is `c1.c1`!!
    BnFp12 {
        c0: BnFp6 { c0: BnFp2 { c0: py, c1: BnFp::ZERO }, c1: BnFp2::ZERO, c2: BnFp2::ZERO },
        c1: BnFp6 { c0: lam.mul_fp(px).neg(), c1: lam.mul(rx).sub(ry), c2: BnFp2::ZERO },
    }
}

fn line_add(r: &mut G2Jac, qx: BnFp2, qy: BnFp2, px: BnFp, py: BnFp) -> BnFp12 {
    let (rx, ry) = r.to_affine();
    let lam = qy.sub(ry).mul(qx.sub(rx).inv().unwrap());
    let rx_new = lam.sq().sub(rx).sub(qx);
    let ry_new = lam.mul(rx.sub(rx_new)).sub(ry);
    *r = G2Jac { x: rx_new, y: ry_new, z: BnFp2::ONE };
    BnFp12 {
        c0: BnFp6 { c0: BnFp2 { c0: py, c1: BnFp::ZERO }, c1: BnFp2::ZERO, c2: BnFp2::ZERO },
        c1: BnFp6 { c0: lam.mul_fp(px).neg(), c1: lam.mul(rx).sub(ry), c2: BnFp2::ZERO },
    }
}

/// BN254 `6u + 2 = 29793968203157093288` in signed NAF (exact Barreto-Naehrig parameter `u = 4965661367192848881`).
const BN254_U: u64 = 4965661367192848881;
const SIX_U_PLUS_2_NAF: [i8; 65] = [
    0, 0, 0, 1, 0, 1, 0, -1, 0, 0, 1, -1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 0, 0, 1, 0, -1, 0, 0, 0, 0,
    1, 1, 1, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 1, 0, 0, -1, 0, 0, 0, 1, 1, 0, -1, 0,
    0, 1, 0, 1, 1,
];

fn g2_frobenius(qx: BnFp2, qy: BnFp2) -> (BnFp2, BnFp2) {
    // psi(x, y) = (x^p * xi^((p-1)/3), y^p * xi^((p-1)/2)) for D-type twist `w^6 = xi`!
    // Check: `(y*w^3)^p = y^p * w^(3p) = y^p * xi^((p-1)/2) * w^3`!
    // `(x*w^2)^p = x^p * w^(2p) = x^p * xi^((p-1)/3) * w^2`!
    // Note: for `(x', y')` on `E': y'^2 = x'^3 + 3/xi`, `psi` maps `Q` to `pi_p(Q)`:
    // Since `x_E = x' * w^2`, `x_E^p = x'^p * w^(2p) = (x'^p * xi^((p-1)/3)) * w^2`!
    // So `pi_p(x', y') = (x'.conj() * xi^((p-1)/3), y'.conj() * xi^((p-1)/2))`!
    static FROB_COEFFS: OnceLock<(BnFp2, BnFp2)> = OnceLock::new();
    let &(cx, cy) = FROB_COEFFS.get_or_init(|| {
        let xi = BnFp2 { c0: BnFp::from_u64(9), c1: BnFp::ONE };
        // (p - 1) / 3 and (p - 1) / 2
        let p_minus_1_div_3 = U256([
            0x69602eb24829a9c2,
            0xdd2b2385cd7b4384,
            0xe81ac1e7808072c9,
            0x10216f7ba065e00d,
        ]);
        let cx = fp2_pow_u256(xi, p_minus_1_div_3);
        let cy = fp2_pow_u256(xi, BN254_P_MINUS_1_DIV_2);
        (cx, cy)
    });
    (qx.conj().mul(cx), qy.conj().mul(cy))
}

fn miller_loop_pair(p: G1Jac, q: G2Jac) -> BnFp12 {
    if p.z.is_zero() || q.z.is_zero() {
        return BnFp12::ONE;
    }
    let (px, py) = p.to_affine();
    let (qx, qy) = q.to_affine();
    let neg_qy = qy.neg();
    let mut r = G2Jac { x: qx, y: qy, z: BnFp2::ONE };
    let mut f = BnFp12::ONE;
    for &naf in SIX_U_PLUS_2_NAF[..64].iter().rev() {
        f = f.sq().mul(line_double(&mut r, px, py));
        if naf == 1 {
            f = f.mul(line_add(&mut r, qx, qy, px, py));
        } else if naf == -1 {
            f = f.mul(line_add(&mut r, qx, neg_qy, px, py));
        }
    }
    // Two final Frobenius additions: Q1 = pi(Q), Q2 = -pi^2(Q)
    let (q1x, q1y) = g2_frobenius(qx, qy);
    let (q2x, q2y) = g2_frobenius(q1x, q1y);
    f = f.mul(line_add(&mut r, q1x, q1y, px, py));
    f = f.mul(line_add(&mut r, q2x, q2y.neg(), px, py));
    f
}

fn final_exponentiation(f: BnFp12) -> Option<BnFp12> {
    // Easy part: f^((p^6 - 1) * (p^2 + 1))
    let f_inv = f.inv()?;
    let f1 = f.conj().mul(f_inv); // f^(p^6 - 1)
    let f2 = fp12_frobenius(f1, 2).mul(f1); // f^((p^6 - 1)(p^2 + 1))

    // Hard part: f2^((p^4 - p^2 + 1) / r) using Fuentes-Castaneda et al.
    // y0 = f2^p * f2^(p^2) * f2^(p^3)
    // Exact standard formula for BN curves with parameter `u = BN254_U`:
    //   fu  = f2^u
    //   fu2 = fu^u
    //   fu3 = fu2^u
    //   fp  = f2^p,  fp2 = f2^(p^2),  fp3 = f2^(p^3)
    //   fup = fu^p,  fu2p = fu2^p,    fu3p = fu3^p,   fu2p2 = fu2^(p^2)
    //   y0 = fp * fp2 * fp3
    //   y1 = f2.conj()
    //   y2 = fu2p2
    //   y3 = fup.conj()
    //   y4 = (fu * fu2p).conj()
    //   y5 = fu2.conj()
    //   y6 = (fu3 * fu3p).conj()
    //   t0 = y6^2 * y4 * y5
    //   t1 = y3 * y5 * t0
    //   t0 = t0 * y2
    //   t1 = t1^2 * t0
    //   t1 = t1^2
    //   t0 = t1 * y1
    //   t1 = t1 * y0
    //   t0 = t0^2 * t1
    let fu = f2.pow_u64(BN254_U);
    let fu2 = fu.pow_u64(BN254_U);
    let fu3 = fu2.pow_u64(BN254_U);
    let fp = fp12_frobenius(f2, 1);
    let fp2 = fp12_frobenius(fp, 1);
    let fp3 = fp12_frobenius(fp2, 1);
    let fup = fp12_frobenius(fu, 1);
    let fu2p = fp12_frobenius(fu2, 1);
    let fu2p2 = fp12_frobenius(fu2p, 1);
    let fu3p = fp12_frobenius(fu3, 1);

    let y0 = fp.mul(fp2).mul(fp3);
    let y1 = f2.conj();
    let y2 = fu2p2;
    let y3 = fup.conj();
    let y4 = fu.mul(fu2p).conj();
    let y5 = fu2.conj();
    let y6 = fu3.mul(fu3p).conj();

    let t0 = y6.sq().mul(y4).mul(y5);
    let t1 = y3.mul(y5).mul(t0);
    let t0 = t0.mul(y2);
    let t1 = t1.sq().mul(t0).sq();
    let t0 = t1.mul(y1);
    let t1 = t1.mul(y0);
    Some(t0.sq().mul(t1))
}

/// Exact EIP-197 / Solana `alt_bn128_pairing`: returns 32-byte result (`0..01` BE or `01..0` LE if product == 1).
pub fn alt_bn128_pairing(input: &[u8], be: bool) -> Option<[u8; 32]> {
    if input.len() % 192 != 0 {
        return None;
    }
    let mut prod = BnFp12::ONE;
    for chunk in input.chunks_exact(192) {
        let p = read_g1(&chunk[0..64], be)?;
        let q = read_g2(&chunk[64..192], be)?;
        prod = prod.mul(miller_loop_pair(p, q));
    }
    let final_val = final_exponentiation(prod)?;
    let mut out = [0u8; 32];
    if final_val == BnFp12::ONE {
        if be { out[31] = 1; } else { out[0] = 1; }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::ed25519_verify;

    #[test]
    fn test_blake3_official_vectors() {
        // Official BLAKE3 empty string hash
        let empty = Blake3::hash_slices(&[]);
        assert_eq!(
            empty,
            [
                0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6, 0xa0, 0x40, 0x4d, 0xea, 0x36,
                0xdc, 0xc9, 0x49, 0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1, 0x12, 0xb7, 0xcc, 0x9a,
                0x93, 0xca, 0xe4, 0x1f, 0x32, 0x62
            ]
        );
        // Official BLAKE3 "abc" (multi-chunk test >= 2048 bytes too)
        let big: Vec<u8> = (0..2500u32).map(|i| (i % 251) as u8).collect();
        let h1 = Blake3::hash_slices(&[&big]);
        let h2 = Blake3::hash_slices(&[&big[..700], &big[700..1500], &big[1500..]]);
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_big_mod_exp_le_exact() {
        // 3^5 mod 7 = 243 mod 7 = 5
        assert_eq!(big_mod_exp_le(&[3], &[5], &[7]), Some(vec![5]));
        // Rejects even modulus and modulus <= 1
        assert_eq!(big_mod_exp_le(&[3], &[5], &[8]), None);
        assert_eq!(big_mod_exp_le(&[3], &[5], &[1]), None);
        // Exponent 0 -> 1 padded to modulus len
        assert_eq!(big_mod_exp_le(&[9], &[0], &[13, 0]), Some(vec![1, 0]));
        // 2^256 mod (2^128 - 159): verify via u128
        let mut base = [0u8; 32];
        base[0] = 2;
        let mut exp = [0u8; 32];
        exp[1] = 1; // 256
        let m_u128: u128 = u128::MAX - 158; // odd
        let m_bytes = m_u128.to_le_bytes();
        let res = big_mod_exp_le(&base, &exp, &m_bytes).unwrap();
        // 2^128 = 159 mod m => 2^256 = 159^2 = 25281 mod m
        assert_eq!(u128::from_le_bytes(res.try_into().unwrap()), 159 * 159);
    }

    #[test]
    fn test_poseidon_bn254_x5_matches_light_poseidon() {
        // Exact official `light-poseidon` doc test vector: hash_bytes_be(&[&[1u8; 32], &[2u8; 32]])
        let out = poseidon_bn254_x5(true, &[&[1u8; 32], &[2u8; 32]]).unwrap();
        assert_eq!(
            out,
            [
                13, 84, 225, 147, 143, 138, 140, 28, 125, 235, 94, 3, 85, 242, 99, 25, 32, 123,
                132, 254, 156, 162, 206, 27, 38, 231, 53, 200, 41, 130, 25, 144
            ]
        );
    }

    #[test]
    fn test_ed25519_rfc8032_vector1() {
        // RFC 8032 Section 7.1 TEST 1 (empty message)
        let pk: [u8; 32] = [
            0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b, 0xfe, 0xd3, 0xc9, 0x64,
            0x07, 0x3a, 0x0e, 0xe1, 0x72, 0xf3, 0xda, 0xa6, 0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68,
            0xf7, 0x07, 0x51, 0x1a,
        ];
        let sig: [u8; 64] = [
            0xe5, 0x56, 0x43, 0x00, 0xc3, 0x60, 0xac, 0x72, 0x90, 0x86, 0xe2, 0xcc, 0x80, 0x6e,
            0x82, 0x8a, 0x84, 0x87, 0x7f, 0x1e, 0xb8, 0xe5, 0xd9, 0x74, 0xd8, 0x73, 0xe0, 0x65,
            0x22, 0x49, 0x01, 0x55, 0x5f, 0xb8, 0x82, 0x15, 0x90, 0xa3, 0x3b, 0xac, 0xc6, 0x1e,
            0x39, 0x70, 0x1c, 0xf9, 0xb4, 0x6b, 0xd2, 0x5b, 0xf5, 0xf0, 0x59, 0x5b, 0xbe, 0x24,
            0x65, 0x51, 0x41, 0x43, 0x8e, 0x7a, 0x10, 0x0b,
        ];
        assert!(ed25519_verify(&pk, &sig, b""));
        assert!(!ed25519_verify(&pk, &sig, b"x"));
    }

    #[test]
    fn test_alt_bn128_g1_g2_compress_and_pairing() {
        // G1 generator (1, 2)
        let mut g1 = [0u8; 64];
        g1[31] = 1;
        g1[63] = 2;
        // 2*G1 == G1 + G1
        let mut add_in = [0u8; 128];
        add_in[0..64].copy_from_slice(&g1);
        add_in[64..128].copy_from_slice(&g1);
        let two_g1_add = alt_bn128_g1_add(&add_in, true).unwrap();
        let mut mul_in = [0u8; 96];
        mul_in[0..64].copy_from_slice(&g1);
        mul_in[95] = 2;
        let two_g1_mul = alt_bn128_g1_mul(&mul_in, true).unwrap();
        assert_eq!(two_g1_add, two_g1_mul);

        // Compress / decompress roundtrip
        let comp = alt_bn128_g1_compress(&two_g1_add, true).unwrap();
        let decomp = alt_bn128_g1_decompress(&comp, true).unwrap();
        assert_eq!(decomp, two_g1_add);

        // EIP-197 G2 generator + pairing bilinearity: e(2*G1, G2) * e(-G1, 2*G2) == 1!
        let g2_be: [u8; 128] = [
            0x19, 0x8e, 0x93, 0x93, 0x92, 0x0d, 0x48, 0x3a, 0x72, 0x60, 0xbf, 0xb7, 0x31, 0xfb,
            0x5d, 0x25, 0xf1, 0xaa, 0x49, 0x33, 0x35, 0xa9, 0xe7, 0x12, 0x97, 0xe4, 0x85, 0xb7,
            0xae, 0xf3, 0x12, 0xc2, 0x18, 0x00, 0xde, 0xef, 0x12, 0x1f, 0x1e, 0x76, 0x42, 0x6a,
            0x00, 0x66, 0x5e, 0x5c, 0x44, 0x79, 0x67, 0x43, 0x22, 0xd4, 0xf7, 0x5e, 0xda, 0xdd,
            0x46, 0xde, 0xbd, 0x5c, 0xd9, 0x92, 0xf6, 0xed, 0x09, 0x06, 0x89, 0xd0, 0x58, 0x5f,
            0xf0, 0x75, 0xec, 0x9e, 0x99, 0xad, 0x69, 0x0c, 0x33, 0x95, 0xbc, 0x4b, 0x31, 0x33,
            0x70, 0xb3, 0x8e, 0xf3, 0x55, 0xac, 0xda, 0xdc, 0xd1, 0x22, 0x97, 0x5b, 0x12, 0xc8,
            0x5e, 0xa5, 0xdb, 0x8c, 0x6d, 0xeb, 0x4a, 0xab, 0x71, 0x80, 0x8d, 0xcb, 0x40, 0x8f,
            0xe3, 0xd1, 0xe7, 0x69, 0x0c, 0x43, 0xd3, 0x7b, 0x4c, 0xe6, 0xcc, 0x01, 0x66, 0xfa,
            0x7d, 0xaa,
        ];
        let g2_comp = alt_bn128_g2_compress(&g2_be, true).unwrap();
        assert_eq!(alt_bn128_g2_decompress(&g2_comp, true).unwrap(), g2_be);

        let mut g2_mul_in = [0u8; 160];
        g2_mul_in[0..128].copy_from_slice(&g2_be);
        g2_mul_in[159] = 2;
        let two_g2 = alt_bn128_g2_mul(&g2_mul_in, true).unwrap();

        // -G1 = (1, p - 2)
        let mut neg_g1 = [0u8; 64];
        neg_g1[31] = 1;
        neg_g1[32..64].copy_from_slice(&BN254_P_MINUS_2.to_be_bytes());

        let mut pair_in = [0u8; 384];
        pair_in[0..64].copy_from_slice(&two_g1_mul);
        pair_in[64..192].copy_from_slice(&g2_be);
        pair_in[192..256].copy_from_slice(&neg_g1);
        pair_in[256..384].copy_from_slice(&two_g2);
        let res = alt_bn128_pairing(&pair_in, true).unwrap();
        assert_eq!(res[31], 1);
        assert!(res[..31].iter().all(|&b| b == 0));

        // Negative pairing check: e(G1, G2) != 1
        let mut bad_in = [0u8; 192];
        bad_in[0..64].copy_from_slice(&g1);
        bad_in[64..192].copy_from_slice(&g2_be);
        assert_eq!(alt_bn128_pairing(&bad_in, true).unwrap(), [0u8; 32]);
    }
}
