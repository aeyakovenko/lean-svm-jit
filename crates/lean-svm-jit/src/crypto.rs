//! Zero-dependency cryptography & hashing primitives for `lean-svm-jit`:
//! - NIST FIPS 180-4 SHA-256 (used by `sol_sha256` and PDA derivation)
//! - Solana Murmur3-32 syscall hashing (`ebpf::hash_symbol_name`)
//! - Ed25519 curve decompression check (for exact Solana `find_program_address` / `create_program_address`!)
//! - FNV-1a 64-bit digest (for fast Lean↔Rust conformance fingerprints)

/// Murmur3-32 hash matching `solana_sbpf::ebpf::hash_symbol_name` (seed = 0).
pub const fn murmur3_32(data: &[u8]) -> u32 {
    const C1: u32 = 0xcc9e_2d51;
    const C2: u32 = 0x1b87_3593;
    let mut h: u32 = 0;
    let mut i = 0;
    while i + 4 <= data.len() {
        let mut k = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        k = k.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h ^= k;
        h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xe654_6b64);
        i += 4;
    }
    let rem = data.len() - i;
    if rem > 0 {
        let mut k: u32 = 0;
        if rem >= 3 {
            k ^= (data[i + 2] as u32) << 16;
        }
        if rem >= 2 {
            k ^= (data[i + 1] as u32) << 8;
        }
        k ^= data[i] as u32;
        k = k.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h ^= k;
    }
    h ^= data.len() as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// FNV-1a 64-bit digest matching `LeanSvmJit.Conformance.fnv1a64`.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h = (h ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Pure-Rust zero-dependency SHA-256 (NIST FIPS 180-4).
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    #[inline]
    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("sha2") {
                // SAFETY: Runtime feature check confirmed ARMv8 SHA-256 (`sha2`) support.
                unsafe {
                    Self::compress_aarch64_sha2(state, block);
                }
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sha")
                && std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("ssse3")
            {
                // SAFETY: the CPU has the SHA extensions, as just checked.
                unsafe { Self::compress_x86_sha(state, block) };
                return;
            }
        }
        Self::compress_scalar(state, block);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
    unsafe fn compress_x86_sha(state: &mut [u32; 8], block: &[u8; 64]) {
        use core::arch::x86_64::{
            __m128i, _mm_add_epi32, _mm_alignr_epi8, _mm_blend_epi16, _mm_loadu_si128,
            _mm_set_epi64x, _mm_sha256msg1_epu32, _mm_sha256msg2_epu32, _mm_sha256rnds2_epu32,
            _mm_shuffle_epi32, _mm_shuffle_epi8, _mm_storeu_si128,
        };
        // The instructions keep the state as (a, b, e, f) and (c, d, g, h), `a` in the highest word.
        let state_ptr = state.as_mut_ptr() as *mut __m128i;
        let cdab = _mm_shuffle_epi32(_mm_loadu_si128(state_ptr), 0xB1);
        let efgh = _mm_shuffle_epi32(_mm_loadu_si128(state_ptr.add(1)), 0x1B);
        let start_abef = _mm_alignr_epi8(cdab, efgh, 8);
        let start_cdgh = _mm_blend_epi16(efgh, cdab, 0xF0);
        let (mut abef, mut cdgh) = (start_abef, start_cdgh);

        let big_endian = _mm_set_epi64x(0x0c0d0e0f_08090a0b, 0x04050607_00010203);
        let words = block.as_ptr() as *const __m128i;
        // The last 16 words of the message schedule.
        let mut w = [0, 1, 2, 3].map(|i| _mm_shuffle_epi8(_mm_loadu_si128(words.add(i)), big_endian));
        let k = SHA256_K.as_ptr() as *const __m128i;
        for i in 0..16 {
            let now = w[i % 4];
            let wk = _mm_add_epi32(now, _mm_loadu_si128(k.add(i)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(wk, 0x0E));
            if i < 12 {
                let (w1, w2, w3) = (w[(i + 1) % 4], w[(i + 2) % 4], w[(i + 3) % 4]);
                let t = _mm_add_epi32(_mm_sha256msg1_epu32(now, w1), _mm_alignr_epi8(w3, w2, 4));
                w[i % 4] = _mm_sha256msg2_epu32(t, w3);
            }
        }
        abef = _mm_add_epi32(abef, start_abef);
        cdgh = _mm_add_epi32(cdgh, start_cdgh);

        let feba = _mm_shuffle_epi32(abef, 0x1B);
        let dchg = _mm_shuffle_epi32(cdgh, 0xB1);
        _mm_storeu_si128(state_ptr, _mm_blend_epi16(feba, dchg, 0xF0));
        _mm_storeu_si128(state_ptr.add(1), _mm_alignr_epi8(dchg, feba, 8));
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "sha2")]
    unsafe fn compress_aarch64_sha2(state: &mut [u32; 8], block: &[u8; 64]) {
        use core::arch::aarch64::{
            vaddq_u32, vld1q_u32, vld1q_u8, vreinterpretq_u32_u8, vrev32q_u8, vsha256h2q_u32,
            vsha256hq_u32, vsha256su0q_u32, vsha256su1q_u32, vst1q_u32,
        };
        let orig_s0 = vld1q_u32(state.as_ptr());
        let orig_s1 = vld1q_u32(state.as_ptr().add(4));
        let mut s0 = orig_s0;
        let mut s1 = orig_s1;

        let mut m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr())));
        let mut m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(16))));
        let mut m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(32))));
        let mut m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(48))));
        let k_ptr = SHA256_K.as_ptr();

        macro_rules! rounds4 {
            ($r:expr, $m:expr) => {{
                let wk = vaddq_u32($m, vld1q_u32(k_ptr.add($r)));
                let t = s0;
                s0 = vsha256hq_u32(s0, s1, wk);
                s1 = vsha256h2q_u32(s1, t, wk);
            }};
        }

        rounds4!(0, m0);
        m0 = vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3);
        rounds4!(4, m1);
        m1 = vsha256su1q_u32(vsha256su0q_u32(m1, m2), m3, m0);
        rounds4!(8, m2);
        m2 = vsha256su1q_u32(vsha256su0q_u32(m2, m3), m0, m1);
        rounds4!(12, m3);
        m3 = vsha256su1q_u32(vsha256su0q_u32(m3, m0), m1, m2);

        rounds4!(16, m0);
        m0 = vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3);
        rounds4!(20, m1);
        m1 = vsha256su1q_u32(vsha256su0q_u32(m1, m2), m3, m0);
        rounds4!(24, m2);
        m2 = vsha256su1q_u32(vsha256su0q_u32(m2, m3), m0, m1);
        rounds4!(28, m3);
        m3 = vsha256su1q_u32(vsha256su0q_u32(m3, m0), m1, m2);

        rounds4!(32, m0);
        m0 = vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3);
        rounds4!(36, m1);
        m1 = vsha256su1q_u32(vsha256su0q_u32(m1, m2), m3, m0);
        rounds4!(40, m2);
        m2 = vsha256su1q_u32(vsha256su0q_u32(m2, m3), m0, m1);
        rounds4!(44, m3);
        m3 = vsha256su1q_u32(vsha256su0q_u32(m3, m0), m1, m2);

        rounds4!(48, m0);
        rounds4!(52, m1);
        rounds4!(56, m2);
        rounds4!(60, m3);

        s0 = vaddq_u32(s0, orig_s0);
        s1 = vaddq_u32(s1, orig_s1);
        vst1q_u32(state.as_mut_ptr(), s0);
        vst1q_u32(state.as_mut_ptr().add(4), s1);
    }

    fn compress_scalar(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            Self::compress(&mut self.state, &blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.state, &blk);
        let mut out = [0u8; 32];
        for (i, &w) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    pub fn hash_slices(slices: &[&[u8]]) -> [u8; 32] {
        let mut h = Self::new();
        for s in slices {
            h.update(s);
        }
        h.finalize()
    }
}

/// Field element in GF(2^255 - 19), radix 2^51 (5 limbs).
#[derive(Clone, Copy)]
struct Fe([u64; 5]);

const MASK51: u64 = (1u64 << 51) - 1;

// Edwards curve constant d = -121665 / 121666 mod p
const EDWARDS_D: Fe = Fe([
    929955233495203,
    466365720129213,
    1662059464998953,
    2033849074728123,
    1442794654840575,
]);
// 2 * d mod p
const EDWARDS_D2: Fe = Fe([
    1859910466990425,
    932731440258426,
    1072319116312658,
    1815898335770999,
    633789495995903,
]);
// sqrt(-1) mod p
const SQRT_M1: Fe = Fe([
    1718705420411056,
    234908883556509,
    2233514472574048,
    2117202627021982,
    765476049583133,
]);
// 1 / sqrt(-1 - d) mod p (RFC 9496 / curve25519-dalek INVSQRT_A_MINUS_D)
const INVSQRT_A_MINUS_D: Fe = Fe([
    278908739862762,
    821645201101625,
    8113234426968,
    1777959178193151,
    2118520810568447,
]);

/// Ed25519 group order L = 2^252 + 27742317777372353535851937790883648493 (little-endian bytes).
const ED25519_L_LE: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

impl Fe {
    fn from_bytes(b: &[u8; 32]) -> Self {
        let load8 = |off: usize| -> u64 { u64::from_le_bytes(b[off..off + 8].try_into().unwrap()) };
        let l0 = load8(0) & MASK51;
        let l1 = (load8(6) >> 3) & MASK51;
        let l2 = (load8(12) >> 6) & MASK51;
        let l3 = (load8(19) >> 1) & MASK51;
        let l4 = (load8(24) >> 12) & MASK51; // clears top bit (sign bit of y)
        Fe([l0, l1, l2, l3, l4])
    }

    const fn zero() -> Self {
        Fe([0, 0, 0, 0, 0])
    }

    const fn one() -> Self {
        Fe([1, 0, 0, 0, 0])
    }

    #[inline(always)]
    fn reduce(mut a: [u128; 5]) -> Self {
        let c0 = a[0] >> 51;
        a[1] += c0;
        a[0] &= MASK51 as u128;
        let c1 = a[1] >> 51;
        a[2] += c1;
        a[1] &= MASK51 as u128;
        let c2 = a[2] >> 51;
        a[3] += c2;
        a[2] &= MASK51 as u128;
        let c3 = a[3] >> 51;
        a[4] += c3;
        a[3] &= MASK51 as u128;
        let c4 = a[4] >> 51;
        a[0] += c4 * 19;
        a[4] &= MASK51 as u128;
        let c0 = a[0] >> 51;
        a[1] += c0;
        a[0] &= MASK51 as u128;
        Fe([a[0] as u64, a[1] as u64, a[2] as u64, a[3] as u64, a[4] as u64])
    }

    #[inline(always)]
    fn add(self, o: Self) -> Self {
        let mut a0 = self.0[0] + o.0[0];
        let mut a1 = self.0[1] + o.0[1] + (a0 >> 51);
        a0 &= MASK51;
        let mut a2 = self.0[2] + o.0[2] + (a1 >> 51);
        a1 &= MASK51;
        let mut a3 = self.0[3] + o.0[3] + (a2 >> 51);
        a2 &= MASK51;
        let mut a4 = self.0[4] + o.0[4] + (a3 >> 51);
        a3 &= MASK51;
        a0 += (a4 >> 51) * 19;
        a4 &= MASK51;
        a1 += a0 >> 51;
        a0 &= MASK51;
        Fe([a0, a1, a2, a3, a4])
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        // Add 2*p to avoid underflow: 2*p = [2*(2^51 - 19), 2*(2^51 - 1), ...]
        let mut a0 = (self.0[0] + 0x000f_ffff_ffff_ffda) - o.0[0];
        let mut a1 = (self.0[1] + 0x000f_ffff_ffff_fffe) - o.0[1] + (a0 >> 51);
        a0 &= MASK51;
        let mut a2 = (self.0[2] + 0x000f_ffff_ffff_fffe) - o.0[2] + (a1 >> 51);
        a1 &= MASK51;
        let mut a3 = (self.0[3] + 0x000f_ffff_ffff_fffe) - o.0[3] + (a2 >> 51);
        a2 &= MASK51;
        let mut a4 = (self.0[4] + 0x000f_ffff_ffff_fffe) - o.0[4] + (a3 >> 51);
        a3 &= MASK51;
        a0 += (a4 >> 51) * 19;
        a4 &= MASK51;
        a1 += a0 >> 51;
        a0 &= MASK51;
        Fe([a0, a1, a2, a3, a4])
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Fe::zero().sub(self)
    }

    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        let a = self.0;
        let b = o.0;
        let b1_19 = (b[1] as u128) * 19;
        let b2_19 = (b[2] as u128) * 19;
        let b3_19 = (b[3] as u128) * 19;
        let b4_19 = (b[4] as u128) * 19;
        let mut t = [0u128; 5];
        t[0] = (a[0] as u128) * (b[0] as u128)
            + (a[1] as u128) * b4_19
            + (a[2] as u128) * b3_19
            + (a[3] as u128) * b2_19
            + (a[4] as u128) * b1_19;
        t[1] = (a[0] as u128) * (b[1] as u128)
            + (a[1] as u128) * (b[0] as u128)
            + (a[2] as u128) * b4_19
            + (a[3] as u128) * b3_19
            + (a[4] as u128) * b2_19;
        t[2] = (a[0] as u128) * (b[2] as u128)
            + (a[1] as u128) * (b[1] as u128)
            + (a[2] as u128) * (b[0] as u128)
            + (a[3] as u128) * b4_19
            + (a[4] as u128) * b3_19;
        t[3] = (a[0] as u128) * (b[3] as u128)
            + (a[1] as u128) * (b[2] as u128)
            + (a[2] as u128) * (b[1] as u128)
            + (a[3] as u128) * (b[0] as u128)
            + (a[4] as u128) * b4_19;
        t[4] = (a[0] as u128) * (b[4] as u128)
            + (a[1] as u128) * (b[3] as u128)
            + (a[2] as u128) * (b[2] as u128)
            + (a[3] as u128) * (b[1] as u128)
            + (a[4] as u128) * (b[0] as u128);
        Self::reduce(t)
    }

    /// Symmetric radix-2^51 squaring (15 muls instead of 25 — bit-identical to `self.mul(self)`!).
    #[inline(always)]
    fn sq(self) -> Self {
        let a0 = self.0[0] as u128;
        let a1 = self.0[1] as u128;
        let a2 = self.0[2] as u128;
        let a3 = self.0[3] as u128;
        let a4 = self.0[4] as u128;
        let a0_2 = a0 * 2;
        let a1_2 = a1 * 2;
        let a1_38 = a1 * 38;
        let a2_38 = a2 * 38;
        let a3_19 = a3 * 19;
        let a3_38 = a3 * 38;
        let a4_19 = a4 * 19;
        Self::reduce([
            a0 * a0 + a1_38 * a4 + a2_38 * a3,
            a0_2 * a1 + a2_38 * a4 + a3_19 * a3,
            a0_2 * a2 + a1 * a1 + a3_38 * a4,
            a0_2 * a3 + a1_2 * a2 + a4_19 * a4,
            a0_2 * a4 + a1_2 * a3 + a2 * a2,
        ])
    }

    #[inline(always)]
    fn pow2k(mut self, k: u32) -> Self {
        for _ in 0..k {
            self = self.sq();
        }
        self
    }

    /// Compute `(self^(2^250 - 1), self^11)` helper shared by `pow_p58` and `invert`.
    fn pow22501(self) -> (Self, Self) {
        let t0 = self.sq();
        let t1 = t0.pow2k(2).mul(self);
        let t2 = t1.mul(t0); // self^11
        let t3 = t2.sq().mul(t1);
        let t4 = t3.pow2k(5).mul(t3);
        let t5 = t4.pow2k(10).mul(t4);
        let t6 = t5.pow2k(20).mul(t5);
        let t7 = t6.pow2k(10).mul(t4);
        let t8 = t7.pow2k(50).mul(t7);
        let t9 = t8.pow2k(100).mul(t8);
        let t10 = t9.pow2k(50).mul(t7);
        (t10, t2)
    }

    /// Compute `self^((p-5)/8)` = `self^(2^252 - 3)`.
    fn pow_p58(self) -> Self {
        let (t10, _) = self.pow22501();
        t10.pow2k(2).mul(self)
    }

    /// Compute `self^(p - 2)` = `self^(2^255 - 21)` (multiplicative inverse mod p, 0 -> 0).
    fn invert(self) -> Self {
        let (t10, t2) = self.pow22501();
        t10.pow2k(5).mul(t2)
    }

    #[inline(always)]
    fn to_canonical_u64x4(self) -> [u64; 4] {
        let mut h = self.0;
        let c0 = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c0;
        let c1 = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c1;
        let c2 = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c2;
        let c3 = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c3;
        let c4 = h[4] >> 51;
        h[4] &= MASK51;
        h[0] += c4 * 19;
        let c0 = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c0;
        // Subtract p if h >= p
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;
        h[0] += 19 * q;
        let c0 = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c0;
        let c1 = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c1;
        let c2 = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c2;
        let c3 = h[3] >> 51;
        h[3] &= MASK51;
        h[4] = (h[4] + c3) & MASK51;

        [
            h[0] | (h[1] << 51),
            (h[1] >> 13) | (h[2] << 38),
            (h[2] >> 26) | (h[3] << 25),
            (h[3] >> 39) | (h[4] << 12),
        ]
    }

    fn to_canonical_bytes(self) -> [u8; 32] {
        let bits = self.to_canonical_u64x4();
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..i * 8 + 8].copy_from_slice(&bits[i].to_le_bytes());
        }
        out
    }

    fn eq_fe(self, o: Self) -> bool {
        self.to_canonical_bytes() == o.to_canonical_bytes()
    }

    fn is_zero(self) -> bool {
        self.to_canonical_bytes() == [0u8; 32]
    }

    fn is_negative(self) -> bool {
        (self.to_canonical_bytes()[0] & 1) == 1
    }

    /// Exact `curve25519_dalek::FieldElement::sqrt_ratio_i(u, v)`.
    fn sqrt_ratio_i(u: Self, v: Self) -> (bool, Self) {
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let mut r = u.mul(v3).mul(u.mul(v7).pow_p58());
        let check = v.mul(r.sq());
        let i_u = u.mul(SQRT_M1);
        let correct_sign_sqrt = check.eq_fe(u);
        let flipped_sign_sqrt = check.eq_fe(u.neg());
        let flipped_sign_sqrt_i = check.eq_fe(i_u.neg());
        if flipped_sign_sqrt || flipped_sign_sqrt_i {
            r = r.mul(SQRT_M1);
        }
        if r.is_negative() {
            r = r.neg();
        }
        (correct_sign_sqrt || flipped_sign_sqrt, r)
    }
}

/// Extended twisted Edwards point `(X : Y : Z : T)` on Ed25519 (`-x^2 + y^2 = 1 + d x^2 y^2`).
#[derive(Clone, Copy)]
struct EdwardsPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl EdwardsPoint {
    const fn identity() -> Self {
        Self {
            x: Fe::zero(),
            y: Fe::one(),
            z: Fe::one(),
            t: Fe::zero(),
        }
    }

    fn neg(self) -> Self {
        Self {
            x: self.x.neg(),
            y: self.y,
            z: self.z,
            t: self.t.neg(),
        }
    }

    /// Complete unified addition (`add-2008-hwcd-3`, works for all points including doubling/identity).
    fn add(self, o: Self) -> Self {
        let a = self.y.sub(self.x).mul(o.y.sub(o.x));
        let b = self.y.add(self.x).mul(o.y.add(o.x));
        let c = self.t.mul(EDWARDS_D2).mul(o.t);
        let d = self.z.mul(o.z);
        let d = d.add(d);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn sub(self, o: Self) -> Self {
        self.add(o.neg())
    }

    fn is_small_order(self) -> bool {
        let p2 = self.add(self);
        let p4 = p2.add(p2);
        let p8 = p4.add(p4);
        p8.x.is_zero() && p8.y.eq_fe(p8.z)
    }

    fn scalar_mul(self, scalar_le: &[u8; 32]) -> Self {
        let mut acc = Self::identity();
        let mut addend = self;
        for &byte in scalar_le {
            for bit in 0..8 {
                if ((byte >> bit) & 1) != 0 {
                    acc = acc.add(addend);
                }
                addend = addend.add(addend);
            }
        }
        acc
    }

    fn decompress(bytes: &[u8; 32]) -> Option<Self> {
        let y = Fe::from_bytes(bytes);
        let y2 = y.sq();
        let u = y2.sub(Fe::one());
        let v = y2.mul(EDWARDS_D).add(Fe::one());
        let (ok, mut x) = Fe::sqrt_ratio_i(u, v);
        if !ok {
            return None;
        }
        let sign = (bytes[31] >> 7) == 1;
        if sign {
            x = x.neg();
        }
        let t = x.mul(y);
        Some(Self { x, y, z: Fe::one(), t })
    }

    fn compress(self) -> [u8; 32] {
        let z_inv = self.z.invert();
        let x = self.x.mul(z_inv);
        let y = self.y.mul(z_inv);
        let mut out = y.to_canonical_bytes();
        out[31] |= (x.is_negative() as u8) << 7;
        out
    }

    /// RFC 9496 §4.3.1 / `curve25519-dalek` `CompressedRistretto::decompress`.
    fn decompress_ristretto(bytes: &[u8; 32]) -> Option<Self> {
        let s = Fe::from_bytes(bytes);
        // Reject non-canonical encodings (including high bit set) and negative field elements
        if s.to_canonical_bytes() != *bytes || s.is_negative() {
            return None;
        }
        let ss = s.sq();
        let u1 = Fe::one().sub(ss);
        let u2 = Fe::one().add(ss);
        let u2_sqr = u2.sq();
        let v = EDWARDS_D.mul(u1.sq()).neg().sub(u2_sqr);
        let (was_square, invsqrt) = Fe::sqrt_ratio_i(Fe::one(), v.mul(u2_sqr));
        if !was_square {
            return None;
        }
        let den_x = invsqrt.mul(u2);
        let den_y = invsqrt.mul(den_x).mul(v);
        let s2 = s.add(s);
        let mut x = s2.mul(den_x);
        if x.is_negative() {
            x = x.neg();
        }
        let y = u1.mul(den_y);
        let t = x.mul(y);
        if t.is_negative() || y.is_zero() {
            return None;
        }
        Some(Self { x, y, z: Fe::one(), t })
    }

    /// RFC 9496 §4.3.2 / `curve25519-dalek` `RistrettoPoint::compress`.
    fn compress_ristretto(self) -> [u8; 32] {
        let u1 = self.z.add(self.y).mul(self.z.sub(self.y));
        let u2 = self.x.mul(self.y);
        let (_, invsqrt) = Fe::sqrt_ratio_i(Fe::one(), u1.mul(u2.sq()));
        let den1 = invsqrt.mul(u1);
        let den2 = invsqrt.mul(u2);
        let z_inv = den1.mul(den2).mul(self.t);
        let ix0 = self.x.mul(SQRT_M1);
        let iy0 = self.y.mul(SQRT_M1);
        let enchanted_denom = den1.mul(INVSQRT_A_MINUS_D);
        let rotate = self.t.mul(z_inv).is_negative();
        let (x, mut y, den_inv) = if rotate {
            (iy0, ix0, enchanted_denom)
        } else {
            (self.x, self.y, den2)
        };
        if x.mul(z_inv).is_negative() {
            y = y.neg();
        }
        let mut s = den_inv.mul(self.z.sub(y));
        if s.is_negative() {
            s = s.neg();
        }
        s.to_canonical_bytes()
    }
}

/// Check if a 32-byte little-endian scalar is strictly canonical (`< L`, matching `Scalar::from_canonical_bytes`).
fn is_canonical_ed25519_scalar(s: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if s[i] < ED25519_L_LE[i] {
            return true;
        }
        if s[i] > ED25519_L_LE[i] {
            return false;
        }
    }
    false // equal to L -> not canonical
}

/// Fast binary Jacobi symbol `(a | p)` for `0 < a < p` where `p = 2^255 - 19` is prime.
/// Zero multiplications — ~6x faster than `pow_p58` and mathematically identical to Legendre `(a/p)`!
#[inline]
fn jacobi_mod_ed25519_p(mut a: [u64; 4]) -> bool {
    // p = 2^255 - 19
    let mut n: [u64; 4] = [
        0xffff_ffff_ffff_ffed,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0x7fff_ffff_ffff_ffff,
    ];
    let mut neg = false;

    loop {
        // 1. Strip all trailing zeros from `a`
        let tz = if a[0] != 0 {
            a[0].trailing_zeros()
        } else if a[1] != 0 {
            64 + a[1].trailing_zeros()
        } else if a[2] != 0 {
            128 + a[2].trailing_zeros()
        } else {
            192 + a[3].trailing_zeros()
        };
        if tz > 0 {
            if (tz & 1) != 0 {
                let n8 = n[0] & 7;
                if n8 == 3 || n8 == 5 {
                    neg = !neg;
                }
            }
            let word_sh = (tz / 64) as usize;
            let bit_sh = tz & 63;
            if word_sh > 0 {
                let mut tmp = [0u64; 4];
                let mut i = 0;
                while i + word_sh < 4 {
                    tmp[i] = a[i + word_sh];
                    i += 1;
                }
                a = tmp;
            }
            if bit_sh > 0 {
                let rsh = bit_sh;
                let lsh = 64 - bit_sh;
                a[0] = (a[0] >> rsh) | (a[1] << lsh);
                a[1] = (a[1] >> rsh) | (a[2] << lsh);
                a[2] = (a[2] >> rsh) | (a[3] << lsh);
                a[3] >>= rsh;
            }
        }

        // 2. If a == 1, done!
        if (a[0] ^ 1) | a[1] | a[2] | a[3] == 0 {
            return !neg;
        }

        // 3. Compare a vs n; if a < n, swap and apply quadratic reciprocity
        let a_lt_n = if a[3] != n[3] {
            a[3] < n[3]
        } else if a[2] != n[2] {
            a[2] < n[2]
        } else if a[1] != n[1] {
            a[1] < n[1]
        } else {
            a[0] < n[0]
        };
        if a_lt_n {
            if (a[0] & n[0] & 3) == 3 {
                neg = !neg;
            }
            core::mem::swap(&mut a, &mut n);
        }

        // 4. Both a and n are odd with a >= n; subtract `a -= n` (result is even!)
        let (d0, b0) = a[0].overflowing_sub(n[0]);
        let (d1, b1a) = a[1].overflowing_sub(n[1]);
        let (d1, b1b) = d1.overflowing_sub(b0 as u64);
        let b1 = b1a | b1b;
        let (d2, b2a) = a[2].overflowing_sub(n[2]);
        let (d2, b2b) = d2.overflowing_sub(b1 as u64);
        let b2 = b2a | b2b;
        let d3 = a[3].wrapping_sub(n[3]).wrapping_sub(b2 as u64);
        a = [d0, d1, d2, d3];
        if (a[0] | a[1] | a[2] | a[3]) == 0 {
            return false;
        }
    }
}

/// Exact Ed25519 GF(2^255 - 19) on-curve check for Solana PDA derivation (`bytes_are_curve_point`)
/// and `sol_curve_validate_point(CURVE25519_EDWARDS)`.
///
/// Since `p = 2^255 - 19` is prime and `-1/d` is a non-square mod `p`, `v = d*y^2 + 1 != 0 (mod p)`
/// for all `y`. Thus `x^2 = u/v` has a solution in GF(p) iff `u == 0 (mod p)` or `(u*v | p) == +1`.
#[inline]
pub fn is_on_ed25519_curve(bytes: &[u8; 32]) -> bool {
    let y = Fe::from_bytes(bytes);
    let y2 = y.sq();
    let u = y2.sub(Fe::one());
    let v = y2.mul(EDWARDS_D).add(Fe::one());
    let uv = u.mul(v).to_canonical_u64x4();
    if (uv[0] | uv[1] | uv[2] | uv[3]) == 0 {
        return true;
    }
    jacobi_mod_ed25519_p(uv)
}

pub fn edwards25519_add(left: &[u8; 32], right: &[u8; 32]) -> Option<[u8; 32]> {
    let p = EdwardsPoint::decompress(left)?;
    let q = EdwardsPoint::decompress(right)?;
    Some(p.add(q).compress())
}

pub fn edwards25519_sub(left: &[u8; 32], right: &[u8; 32]) -> Option<[u8; 32]> {
    let p = EdwardsPoint::decompress(left)?;
    let q = EdwardsPoint::decompress(right)?;
    Some(p.sub(q).compress())
}

pub fn edwards25519_mul(scalar: &[u8; 32], point: &[u8; 32]) -> Option<[u8; 32]> {
    if !is_canonical_ed25519_scalar(scalar) {
        return None;
    }
    let p = EdwardsPoint::decompress(point)?;
    Some(p.scalar_mul(scalar).compress())
}

pub fn ristretto255_validate(bytes: &[u8; 32]) -> bool {
    EdwardsPoint::decompress_ristretto(bytes).is_some()
}

pub fn ristretto255_add(left: &[u8; 32], right: &[u8; 32]) -> Option<[u8; 32]> {
    let p = EdwardsPoint::decompress_ristretto(left)?;
    let q = EdwardsPoint::decompress_ristretto(right)?;
    Some(p.add(q).compress_ristretto())
}

pub fn ristretto255_sub(left: &[u8; 32], right: &[u8; 32]) -> Option<[u8; 32]> {
    let p = EdwardsPoint::decompress_ristretto(left)?;
    let q = EdwardsPoint::decompress_ristretto(right)?;
    Some(p.sub(q).compress_ristretto())
}

pub fn ristretto255_mul(scalar: &[u8; 32], point: &[u8; 32]) -> Option<[u8; 32]> {
    if !is_canonical_ed25519_scalar(scalar) {
        return None;
    }
    let p = EdwardsPoint::decompress_ristretto(point)?;
    Some(p.scalar_mul(scalar).compress_ristretto())
}

pub fn edwards25519_multiscalar_mul(scalars: &[[u8; 32]], points: &[[u8; 32]]) -> Option<[u8; 32]> {
    if scalars.len() != points.len() || scalars.len() > 512 {
        return None;
    }
    let mut acc = EdwardsPoint::identity();
    for (s, pt_bytes) in scalars.iter().zip(points.iter()) {
        if !is_canonical_ed25519_scalar(s) {
            return None;
        }
        let p = EdwardsPoint::decompress(pt_bytes)?;
        acc = acc.add(p.scalar_mul(s));
    }
    Some(acc.compress())
}

pub fn ristretto255_multiscalar_mul(scalars: &[[u8; 32]], points: &[[u8; 32]]) -> Option<[u8; 32]> {
    if scalars.len() != points.len() || scalars.len() > 512 {
        return None;
    }
    let mut acc = EdwardsPoint::identity();
    for (s, pt_bytes) in scalars.iter().zip(points.iter()) {
        if !is_canonical_ed25519_scalar(s) {
            return None;
        }
        let p = EdwardsPoint::decompress_ristretto(pt_bytes)?;
        acc = acc.add(p.scalar_mul(s));
    }
    Some(acc.compress_ristretto())
}

/// Pure-Rust zero-dependency SHA-512 (FIPS 180-4) for Ed25519 signature verification.
pub struct Sha512 {
    state: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_len: u128,
}

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

impl Sha512 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
                0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
            ],
            buf: [0u8; 128],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u64; 8], block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA512_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u128;
        if self.buf_len > 0 {
            let take = (128 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 128 {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 128 {
            let blk: [u8; 128] = data[..128].try_into().unwrap();
            Self::compress(&mut self.state, &blk);
            data = &data[128..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 64] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 112 {
            self.buf[self.buf_len..128].fill(0);
            let blk = self.buf;
            Self::compress(&mut self.state, &blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..112].fill(0);
        self.buf[112..128].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.state, &blk);
        let mut out = [0u8; 64];
        for (i, &w) in self.state.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    pub fn hash_slices(slices: &[&[u8]]) -> [u8; 64] {
        let mut h = Self::new();
        for s in slices {
            h.update(s);
        }
        h.finalize()
    }
}

/// Reduce a 512-bit little-endian integer modulo Ed25519 group order `L`.
fn ed25519_scalar_reduce_512(input: &[u8; 64]) -> [u8; 32] {
    // Bit-by-bit modular reduction (`rem = (rem * 2 + bit) mod L`), 512 steps, zero allocations, 100% exact.
    let l = [
        u64::from_le_bytes(ED25519_L_LE[0..8].try_into().unwrap()),
        u64::from_le_bytes(ED25519_L_LE[8..16].try_into().unwrap()),
        u64::from_le_bytes(ED25519_L_LE[16..24].try_into().unwrap()),
        u64::from_le_bytes(ED25519_L_LE[24..32].try_into().unwrap()),
    ];
    let mut rem = [0u64; 4];
    for byte_idx in (0..64).rev() {
        let byte = input[byte_idx];
        for bit_idx in (0..8).rev() {
            let bit = ((byte >> bit_idx) & 1) as u64;
            let mut carry = bit;
            for limb in &mut rem {
                let next_carry = *limb >> 63;
                *limb = (*limb << 1) | carry;
                carry = next_carry;
            }
            let ge = carry != 0
                || rem[3] > l[3]
                || (rem[3] == l[3]
                    && (rem[2] > l[2]
                        || (rem[2] == l[2]
                            && (rem[1] > l[1] || (rem[1] == l[1] && rem[0] >= l[0])))));
            if ge {
                let mut borrow = 0u64;
                for i in 0..4 {
                    let (d1, b1) = rem[i].overflowing_sub(l[i]);
                    let (d2, b2) = d1.overflowing_sub(borrow);
                    rem[i] = d2;
                    borrow = (b1 || b2) as u64;
                }
            }
        }
    }
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&rem[i].to_le_bytes());
    }
    out
}

const ED25519_BASEPOINT_COMPRESSED: [u8; 32] = [
    0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
];

/// Pure-Rust zero-dependency Ed25519 signature verification (RFC 8032 / Solana `Ed25519SigVerify`).
pub fn ed25519_verify(pubkey: &[u8; 32], signature: &[u8; 64], message: &[u8]) -> bool {
    let r_bytes: [u8; 32] = signature[0..32].try_into().unwrap();
    let s_bytes: [u8; 32] = signature[32..64].try_into().unwrap();
    if !is_canonical_ed25519_scalar(&s_bytes) {
        return false;
    }
    let Some(a_pt) = EdwardsPoint::decompress(pubkey) else {
        return false;
    };
    if a_pt.is_small_order() {
        return false;
    }
    let Some(base) = EdwardsPoint::decompress(&ED25519_BASEPOINT_COMPRESSED) else {
        return false;
    };
    let h = Sha512::hash_slices(&[&r_bytes, pubkey, message]);
    let k = ed25519_scalar_reduce_512(&h);
    // Compute R' = [s]B - [k]A and enforce canonical R encoding + non-small-order (Agave SIMD-0152)
    let expected_r = base.scalar_mul(&s_bytes).sub(a_pt.scalar_mul(&k));
    if expected_r.is_small_order() {
        return false;
    }
    expected_r.compress() == r_bytes
}

/// Solana `create_program_address`: returns `Some(pda)` iff the SHA-256 hash is NOT on Ed25519 curve.
pub fn create_program_address(seeds: &[&[u8]], program_id: &[u8; 32]) -> Option<[u8; 32]> {
    if seeds.len() > 16 {
        return None;
    }
    let mut h = Sha256::new();
    for s in seeds {
        if s.len() > 32 {
            return None;
        }
        h.update(s);
    }
    h.update(program_id);
    h.update(b"ProgramDerivedAddress");
    let candidate = h.finalize();
    if is_on_ed25519_curve(&candidate) {
        None
    } else {
        Some(candidate)
    }
}

/// Solana `find_program_address`: searches bump from `255` down to `0` using a pre-hashed
/// `Sha256` prefix state (zero heap allocations, zero redundant seed compression per bump).
pub fn find_program_address(seeds: &[&[u8]], program_id: &[u8; 32]) -> Option<([u8; 32], u8)> {
    if seeds.len() >= 16 {
        return None;
    }
    let mut prefix = Sha256::new();
    for s in seeds {
        if s.len() > 32 {
            return None;
        }
        prefix.update(s);
    }
    for bump in (0u8..=255).rev() {
        let mut h = prefix.clone();
        h.update(&[bump]);
        h.update(program_id);
        h.update(b"ProgramDerivedAddress");
        let candidate = h.finalize();
        if !is_on_ed25519_curve(&candidate) {
            return Some((candidate, bump));
        }
    }
    None
}

/// Pure-Rust zero-dependency Keccak-256 (Ethereum / Solana `sol_keccak256`, 0x01 padding).
pub struct Keccak256 {
    state: [u64; 25],
    buf: [u8; 136],
    buf_len: usize,
}

const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001, 0x0000_0000_0000_8082, 0x8000_0000_0000_808a, 0x8000_0000_8000_8000,
    0x0000_0000_0000_808b, 0x0000_0000_8000_0001, 0x8000_0000_8000_8081, 0x8000_0000_0000_8009,
    0x0000_0000_0000_008a, 0x0000_0000_0000_0088, 0x0000_0000_8000_8009, 0x0000_0000_8000_000a,
    0x0000_0000_8000_808b, 0x8000_0000_0000_008b, 0x8000_0000_0000_8089, 0x8000_0000_0000_8003,
    0x8000_0000_0000_8002, 0x8000_0000_0000_0080, 0x0000_0000_0000_800a, 0x8000_0000_8000_000a,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8080, 0x0000_0000_8000_0001, 0x8000_0000_8000_8008,
];

const KECCAK_ROT: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

const KECCAK_PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

impl Default for Keccak256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Keccak256 {
    pub fn new() -> Self {
        Self {
            state: [0u64; 25],
            buf: [0u8; 136],
            buf_len: 0,
        }
    }

    fn keccak_f(a: &mut [u64; 25]) {
        for &rc in &KECCAK_RC {
            let mut c = [0u64; 5];
            for x in 0..5 {
                c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
            }
            for x in 0..5 {
                let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
                for y in (0..25).step_by(5) {
                    a[x + y] ^= d;
                }
            }
            let mut cur = a[1];
            for i in 0..24 {
                let j = KECCAK_PI[i];
                let next = a[j];
                a[j] = cur.rotate_left(KECCAK_ROT[i]);
                cur = next;
            }
            for y in (0..25).step_by(5) {
                let t = [a[y], a[y + 1], a[y + 2], a[y + 3], a[y + 4]];
                for x in 0..5 {
                    a[y + x] = t[x] ^ ((!t[(x + 1) % 5]) & t[(x + 2) % 5]);
                }
            }
            a[0] ^= rc;
        }
    }

    fn absorb_block(&mut self, block: &[u8; 136]) {
        for i in 0..17 {
            let w = u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
            self.state[i] ^= w;
        }
        Self::keccak_f(&mut self.state);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        if self.buf_len > 0 {
            let take = (136 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 136 {
                let blk = self.buf;
                self.absorb_block(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 136 {
            let blk: [u8; 136] = data[..136].try_into().unwrap();
            self.absorb_block(&blk);
            data = &data[136..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let mut pad = [0u8; 136];
        pad[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
        pad[self.buf_len] ^= 0x01;
        pad[135] ^= 0x80;
        self.absorb_block(&pad);
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..i * 8 + 8].copy_from_slice(&self.state[i].to_le_bytes());
        }
        out
    }
}

// ============================================================================
// Pure-Rust zero-dependency secp256k1 ECDSA public key recovery (`sol_secp256k1_recover`)
// ============================================================================

mod secp256k1_impl {
    /// Field prime p = 2^256 - 2^32 - 977 (little-endian 64-bit limbs).
    const P: [u64; 4] = [
        0xFFFF_FFFE_FFFF_FC2F,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    /// 2^256 - p = 2^32 + 977 = 0x1_0000_03D1.
    const P_K: u128 = 0x1_0000_03D1;
    /// (p + 1) / 4 for square root mod p (since p ≡ 3 mod 4).
    const P_PLUS_1_DIV_4: [u64; 4] = [
        0xFFFF_FFFF_BFFF_FF0C,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0x3FFF_FFFF_FFFF_FFFF,
    ];
    /// p - 2 for Fermat inversion mod p.
    const P_MINUS_2: [u64; 4] = [
        0xFFFF_FFFE_FFFF_FC2D,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    /// Curve order n (little-endian 64-bit limbs).
    const N: [u64; 4] = [
        0xBFD2_5E8C_D036_4141,
        0xBAAE_DCE6_AF48_A03B,
        0xFFFF_FFFF_FFFF_FFFE,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    /// n - 2 for Fermat inversion mod n.
    const N_MINUS_2: [u64; 4] = [
        0xBFD2_5E8C_D036_413F,
        0xBAAE_DCE6_AF48_A03B,
        0xFFFF_FFFF_FFFF_FFFE,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    const GX: [u64; 4] = [
        0x59F2_815B_16F8_1798,
        0x029B_FCDB_2DCE_28D9,
        0x55A0_6295_CE87_0B07,
        0x79BE_667E_F9DC_BBAC,
    ];
    const GY: [u64; 4] = [
        0x9C47_D08F_FB10_D4B8,
        0xFD17_B448_A685_5419,
        0x5DA4_FBFC_0E11_08A8,
        0x483A_DA77_26A3_C465,
    ];

    #[inline]
    fn from_be_bytes(b: &[u8; 32]) -> [u64; 4] {
        [
            u64::from_be_bytes(b[24..32].try_into().unwrap()),
            u64::from_be_bytes(b[16..24].try_into().unwrap()),
            u64::from_be_bytes(b[8..16].try_into().unwrap()),
            u64::from_be_bytes(b[0..8].try_into().unwrap()),
        ]
    }

    #[inline]
    fn to_be_bytes(a: [u64; 4]) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&a[3].to_be_bytes());
        out[8..16].copy_from_slice(&a[2].to_be_bytes());
        out[16..24].copy_from_slice(&a[1].to_be_bytes());
        out[24..32].copy_from_slice(&a[0].to_be_bytes());
        out
    }

    #[inline]
    fn is_zero(a: &[u64; 4]) -> bool {
        (a[0] | a[1] | a[2] | a[3]) == 0
    }

    #[inline]
    fn gte(a: &[u64; 4], b: &[u64; 4]) -> bool {
        for i in (0..4).rev() {
            if a[i] > b[i] {
                return true;
            }
            if a[i] < b[i] {
                return false;
            }
        }
        true
    }

    #[inline]
    fn add_raw(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
        let mut out = [0u64; 4];
        let mut c = 0u128;
        for i in 0..4 {
            let s = (a[i] as u128) + (b[i] as u128) + c;
            out[i] = s as u64;
            c = s >> 64;
        }
        (out, c != 0)
    }

    #[inline]
    fn sub_raw(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
        let mut out = [0u64; 4];
        let mut borrow = 0i128;
        for i in 0..4 {
            let d = (a[i] as i128) - (b[i] as i128) - borrow;
            if d < 0 {
                out[i] = (d + (1i128 << 64)) as u64;
                borrow = 1;
            } else {
                out[i] = d as u64;
                borrow = 0;
            }
        }
        (out, borrow != 0)
    }

    // --- Field arithmetic mod P ---
    #[inline]
    fn fp_add(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        let (s, c) = add_raw(&a, &b);
        if c || gte(&s, &P) {
            sub_raw(&s, &P).0
        } else {
            s
        }
    }

    #[inline]
    fn fp_sub(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        let (d, borrow) = sub_raw(&a, &b);
        if borrow {
            add_raw(&d, &P).0
        } else {
            d
        }
    }

    #[inline]
    fn fp_neg(a: [u64; 4]) -> [u64; 4] {
        if is_zero(&a) {
            a
        } else {
            sub_raw(&P, &a).0
        }
    }

    #[inline]
    fn fp_mul(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        let mut t = [0u64; 8];
        for i in 0..4 {
            let mut c = 0u128;
            for j in 0..4 {
                let prod = (a[i] as u128) * (b[j] as u128) + (t[i + j] as u128) + c;
                t[i + j] = prod as u64;
                c = prod >> 64;
            }
            t[i + 4] = c as u64;
        }
        // Reduce: t[0..4] + t[4..8] * P_K
        let mut r = [0u64; 4];
        let mut c = 0u128;
        for i in 0..4 {
            let s = (t[i] as u128) + (t[i + 4] as u128) * P_K + c;
            r[i] = s as u64;
            c = s >> 64;
        }
        // Fold remaining carry c * P_K
        if c != 0 {
            let ck = c * P_K;
            let s0 = (r[0] as u128) + (ck as u64 as u128);
            r[0] = s0 as u64;
            let s1 = (r[1] as u128) + (ck >> 64) + (s0 >> 64);
            r[1] = s1 as u64;
            let s2 = (r[2] as u128) + (s1 >> 64);
            r[2] = s2 as u64;
            let s3 = (r[3] as u128) + (s2 >> 64);
            r[3] = s3 as u64;
            if (s3 >> 64) != 0 {
                // Overflowed 2^256 again -> add P_K (cannot overflow again since r < P_K)
                let (r2, _) = add_raw(&r, &[P_K as u64, 0, 0, 0]);
                r = r2;
            }
        }
        if gte(&r, &P) {
            sub_raw(&r, &P).0
        } else {
            r
        }
    }

    #[inline]
    fn fp_sq(a: [u64; 4]) -> [u64; 4] {
        fp_mul(a, a)
    }

    fn fp_pow(mut base: [u64; 4], exp: [u64; 4]) -> [u64; 4] {
        let mut res = [1u64, 0, 0, 0];
        for limb in exp {
            for bit in 0..64 {
                if ((limb >> bit) & 1) != 0 {
                    res = fp_mul(res, base);
                }
                base = fp_sq(base);
            }
        }
        res
    }

    // --- Scalar arithmetic mod N ---
    #[inline]
    fn fn_add(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        let (s, c) = add_raw(&a, &b);
        if c || gte(&s, &N) {
            sub_raw(&s, &N).0
        } else {
            s
        }
    }

    #[inline]
    fn fn_neg(a: [u64; 4]) -> [u64; 4] {
        if is_zero(&a) {
            a
        } else {
            sub_raw(&N, &a).0
        }
    }

    fn fn_mul(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        let mut acc = [0u64; 4];
        for limb in (0..4).rev() {
            for bit in (0..64).rev() {
                acc = fn_add(acc, acc);
                if ((b[limb] >> bit) & 1) != 0 {
                    acc = fn_add(acc, a);
                }
            }
        }
        acc
    }

    fn fn_inv(mut base: [u64; 4]) -> [u64; 4] {
        let mut res = [1u64, 0, 0, 0];
        for limb in N_MINUS_2 {
            for bit in 0..64 {
                if ((limb >> bit) & 1) != 0 {
                    res = fn_mul(res, base);
                }
                base = fn_mul(base, base);
            }
        }
        res
    }

    // --- Jacobian point arithmetic on y^2 = x^3 + 7 ---
    #[derive(Clone, Copy)]
    struct JacPoint {
        x: [u64; 4],
        y: [u64; 4],
        z: [u64; 4],
        inf: bool,
    }

    impl JacPoint {
        const fn infinity() -> Self {
            Self {
                x: [0; 4],
                y: [1, 0, 0, 0],
                z: [0; 4],
                inf: true,
            }
        }

        const fn from_affine(x: [u64; 4], y: [u64; 4]) -> Self {
            Self {
                x,
                y,
                z: [1, 0, 0, 0],
                inf: false,
            }
        }

        fn double(self) -> Self {
            if self.inf || is_zero(&self.y) {
                return Self::infinity();
            }
            let y2 = fp_sq(self.y);
            let y4 = fp_sq(y2);
            let s = fp_add(fp_add(fp_mul(self.x, y2), fp_mul(self.x, y2)), fp_add(fp_mul(self.x, y2), fp_mul(self.x, y2)));
            let x2 = fp_sq(self.x);
            let m = fp_add(fp_add(x2, x2), x2); // 3 * X^2 (since a = 0)
            let x3 = fp_sub(fp_sq(m), fp_add(s, s));
            let y4_2 = fp_add(y4, y4);
            let y4_4 = fp_add(y4_2, y4_2);
            let y4_8 = fp_add(y4_4, y4_4);
            let y3 = fp_sub(fp_mul(m, fp_sub(s, x3)), y4_8);
            let z3 = fp_add(fp_mul(self.y, self.z), fp_mul(self.y, self.z));
            Self { x: x3, y: y3, z: z3, inf: false }
        }

        fn add(self, o: Self) -> Self {
            if self.inf {
                return o;
            }
            if o.inf {
                return self;
            }
            let z1z1 = fp_sq(self.z);
            let z2z2 = fp_sq(o.z);
            let u1 = fp_mul(self.x, z2z2);
            let u2 = fp_mul(o.x, z1z1);
            let s1 = fp_mul(self.y, fp_mul(o.z, z2z2));
            let s2 = fp_mul(o.y, fp_mul(self.z, z1z1));
            if u1 == u2 {
                return if s1 == s2 {
                    self.double()
                } else {
                    Self::infinity()
                };
            }
            let h = fp_sub(u2, u1);
            let r = fp_sub(s2, s1);
            let hh = fp_sq(h);
            let hhh = fp_mul(h, hh);
            let v = fp_mul(u1, hh);
            let x3 = fp_sub(fp_sub(fp_sq(r), hhh), fp_add(v, v));
            let y3 = fp_sub(fp_mul(r, fp_sub(v, x3)), fp_mul(s1, hhh));
            let z3 = fp_mul(fp_mul(self.z, o.z), h);
            Self { x: x3, y: y3, z: z3, inf: false }
        }

        /// Simultaneous double-scalar multiplication `u1 * G + u2 * R` (Shamir's trick).
        fn mul_sum(u1: [u64; 4], g: Self, u2: [u64; 4], r: Self) -> Self {
            let gr = g.add(r);
            let mut acc = Self::infinity();
            for limb in (0..4).rev() {
                for bit in (0..64).rev() {
                    acc = acc.double();
                    let b1 = ((u1[limb] >> bit) & 1) != 0;
                    let b2 = ((u2[limb] >> bit) & 1) != 0;
                    match (b1, b2) {
                        (true, true) => acc = acc.add(gr),
                        (true, false) => acc = acc.add(g),
                        (false, true) => acc = acc.add(r),
                        (false, false) => {}
                    }
                }
            }
            acc
        }

        fn to_affine(self) -> Option<([u64; 4], [u64; 4])> {
            if self.inf || is_zero(&self.z) {
                return None;
            }
            let z_inv = fp_pow(self.z, P_MINUS_2);
            let z_inv2 = fp_sq(z_inv);
            let z_inv3 = fp_mul(z_inv2, z_inv);
            Some((fp_mul(self.x, z_inv2), fp_mul(self.y, z_inv3)))
        }
    }

    pub fn recover(hash: &[u8; 32], recovery_id: u64, sig: &[u8; 64]) -> Result<[u8; 64], u64> {
        if recovery_id > 3 {
            return Err(2); // InvalidRecoveryId
        }
        let recid = recovery_id as u8;
        let r = from_be_bytes(sig[0..32].try_into().unwrap());
        let s = from_be_bytes(sig[32..64].try_into().unwrap());
        if is_zero(&r) || gte(&r, &N) || is_zero(&s) || gte(&s, &N) {
            return Err(3); // InvalidSignature
        }

        let x = if recid >= 2 {
            let (xn, overflow) = add_raw(&r, &N);
            if overflow || gte(&xn, &P) {
                return Err(3);
            }
            xn
        } else {
            // Since r < N < P, x is already < P
            r
        };

        // Compute y^2 = x^3 + 7 mod p
        let x3 = fp_mul(fp_sq(x), x);
        let y2 = fp_add(x3, [7, 0, 0, 0]);
        let cand = fp_pow(y2, P_PLUS_1_DIV_4);
        if fp_sq(cand) != y2 {
            return Err(3); // x not on curve
        }
        let y = if ((cand[0] & 1) as u8) != (recid & 1) {
            fp_neg(cand)
        } else {
            cand
        };

        let mut z = from_be_bytes(hash);
        if gte(&z, &N) {
            z = sub_raw(&z, &N).0;
        }
        let r_inv = fn_inv(r);
        let u1 = fn_mul(fn_neg(z), r_inv);
        let u2 = fn_mul(s, r_inv);

        let g_pt = JacPoint::from_affine(GX, GY);
        let r_pt = JacPoint::from_affine(x, y);
        let q = JacPoint::mul_sum(u1, g_pt, u2, r_pt);
        let Some((qx, qy)) = q.to_affine() else {
            return Err(3);
        };
        let mut out = [0u8; 64];
        out[0..32].copy_from_slice(&to_be_bytes(qx));
        out[32..64].copy_from_slice(&to_be_bytes(qy));
        Ok(out)
    }
}

/// Exact Solana `sol_secp256k1_recover`: returns 64-byte uncompressed pubkey (`x || y` big-endian)
/// or Solana `Secp256k1RecoverError` (`2` = InvalidRecoveryId, `3` = InvalidSignature).
pub fn secp256k1_recover(
    hash: &[u8; 32],
    recovery_id: u64,
    signature: &[u8; 64],
) -> Result<[u8; 64], u64> {
    secp256k1_impl::recover(hash, recovery_id, signature)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_hw_matches_scalar() {
        let mut s_hw = [
            0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
        ];
        let mut s_sc = s_hw;
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..500 {
            let mut blk = [0u8; 64];
            for chunk in blk.chunks_exact_mut(8) {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                chunk.copy_from_slice(&x.to_le_bytes());
            }
            Sha256::compress(&mut s_hw, &blk);
            Sha256::compress_scalar(&mut s_sc, &blk);
            assert_eq!(s_hw, s_sc);
        }
        // NIST "abc" vector
        let h = Sha256::hash_slices(&[b"abc"]);
        assert_eq!(
            h,
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d,
                0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10,
                0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }

    #[test]
    fn test_ed25519_jacobi_matches_sqrt_ratio_20k() {
        let edge_cases: [[u8; 32]; 10] = [
            [0u8; 32],
            {
                let mut b = [0u8; 32];
                b[0] = 1;
                b
            },
            {
                let mut b = [0u8; 32];
                b[0] = 1;
                b[31] = 0x80;
                b
            },
            {
                let mut b = [0xffu8; 32];
                b[0] = 0xec; // p - 1
                b[31] = 0x7f;
                b
            },
            {
                let mut b = [0xffu8; 32];
                b[0] = 0xed; // p
                b[31] = 0x7f;
                b
            },
            {
                let mut b = [0xffu8; 32];
                b[0] = 0xee; // p + 1
                b[31] = 0x7f;
                b
            },
            [0xffu8; 32],
            {
                let mut b = [0xffu8; 32];
                b[31] = 0x7f;
                b
            },
            {
                let mut b = [0u8; 32];
                b[31] = 0x80;
                b
            },
            {
                let mut b = [0u8; 32];
                b[0] = 2;
                b
            },
        ];
        for b in edge_cases {
            let fast = is_on_ed25519_curve(&b);
            let ref_ok = EdwardsPoint::decompress(&b).is_some();
            assert_eq!(fast, ref_ok, "edge case mismatch for {b:02x?}");
        }
        let mut x = 0x1234_5678_9abc_def0u64;
        let mut on_cnt = 0usize;
        for i in 0..20_000 {
            let mut b = [0u8; 32];
            for chunk in b.chunks_exact_mut(8) {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                chunk.copy_from_slice(&x.to_le_bytes());
            }
            let fast = is_on_ed25519_curve(&b);
            let ref_ok = EdwardsPoint::decompress(&b).is_some();
            assert_eq!(fast, ref_ok, "mismatch at iter {i}");
            if fast {
                on_cnt += 1;
            }
        }
        assert!(on_cnt > 9000 && on_cnt < 11000, "unexpected on-curve ratio: {on_cnt}/20000");
    }

    #[test]
    fn test_ed25519_verify_rejects_non_canonical_r_with_prime_order_pubkey() {
        // Use prime-order basepoint A = B, non-canonical R = -0 or y = p + 1 (both decode to identity),
        // and s = H(R || A || msg) mod L so `[s]B == (0,1) + [k]B` algebraically!
        // Only canonical R encoding check (`expected_r.compress() == r_bytes`) + small-order R check
        // catches this forgery.
        let a_bytes = ED25519_BASEPOINT_COMPRESSED;
        let msg = b"prime-order-noncanon-r";
        let mut r_neg_zero = [0u8; 32];
        r_neg_zero[0] = 1;
        r_neg_zero[31] = 0x80;
        let mut r_ge_p = [0xFFu8; 32];
        r_ge_p[0] = 0xEE; // p + 1 = 2^255 - 18
        r_ge_p[31] = 0x7F;
        let mut r_canon_id = [0u8; 32];
        r_canon_id[0] = 1;

        for r_bytes in [r_neg_zero, r_ge_p, r_canon_id] {
            let h = Sha512::hash_slices(&[&r_bytes, &a_bytes, msg]);
            let s_bytes = ed25519_scalar_reduce_512(&h);
            let mut sig = [0u8; 64];
            sig[0..32].copy_from_slice(&r_bytes);
            sig[32..64].copy_from_slice(&s_bytes);
            assert!(
                !ed25519_verify(&a_bytes, &sig, msg),
                "must reject non-canonical/small-order R={r_bytes:02x?}"
            );
        }
    }
}
