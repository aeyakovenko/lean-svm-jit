//! What the `alt_bn128` operations make of each encoding of a point, compared with `solana-bn254`, which Agave uses.
//! The top two bits of an encoding are flags there, and each operation has its own checks.

use lean_svm_jit::crypto_ext as ours;
use solana_bn254::{compression::prelude as packed, prelude as plain};

type Op = fn(&[u8]) -> Option<Vec<u8>>;

/// Ours and theirs, big-endian and little-endian: points to encode, whether the encoding is compressed, and the bytes
/// behind the last point.
macro_rules! op {
    ($ours:ident, $module:ident, $be:ident, $le:ident) => {
        [
            ((|i| ours::$ours(i, true).map(|o| o.to_vec())) as Op, (|i| $module::$be(i.try_into().unwrap()).ok().map(|o| o.to_vec())) as Op),
            (|i| ours::$ours(i, false).map(|o| o.to_vec()), |i| $module::$le(i.try_into().unwrap()).ok().map(|o| o.to_vec())),
        ]
    };
}

/// Each way to write a point: the coordinates as little-endian numbers, `[x, y]` or `[x0, x1, y0, y1]`.
fn points(g2: bool) -> Vec<Vec<[u8; 32]>> {
    let n = if g2 { 64 } else { 32 };
    let split = |le: &[u8]| -> Vec<[u8; 32]> { le.chunks(32).map(|c| c.try_into().unwrap()).collect() };
    let small = |v: u8| {
        let mut x = vec![0u8; n];
        x[0] = v;
        x
    };
    let mut all = vec![vec![[0; 32]; n / 16]];
    // Points of the curve, which in G2 are outside the subgroup, and their negatives.
    for v in 0..12 {
        for sign in [0, 0x80] {
            let mut x = small(v);
            x[n - 1] |= sign;
            let point = if g2 { packed::alt_bn128_g2_decompress_le(&x).map(|p| p.to_vec()) } else {
                packed::alt_bn128_g1_decompress_le(&x).map(|p| p.to_vec())
            };
            all.extend(point.ok().map(|p| split(&p)));
        }
    }
    if g2 {
        // The generator, twice and three times it.
        let hex = "edf692d95cbdde46ddda5ef7d422436779445c5e66006a42761e1f12efde0018c212f3aeb785e49712e7a9353349aaf1255dfb31b7bf60723a480d9293938e19\
                   aa7dfa6601cce64c7bd3430c69e7d1e38f40cb8d8071ab4aeb6d8cdba55ec8125b9722d1dcdaac55f38eb37033314bbc95330c69ad999eec75f05f58d0890609";
        let g: Vec<u8> = (0..128).map(|i| u8::from_str_radix(&hex[2 * i..][..2], 16).unwrap()).collect();
        let twice = plain::alt_bn128_g2_addition_le(&[&g[..], &g].concat().try_into().unwrap()).unwrap();
        let thrice = plain::alt_bn128_g2_addition_le(&[&g[..], &twice].concat().try_into().unwrap()).unwrap();
        all.extend([&g[..], &twice, &thrice].map(split));
    }
    // Not on the curve, and a coordinate that is the modulus, one less, or more.
    let p = modulus();
    let less = {
        let mut less = p;
        less[0] -= 1;
        less
    };
    let good = all.last().unwrap().clone();
    for at in 0..good.len() {
        for value in [[0; 32], p, less, [0x3f; 32]] {
            let mut changed = good.clone();
            changed[at] = value;
            all.push(changed);
        }
    }
    all
}

/// The modulus of the field, little-endian.
fn modulus() -> [u8; 32] {
    let hex = "47fd7cd8168c203c8dca7168916a81975d588181b64550b829a031e1724e6430";
    std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..][..2], 16).unwrap())
}

/// The encodings of a point with each value of the two flags, whole or only its x.
fn encodings(point: &[[u8; 32]], compressed: bool, be: bool) -> Vec<Vec<u8>> {
    let half = point.len() / 2;
    let coords = if compressed { &point[..half] } else { point };
    (0..4u8)
        .map(|flags| {
            let mut bytes = coords.concat();
            *bytes.last_mut().unwrap() |= flags << 6;
            if be {
                bytes.chunks_mut(32 * half).for_each(|c| c.reverse());
            }
            bytes
        })
        .collect()
}

/// Compares one operation on all `inputs`; returns how many it takes.
fn compare(name: &str, (ours, theirs): (Op, Op), inputs: &[Vec<u8>]) -> usize {
    let wrong: Vec<_> = inputs.iter().filter(|i| ours(i) != theirs(i)).collect();
    for input in wrong.iter().take(3) {
        println!("{name}: {:x?}, on Agave {:x?}: {input:x?}", ours(input), theirs(input));
    }
    assert!(wrong.is_empty(), "{name}: {} of {} differ", wrong.len(), inputs.len());
    let taken = inputs.iter().filter(|i| theirs(i).is_some()).count();
    println!("{name}: {taken} of {} taken", inputs.len());
    taken
}

/// Runs an operation in both byte orders. `rest` are the bytes before and after the point.
fn check(name: &str, op: [(Op, Op); 2], g2: bool, compressed: bool, rest: impl Fn(bool) -> Vec<(Vec<u8>, Vec<u8>)>) {
    for (op, be) in op.into_iter().zip([true, false]) {
        let mut inputs = vec![];
        for (before, after) in rest(be) {
            for point in points(g2) {
                inputs.extend(encodings(&point, compressed, be).iter().map(|e| [&before[..], e, &after].concat()));
            }
        }
        let taken = compare(&format!("{name}, be {be}"), op, &inputs);
        assert!(taken > 9 && taken < inputs.len());
    }
}

fn good(g2: bool, be: bool) -> Vec<u8> {
    let points = points(g2);
    // In G2 the first point of the subgroup.
    let at = if g2 { points.len() - 16 - 3 } else { 1 };
    encodings(&points[at], false, be).swap_remove(0)
}

fn scalars(be: bool) -> Vec<(Vec<u8>, Vec<u8>)> {
    [[0u8; 32], [0xff; 32], std::array::from_fn(|i| (i == if be { 31 } else { 0 }) as u8 * 5)]
        .map(|s| (vec![], s.to_vec()))
        .to_vec()
}

#[test]
fn compressed_and_back() {
    let alone = |_| vec![(vec![], vec![])];
    check("G1 compress", op!(alt_bn128_g1_compress, packed, alt_bn128_g1_compress_be, alt_bn128_g1_compress_le), false, false, alone);
    check("G2 compress", op!(alt_bn128_g2_compress, packed, alt_bn128_g2_compress_be, alt_bn128_g2_compress_le), true, false, alone);
    check("G1 decompress", op!(alt_bn128_g1_decompress, packed, alt_bn128_g1_decompress_be, alt_bn128_g1_decompress_le), false, true, alone);
    check("G2 decompress", op!(alt_bn128_g2_decompress, packed, alt_bn128_g2_decompress_be, alt_bn128_g2_decompress_le), true, true, alone);
}

#[test]
fn sums_and_products() {
    for g2 in [false, true] {
        // Beside a good point, and beside one that is the same or its negative.
        let pair = |be| vec![(good(g2, be), vec![]), (vec![], good(g2, be))];
        if g2 {
            check("G2 add", op!(alt_bn128_g2_add, plain, alt_bn128_g2_addition_be, alt_bn128_g2_addition_le), g2, false, pair);
            check("G2 mul", op!(alt_bn128_g2_mul, plain, alt_bn128_g2_multiplication_be, alt_bn128_g2_multiplication_le), g2, false, scalars);
        } else {
            check("G1 add", op!(alt_bn128_g1_add, plain, alt_bn128_g1_addition_be, alt_bn128_g1_addition_le), g2, false, pair);
            check("G1 mul", op!(alt_bn128_g1_mul, plain, alt_bn128_g1_multiplication_be, alt_bn128_g1_multiplication_le), g2, false, scalars);
        }
    }
}

#[test]
fn pairings() {
    let op = || op!(alt_bn128_pairing, plain, alt_bn128_pairing_be, alt_bn128_pairing_le);
    check("pairing, G1", op(), false, false, |be| vec![(vec![], good(true, be))]);
    check("pairing, G2", op(), true, false, |be| vec![(good(false, be), vec![])]);
}
