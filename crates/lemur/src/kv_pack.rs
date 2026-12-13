//! BS-14: the f16 cache packed losslessly at a fixed rate. A tile is up to [`TILE_ROWS`] positions of
//! one KV head's columns. Each column keeps a base exponent; each value keeps its sign, its exponent
//! as one of [`WINDOW`] codes above the base, and its 10 mantissa bits: 14 bits for 16. A value whose
//! exponent is outside its column's window writes [`ESCAPE`] as its code and goes, whole, to the
//! tile's escape list, in the order the tile is read. Every value round-trips to the bit, NaN, the
//! infinities, the subnormals and both zeros included.
//!
//! Codes are read row by row; each 16 consecutive codes fill exactly [`GROUP_WORDS`] u32 words, the
//! first code in the lowest bits, so a reader can start at any group of 16.

/// Positions in a full tile.
pub const TILE_ROWS: usize = 64;
/// Exponent codes a column's window holds; the eighth 3-bit code is [`ESCAPE`].
pub const WINDOW: u16 = 7;
/// The exponent code of a value that is in the escape list.
pub const ESCAPE: u16 = 7;
/// Codes in one group, and the u32 words that hold them.
pub const GROUP: usize = 16;
pub const GROUP_WORDS: usize = 7;
const CODE_BITS: usize = 14;

/// One tile of `rows` positions by `cols` columns, packed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedTile {
    pub rows: usize,
    pub cols: usize,
    /// Each column's lowest exponent in its window.
    pub base: Vec<u8>,
    /// The values' 14-bit codes, row by row, [`GROUP_WORDS`] words a group of 16.
    pub words: Vec<u32>,
    /// The f16 bits of each escaped value, in the order the tile is read.
    pub escapes: Vec<u16>,
}

impl PackedTile {
    /// The tile's bytes as stored: bases, codes and escapes.
    pub fn bytes(&self) -> usize {
        self.base.len() + 4 * self.words.len() + 2 * self.escapes.len()
    }
}

/// Packs `bits`, `rows` x `cols` f16 values row by row.
pub fn pack_tile(bits: &[u16], rows: usize, cols: usize) -> PackedTile {
    assert_eq!(bits.len(), rows * cols, "a tile of {rows} x {cols}");
    let base: Vec<u8> = (0..cols).map(|c| best_base(bits.iter().skip(c).step_by(cols).copied())).collect();
    let mut words = vec![0u32; bits.len().div_ceil(GROUP) * GROUP_WORDS];
    let mut escapes = Vec::new();
    for (i, &v) in bits.iter().enumerate() {
        let off = exponent(v).wrapping_sub(base[i % cols] as u16);
        let off = if off < WINDOW {
            off
        } else {
            escapes.push(v);
            ESCAPE
        };
        put(&mut words, i, (v >> 15) << 13 | off << 10 | (v & 0x3ff));
    }
    PackedTile { rows, cols, base, words, escapes }
}

/// The f16 bits `t` was packed from, row by row.
pub fn unpack_tile(t: &PackedTile) -> Vec<u16> {
    let mut escapes = t.escapes.iter();
    (0..t.rows * t.cols)
        .map(|i| {
            let code = get(&t.words, i);
            let off = (code >> 10) & 7;
            if off == ESCAPE {
                *escapes.next().expect("an escape for every escape code")
            } else {
                (code >> 13) << 15 | (t.base[i % t.cols] as u16 + off) << 10 | (code & 0x3ff)
            }
        })
        .collect()
}

fn exponent(v: u16) -> u16 {
    (v >> 10) & 0x1f
}

/// The lowest exponent of the window of [`WINDOW`] codes that holds the most of `column`: the
/// lowest such, where two hold as many.
fn best_base(column: impl Iterator<Item = u16>) -> u8 {
    let mut count = [0usize; 32];
    column.for_each(|v| count[exponent(v) as usize] += 1);
    let held = |b: usize| count[b..b + WINDOW as usize].iter().sum::<usize>();
    let top = 32 - WINDOW as usize;
    (0..=top).fold((0, 0), |(best, n), b| if held(b) > n { (b, held(b)) } else { (best, n) }).0 as u8
}

/// Where code `i` lies: its group's first word, and its bit within the group's 224.
fn at(i: usize) -> (usize, usize) {
    (i / GROUP * GROUP_WORDS, i % GROUP * CODE_BITS)
}

fn put(words: &mut [u32], i: usize, code: u16) {
    let (w0, bit) = at(i);
    let (w, s) = (w0 + bit / 32, bit % 32);
    words[w] |= (code as u32) << s;
    if s + CODE_BITS > 32 {
        words[w + 1] |= (code as u32) >> (32 - s);
    }
}

fn get(words: &[u32], i: usize) -> u16 {
    let (w0, bit) = at(i);
    let (w, s) = (w0 + bit / 32, bit % 32);
    let mut v = words[w] >> s;
    if s + CODE_BITS > 32 {
        v |= words[w + 1] << (32 - s);
    }
    (v & ((1 << CODE_BITS) - 1)) as u16
}

/// Escapes a slot has room for. BS-04's 121k cache: p99.9 297 a tile of 8,192, at most 378.
pub const SLOT_ESCAPES: usize = 384;
/// Where each part of a slot starts: the bases (a byte a column), each row's first escape (u16), the
/// escape count and the packed flag (u16 each), the codes, the escapes.
pub const SLOT_ROWS_AT: usize = 128;
pub const SLOT_COUNT_AT: usize = 256;
pub const SLOT_WORDS_AT: usize = 272;
pub const SLOT_ESCAPES_AT: usize = SLOT_WORDS_AT + TILE_ROWS * 128 / GROUP * GROUP_WORDS * 4;
/// One full tile of one 128-wide head as the card stores it, packed.
pub const SLOT_BYTES: usize = SLOT_ESCAPES_AT + 2 * SLOT_ESCAPES;

/// A full tile of 64 x 128 as the card stores it: `None` where its escapes overflow
/// [`SLOT_ESCAPES`] and it stays f16.
pub fn to_slot(t: &PackedTile) -> Option<Vec<u8>> {
    assert_eq!((t.rows, t.cols), (TILE_ROWS, 128), "a slot holds a full tile of a 128-wide head");
    if t.escapes.len() > SLOT_ESCAPES {
        return None;
    }
    let mut slot = vec![0u8; SLOT_BYTES];
    slot[..128].copy_from_slice(&t.base);
    let mut seen = 0u16;
    for r in 0..TILE_ROWS {
        slot[SLOT_ROWS_AT + 2 * r..][..2].copy_from_slice(&seen.to_le_bytes());
        seen += (0..128).filter(|c| (get(&t.words, r * 128 + c) >> 10) & 7 == ESCAPE).count() as u16;
    }
    slot[SLOT_COUNT_AT..][..2].copy_from_slice(&(t.escapes.len() as u16).to_le_bytes());
    slot[SLOT_COUNT_AT + 2..][..2].copy_from_slice(&1u16.to_le_bytes());
    for (i, w) in t.words.iter().enumerate() {
        slot[SLOT_WORDS_AT + 4 * i..][..4].copy_from_slice(&w.to_le_bytes());
    }
    for (i, e) in t.escapes.iter().enumerate() {
        slot[SLOT_ESCAPES_AT + 2 * i..][..2].copy_from_slice(&e.to_le_bytes());
    }
    Some(slot)
}

/// The tile a slot holds, `None` where its flag says the tile is f16.
pub fn from_slot(slot: &[u8]) -> Option<PackedTile> {
    let u16_at = |o: usize| u16::from_le_bytes([slot[o], slot[o + 1]]);
    if u16_at(SLOT_COUNT_AT + 2) == 0 {
        return None;
    }
    let n = u16_at(SLOT_COUNT_AT) as usize;
    let words = (0..(SLOT_ESCAPES_AT - SLOT_WORDS_AT) / 4)
        .map(|i| u32::from_le_bytes(slot[SLOT_WORDS_AT + 4 * i..][..4].try_into().unwrap()))
        .collect();
    let escapes = (0..n).map(|i| u16_at(SLOT_ESCAPES_AT + 2 * i)).collect();
    Some(PackedTile { rows: TILE_ROWS, cols: 128, base: slot[..128].to_vec(), words, escapes })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(mut s: u64) -> impl FnMut() -> u64 {
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    fn f16_bits(sign: u16, exp: u16, mant: u16) -> u16 {
        sign << 15 | exp << 10 | mant
    }

    #[test]
    fn every_f16_bit_pattern_round_trips_through_a_packed_tile() {
        // All 65,536 patterns, shuffled, in eight full tiles of 64 x 128: NaNs, infinities,
        // subnormals and both zeros among them, every column spread over every exponent.
        let mut all: Vec<u16> = (0..=u16::MAX).collect();
        let mut rnd = xorshift(0x0b51_4000_0000_0001);
        for i in (1..all.len()).rev() {
            all.swap(i, (rnd() % (i as u64 + 1)) as usize);
        }
        for (n, tile) in all.chunks(TILE_ROWS * 128).enumerate() {
            let p = pack_tile(tile, TILE_ROWS, 128);
            let back = unpack_tile(&p);
            let wrong = tile.iter().zip(&back).filter(|(a, b)| a != b).count();
            assert_eq!(wrong, 0, "tile {n}: {wrong} of {} values do not round-trip", tile.len());
        }
    }

    #[test]
    fn a_tile_whose_columns_each_sit_in_one_window_packs_to_fourteen_bits_a_value_and_no_escapes() {
        let mut rnd = xorshift(0x0b51_4000_0000_0002);
        let cols = 128;
        // Column c's exponents run from 3 + c % 20 over 7 codes, any sign and mantissa.
        let bits: Vec<u16> = (0..TILE_ROWS * cols)
            .map(|i| {
                let c = i % cols;
                f16_bits((rnd() % 2) as u16, (3 + c % 20) as u16 + (rnd() % 7) as u16, (rnd() % 1024) as u16)
            })
            .collect();
        let p = pack_tile(&bits, TILE_ROWS, cols);
        assert_eq!(p.escapes.len(), 0, "every value is in its column's window");
        assert_eq!(p.words.len(), TILE_ROWS * cols / GROUP * GROUP_WORDS, "14 bits a value");
        assert_eq!(p.bytes(), cols + TILE_ROWS * cols * CODE_BITS / 8, "the bases and the codes, nothing else");
        assert_eq!(unpack_tile(&p), bits);
    }

    #[test]
    fn a_column_escapes_only_the_values_outside_its_best_window() {
        // Column 0: 60 values at exponents 10..=16, four at exponent 2, which is not in any window
        // that holds the 60. Column 1: all at exponent 0 (zeros and subnormals). The best windows
        // start at 10 and at 0, and exactly the four escape, in the order they are read.
        let rows = TILE_ROWS;
        let mut bits = vec![0u16; rows * 2];
        let mut rnd = xorshift(0x0b51_4000_0000_0003);
        let lows = [5, 17, 40, 63];
        for r in 0..rows {
            let e = if lows.contains(&r) { 2 } else { 10 + (r % 7) as u16 };
            bits[2 * r] = f16_bits((r % 2) as u16, e, (rnd() % 1024) as u16);
            bits[2 * r + 1] = f16_bits(((r / 2) % 2) as u16, 0, (r * 13 % 1024) as u16);
        }
        let p = pack_tile(&bits, rows, 2);
        assert_eq!(p.base, vec![10, 0], "each column's window starts at its best base");
        let want: Vec<u16> = lows.iter().map(|&r| bits[2 * r]).collect();
        assert_eq!(p.escapes, want, "the four low values escape, in the order they are read");
        assert_eq!(unpack_tile(&p), bits);
    }

    #[test]
    fn a_tile_round_trips_through_the_cards_slot_with_each_rows_first_escape() {
        // A tile with escapes in rows 0, 3 and 63 (one column far from the rest): its slot says
        // where each row's escapes start, and reads back to the same tile and the same bits.
        let mut rnd = xorshift(0x0b51_4000_0000_0005);
        let mut bits: Vec<u16> = (0..TILE_ROWS * 128).map(|i| f16_bits((rnd() % 2) as u16, 12 + (i % 5) as u16, (rnd() % 1024) as u16)).collect();
        for (r, n) in [(0, 2), (3, 5), (63, 1)] {
            for c in 0..n {
                bits[r * 128 + 7 * c] = f16_bits(0, 30, c as u16);
            }
        }
        let t = pack_tile(&bits, TILE_ROWS, 128);
        assert_eq!(t.escapes.len(), 8);
        let slot = to_slot(&t).expect("8 escapes fit");
        assert_eq!(slot.len(), SLOT_BYTES);
        let row = |r: usize| u16::from_le_bytes([slot[SLOT_ROWS_AT + 2 * r], slot[SLOT_ROWS_AT + 2 * r + 1]]);
        assert_eq!((row(0), row(1), row(3), row(4), row(63)), (0, 2, 2, 7, 7), "each row's first escape");
        assert_eq!(from_slot(&slot).as_ref(), Some(&t));
        assert_eq!(unpack_tile(&from_slot(&slot).unwrap()), bits);
    }

    #[test]
    fn a_tile_whose_escapes_overflow_the_slot_stays_f16() {
        // 385 values far from their column's window: one past the room.
        let mut bits = vec![f16_bits(0, 15, 0); TILE_ROWS * 128];
        let n = bits.len();
        for i in 0..=SLOT_ESCAPES {
            bits[i * 21 % n] = f16_bits(1, 1, i as u16 % 1024);
        }
        let t = pack_tile(&bits, TILE_ROWS, 128);
        assert_eq!(t.escapes.len(), SLOT_ESCAPES + 1);
        assert_eq!(to_slot(&t), None, "an overflowing tile has no slot");
        let mut fit = bits.clone();
        fit[0] = f16_bits(0, 15, 0);
        let t = pack_tile(&fit, TILE_ROWS, 128);
        assert!(t.escapes.len() <= SLOT_ESCAPES && to_slot(&t).is_some(), "one fewer fits");
        // A slot whose flag is 0 is a tile left f16.
        let mut slot = to_slot(&t).unwrap();
        slot[SLOT_COUNT_AT + 2] = 0;
        assert_eq!(from_slot(&slot), None);
    }

    #[test]
    fn a_partial_tile_round_trips_and_pads_its_last_group() {
        // 37 rows of 24 columns: 888 values, 55.5 groups of 16, so the last group is half padding.
        let mut rnd = xorshift(0x0b51_4000_0000_0004);
        let bits: Vec<u16> = (0..37 * 24).map(|_| (rnd() % 65536) as u16).collect();
        let p = pack_tile(&bits, 37, 24);
        assert_eq!(p.words.len(), (37 * 24usize).div_ceil(GROUP) * GROUP_WORDS);
        assert_eq!(unpack_tile(&p), bits);
    }

    /// The proof BS-14 names: every value of a real cache round-trips. `LEMUR_KV_DUMP` names a
    /// directory of `k.Lnn.f16` and `v.Lnn.f16`, each positions x `LEMUR_KV_DUMP_WIDTH` (default 512,
    /// four heads of 128) f16; unset, the test is skipped, by name. Prints the bytes and escapes.
    #[test]
    fn every_value_of_a_dumped_cache_round_trips() {
        let Ok(dir) = std::env::var("LEMUR_KV_DUMP") else {
            return println!("SKIPPED — LEMUR_KV_DUMP names no cache dump");
        };
        let width: usize = std::env::var("LEMUR_KV_DUMP_WIDTH").ok().and_then(|w| w.parse().ok()).unwrap_or(512);
        let hd = 128;
        let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "f16")).collect();
        names.sort();
        assert!(!names.is_empty(), "no .f16 files in {dir}");
        let (mut values, mut escapes, mut packed) = (0usize, 0usize, 0usize);
        // Each full tile's escapes, to size a fixed escape store from its tail, not its mean.
        let mut per_tile: Vec<u32> = Vec::new();
        for path in &names {
            let raw = std::fs::read(path).unwrap();
            let all: Vec<u16> = raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            let positions = all.len() / width;
            let mut tile = Vec::with_capacity(TILE_ROWS * hd);
            for head in 0..width / hd {
                for p0 in (0..positions).step_by(TILE_ROWS) {
                    let rows = TILE_ROWS.min(positions - p0);
                    tile.clear();
                    for p in p0..p0 + rows {
                        tile.extend_from_slice(&all[p * width + head * hd..p * width + (head + 1) * hd]);
                    }
                    let t = pack_tile(&tile, rows, hd);
                    assert_eq!(unpack_tile(&t), tile, "{}: head {head}, positions {p0}..{}", path.display(), p0 + rows);
                    values += tile.len();
                    escapes += t.escapes.len();
                    if rows == TILE_ROWS {
                        per_tile.push(t.escapes.len() as u32);
                    }
                    packed += t.bytes();
                }
            }
        }
        println!("{} files, {values} values: {escapes} escaped ({:.4}), {packed} bytes packed against {} ({:.4})", names.len(), escapes as f64 / values as f64, 2 * values, packed as f64 / (2 * values) as f64);
        per_tile.sort_unstable();
        let at = |q: f64| per_tile[((per_tile.len() - 1) as f64 * q) as usize];
        println!("escapes a full tile of {}: p50 {} p90 {} p99 {} p99.9 {} max {} over {} tiles", TILE_ROWS * hd, at(0.5), at(0.9), at(0.99), at(0.999), at(1.0), per_tile.len());
        for cap in [128u32, 192, 256, 384, 512, 768, 1024] {
            let over = per_tile.iter().filter(|&&n| n > cap).count();
            println!("room for {cap}: {over} tiles over ({:.5})", over as f64 / per_tile.len() as f64);
        }
    }
}
