// Precomputed 64-bit attack tables: Pawn, Knight, King + Compact Fancy Magic Bitboards for Sliders.
use std::sync::OnceLock;
use crate::bitboard::{bit, NOT_FILE_A, NOT_FILE_AB, NOT_FILE_GH, NOT_FILE_H};
use crate::types::{BLACK, WHITE};

#[derive(Copy, Clone, Default)]
struct MagicEntry {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

pub struct AttackTables {
    pub pawn: [[u64; 64]; 2],
    pub knight: [u64; 64],
    pub king: [u64; 64],
    pub king_zone: [u64; 64],
    pub passed_mask: [[u64; 64]; 2],
    pub center_dist: [i32; 64],
    bishop_magics: [MagicEntry; 64],
    rook_magics: [MagicEntry; 64],
    slider_table: Vec<u64>,
}

static ATTACKS: OnceLock<AttackTables> = OnceLock::new();

#[inline(always)]
pub fn tables() -> &'static AttackTables {
    ATTACKS.get_or_init(AttackTables::init)
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let t = tables();
    let e = unsafe { *t.bishop_magics.get_unchecked(sq) };
    let idx = ((occ & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
    unsafe { *t.slider_table.get_unchecked(e.offset + idx) }
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let t = tables();
    let e = unsafe { *t.rook_magics.get_unchecked(sq) };
    let idx = ((occ & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
    unsafe { *t.slider_table.get_unchecked(e.offset + idx) }
}

#[inline(always)]
pub fn queen_attacks(sq: usize, occ: u64) -> u64 {
    bishop_attacks(sq, occ) | rook_attacks(sq, occ)
}

fn rng_u64(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

fn sparse_random(state: &mut u64) -> u64 {
    rng_u64(state) & rng_u64(state) & rng_u64(state)
}

fn rook_mask(sq: usize) -> u64 {
    let r = (sq >> 3) as i32;
    let f = (sq & 7) as i32;
    let mut mask = 0u64;
    for rr in (r + 1)..7 { mask |= bit((rr * 8 + f) as usize); }
    for rr in (1..r).rev() { mask |= bit((rr * 8 + f) as usize); }
    for ff in (f + 1)..7 { mask |= bit((r * 8 + ff) as usize); }
    for ff in (1..f).rev() { mask |= bit((r * 8 + ff) as usize); }
    mask
}

fn bishop_mask(sq: usize) -> u64 {
    let r = (sq >> 3) as i32;
    let f = (sq & 7) as i32;
    let mut mask = 0u64;
    for &(dr, df) in &[(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let (mut rr, mut ff) = (r + dr, f + df);
        while rr > 0 && rr < 7 && ff > 0 && ff < 7 {
            mask |= bit((rr * 8 + ff) as usize);
            rr += dr;
            ff += df;
        }
    }
    mask
}

pub fn rook_attacks_slow(sq: usize, occ: u64) -> u64 {
    let r = (sq >> 3) as i32;
    let f = (sq & 7) as i32;
    let mut atk = 0u64;
    for &(dr, df) in &[(1, 0), (-1, 0), (0, 1), (0, -1)] {
        let (mut rr, mut ff) = (r + dr, f + df);
        while (0..8).contains(&rr) && (0..8).contains(&ff) {
            let b = bit((rr * 8 + ff) as usize);
            atk |= b;
            if (occ & b) != 0 { break; }
            rr += dr;
            ff += df;
        }
    }
    atk
}

pub fn bishop_attacks_slow(sq: usize, occ: u64) -> u64 {
    let r = (sq >> 3) as i32;
    let f = (sq & 7) as i32;
    let mut atk = 0u64;
    for &(dr, df) in &[(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let (mut rr, mut ff) = (r + dr, f + df);
        while (0..8).contains(&rr) && (0..8).contains(&ff) {
            let b = bit((rr * 8 + ff) as usize);
            atk |= b;
            if (occ & b) != 0 { break; }
            rr += dr;
            ff += df;
        }
    }
    atk
}

fn find_magic(
    sq: usize,
    is_bishop: bool,
    rng: &mut u64,
    slider_table: &mut Vec<u64>,
) -> MagicEntry {
    let mask = if is_bishop { bishop_mask(sq) } else { rook_mask(sq) };
    let bits = mask.count_ones();
    let shift = 64 - bits;
    let size = 1usize << bits;

    // Enumerate all occupancy subsets using Carry-Rippler trick
    let mut occs = Vec::with_capacity(size);
    let mut atks = Vec::with_capacity(size);
    let mut sub = 0u64;
    loop {
        occs.push(sub);
        atks.push(if is_bishop {
            bishop_attacks_slow(sq, sub)
        } else {
            rook_attacks_slow(sq, sub)
        });
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }

    let mut used = vec![0u64; size];
    let mut epoch = vec![0u32; size];
    let mut cur_epoch = 0u32;

    loop {
        let magic = sparse_random(rng);
        if (mask.wrapping_mul(magic) & 0xFF00_0000_0000_0000).count_ones() < 6 {
            continue;
        }
        cur_epoch = cur_epoch.wrapping_add(1);
        if cur_epoch == 0 {
            epoch.fill(0);
            cur_epoch = 1;
        }
        let mut ok = true;
        for i in 0..size {
            let idx = (occs[i].wrapping_mul(magic) >> shift) as usize;
            if epoch[idx] != cur_epoch {
                epoch[idx] = cur_epoch;
                used[idx] = atks[i];
            } else if used[idx] != atks[i] {
                ok = false;
                break;
            }
        }
        if ok {
            let offset = slider_table.len();
            slider_table.extend_from_slice(&used);
            return MagicEntry {
                mask,
                magic,
                shift,
                offset,
            };
        }
    }
}

impl AttackTables {
    fn init() -> Self {
        let mut pawn = [[0u64; 64]; 2];
        let mut knight = [0u64; 64];
        let mut king = [0u64; 64];
        let mut king_zone = [0u64; 64];
        let mut passed_mask = [[0u64; 64]; 2];
        let mut center_dist = [0i32; 64];

        for sq in 0..64 {
            let b = bit(sq);
            pawn[WHITE][sq] = ((b & NOT_FILE_A) << 7) | ((b & NOT_FILE_H) << 9);
            pawn[BLACK][sq] = ((b & NOT_FILE_H) >> 7) | ((b & NOT_FILE_A) >> 9);

            knight[sq] = ((b & NOT_FILE_H) << 17)
                | ((b & NOT_FILE_A) << 15)
                | ((b & NOT_FILE_GH) << 10)
                | ((b & NOT_FILE_AB) << 6)
                | ((b & NOT_FILE_A) >> 17)
                | ((b & NOT_FILE_H) >> 15)
                | ((b & NOT_FILE_AB) >> 10)
                | ((b & NOT_FILE_GH) >> 6);

            let k = (b << 8)
                | (b >> 8)
                | ((b & NOT_FILE_H) << 1)
                | ((b & NOT_FILE_A) >> 1)
                | ((b & NOT_FILE_H) << 9)
                | ((b & NOT_FILE_A) << 7)
                | ((b & NOT_FILE_H) >> 7)
                | ((b & NOT_FILE_A) >> 9);
            king[sq] = k;
            king_zone[sq] = k | b;

            let r = (sq >> 3) as i32;
            let f = (sq & 7) as i32;
            let dr = (3 - r).max(r - 4);
            let df = (3 - f).max(f - 4);
            center_dist[sq] = dr + df;

            // Passed pawn masks (all squares ahead on same and adjacent files)
            let mut wp = 0u64;
            for rr in (r + 1)..8 {
                for ff in (f - 1).max(0)..=(f + 1).min(7) {
                    wp |= bit((rr * 8 + ff) as usize);
                }
            }
            passed_mask[WHITE][sq] = wp;

            let mut bp = 0u64;
            for rr in 0..r {
                for ff in (f - 1).max(0)..=(f + 1).min(7) {
                    bp |= bit((rr * 8 + ff) as usize);
                }
            }
            passed_mask[BLACK][sq] = bp;
        }

        // Compact fancy magic table (~107,648 entries = 860 KB, fits cleanly in CPU cache)
        let mut slider_table = Vec::with_capacity(110_000);
        let mut bishop_magics = [MagicEntry::default(); 64];
        let mut rook_magics = [MagicEntry::default(); 64];
        let mut rng = 0x1020_3040_5060_7081u64;

        for sq in 0..64 {
            bishop_magics[sq] = find_magic(sq, true, &mut rng, &mut slider_table);
            rook_magics[sq] = find_magic(sq, false, &mut rng, &mut slider_table);
        }

        AttackTables {
            pawn,
            knight,
            king,
            king_zone,
            passed_mask,
            center_dist,
            bishop_magics,
            rook_magics,
            slider_table,
        }
    }
}
