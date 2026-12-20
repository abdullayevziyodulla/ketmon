// 64-bit Bitboard helpers and masks.

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_B: u64 = FILE_A << 1;
pub const FILE_C: u64 = FILE_A << 2;
pub const FILE_D: u64 = FILE_A << 3;
pub const FILE_E: u64 = FILE_A << 4;
pub const FILE_F: u64 = FILE_A << 5;
pub const FILE_G: u64 = FILE_A << 6;
pub const FILE_H: u64 = FILE_A << 7;

pub const NOT_FILE_A: u64 = !FILE_A;
pub const NOT_FILE_H: u64 = !FILE_H;
pub const NOT_FILE_AB: u64 = !(FILE_A | FILE_B);
pub const NOT_FILE_GH: u64 = !(FILE_G | FILE_H);

pub const RANK_1: u64 = 0x0000_0000_0000_00FF;
pub const RANK_2: u64 = RANK_1 << 8;
pub const RANK_3: u64 = RANK_1 << 16;
pub const RANK_4: u64 = RANK_1 << 24;
pub const RANK_5: u64 = RANK_1 << 32;
pub const RANK_6: u64 = RANK_1 << 40;
pub const RANK_7: u64 = RANK_1 << 48;
pub const RANK_8: u64 = RANK_1 << 56;

pub const FILES: [u64; 8] = [
    FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H,
];

pub const ADJACENT_FILES: [u64; 8] = [
    FILE_B,
    FILE_A | FILE_C,
    FILE_B | FILE_D,
    FILE_C | FILE_E,
    FILE_D | FILE_F,
    FILE_E | FILE_G,
    FILE_F | FILE_H,
    FILE_G,
];

pub const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;
pub const DARK_SQUARES: u64 = 0xAA55_AA55_AA55_AA55;

#[inline(always)]
pub const fn bit(sq: usize) -> u64 {
    1u64 << sq
}

#[inline(always)]
pub fn pop_lsb(bb: &mut u64) -> usize {
    let sq = bb.trailing_zeros() as usize;
    *bb &= *bb - 1;
    sq
}

#[inline(always)]
pub const fn shift_n(bb: u64) -> u64 {
    bb << 8
}

#[inline(always)]
pub const fn shift_s(bb: u64) -> u64 {
    bb >> 8
}

#[inline(always)]
pub const fn shift_ne(bb: u64) -> u64 {
    (bb & NOT_FILE_H) << 9
}

#[inline(always)]
pub const fn shift_nw(bb: u64) -> u64 {
    (bb & NOT_FILE_A) << 7
}

#[inline(always)]
pub const fn shift_se(bb: u64) -> u64 {
    (bb & NOT_FILE_H) >> 7
}

#[inline(always)]
pub const fn shift_sw(bb: u64) -> u64 {
    (bb & NOT_FILE_A) >> 9
}

#[inline(always)]
pub const fn white_pawn_attacks(pawns: u64) -> u64 {
    shift_nw(pawns) | shift_ne(pawns)
}

#[inline(always)]
pub const fn black_pawn_attacks(pawns: u64) -> u64 {
    shift_sw(pawns) | shift_se(pawns)
}
