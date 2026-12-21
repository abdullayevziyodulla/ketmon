// Bitboard Static Exchange Evaluation (SEE) with full X-ray slider discovery.
use crate::attacks::{bishop_attacks, rook_attacks};
use crate::bitboard::bit;
use crate::board::Board;
use crate::types::*;

pub const SEE_VAL: [i32; 7] = [100, 320, 330, 500, 900, 20_000, 0];

#[inline(always)]
fn least_valuable_attacker(board: &Board, attackers: u64, side: usize) -> Option<(usize, u64)> {
    let side_atk = attackers & board.colors[side];
    if side_atk == 0 {
        return None;
    }
    for p in PAWN..=KING {
        let bb = side_atk & board.pieces[p];
        if bb != 0 {
            let lsb = bb & bb.wrapping_neg();
            return Some((p, lsb));
        }
    }
    None
}

/// Exact material exchange score (centipawns) of playing `mv` (tactical or quiet) on `board`.
pub fn see(board: &Board, mv: Move) -> i32 {
    let flag = mv.flag();
    if flag == FLAG_CASTLE_KING || flag == FLAG_CASTLE_QUEEN {
        return 0;
    }

    let from = mv.from_sq();
    let to = mv.to_sq();

    let moved = board.mailbox[from] as usize;
    let captured = if flag == FLAG_EN_PASSANT {
        PAWN
    } else {
        board.mailbox[to] as usize
    };

    let mut gain = [0i32; 32];
    let mut d = 0usize;

    let mut val = SEE_VAL[captured];
    let mut attacker_type = moved;
    if mv.is_promo() {
        let promo = mv.promo_piece();
        val += SEE_VAL[promo] - SEE_VAL[PAWN];
        attacker_type = promo;
    }
    gain[0] = val;

    let mut occ = board.occ() ^ bit(from);
    if flag == FLAG_EN_PASSANT {
        let cap_sq = if board.side == WHITE { to - 8 } else { to + 8 };
        occ ^= bit(cap_sq);
    }

    let diag_sliders = board.pieces[BISHOP] | board.pieces[QUEEN];
    let ortho_sliders = board.pieces[ROOK] | board.pieces[QUEEN];
    let mut attackers = board.attackers_to(to, occ) & occ;

    let mut side = board.side ^ 1;
    let mut next_victim_val = SEE_VAL[attacker_type];

    while d < 31 {
        let Some((att_type, att_bit)) = least_valuable_attacker(board, attackers, side) else {
            break;
        };

        d += 1;
        gain[d] = next_victim_val - gain[d - 1];
        if (-gain[d - 1]).max(gain[d]) < 0 {
            break;
        }

        occ ^= att_bit;
        // Reveal any X-ray bishop/rook/queen behind the removed attacker
        if att_type == PAWN || att_type == BISHOP || att_type == QUEEN {
            attackers |= bishop_attacks(to, occ) & diag_sliders;
        }
        if att_type == ROOK || att_type == QUEEN {
            attackers |= rook_attacks(to, occ) & ortho_sliders;
        }
        attackers &= occ;

        next_victim_val = SEE_VAL[att_type];
        side ^= 1;

        if att_type == KING {
            // If opponent still has an attacker on `to`, king recapture was illegal
            if (attackers & board.colors[side]) != 0 {
                d -= 1;
            }
            break;
        }
    }

    while d > 0 {
        gain[d - 1] = -((-gain[d - 1]).max(gain[d]));
        d -= 1;
    }

    gain[0]
}
