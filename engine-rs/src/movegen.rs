// Ultra-fast 64-bit bitboard pseudo-legal move generator (stack-allocated MoveList, zero heap allocs & zero stack memset).
use std::mem::MaybeUninit;

use crate::attacks::{bishop_attacks, queen_attacks, rook_attacks, tables};
use crate::bitboard::{bit, pop_lsb, shift_n, shift_ne, shift_nw, shift_s, shift_se, shift_sw, RANK_2, RANK_3, RANK_6, RANK_7};
use crate::board::Board;
use crate::types::*;

pub struct MoveList {
    moves: [MaybeUninit<Move>; MAX_MOVES],
    scores: [MaybeUninit<i32>; MAX_MOVES],
    pub len: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> Self {
        MoveList {
            moves: [const { MaybeUninit::uninit() }; MAX_MOVES],
            scores: [const { MaybeUninit::uninit() }; MAX_MOVES],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        unsafe {
            self.moves.get_unchecked_mut(self.len).write(mv);
        }
        self.len += 1;
    }

    #[inline(always)]
    pub fn get_move(&self, idx: usize) -> Move {
        unsafe { self.moves.get_unchecked(idx).assume_init() }
    }

    #[inline(always)]
    pub fn set_move(&mut self, idx: usize, mv: Move) {
        unsafe {
            self.moves.get_unchecked_mut(idx).write(mv);
        }
    }

    #[inline(always)]
    pub fn get_score(&self, idx: usize) -> i32 {
        unsafe { self.scores.get_unchecked(idx).assume_init() }
    }

    #[inline(always)]
    pub fn set_score(&mut self, idx: usize, sc: i32) {
        unsafe {
            self.scores.get_unchecked_mut(idx).write(sc);
        }
    }

    #[inline(always)]
    pub fn pick_next_range(&mut self, idx: usize, end: usize) -> (Move, i32) {
        let mut best_idx = idx;
        let mut best_score = self.get_score(idx);
        for i in (idx + 1)..end {
            let sc = self.get_score(i);
            if sc > best_score {
                best_score = sc;
                best_idx = i;
            }
        }
        if best_idx != idx {
            self.moves.swap(idx, best_idx);
            self.scores.swap(idx, best_idx);
        }
        (self.get_move(idx), best_score)
    }

    #[inline(always)]
    pub fn pick_next(&mut self, idx: usize) -> Move {
        let end = self.len;
        self.pick_next_range(idx, end).0
    }
}

pub fn generate_moves(board: &Board, list: &mut MoveList, captures_only: bool) {
    let us = board.side;
    let them = us ^ 1;
    let our_occ = board.colors[us];
    let their_occ = board.colors[them];
    let occ = our_occ | their_occ;
    let empty = !occ;
    let t = tables();

    // 1. Pawns
    let pawns = board.piece_bb(us, PAWN);
    if us == WHITE {
        let promo_pawns = pawns & RANK_7;
        let normal_pawns = pawns & !RANK_7;

        // Quiet pushes
        if !captures_only {
            let mut single = shift_n(normal_pawns) & empty;
            let mut double = shift_n(single & RANK_3) & empty;
            while single != 0 {
                let to = pop_lsb(&mut single);
                list.push(Move::new(to - 8, to, FLAG_QUIET));
            }
            while double != 0 {
                let to = pop_lsb(&mut double);
                list.push(Move::new(to - 16, to, FLAG_DOUBLE_PAWN));
            }
        }

        // Normal captures
        let mut cap_nw = shift_nw(normal_pawns) & their_occ;
        let mut cap_ne = shift_ne(normal_pawns) & their_occ;
        while cap_nw != 0 {
            let to = pop_lsb(&mut cap_nw);
            list.push(Move::new(to - 7, to, FLAG_CAPTURE));
        }
        while cap_ne != 0 {
            let to = pop_lsb(&mut cap_ne);
            list.push(Move::new(to - 9, to, FLAG_CAPTURE));
        }

        // Promotions
        if promo_pawns != 0 {
            let mut push_p = shift_n(promo_pawns) & empty;
            while push_p != 0 {
                let to = pop_lsb(&mut push_p);
                let from = to - 8;
                list.push(Move::new(from, to, FLAG_PROMO_Q));
                if !captures_only {
                    list.push(Move::new(from, to, FLAG_PROMO_R));
                    list.push(Move::new(from, to, FLAG_PROMO_B));
                    list.push(Move::new(from, to, FLAG_PROMO_N));
                }
            }
            let mut cap_p_nw = shift_nw(promo_pawns) & their_occ;
            while cap_p_nw != 0 {
                let to = pop_lsb(&mut cap_p_nw);
                let from = to - 7;
                list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
                if !captures_only {
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
                }
            }
            let mut cap_p_ne = shift_ne(promo_pawns) & their_occ;
            while cap_p_ne != 0 {
                let to = pop_lsb(&mut cap_p_ne);
                let from = to - 9;
                list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
                if !captures_only {
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
                }
            }
        }

        // En passant
        if board.ep_sq != NO_SQ {
            let ep = board.ep_sq as usize;
            let mut ep_attackers = t.pawn[BLACK][ep] & pawns;
            while ep_attackers != 0 {
                let from = pop_lsb(&mut ep_attackers);
                list.push(Move::new(from, ep, FLAG_EN_PASSANT));
            }
        }
    } else {
        // BLACK pawns
        let promo_pawns = pawns & RANK_2;
        let normal_pawns = pawns & !RANK_2;

        if !captures_only {
            let mut single = shift_s(normal_pawns) & empty;
            let mut double = shift_s(single & RANK_6) & empty;
            while single != 0 {
                let to = pop_lsb(&mut single);
                list.push(Move::new(to + 8, to, FLAG_QUIET));
            }
            while double != 0 {
                let to = pop_lsb(&mut double);
                list.push(Move::new(to + 16, to, FLAG_DOUBLE_PAWN));
            }
        }

        let mut cap_sw = shift_sw(normal_pawns) & their_occ;
        let mut cap_se = shift_se(normal_pawns) & their_occ;
        while cap_sw != 0 {
            let to = pop_lsb(&mut cap_sw);
            list.push(Move::new(to + 9, to, FLAG_CAPTURE));
        }
        while cap_se != 0 {
            let to = pop_lsb(&mut cap_se);
            list.push(Move::new(to + 7, to, FLAG_CAPTURE));
        }

        if promo_pawns != 0 {
            let mut push_p = shift_s(promo_pawns) & empty;
            while push_p != 0 {
                let to = pop_lsb(&mut push_p);
                let from = to + 8;
                list.push(Move::new(from, to, FLAG_PROMO_Q));
                if !captures_only {
                    list.push(Move::new(from, to, FLAG_PROMO_R));
                    list.push(Move::new(from, to, FLAG_PROMO_B));
                    list.push(Move::new(from, to, FLAG_PROMO_N));
                }
            }
            let mut cap_p_sw = shift_sw(promo_pawns) & their_occ;
            while cap_p_sw != 0 {
                let to = pop_lsb(&mut cap_p_sw);
                let from = to + 9;
                list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
                if !captures_only {
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
                }
            }
            let mut cap_p_se = shift_se(promo_pawns) & their_occ;
            while cap_p_se != 0 {
                let to = pop_lsb(&mut cap_p_se);
                let from = to + 7;
                list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
                if !captures_only {
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
                }
            }
        }

        if board.ep_sq != NO_SQ {
            let ep = board.ep_sq as usize;
            let mut ep_attackers = t.pawn[WHITE][ep] & pawns;
            while ep_attackers != 0 {
                let from = pop_lsb(&mut ep_attackers);
                list.push(Move::new(from, ep, FLAG_EN_PASSANT));
            }
        }
    }

    let targets = if captures_only { their_occ } else { !our_occ };

    // 2. Knights
    let mut knights = board.piece_bb(us, KNIGHT);
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut atk = t.knight[from] & targets;
        let mut caps = atk & their_occ;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
        if !captures_only {
            atk &= empty;
            while atk != 0 {
                let to = pop_lsb(&mut atk);
                list.push(Move::new(from, to, FLAG_QUIET));
            }
        }
    }

    // 3. Bishops
    let mut bishops = board.piece_bb(us, BISHOP);
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut atk = bishop_attacks(from, occ) & targets;
        let mut caps = atk & their_occ;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
        if !captures_only {
            atk &= empty;
            while atk != 0 {
                let to = pop_lsb(&mut atk);
                list.push(Move::new(from, to, FLAG_QUIET));
            }
        }
    }

    // 4. Rooks
    let mut rooks = board.piece_bb(us, ROOK);
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut atk = rook_attacks(from, occ) & targets;
        let mut caps = atk & their_occ;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
        if !captures_only {
            atk &= empty;
            while atk != 0 {
                let to = pop_lsb(&mut atk);
                list.push(Move::new(from, to, FLAG_QUIET));
            }
        }
    }

    // 5. Queens
    let mut queens = board.piece_bb(us, QUEEN);
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut atk = queen_attacks(from, occ) & targets;
        let mut caps = atk & their_occ;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
        if !captures_only {
            atk &= empty;
            while atk != 0 {
                let to = pop_lsb(&mut atk);
                list.push(Move::new(from, to, FLAG_QUIET));
            }
        }
    }

    // 6. King + Castling
    let ksq = board.king_sq(us);
    let mut katk = t.king[ksq] & targets;
    let mut kcaps = katk & their_occ;
    while kcaps != 0 {
        let to = pop_lsb(&mut kcaps);
        list.push(Move::new(ksq, to, FLAG_CAPTURE));
    }
    if !captures_only {
        katk &= empty;
        while katk != 0 {
            let to = pop_lsb(&mut katk);
            list.push(Move::new(ksq, to, FLAG_QUIET));
        }

        if us == WHITE && ksq == 4 {
            if (board.castling & CASTLE_WK) != 0
                && (occ & (bit(5) | bit(6))) == 0
                && (board.piece_bb(WHITE, ROOK) & bit(7)) != 0
                && !board.is_square_attacked(4, BLACK)
                && !board.is_square_attacked(5, BLACK)
                && !board.is_square_attacked(6, BLACK)
            {
                list.push(Move::new(4, 6, FLAG_CASTLE_KING));
            }
            if (board.castling & CASTLE_WQ) != 0
                && (occ & (bit(1) | bit(2) | bit(3))) == 0
                && (board.piece_bb(WHITE, ROOK) & bit(0)) != 0
                && !board.is_square_attacked(4, BLACK)
                && !board.is_square_attacked(3, BLACK)
                && !board.is_square_attacked(2, BLACK)
            {
                list.push(Move::new(4, 2, FLAG_CASTLE_QUEEN));
            }
        } else if us == BLACK && ksq == 60 {
            if (board.castling & CASTLE_BK) != 0
                && (occ & (bit(61) | bit(62))) == 0
                && (board.piece_bb(BLACK, ROOK) & bit(63)) != 0
                && !board.is_square_attacked(60, WHITE)
                && !board.is_square_attacked(61, WHITE)
                && !board.is_square_attacked(62, WHITE)
            {
                list.push(Move::new(60, 62, FLAG_CASTLE_KING));
            }
            if (board.castling & CASTLE_BQ) != 0
                && (occ & (bit(57) | bit(58) | bit(59))) == 0
                && (board.piece_bb(BLACK, ROOK) & bit(56)) != 0
                && !board.is_square_attacked(60, WHITE)
                && !board.is_square_attacked(59, WHITE)
                && !board.is_square_attacked(58, WHITE)
            {
                list.push(Move::new(60, 58, FLAG_CASTLE_QUEEN));
            }
        }
    }
}

pub fn generate_tacticals(board: &Board, list: &mut MoveList, include_underpromos: bool) {
    let us = board.side;
    let them = us ^ 1;
    let their_occ = board.colors[them];
    let occ = board.colors[us] | their_occ;
    let empty = !occ;
    let t = tables();

    // 1. Pawn captures, promotions, en passant
    let pawns = board.piece_bb(us, PAWN);
    if us == WHITE {
        let promo_pawns = pawns & RANK_7;
        let normal_pawns = pawns & !RANK_7;

        let mut cap_nw = shift_nw(normal_pawns) & their_occ;
        let mut cap_ne = shift_ne(normal_pawns) & their_occ;
        while cap_nw != 0 {
            let to = pop_lsb(&mut cap_nw);
            list.push(Move::new(to - 7, to, FLAG_CAPTURE));
        }
        while cap_ne != 0 {
            let to = pop_lsb(&mut cap_ne);
            list.push(Move::new(to - 9, to, FLAG_CAPTURE));
        }

        if promo_pawns != 0 {
            let mut push_p = shift_n(promo_pawns) & empty;
            while push_p != 0 {
                let to = pop_lsb(&mut push_p);
                let from = to - 8;
                list.push(Move::new(from, to, FLAG_PROMO_Q));
                if include_underpromos {
                    list.push(Move::new(from, to, FLAG_PROMO_R));
                    list.push(Move::new(from, to, FLAG_PROMO_B));
                    list.push(Move::new(from, to, FLAG_PROMO_N));
                }
            }
            let mut cap_p_nw = shift_nw(promo_pawns) & their_occ;
            while cap_p_nw != 0 {
                let to = pop_lsb(&mut cap_p_nw);
                let from = to - 7;
                list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
                if include_underpromos {
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
                }
            }
            let mut cap_p_ne = shift_ne(promo_pawns) & their_occ;
            while cap_p_ne != 0 {
                let to = pop_lsb(&mut cap_p_ne);
                let from = to - 9;
                list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
                if include_underpromos {
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
                }
            }
        }

        if board.ep_sq != NO_SQ {
            let ep = board.ep_sq as usize;
            let mut ep_attackers = t.pawn[BLACK][ep] & pawns;
            while ep_attackers != 0 {
                let from = pop_lsb(&mut ep_attackers);
                list.push(Move::new(from, ep, FLAG_EN_PASSANT));
            }
        }
    } else {
        let promo_pawns = pawns & RANK_2;
        let normal_pawns = pawns & !RANK_2;

        let mut cap_sw = shift_sw(normal_pawns) & their_occ;
        let mut cap_se = shift_se(normal_pawns) & their_occ;
        while cap_sw != 0 {
            let to = pop_lsb(&mut cap_sw);
            list.push(Move::new(to + 9, to, FLAG_CAPTURE));
        }
        while cap_se != 0 {
            let to = pop_lsb(&mut cap_se);
            list.push(Move::new(to + 7, to, FLAG_CAPTURE));
        }

        if promo_pawns != 0 {
            let mut push_p = shift_s(promo_pawns) & empty;
            while push_p != 0 {
                let to = pop_lsb(&mut push_p);
                let from = to + 8;
                list.push(Move::new(from, to, FLAG_PROMO_Q));
                if include_underpromos {
                    list.push(Move::new(from, to, FLAG_PROMO_R));
                    list.push(Move::new(from, to, FLAG_PROMO_B));
                    list.push(Move::new(from, to, FLAG_PROMO_N));
                }
            }
            let mut cap_p_sw = shift_sw(promo_pawns) & their_occ;
            while cap_p_sw != 0 {
                let to = pop_lsb(&mut cap_p_sw);
                let from = to + 9;
                list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
                if include_underpromos {
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
                }
            }
            let mut cap_p_se = shift_se(promo_pawns) & their_occ;
            while cap_p_se != 0 {
                let to = pop_lsb(&mut cap_p_se);
                let from = to + 7;
                list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
                if include_underpromos {
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
                }
            }
        }

        if board.ep_sq != NO_SQ {
            let ep = board.ep_sq as usize;
            let mut ep_attackers = t.pawn[WHITE][ep] & pawns;
            while ep_attackers != 0 {
                let from = pop_lsb(&mut ep_attackers);
                list.push(Move::new(from, ep, FLAG_EN_PASSANT));
            }
        }
    }

    // 2..6 Piece captures
    let mut knights = board.piece_bb(us, KNIGHT);
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut caps = t.knight[from] & their_occ;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
    }

    let mut bishops = board.piece_bb(us, BISHOP);
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut caps = bishop_attacks(from, occ) & their_occ;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
    }

    let mut rooks = board.piece_bb(us, ROOK);
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut caps = rook_attacks(from, occ) & their_occ;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
    }

    let mut queens = board.piece_bb(us, QUEEN);
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut caps = queen_attacks(from, occ) & their_occ;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
    }

    let ksq = board.king_sq(us);
    let mut kcaps = t.king[ksq] & their_occ;
    while kcaps != 0 {
        let to = pop_lsb(&mut kcaps);
        list.push(Move::new(ksq, to, FLAG_CAPTURE));
    }
}

pub fn generate_quiets(board: &Board, list: &mut MoveList) {
    let us = board.side;
    let occ = board.occ();
    let empty = !occ;
    let t = tables();

    // 1. Quiet pawn pushes
    let pawns = board.piece_bb(us, PAWN);
    if us == WHITE {
        let normal_pawns = pawns & !RANK_7;
        let mut single = shift_n(normal_pawns) & empty;
        let mut double = shift_n(single & RANK_3) & empty;
        while single != 0 {
            let to = pop_lsb(&mut single);
            list.push(Move::new(to - 8, to, FLAG_QUIET));
        }
        while double != 0 {
            let to = pop_lsb(&mut double);
            list.push(Move::new(to - 16, to, FLAG_DOUBLE_PAWN));
        }
    } else {
        let normal_pawns = pawns & !RANK_2;
        let mut single = shift_s(normal_pawns) & empty;
        let mut double = shift_s(single & RANK_6) & empty;
        while single != 0 {
            let to = pop_lsb(&mut single);
            list.push(Move::new(to + 8, to, FLAG_QUIET));
        }
        while double != 0 {
            let to = pop_lsb(&mut double);
            list.push(Move::new(to + 16, to, FLAG_DOUBLE_PAWN));
        }
    }

    // 2..6 Quiet piece moves
    let mut knights = board.piece_bb(us, KNIGHT);
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut atk = t.knight[from] & empty;
        while atk != 0 {
            let to = pop_lsb(&mut atk);
            list.push(Move::new(from, to, FLAG_QUIET));
        }
    }

    let mut bishops = board.piece_bb(us, BISHOP);
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut atk = bishop_attacks(from, occ) & empty;
        while atk != 0 {
            let to = pop_lsb(&mut atk);
            list.push(Move::new(from, to, FLAG_QUIET));
        }
    }

    let mut rooks = board.piece_bb(us, ROOK);
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut atk = rook_attacks(from, occ) & empty;
        while atk != 0 {
            let to = pop_lsb(&mut atk);
            list.push(Move::new(from, to, FLAG_QUIET));
        }
    }

    let mut queens = board.piece_bb(us, QUEEN);
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut atk = queen_attacks(from, occ) & empty;
        while atk != 0 {
            let to = pop_lsb(&mut atk);
            list.push(Move::new(from, to, FLAG_QUIET));
        }
    }

    let ksq = board.king_sq(us);
    let mut katk = t.king[ksq] & empty;
    while katk != 0 {
        let to = pop_lsb(&mut katk);
        list.push(Move::new(ksq, to, FLAG_QUIET));
    }

    if us == WHITE && ksq == 4 {
        if (board.castling & CASTLE_WK) != 0
            && (occ & (bit(5) | bit(6))) == 0
            && (board.piece_bb(WHITE, ROOK) & bit(7)) != 0
            && !board.is_square_attacked(4, BLACK)
            && !board.is_square_attacked(5, BLACK)
            && !board.is_square_attacked(6, BLACK)
        {
            list.push(Move::new(4, 6, FLAG_CASTLE_KING));
        }
        if (board.castling & CASTLE_WQ) != 0
            && (occ & (bit(1) | bit(2) | bit(3))) == 0
            && (board.piece_bb(WHITE, ROOK) & bit(0)) != 0
            && !board.is_square_attacked(4, BLACK)
            && !board.is_square_attacked(3, BLACK)
            && !board.is_square_attacked(2, BLACK)
        {
            list.push(Move::new(4, 2, FLAG_CASTLE_QUEEN));
        }
    } else if us == BLACK && ksq == 60 {
        if (board.castling & CASTLE_BK) != 0
            && (occ & (bit(61) | bit(62))) == 0
            && (board.piece_bb(BLACK, ROOK) & bit(63)) != 0
            && !board.is_square_attacked(60, WHITE)
            && !board.is_square_attacked(61, WHITE)
            && !board.is_square_attacked(62, WHITE)
        {
            list.push(Move::new(60, 62, FLAG_CASTLE_KING));
        }
        if (board.castling & CASTLE_BQ) != 0
            && (occ & (bit(57) | bit(58) | bit(59))) == 0
            && (board.piece_bb(BLACK, ROOK) & bit(56)) != 0
            && !board.is_square_attacked(60, WHITE)
            && !board.is_square_attacked(59, WHITE)
            && !board.is_square_attacked(58, WHITE)
        {
            list.push(Move::new(60, 58, FLAG_CASTLE_QUEEN));
        }
    }
}

pub fn perft(board: &mut Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    generate_moves(board, &mut list, false);
    let mut nodes = 0u64;
    for i in 0..list.len {
        if board.make_move(list.get_move(i)) {
            nodes += if depth == 1 { 1 } else { perft(board, depth - 1) };
            board.unmake_move();
        }
    }
    nodes
}
