// 64-bit Bitboard + Mailbox Board with O(1) incremental Zobrist, Pawn Hash, and PeSTO accumulators.
use crate::attacks::{bishop_attacks, rook_attacks, tables};
use crate::bitboard::{bit, DARK_SQUARES, LIGHT_SQUARES};
use crate::movegen::{generate_moves, MoveList};
use crate::pst::{PHASE_WEIGHT, SIGNED_EG, SIGNED_MG};
use crate::types::*;
use crate::zobrist;

const CASTLE_MASK: [u8; 64] = {
    let mut m = [15u8; 64];
    m[0] &= !CASTLE_WQ;
    m[4] &= !(CASTLE_WK | CASTLE_WQ);
    m[7] &= !CASTLE_WK;
    m[56] &= !CASTLE_BQ;
    m[60] &= !(CASTLE_BK | CASTLE_BQ);
    m[63] &= !CASTLE_BK;
    m
};

#[derive(Copy, Clone, Default)]
pub struct UndoState {
    pub mv: Move,
    pub captured: u8,
    pub castling: u8,
    pub ep_sq: u8,
    pub halfmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
    pub mg: i32,
    pub eg: i32,
    pub phase: i32,
}

#[derive(Clone)]
pub struct Board {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub mailbox: [u8; 64],
    pub side: usize,
    pub castling: u8,
    pub ep_sq: u8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
    pub mg: i32,
    pub eg: i32,
    pub phase: i32,
    pub history: Vec<UndoState>,
}

impl Board {
    pub fn new() -> Self {
        let mut b = Self::empty();
        b.load_fen(START_FEN).expect("valid START_FEN");
        b
    }

    pub fn empty() -> Self {
        Board {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [NO_PIECE; 64],
            side: WHITE,
            castling: 0,
            ep_sq: NO_SQ,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            pawn_hash: 0,
            mg: 0,
            eg: 0,
            phase: 0,
            history: Vec::with_capacity(1024),
        }
    }

    #[inline(always)]
    pub fn piece_bb(&self, color: usize, piece: usize) -> u64 {
        self.pieces[piece] & self.colors[color]
    }

    #[inline(always)]
    pub fn occ(&self) -> u64 {
        self.colors[WHITE] | self.colors[BLACK]
    }

    #[inline(always)]
    pub fn king_sq(&self, color: usize) -> usize {
        (self.pieces[KING] & self.colors[color]).trailing_zeros() as usize
    }

    #[inline(always)]
    pub fn put_piece(&mut self, color: usize, piece: usize, sq: usize) {
        let b = bit(sq);
        self.pieces[piece] |= b;
        self.colors[color] |= b;
        self.mailbox[sq] = piece as u8;

        let z = zobrist::keys().piece[color][piece][sq];
        self.hash ^= z;
        if piece == PAWN {
            self.pawn_hash ^= z;
        }
        self.mg += SIGNED_MG[color][piece][sq];
        self.eg += SIGNED_EG[color][piece][sq];
        self.phase += PHASE_WEIGHT[piece];
    }

    #[inline(always)]
    pub fn remove_piece(&mut self, color: usize, piece: usize, sq: usize) {
        let b = bit(sq);
        self.pieces[piece] ^= b;
        self.colors[color] ^= b;
        self.mailbox[sq] = NO_PIECE;

        let z = zobrist::keys().piece[color][piece][sq];
        self.hash ^= z;
        if piece == PAWN {
            self.pawn_hash ^= z;
        }
        self.mg -= SIGNED_MG[color][piece][sq];
        self.eg -= SIGNED_EG[color][piece][sq];
        self.phase -= PHASE_WEIGHT[piece];
    }

    #[inline(always)]
    pub fn move_piece(&mut self, color: usize, piece: usize, from: usize, to: usize) {
        let mask = bit(from) | bit(to);
        self.pieces[piece] ^= mask;
        self.colors[color] ^= mask;
        self.mailbox[from] = NO_PIECE;
        self.mailbox[to] = piece as u8;

        let zp = &zobrist::keys().piece[color][piece];
        let z = zp[from] ^ zp[to];
        self.hash ^= z;
        if piece == PAWN {
            self.pawn_hash ^= z;
        }
        self.mg += SIGNED_MG[color][piece][to] - SIGNED_MG[color][piece][from];
        self.eg += SIGNED_EG[color][piece][to] - SIGNED_EG[color][piece][from];
    }

    #[inline(always)]
    fn put_raw(&mut self, color: usize, piece: usize, sq: usize) {
        let b = bit(sq);
        self.pieces[piece] |= b;
        self.colors[color] |= b;
        self.mailbox[sq] = piece as u8;
    }

    #[inline(always)]
    fn remove_raw(&mut self, color: usize, piece: usize, sq: usize) {
        let b = bit(sq);
        self.pieces[piece] ^= b;
        self.colors[color] ^= b;
        self.mailbox[sq] = NO_PIECE;
    }

    #[inline(always)]
    fn move_raw(&mut self, color: usize, piece: usize, from: usize, to: usize) {
        let mask = bit(from) | bit(to);
        self.pieces[piece] ^= mask;
        self.colors[color] ^= mask;
        self.mailbox[from] = NO_PIECE;
        self.mailbox[to] = piece as u8;
    }

    pub fn load_fen(&mut self, fen: &str) -> Result<(), String> {
        *self = Self::empty();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 2 {
            return Err(format!("Invalid FEN: {}", fen));
        }

        let rows: Vec<&str> = parts[0].split('/').collect();
        if rows.len() != 8 {
            return Err(format!("Invalid FEN rows: {}", fen));
        }

        for (r_idx, row) in rows.iter().enumerate() {
            let rank = 7 - r_idx;
            let mut file = 0usize;
            for ch in row.chars() {
                if let Some(d) = ch.to_digit(10) {
                    file += d as usize;
                } else {
                    let (color, piece) = match ch {
                        'P' => (WHITE, PAWN),
                        'N' => (WHITE, KNIGHT),
                        'B' => (WHITE, BISHOP),
                        'R' => (WHITE, ROOK),
                        'Q' => (WHITE, QUEEN),
                        'K' => (WHITE, KING),
                        'p' => (BLACK, PAWN),
                        'n' => (BLACK, KNIGHT),
                        'b' => (BLACK, BISHOP),
                        'r' => (BLACK, ROOK),
                        'q' => (BLACK, QUEEN),
                        'k' => (BLACK, KING),
                        _ => return Err(format!("Invalid FEN char '{}'", ch)),
                    };
                    if file >= 8 {
                        return Err(format!("FEN rank overflow in {}", fen));
                    }
                    self.put_piece(color, piece, make_sq(rank, file));
                    file += 1;
                }
            }
            if file != 8 {
                return Err(format!("Invalid FEN rank width in {}", fen));
            }
        }

        self.side = if parts[1] == "b" { BLACK } else { WHITE };

        let castle_str = parts.get(2).copied().unwrap_or("-");
        let mut c = 0u8;
        if castle_str != "-" {
            if castle_str.contains('K') { c |= CASTLE_WK; }
            if castle_str.contains('Q') { c |= CASTLE_WQ; }
            if castle_str.contains('k') { c |= CASTLE_BK; }
            if castle_str.contains('q') { c |= CASTLE_BQ; }
        }
        self.castling = c;

        let ep_str = parts.get(3).copied().unwrap_or("-");
        self.ep_sq = if ep_str == "-" {
            NO_SQ
        } else {
            str_to_sq(ep_str).map(|s| s as u8).unwrap_or(NO_SQ)
        };

        self.halfmove = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        self.fullmove = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);

        let zk = zobrist::keys();
        self.hash ^= zk.castling[self.castling as usize];
        if self.ep_sq != NO_SQ {
            self.hash ^= zk.ep[(self.ep_sq & 7) as usize];
        }
        if self.side == BLACK {
            self.hash ^= zk.side;
        }
        Ok(())
    }

    pub fn to_fen(&self) -> String {
        let mut out = String::with_capacity(80);
        for rank in (0..8).rev() {
            let mut empty = 0u8;
            for file in 0..8 {
                let sq = make_sq(rank, file);
                let p = self.mailbox[sq];
                if p == NO_PIECE {
                    empty += 1;
                } else {
                    if empty > 0 {
                        out.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    let color = if (self.colors[WHITE] & bit(sq)) != 0 { WHITE } else { BLACK };
                    out.push(piece_char(color, p as usize));
                }
            }
            if empty > 0 {
                out.push((b'0' + empty) as char);
            }
            if rank > 0 {
                out.push('/');
            }
        }
        out.push_str(if self.side == WHITE { " w " } else { " b " });
        if self.castling == 0 {
            out.push('-');
        } else {
            if (self.castling & CASTLE_WK) != 0 { out.push('K'); }
            if (self.castling & CASTLE_WQ) != 0 { out.push('Q'); }
            if (self.castling & CASTLE_BK) != 0 { out.push('k'); }
            if (self.castling & CASTLE_BQ) != 0 { out.push('q'); }
        }
        out.push(' ');
        if self.ep_sq == NO_SQ {
            out.push('-');
        } else {
            out.push_str(&sq_to_str(self.ep_sq as usize));
        }
        out.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        out
    }

    pub fn to_ascii(&self) -> String {
        let mut s = String::from("\n  +---+---+---+---+---+---+---+---+\n");
        for rank in (0..8).rev() {
            s.push_str(&format!("{} |", rank + 1));
            for file in 0..8 {
                let sq = make_sq(rank, file);
                let p = self.mailbox[sq];
                let ch = if p == NO_PIECE {
                    ' '
                } else {
                    let color = if (self.colors[WHITE] & bit(sq)) != 0 { WHITE } else { BLACK };
                    piece_char(color, p as usize)
                };
                s.push_str(&format!(" {} |", ch));
            }
            s.push_str("\n  +---+---+---+---+---+---+---+---+\n");
        }
        s.push_str("    a   b   c   d   e   f   g   h\n");
        s.push_str(&format!("FEN: {}\nKey: {:016x}\n", self.to_fen(), self.hash));
        s
    }

    pub fn compute_hash(&self) -> u64 {
        let zk = zobrist::keys();
        let mut h = 0u64;
        for color in 0..2 {
            for piece in 0..6 {
                let mut bb = self.piece_bb(color, piece);
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    h ^= zk.piece[color][piece][sq];
                }
            }
        }
        h ^= zk.castling[self.castling as usize];
        if self.ep_sq != NO_SQ {
            h ^= zk.ep[(self.ep_sq & 7) as usize];
        }
        if self.side == BLACK {
            h ^= zk.side;
        }
        h
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: usize, by_color: usize) -> bool {
        let t = tables();
        let enemies = self.colors[by_color];
        if (t.pawn[by_color ^ 1][sq] & self.pieces[PAWN] & enemies) != 0 {
            return true;
        }
        if (t.knight[sq] & self.pieces[KNIGHT] & enemies) != 0 {
            return true;
        }
        if (t.king[sq] & self.pieces[KING] & enemies) != 0 {
            return true;
        }
        let occ = self.occ();
        let diag_sliders = (self.pieces[BISHOP] | self.pieces[QUEEN]) & enemies;
        if (bishop_attacks(sq, occ) & diag_sliders) != 0 {
            return true;
        }
        let ortho_sliders = (self.pieces[ROOK] | self.pieces[QUEEN]) & enemies;
        if (rook_attacks(sq, occ) & ortho_sliders) != 0 {
            return true;
        }
        false
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.is_square_attacked(self.king_sq(self.side), self.side ^ 1)
    }

    #[inline(always)]
    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        let t = tables();
        let wp = t.pawn[BLACK][sq] & self.piece_bb(WHITE, PAWN);
        let bp = t.pawn[WHITE][sq] & self.piece_bb(BLACK, PAWN);
        let kn = t.knight[sq] & self.pieces[KNIGHT];
        let kg = t.king[sq] & self.pieces[KING];
        let bq = bishop_attacks(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]);
        let rq = rook_attacks(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]);
        wp | bp | kn | kg | bq | rq
    }

    pub fn make_move(&mut self, mv: Move) -> bool {
        let from = mv.from_sq();
        let to = mv.to_sq();
        let flag = mv.flag();
        let us = self.side;
        let them = us ^ 1;
        let moved = self.mailbox[from] as usize;
        let captured = if flag == FLAG_EN_PASSANT {
            PAWN as u8
        } else {
            self.mailbox[to]
        };

        self.history.push(UndoState {
            mv,
            captured,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
            mg: self.mg,
            eg: self.eg,
            phase: self.phase,
        });

        let zk = zobrist::keys();
        self.hash ^= zk.castling[self.castling as usize];
        if self.ep_sq != NO_SQ {
            self.hash ^= zk.ep[(self.ep_sq & 7) as usize];
            self.ep_sq = NO_SQ;
        }

        if moved == PAWN || captured != NO_PIECE {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }
        if us == BLACK {
            self.fullmove += 1;
        }

        match flag {
            FLAG_QUIET => {
                self.move_piece(us, moved, from, to);
            }
            FLAG_DOUBLE_PAWN => {
                self.move_piece(us, PAWN, from, to);
                self.ep_sq = if us == WHITE { (from + 8) as u8 } else { (from - 8) as u8 };
            }
            FLAG_CASTLE_KING => {
                self.move_piece(us, KING, from, to);
                self.move_piece(us, ROOK, from + 3, from + 1);
            }
            FLAG_CASTLE_QUEEN => {
                self.move_piece(us, KING, from, to);
                self.move_piece(us, ROOK, from - 4, from - 1);
            }
            FLAG_CAPTURE => {
                self.remove_piece(them, captured as usize, to);
                self.move_piece(us, moved, from, to);
            }
            FLAG_EN_PASSANT => {
                let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
                self.remove_piece(them, PAWN, cap_sq);
                self.move_piece(us, PAWN, from, to);
            }
            _ => {
                // Promotions (quiet or capture)
                if captured != NO_PIECE {
                    self.remove_piece(them, captured as usize, to);
                }
                self.remove_piece(us, PAWN, from);
                self.put_piece(us, mv.promo_piece(), to);
            }
        }

        self.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        self.side = them;

        self.hash ^= zk.castling[self.castling as usize] ^ zk.side;
        if self.ep_sq != NO_SQ {
            self.hash ^= zk.ep[(self.ep_sq & 7) as usize];
        }

        if self.is_square_attacked(self.king_sq(us), them) {
            self.unmake_move();
            return false;
        }
        true
    }

    pub fn unmake_move(&mut self) {
        let undo = self.history.pop().expect("empty history on unmake_move");
        self.side ^= 1;
        let us = self.side;
        let them = us ^ 1;
        if us == BLACK {
            self.fullmove -= 1;
        }

        let mv = undo.mv;
        let from = mv.from_sq();
        let to = mv.to_sq();
        let flag = mv.flag();

        match flag {
            FLAG_QUIET | FLAG_DOUBLE_PAWN => {
                let moved = self.mailbox[to] as usize;
                self.move_raw(us, moved, to, from);
            }
            FLAG_CASTLE_KING => {
                self.move_raw(us, KING, to, from);
                self.move_raw(us, ROOK, from + 1, from + 3);
            }
            FLAG_CASTLE_QUEEN => {
                self.move_raw(us, KING, to, from);
                self.move_raw(us, ROOK, from - 1, from - 4);
            }
            FLAG_CAPTURE => {
                let moved = self.mailbox[to] as usize;
                self.move_raw(us, moved, to, from);
                self.put_raw(them, undo.captured as usize, to);
            }
            FLAG_EN_PASSANT => {
                self.move_raw(us, PAWN, to, from);
                let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
                self.put_raw(them, PAWN, cap_sq);
            }
            _ => {
                self.remove_raw(us, mv.promo_piece(), to);
                self.put_raw(us, PAWN, from);
                if undo.captured != NO_PIECE {
                    self.put_raw(them, undo.captured as usize, to);
                }
            }
        }

        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;
        self.mg = undo.mg;
        self.eg = undo.eg;
        self.phase = undo.phase;
    }

    pub fn make_null_move(&mut self) {
        self.history.push(UndoState {
            mv: Move::NONE,
            captured: NO_PIECE,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
            mg: self.mg,
            eg: self.eg,
            phase: self.phase,
        });
        let zk = zobrist::keys();
        if self.ep_sq != NO_SQ {
            self.hash ^= zk.ep[(self.ep_sq & 7) as usize];
            self.ep_sq = NO_SQ;
        }
        self.side ^= 1;
        self.hash ^= zk.side;
    }

    pub fn unmake_null_move(&mut self) {
        let undo = self.history.pop().expect("empty history on unmake_null_move");
        self.side ^= 1;
        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;
        self.mg = undo.mg;
        self.eg = undo.eg;
        self.phase = undo.phase;
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, color: usize) -> bool {
        ((self.pieces[KNIGHT] | self.pieces[BISHOP] | self.pieces[ROOK] | self.pieces[QUEEN])
            & self.colors[color])
            != 0
    }

    pub fn is_repetition(&self) -> bool {
        let len = self.history.len();
        if len < 2 {
            return false;
        }
        let limit = len.saturating_sub(self.halfmove as usize);
        let mut i = len;
        while i >= limit + 2 {
            i -= 2;
            if self.history[i].mv.is_none() {
                break; // stop at null-move boundary
            }
            if self.history[i].hash == self.hash {
                return true;
            }
        }
        false
    }

    pub fn is_insufficient_material(&self) -> bool {
        if (self.pieces[PAWN] | self.pieces[ROOK] | self.pieces[QUEEN]) != 0 {
            return false;
        }
        let minors = self.pieces[KNIGHT] | self.pieces[BISHOP];
        let count = minors.count_ones();
        if count <= 1 {
            return true;
        }
        if count == 2 && self.pieces[KNIGHT] == 0 {
            let wb = self.piece_bb(WHITE, BISHOP);
            let bb = self.piece_bb(BLACK, BISHOP);
            if wb != 0 && bb != 0 {
                let w_light = (wb & LIGHT_SQUARES) != 0;
                let b_light = (bb & LIGHT_SQUARES) != 0;
                let w_dark = (wb & DARK_SQUARES) != 0;
                let b_dark = (bb & DARK_SQUARES) != 0;
                return (w_light && b_light) || (w_dark && b_dark);
            }
        }
        false
    }

    #[inline(always)]
    pub fn is_draw(&self) -> bool {
        self.halfmove >= 100 || self.is_insufficient_material() || self.is_repetition()
    }

    pub fn parse_uci_move(&mut self, uci: &str) -> Option<Move> {
        if uci.len() < 4 {
            return None;
        }
        let from = str_to_sq(&uci[0..2])?;
        let to = str_to_sq(&uci[2..4])?;
        let promo = if uci.len() >= 5 {
            match uci.as_bytes()[4].to_ascii_lowercase() {
                b'n' => Some(KNIGHT),
                b'b' => Some(BISHOP),
                b'r' => Some(ROOK),
                b'q' => Some(QUEEN),
                _ => None,
            }
        } else {
            None
        };

        let mut list = MoveList::new();
        generate_moves(self, &mut list, false);
        for i in 0..list.len {
            let m = list.moves[i];
            if m.from_sq() == from && m.to_sq() == to {
                let promo_ok = match promo {
                    Some(p) => m.is_promo() && m.promo_piece() == p,
                    None => !m.is_promo(),
                };
                if promo_ok && self.make_move(m) {
                    self.unmake_move();
                    return Some(m);
                }
            }
        }
        None
    }
}
