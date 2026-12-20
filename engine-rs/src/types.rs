// Core engine types: Color, Piece, Square (0..63), and compact 16-bit Move.

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
pub const NO_PIECE: u8 = 6;

pub const NO_SQ: u8 = 64;

// Castling rights bitmask
pub const CASTLE_WK: u8 = 1;
pub const CASTLE_WQ: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;

// Search constants
pub const INF: i32 = 30_000;
pub const MATE_SCORE: i32 = 29_000;
pub const MATE_THRESHOLD: i32 = 28_000;
pub const MAX_PLY: usize = 100;
pub const MAX_MOVES: usize = 256;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// Move flags (4 bits)
pub const FLAG_QUIET: u16 = 0;
pub const FLAG_DOUBLE_PAWN: u16 = 1;
pub const FLAG_CASTLE_KING: u16 = 2;
pub const FLAG_CASTLE_QUEEN: u16 = 3;
pub const FLAG_CAPTURE: u16 = 4;
pub const FLAG_EN_PASSANT: u16 = 5;
pub const FLAG_PROMO_N: u16 = 8;
pub const FLAG_PROMO_B: u16 = 9;
pub const FLAG_PROMO_R: u16 = 10;
pub const FLAG_PROMO_Q: u16 = 11;
pub const FLAG_PROMO_CAP_N: u16 = 12;
pub const FLAG_PROMO_CAP_B: u16 = 13;
pub const FLAG_PROMO_CAP_R: u16 = 14;
pub const FLAG_PROMO_CAP_Q: u16 = 15;

#[derive(Copy, Clone, Eq, PartialEq, Debug, Default)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline(always)]
    pub const fn new(from: usize, to: usize, flag: u16) -> Self {
        Move((from as u16) | ((to as u16) << 6) | (flag << 12))
    }

    #[inline(always)]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn from_sq(self) -> usize {
        (self.0 & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn to_sq(self) -> usize {
        ((self.0 >> 6) & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn flag(self) -> u16 {
        self.0 >> 12
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        (self.flag() & 4) != 0
    }

    #[inline(always)]
    pub const fn is_promo(self) -> bool {
        (self.flag() & 8) != 0
    }

    #[inline(always)]
    pub const fn is_tactical(self) -> bool {
        (self.flag() & 12) != 0
    }

    #[inline(always)]
    pub const fn is_quiet(self) -> bool {
        (self.flag() & 12) == 0
    }

    #[inline(always)]
    pub const fn promo_piece(self) -> usize {
        ((self.flag() & 3) + 1) as usize // 1=N, 2=B, 3=R, 4=Q
    }

    pub fn to_uci(self) -> String {
        if self.is_none() {
            return "0000".to_string();
        }
        let f = self.from_sq();
        let t = self.to_sq();
        let mut s = String::with_capacity(5);
        s.push((b'a' + (f & 7) as u8) as char);
        s.push((b'1' + (f >> 3) as u8) as char);
        s.push((b'a' + (t & 7) as u8) as char);
        s.push((b'1' + (t >> 3) as u8) as char);
        if self.is_promo() {
            let ch = match self.promo_piece() {
                KNIGHT => 'n',
                BISHOP => 'b',
                ROOK => 'r',
                QUEEN => 'q',
                _ => 'q',
            };
            s.push(ch);
        }
        s
    }
}

#[inline(always)]
pub const fn sq_rank(sq: usize) -> usize {
    sq >> 3
}

#[inline(always)]
pub const fn sq_file(sq: usize) -> usize {
    sq & 7
}

#[inline(always)]
pub const fn make_sq(rank: usize, file: usize) -> usize {
    (rank << 3) | file
}

pub fn sq_to_str(sq: usize) -> String {
    let mut s = String::with_capacity(2);
    s.push((b'a' + (sq & 7) as u8) as char);
    s.push((b'1' + (sq >> 3) as u8) as char);
    s
}

pub fn str_to_sq(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 {
        return None;
    }
    let file = b[0].wrapping_sub(b'a');
    let rank = b[1].wrapping_sub(b'1');
    if file < 8 && rank < 8 {
        Some(((rank as usize) << 3) | (file as usize))
    } else {
        None
    }
}

pub fn piece_char(color: usize, piece: usize) -> char {
    const CHARS: [[char; 6]; 2] = [
        ['P', 'N', 'B', 'R', 'Q', 'K'],
        ['p', 'n', 'b', 'r', 'q', 'k'],
    ];
    CHARS[color][piece]
}
