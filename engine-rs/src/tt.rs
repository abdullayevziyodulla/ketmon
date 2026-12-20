// Cache-friendly 2-Bucket Transposition Table (16 bytes/entry, depth-preferred + always-replace).
use crate::types::{Move, MATE_THRESHOLD};

pub const TT_NONE: u8 = 0;
pub const TT_EXACT: u8 = 1;
pub const TT_LOWER: u8 = 2;
pub const TT_UPPER: u8 = 3;
pub const EVAL_NONE: i32 = -32_000;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TTEntry {
    pub key: u64,
    pub mv: u16,
    pub score: i16,
    pub depth: i8,
    pub flags: u8, // bits 0..1 = bound, bits 2..7 = generation (0..63)
    pub eval: i16, // cached raw static eval (EVAL_NONE if absent)
}

impl Default for TTEntry {
    fn default() -> Self {
        TTEntry {
            key: 0,
            mv: 0,
            score: 0,
            depth: 0,
            flags: 0,
            eval: EVAL_NONE as i16,
        }
    }
}

#[derive(Copy, Clone)]
pub struct TTProbe {
    pub mv: Move,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: u8,
}

pub struct TranspositionTable {
    entries: Vec<TTEntry>,
    bucket_mask: usize,
    generation: u8,
}

impl TranspositionTable {
    pub fn new(size_mb: usize) -> Self {
        let mut tt = TranspositionTable {
            entries: Vec::new(),
            bucket_mask: 0,
            generation: 0,
        };
        tt.resize(size_mb);
        tt
    }

    pub fn resize(&mut self, size_mb: usize) {
        let mb = size_mb.clamp(1, 1024);
        let max_entries = (mb * 1024 * 1024) / std::mem::size_of::<TTEntry>();
        let mut buckets = 1usize;
        while (buckets << 2) <= max_entries {
            buckets <<= 1;
        }
        self.bucket_mask = buckets - 1;
        self.entries = vec![TTEntry::default(); buckets * 2];
        self.generation = 0;
    }

    pub fn clear(&mut self) {
        self.entries.fill(TTEntry::default());
        self.generation = 0;
    }

    #[inline(always)]
    pub fn new_search(&mut self) {
        self.generation = (self.generation + 1) & 63;
    }

    #[inline(always)]
    pub fn probe(&self, hash: u64, ply: usize) -> Option<TTProbe> {
        let base = ((hash as usize) & self.bucket_mask) << 1;
        let e0 = unsafe { *self.entries.get_unchecked(base) };
        let entry = if (e0.flags & 3) != TT_NONE && e0.key == hash {
            e0
        } else {
            let e1 = unsafe { *self.entries.get_unchecked(base + 1) };
            if (e1.flags & 3) != TT_NONE && e1.key == hash {
                e1
            } else {
                return None;
            }
        };

        let mut score = entry.score as i32;
        if score >= MATE_THRESHOLD {
            score -= ply as i32;
        } else if score <= -MATE_THRESHOLD {
            score += ply as i32;
        }

        Some(TTProbe {
            mv: Move(entry.mv),
            score,
            eval: entry.eval as i32,
            depth: entry.depth as i32,
            bound: entry.flags & 3,
        })
    }

    #[inline(always)]
    pub fn store(
        &mut self,
        hash: u64,
        depth: i32,
        score: i32,
        eval: i32,
        bound: u8,
        best_move: Move,
        ply: usize,
    ) {
        let base = ((hash as usize) & self.bucket_mask) << 1;
        let s1 = base + 1;

        let mut stored_score = score;
        if stored_score >= MATE_THRESHOLD {
            stored_score += ply as i32;
        } else if stored_score <= -MATE_THRESHOLD {
            stored_score -= ply as i32;
        }
        let d8 = depth.clamp(-128, 127) as i8;
        let flags = bound | (self.generation << 2);
        let stored_eval = eval.clamp(EVAL_NONE, 31_000) as i16;

        let e0 = self.entries[base];
        let b0 = e0.flags & 3;
        if b0 != TT_NONE && e0.key == hash {
            if bound == TT_EXACT || d8 >= e0.depth - 1 || (e0.flags >> 2) != self.generation {
                let mv = if !best_move.is_none() { best_move.0 } else { e0.mv };
                let ev = if eval != EVAL_NONE { stored_eval } else { e0.eval };
                self.entries[base] = TTEntry {
                    key: hash,
                    mv,
                    score: stored_score as i16,
                    depth: d8,
                    flags,
                    eval: ev,
                };
            }
            return;
        }

        let e1 = self.entries[s1];
        let b1 = e1.flags & 3;
        if b1 != TT_NONE && e1.key == hash {
            let mv = if !best_move.is_none() { best_move.0 } else { e1.mv };
            let ev = if eval != EVAL_NONE { stored_eval } else { e1.eval };
            let updated = TTEntry {
                key: hash,
                mv,
                score: stored_score as i16,
                depth: d8,
                flags,
                eval: ev,
            };
            if d8 >= e0.depth || (e0.flags >> 2) != self.generation {
                self.entries[base] = updated;
            } else {
                self.entries[s1] = updated;
            }
            return;
        }

        let new_entry = TTEntry {
            key: hash,
            mv: best_move.0,
            score: stored_score as i16,
            depth: d8,
            flags,
            eval: stored_eval,
        };

        if b0 == TT_NONE || (e0.flags >> 2) != self.generation || d8 >= e0.depth {
            if b0 != TT_NONE {
                self.entries[s1] = e0; // Demote evicted Slot 0 -> Slot 1
            }
            self.entries[base] = new_entry;
        } else if d8 > 0 || b1 == TT_NONE || (e1.flags >> 2) != self.generation || e1.depth <= 0 {
            // Never let depth-0 qsearch entries evict fresh main-search entries in Slot 1
            self.entries[s1] = new_entry;
        }
    }

    pub fn hashfull(&self) -> u32 {
        let sample = 1000.min(self.entries.len());
        let mut used = 0u32;
        for e in &self.entries[..sample] {
            if (e.flags & 3) != TT_NONE && (e.flags >> 2) == self.generation {
                used += 1;
            }
        }
        (used * 1000) / (sample as u32)
    }
}
