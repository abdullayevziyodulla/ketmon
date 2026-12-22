// Lockless Shared 2-Bucket Transposition Table (16 bytes/entry, XOR-verified atomic slots).
// Safe for concurrent multi-threaded Lazy SMP probing and storing with zero mutex overhead.
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use crate::types::{Move, MATE_THRESHOLD};

pub const TT_NONE: u8 = 0;
pub const TT_EXACT: u8 = 1;
pub const TT_LOWER: u8 = 2;
pub const TT_UPPER: u8 = 3;
pub const EVAL_NONE: i32 = -32_000;

#[inline(always)]
fn pack_data(mv: u16, score: i16, eval: i16, depth: i8, flags: u8) -> u64 {
    (mv as u64)
        | (((score as u16) as u64) << 16)
        | (((eval as u16) as u64) << 32)
        | (((depth as u8) as u64) << 48)
        | ((flags as u64) << 56)
}

#[inline(always)]
fn unpack_mv(data: u64) -> u16 {
    (data & 0xFFFF) as u16
}

#[inline(always)]
fn unpack_score(data: u64) -> i16 {
    ((data >> 16) & 0xFFFF) as u16 as i16
}

#[inline(always)]
fn unpack_eval(data: u64) -> i16 {
    ((data >> 32) & 0xFFFF) as u16 as i16
}

#[inline(always)]
fn unpack_depth(data: u64) -> i8 {
    ((data >> 48) & 0xFF) as u8 as i8
}

#[inline(always)]
fn unpack_flags(data: u64) -> u8 {
    ((data >> 56) & 0xFF) as u8
}

#[repr(C)]
struct AtomicTTEntry {
    key_xor: AtomicU64,
    data: AtomicU64,
}

impl AtomicTTEntry {
    #[inline(always)]
    fn empty() -> Self {
        let d = pack_data(0, 0, EVAL_NONE as i16, 0, TT_NONE);
        AtomicTTEntry {
            key_xor: AtomicU64::new(d),
            data: AtomicU64::new(d),
        }
    }

    #[inline(always)]
    fn load(&self) -> (u64, u64) {
        let d = self.data.load(Ordering::Relaxed);
        let k = self.key_xor.load(Ordering::Relaxed) ^ d;
        (k, d)
    }

    #[inline(always)]
    fn store(&self, key: u64, data: u64) {
        self.key_xor.store(key ^ data, Ordering::Relaxed);
        self.data.store(data, Ordering::Relaxed);
    }

    #[inline(always)]
    fn clear(&self) {
        let d = pack_data(0, 0, EVAL_NONE as i16, 0, TT_NONE);
        self.key_xor.store(d, Ordering::Relaxed);
        self.data.store(d, Ordering::Relaxed);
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
    entries: Vec<AtomicTTEntry>,
    bucket_mask: usize,
    generation: AtomicU8,
}

impl TranspositionTable {
    pub fn new(size_mb: usize) -> Self {
        let mb = size_mb.clamp(1, 4096);
        let max_entries = (mb * 1024 * 1024) / std::mem::size_of::<AtomicTTEntry>();
        let mut buckets = 1usize;
        while (buckets << 2) <= max_entries {
            buckets <<= 1;
        }
        let total = buckets * 2;
        let mut entries = Vec::with_capacity(total);
        for _ in 0..total {
            entries.push(AtomicTTEntry::empty());
        }
        TranspositionTable {
            entries,
            bucket_mask: buckets - 1,
            generation: AtomicU8::new(0),
        }
    }

    pub fn clear(&self) {
        for e in &self.entries {
            e.clear();
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn new_search(&self) {
        let prev = self.generation.load(Ordering::Relaxed);
        self.generation.store((prev + 1) & 63, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn probe(&self, hash: u64, ply: usize) -> Option<TTProbe> {
        let base = ((hash as usize) & self.bucket_mask) << 1;
        let (k0, d0) = unsafe { self.entries.get_unchecked(base).load() };
        let data = if (unpack_flags(d0) & 3) != TT_NONE && k0 == hash {
            d0
        } else {
            let (k1, d1) = unsafe { self.entries.get_unchecked(base + 1).load() };
            if (unpack_flags(d1) & 3) != TT_NONE && k1 == hash {
                d1
            } else {
                return None;
            }
        };

        let mut score = unpack_score(data) as i32;
        if score >= MATE_THRESHOLD {
            score -= ply as i32;
        } else if score <= -MATE_THRESHOLD {
            score += ply as i32;
        }

        Some(TTProbe {
            mv: Move(unpack_mv(data)),
            score,
            eval: unpack_eval(data) as i32,
            depth: unpack_depth(data) as i32,
            bound: unpack_flags(data) & 3,
        })
    }

    #[inline(always)]
    pub fn store(
        &self,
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
        let gen = self.generation.load(Ordering::Relaxed);

        let mut stored_score = score;
        if stored_score >= MATE_THRESHOLD {
            stored_score += ply as i32;
        } else if stored_score <= -MATE_THRESHOLD {
            stored_score -= ply as i32;
        }
        let d8 = depth.clamp(-128, 127) as i8;
        let flags = bound | (gen << 2);
        let stored_eval = eval.clamp(EVAL_NONE, 31_000) as i16;

        let e0_slot = unsafe { self.entries.get_unchecked(base) };
        let e1_slot = unsafe { self.entries.get_unchecked(s1) };

        let (k0, d0) = e0_slot.load();
        let f0 = unpack_flags(d0);
        let b0 = f0 & 3;
        let depth0 = unpack_depth(d0);

        if b0 != TT_NONE && k0 == hash {
            if bound == TT_EXACT || d8 >= depth0 - 1 || (f0 >> 2) != gen {
                let mv = if !best_move.is_none() { best_move.0 } else { unpack_mv(d0) };
                let ev = if eval != EVAL_NONE { stored_eval } else { unpack_eval(d0) };
                let nd = pack_data(mv, stored_score as i16, ev, d8, flags);
                e0_slot.store(hash, nd);
            }
            return;
        }

        let (k1, d1) = e1_slot.load();
        let f1 = unpack_flags(d1);
        let b1 = f1 & 3;
        let depth1 = unpack_depth(d1);

        if b1 != TT_NONE && k1 == hash {
            let mv = if !best_move.is_none() { best_move.0 } else { unpack_mv(d1) };
            let ev = if eval != EVAL_NONE { stored_eval } else { unpack_eval(d1) };
            let nd = pack_data(mv, stored_score as i16, ev, d8, flags);
            if d8 >= depth0 || (f0 >> 2) != gen {
                e0_slot.store(hash, nd);
            } else {
                e1_slot.store(hash, nd);
            }
            return;
        }

        let new_data = pack_data(best_move.0, stored_score as i16, stored_eval, d8, flags);

        if b0 == TT_NONE || (f0 >> 2) != gen || d8 >= depth0 {
            if b0 != TT_NONE {
                e1_slot.store(k0, d0); // Demote evicted Slot 0 -> Slot 1
            }
            e0_slot.store(hash, new_data);
        } else if d8 > 0 || b1 == TT_NONE || (f1 >> 2) != gen || depth1 <= 0 {
            // Never let depth-0 qsearch entries evict fresh main-search entries in Slot 1
            e1_slot.store(hash, new_data);
        }
    }

    pub fn hashfull(&self) -> u32 {
        let sample = 1000.min(self.entries.len());
        let gen = self.generation.load(Ordering::Relaxed);
        let mut used = 0u32;
        for e in &self.entries[..sample] {
            let (_, d) = e.load();
            let f = unpack_flags(d);
            if (f & 3) != TT_NONE && (f >> 2) == gen {
                used += 1;
            }
        }
        (used * 1000) / (sample as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn test_lockless_tt_concurrent_access() {
        let tt = Arc::new(TranspositionTable::new(4));
        tt.new_search();
        let mut handles = Vec::new();
        for tid in 0..4u64 {
            let t = Arc::clone(&tt);
            handles.push(thread::spawn(move || {
                for i in 0..5000u64 {
                    let h = (i.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (tid * 1337);
                    t.store(h, (i % 12) as i32, (i % 400) as i32 - 200, 15, TT_EXACT, Move((i as u16) | 1), 2);
                    if let Some(p) = t.probe(h, 2) {
                        assert!(p.depth >= 0 && p.depth < 12);
                        assert!(p.score >= -200 && p.score < 200);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }
}
