// Lockless Shared 4-Way 64-Byte Cacheline Transposition Table (16 bytes/entry, XOR-verified atomic slots).
// Safe for concurrent multi-threaded Lazy SMP probing and storing with zero mutex overhead.
// Each 4-slot bucket fits in a single 64-byte CPU cacheline, paired with hardware `_mm_prefetch`.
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

#[repr(C, align(64))]
struct TTBucket {
    slots: [AtomicTTEntry; 4],
}

const _: () = assert!(std::mem::size_of::<TTBucket>() == 64);

impl TTBucket {
    #[inline(always)]
    fn empty() -> Self {
        TTBucket {
            slots: [
                AtomicTTEntry::empty(),
                AtomicTTEntry::empty(),
                AtomicTTEntry::empty(),
                AtomicTTEntry::empty(),
            ],
        }
    }

    #[inline(always)]
    fn clear(&self) {
        for s in &self.slots {
            s.clear();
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
    pub tt_pv: bool,
}

pub struct TranspositionTable {
    buckets: Vec<TTBucket>,
    generation: AtomicU8,
}

impl TranspositionTable {
    pub fn new(size_mb: usize) -> Self {
        let mb = size_mb.clamp(1, 4096);
        let num_buckets = ((mb * 1024 * 1024) / std::mem::size_of::<TTBucket>()).max(1);
        let mut buckets = Vec::with_capacity(num_buckets);
        for _ in 0..num_buckets {
            buckets.push(TTBucket::empty());
        }
        TranspositionTable {
            buckets,
            generation: AtomicU8::new(0),
        }
    }

    #[inline(always)]
    fn bucket_index(&self, hash: u64) -> usize {
        (((hash as u128).wrapping_mul(self.buckets.len() as u128)) >> 64) as usize
    }

    #[inline(always)]
    pub fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let idx = self.bucket_index(hash);
            let ptr = self.buckets.as_ptr().add(idx) as *const i8;
            std::arch::x86_64::_mm_prefetch(ptr, std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    pub fn clear(&self) {
        for b in &self.buckets {
            b.clear();
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn new_search(&self) {
        let prev = self.generation.load(Ordering::Relaxed);
        self.generation.store((prev + 1) & 31, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn probe(&self, hash: u64, ply: usize) -> Option<TTProbe> {
        let idx = self.bucket_index(hash);
        let bucket = unsafe { self.buckets.get_unchecked(idx) };

        let mut hit_data = 0u64;
        let mut found = false;
        for i in 0..4 {
            let (k, d) = bucket.slots[i].load();
            if (unpack_flags(d) & 3) != TT_NONE && k == hash {
                hit_data = d;
                found = true;
                break;
            }
        }
        if !found {
            return None;
        }

        let mut score = unpack_score(hit_data) as i32;
        if score >= MATE_THRESHOLD {
            score -= ply as i32;
        } else if score <= -MATE_THRESHOLD {
            score += ply as i32;
        }
        let flags = unpack_flags(hit_data);

        Some(TTProbe {
            mv: Move(unpack_mv(hit_data)),
            score,
            eval: unpack_eval(hit_data) as i32,
            depth: unpack_depth(hit_data) as i32,
            bound: flags & 3,
            tt_pv: (flags & 4) != 0,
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
        tt_pv: bool,
    ) {
        let idx = self.bucket_index(hash);
        let bucket = unsafe { self.buckets.get_unchecked(idx) };
        let gen = self.generation.load(Ordering::Relaxed);

        let mut stored_score = score;
        if stored_score >= MATE_THRESHOLD {
            stored_score += ply as i32;
        } else if stored_score <= -MATE_THRESHOLD {
            stored_score -= ply as i32;
        }
        let d8 = depth.clamp(-128, 127) as i8;
        let pv_bit = if tt_pv { 4u8 } else { 0u8 };
        let flags = bound | pv_bit | (gen << 3);
        let stored_eval = eval.clamp(EVAL_NONE, 31_000) as i16;

        let mut replace_idx = 0usize;
        let mut worst_quality = i32::MAX;
        let mut worst_is_empty = false;
        let mut worst_age = 0i32;
        let mut worst_depth = i8::MAX;

        for i in 0..4 {
            let (k, d) = bucket.slots[i].load();
            let f = unpack_flags(d);
            let b = f & 3;
            let slot_depth = unpack_depth(d);
            let slot_gen = f >> 3;

            if b != TT_NONE && k == hash {
                // Exact hash match: update in-place if deeper, exact, or new generation
                if bound == TT_EXACT || d8 >= slot_depth - 2 || slot_gen != gen {
                    let mv = if !best_move.is_none() { best_move.0 } else { unpack_mv(d) };
                    let ev = if eval != EVAL_NONE { stored_eval } else { unpack_eval(d) };
                    let nd = pack_data(mv, stored_score as i16, ev, d8, flags | (f & 4));
                    bucket.slots[i].store(hash, nd);
                }
                return;
            }

            if b == TT_NONE {
                replace_idx = i;
                worst_is_empty = true;
                worst_quality = i32::MIN;
                continue;
            }

            if !worst_is_empty {
                let age_diff = ((gen.wrapping_sub(slot_gen)) & 31) as i32;
                let quality = (slot_depth as i32) - 8 * age_diff;
                if quality < worst_quality {
                    worst_quality = quality;
                    replace_idx = i;
                    worst_age = age_diff;
                    worst_depth = slot_depth;
                }
            }
        }

        // Never let depth-0 qsearch evict a bucket full of fresh main-search entries
        if d8 > 0 || worst_is_empty || worst_age > 0 || worst_depth <= 0 {
            let new_data = pack_data(best_move.0, stored_score as i16, stored_eval, d8, flags);
            bucket.slots[replace_idx].store(hash, new_data);
        }
    }

    pub fn hashfull(&self) -> u32 {
        let sample_buckets = 250.min(self.buckets.len());
        let gen = self.generation.load(Ordering::Relaxed);
        let mut used = 0u32;
        for b in &self.buckets[..sample_buckets] {
            for s in &b.slots {
                let (_, d) = s.load();
                let f = unpack_flags(d);
                if (f & 3) != TT_NONE && (f >> 3) == gen {
                    used += 1;
                }
            }
        }
        (used * 1000) / ((sample_buckets * 4) as u32)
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
                    t.prefetch(h);
                    t.store(
                        h,
                        (i % 12) as i32,
                        (i % 400) as i32 - 200,
                        15,
                        TT_EXACT,
                        Move((i as u16) | 1),
                        2,
                        (i & 1) == 0,
                    );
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
