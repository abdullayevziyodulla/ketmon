import { MATE_THRESHOLD } from './constants.js';

export const TT_NONE = 0;
export const TT_EXACT = 1;
export const TT_LOWER = 2;
export const TT_UPPER = 3;

const ENTRY_BYTES = 16;

// 2-Bucket Transposition Table (same MB budget, dramatically fewer hash collisions):
// Slot 0 = Depth-preferred (demotes evicted entry into Slot 1)
// Slot 1 = Always-replace (keeps recent search subtrees hot)
export class TranspositionTable {
  constructor(sizeMB = 32) {
    this.generation = 0;
    this.resize(sizeMB);
  }

  resize(sizeMB) {
    const clampedMB = Math.max(1, Math.min(512, sizeMB | 0));
    const maxEntries = Math.floor((clampedMB * 1024 * 1024) / ENTRY_BYTES);
    let buckets = 1;
    while ((buckets << 2) <= maxEntries) buckets <<= 1;

    this.buckets = buckets;
    this.bucketMask = buckets - 1;
    this.size = buckets * 2;
    this.keysLo = new Uint32Array(this.size);
    this.keysHi = new Uint32Array(this.size);
    this.moves = new Int32Array(this.size);
    this.scores = new Int16Array(this.size);
    this.depths = new Int8Array(this.size);
    // flags packs: bits 0..1 = bound type (0..3), bits 2..7 = generation (0..63)
    this.flags = new Uint8Array(this.size);
    this.generation = 0;
  }

  clear() {
    this.keysLo.fill(0);
    this.keysHi.fill(0);
    this.moves.fill(0);
    this.scores.fill(0);
    this.depths.fill(0);
    this.flags.fill(0);
    this.generation = 0;
  }

  newSearch() {
    this.generation = (this.generation + 1) & 63;
  }

  // Checks both slots in the bucket (cache-line adjacent). Returns entry index (>= 0) or -1 on miss.
  probeIndex(hashLo, hashHi) {
    const base = (hashLo & this.bucketMask) << 1;
    if (
      (this.flags[base] & 3) !== TT_NONE &&
      this.keysLo[base] === hashLo &&
      this.keysHi[base] === hashHi
    ) {
      return base;
    }
    const s1 = base + 1;
    if (
      (this.flags[s1] & 3) !== TT_NONE &&
      this.keysLo[s1] === hashLo &&
      this.keysHi[s1] === hashHi
    ) {
      return s1;
    }
    return -1;
  }

  getScore(idx, ply) {
    let s = this.scores[idx];
    if (s >= MATE_THRESHOLD) s -= ply;
    else if (s <= -MATE_THRESHOLD) s += ply;
    return s;
  }

  getBound(idx) {
    return this.flags[idx] & 3;
  }

  writeSlot(idx, hashLo, hashHi, depth, storedScore, bound, bestMove, sameKey) {
    this.keysLo[idx] = hashLo;
    this.keysHi[idx] = hashHi;
    this.depths[idx] = depth;
    this.scores[idx] = storedScore;
    this.flags[idx] = bound | (this.generation << 2);
    if (bestMove !== 0 || !sameKey) {
      this.moves[idx] = bestMove;
    }
  }

  store(hashLo, hashHi, depth, score, bound, bestMove, ply) {
    const base = (hashLo & this.bucketMask) << 1;
    const s1 = base + 1;

    let storedScore = score;
    if (storedScore >= MATE_THRESHOLD) storedScore += ply;
    else if (storedScore <= -MATE_THRESHOLD) storedScore -= ply;

    const f0 = this.flags[base];
    const b0 = f0 & 3;
    const same0 = b0 !== TT_NONE && this.keysLo[base] === hashLo && this.keysHi[base] === hashHi;

    if (same0) {
      if (bound === TT_EXACT || depth >= this.depths[base] - 1 || (f0 >> 2) !== this.generation) {
        this.writeSlot(base, hashLo, hashHi, depth, storedScore, bound, bestMove, true);
      }
      return;
    }

    const f1 = this.flags[s1];
    const b1 = f1 & 3;
    const same1 = b1 !== TT_NONE && this.keysLo[s1] === hashLo && this.keysHi[s1] === hashHi;

    if (same1) {
      // Promote to Slot 0 if deeper than Slot 0, else update Slot 1 in place
      if (depth >= this.depths[base] || (f0 >> 2) !== this.generation) {
        this.writeSlot(base, hashLo, hashHi, depth, storedScore, bound, bestMove, false);
      } else {
        this.writeSlot(s1, hashLo, hashHi, depth, storedScore, bound, bestMove, true);
      }
      return;
    }

    // New key: replace Slot 0 if empty, older generation, or new entry is deeper (demoting old Slot 0 -> Slot 1)
    if (b0 === TT_NONE || (f0 >> 2) !== this.generation || depth >= this.depths[base]) {
      if (b0 !== TT_NONE) {
        this.keysLo[s1] = this.keysLo[base];
        this.keysHi[s1] = this.keysHi[base];
        this.depths[s1] = this.depths[base];
        this.scores[s1] = this.scores[base];
        this.flags[s1] = this.flags[base];
        this.moves[s1] = this.moves[base];
      }
      this.writeSlot(base, hashLo, hashHi, depth, storedScore, bound, bestMove, false);
    } else {
      // Always-replace Slot 1
      this.writeSlot(s1, hashLo, hashHi, depth, storedScore, bound, bestMove, false);
    }
  }

  hashfull() {
    const sample = Math.min(1000, this.size);
    let used = 0;
    for (let i = 0; i < sample; i++) {
      const f = this.flags[i];
      if ((f & 3) !== TT_NONE && (f >> 2) === this.generation) used++;
    }
    return Math.round((used / sample) * 1000);
  }
}
