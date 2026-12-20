// Deterministic 64-bit Zobrist keys split into two 32-bit unsigned integers (Lo/Hi)
// to avoid BigInt heap allocations in V8 hot paths.

function createRng(seed) {
  let state = seed >>> 0;
  return function nextUint32() {
    // Mulberry32 / SplitMix32 style PRNG with great avalanche properties
    state = (state + 0x9e3779b9) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
    return (z ^ (z >>> 16)) >>> 0;
  };
}

const nextU32 = createRng(0x6d2b79f5);

// Indexed by (piece << 6) | sq64  -> 16 * 64 = 1024 entries
export const PIECE_KEY_LO = new Uint32Array(1024);
export const PIECE_KEY_HI = new Uint32Array(1024);

for (let i = 0; i < 1024; i++) {
  PIECE_KEY_LO[i] = nextU32();
  PIECE_KEY_HI[i] = nextU32();
}

// Castling rights: 0..15
export const CASTLE_KEY_LO = new Uint32Array(16);
export const CASTLE_KEY_HI = new Uint32Array(16);
for (let i = 0; i < 16; i++) {
  CASTLE_KEY_LO[i] = nextU32();
  CASTLE_KEY_HI[i] = nextU32();
}

// En passant file: 0..7
export const EP_KEY_LO = new Uint32Array(8);
export const EP_KEY_HI = new Uint32Array(8);
for (let i = 0; i < 8; i++) {
  EP_KEY_LO[i] = nextU32();
  EP_KEY_HI[i] = nextU32();
}

// Side to move (XORed when BLACK to move)
export const SIDE_KEY_LO = nextU32();
export const SIDE_KEY_HI = nextU32();
