#!/usr/bin/env python3
"""
Fast GPU NNUE Trainer for Ketmon (PyTorch CUDA + Vectorized Bullet 32-byte .data loader).

Supports:
  - Gen 1 (`KTNNUE01`): (768 -> 256)x2 -> 1
  - Gen 2 (`KTNNUE02`): (768 -> 384/512)x2 -> 8 output buckets
  - Gen 3 (`KTNNUE03`): (768x8 King Buckets w/ Horizontal Mirroring + Shared Factorizer -> 512/768/1024)x2 -> 8 output buckets

All variants use SCReLU activation, int16 feature/output weights (QA=255, QB=256),
i32 output biases, and automatic logistic WDL scale calibration (`--eval-scale auto`).
"""
import argparse
import math
import os
import queue
import struct
import threading
import time
import numpy as np
import torch
import torch.nn as nn

BASE_INPUT_SIZE = 768
DEFAULT_QA = 181
DEFAULT_QB = 256

# Exact mirror of Rust `nnue::KING_BUCKET_MAP_8`
KING_BUCKET_MAP_8 = np.array(
    [
        0, 0, 1, 2, 2, 1, 0, 0,
        3, 3, 4, 4, 4, 4, 3, 3,
        5, 5, 5, 5, 5, 5, 5, 5,
        5, 5, 5, 5, 5, 5, 5, 5,
        6, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6,
        7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7,
    ],
    dtype=np.int32,
)

# Exact mirror of Rust `nnue::KING_BUCKET_MAP_16`
KING_BUCKET_MAP_16 = np.array(
    [
         0,  1,  2,  3,  3,  2,  1,  0,
         4,  5,  6,  7,  7,  6,  5,  4,
         8,  8,  9,  9,  9,  9,  8,  8,
        10, 10, 11, 11, 11, 11, 10, 10,
        12, 12, 13, 13, 13, 13, 12, 12,
        12, 12, 13, 13, 13, 13, 12, 12,
        14, 14, 15, 15, 15, 15, 14, 14,
        14, 14, 15, 15, 15, 15, 14, 14,
    ],
    dtype=np.int32,
)

BULLET_DTYPE = np.dtype(
    [
        ("occ", "<u8"),
        ("pcs", "u1", 16),
        ("score", "<i2"),
        ("result", "u1"),
        ("ksq", "u1"),
        ("opp_ksq", "u1"),
        ("extra", "u1", 3),
    ]
)
assert BULLET_DTYPE.itemsize == 32


def unpack_bullet_chunk(records: np.ndarray, num_buckets: int, king_buckets: int = 1):
    """Vectorized C-speed unpacking of Bullet 32-byte records into EmbeddingBag inputs + king/material buckets."""
    n = len(records)
    occ_bytes = np.ascontiguousarray(records["occ"]).view(np.uint8).reshape(n, 8)
    mask = np.unpackbits(occ_bytes, axis=1, bitorder="little")  # (n, 64)
    row_idx, stm_sq = np.nonzero(mask)

    counts = mask.sum(axis=1, dtype=np.int64)
    offsets = np.empty(n, dtype=np.int64)
    offsets[0] = 0
    if n > 1:
        np.cumsum(counts[:-1], out=offsets[1:])

    piece_ord = np.arange(len(row_idx), dtype=np.int64) - np.repeat(offsets, counts)

    pcs = records["pcs"]  # (n, 16)
    nibbles = np.empty((n, 32), dtype=np.uint8)
    nibbles[:, 0::2] = pcs & 0x0F
    nibbles[:, 1::2] = pcs >> 4

    nibs = nibbles[row_idx, piece_ord].astype(np.int32)
    piece = nibs & 7
    is_opp = (nibs >> 3) & 1
    stm_sq_i32 = stm_sq.astype(np.int32)

    if king_buckets <= 1:
        stm_feat = (is_opp * 384 + piece * 64 + stm_sq_i32).astype(np.int32)
        ntm_feat = ((is_opp ^ 1) * 384 + piece * 64 + (stm_sq_i32 ^ 56)).astype(np.int32)
    else:
        # Both `ksq` and `opp_ksq` in BulletRecord are already own-perspective relative (0..63).
        stm_ksq = records["ksq"].astype(np.int32)
        ntm_ksq = records["opp_ksq"].astype(np.int32)
        stm_mirror = np.where((stm_ksq & 7) >= 4, 7, 0).astype(np.int32)
        ntm_mirror = np.where((ntm_ksq & 7) >= 4, 7, 0).astype(np.int32)
        kb_map = KING_BUCKET_MAP_16 if king_buckets == 16 else KING_BUCKET_MAP_8
        stm_kb = kb_map[stm_ksq]
        ntm_kb = kb_map[ntm_ksq]

        stm_base = is_opp * 384 + piece * 64 + (stm_sq_i32 ^ stm_mirror[row_idx])
        ntm_base = (is_opp ^ 1) * 384 + piece * 64 + ((stm_sq_i32 ^ 56) ^ ntm_mirror[row_idx])
        stm_feat = (stm_kb[row_idx] * BASE_INPUT_SIZE + stm_base).astype(np.int32)
        ntm_feat = (ntm_kb[row_idx] * BASE_INPUT_SIZE + ntm_base).astype(np.int32)

    if num_buckets <= 1:
        buckets = np.zeros(n, dtype=np.int64)
    else:
        buckets = np.clip((counts - 2) // 4, 0, num_buckets - 1).astype(np.int64)

    scores = records["score"].astype(np.float32)
    wdl = records["result"].astype(np.float32) * 0.5  # 0 -> 0.0, 1 -> 0.5, 2 -> 1.0
    return stm_feat, ntm_feat, offsets.astype(np.int32), buckets, scores, wdl


def fit_optimal_eval_scale(sample_records: np.ndarray) -> float:
    """Golden-section search for the logistic scale K (in cp) minimizing MSE(sigmoid(score/K), wdl)."""
    sc = sample_records["score"].astype(np.float64)
    wdl = sample_records["result"].astype(np.float64) * 0.5

    def loss(k: float) -> float:
        p = 1.0 / (1.0 + np.exp(-np.clip(sc / k, -30.0, 30.0)))
        return float(np.mean((p - wdl) ** 2))

    lo, hi = 120.0, 500.0
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = loss(c), loss(d)
    for _ in range(24):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = loss(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = loss(d)
    best_k = 0.5 * (lo + hi)
    return float(round(best_k))


class KetmonNNUE(nn.Module):
    def __init__(self, hidden: int = 768, buckets: int = 8, king_buckets: int = 8, pairwise: bool = False):
        super().__init__()
        self.hidden = hidden
        self.buckets = buckets
        self.king_buckets = king_buckets
        self.pairwise = pairwise
        self.out_per_side = hidden // 2 if pairwise else hidden
        self.out_total = self.out_per_side * 2
        self.input_size = BASE_INPUT_SIZE * king_buckets

        self.ft = nn.EmbeddingBag(self.input_size, hidden, mode="sum", sparse=False)
        if king_buckets > 1:
            # Shared 768-feature Factorizer: lets rare king buckets inherit full-dataset knowledge,
            # then gets folded cleanly into `ft.weight` at export time with ZERO runtime cost!
            self.ft_base = nn.EmbeddingBag(BASE_INPUT_SIZE, hidden, mode="sum", sparse=False)
            nn.init.normal_(self.ft_base.weight, mean=0.0, std=1.0 / math.sqrt(32.0))
            nn.init.zeros_(self.ft.weight)
        else:
            self.ft_base = None
            nn.init.normal_(self.ft.weight, mean=0.0, std=1.0 / math.sqrt(32.0))

        self.ft_bias = nn.Parameter(torch.zeros(hidden))
        self.out_w = nn.Parameter(torch.empty(buckets, self.out_total))
        self.out_b = nn.Parameter(torch.zeros(buckets))

        nn.init.zeros_(self.ft_bias)
        nn.init.normal_(self.out_w, mean=0.0, std=1.0 / math.sqrt(self.out_total))
        nn.init.zeros_(self.out_b)

    def forward(self, stm_feat, ntm_feat, offsets, buckets):
        if self.ft_base is not None:
            stm_acc = self.ft(stm_feat, offsets) + self.ft_base(stm_feat % BASE_INPUT_SIZE, offsets) + self.ft_bias
            ntm_acc = self.ft(ntm_feat, offsets) + self.ft_base(ntm_feat % BASE_INPUT_SIZE, offsets) + self.ft_bias
        else:
            stm_acc = self.ft(stm_feat, offsets) + self.ft_bias
            ntm_acc = self.ft(ntm_feat, offsets) + self.ft_bias

        stm_c = torch.clamp(stm_acc, 0.0, 1.0)
        ntm_c = torch.clamp(ntm_acc, 0.0, 1.0)
        if self.pairwise:
            half = self.out_per_side
            stm_act = stm_c[:, :half] * stm_c[:, half:]
            ntm_act = ntm_c[:, :half] * ntm_c[:, half:]
        else:
            stm_act = stm_c.square()
            ntm_act = ntm_c.square()
        h = torch.cat([stm_act, ntm_act], dim=1)
        if self.buckets == 1:
            return (h * self.out_w[0]).sum(dim=1) + self.out_b[0]
        w = self.out_w[buckets]
        b = self.out_b[buckets]
        return (h * w).sum(dim=1) + b

    @torch.no_grad()
    def clamp_for_quantization(self):
        # Guarantees int16 safety & AVX2/SSE2 overflow-free i32 sums:
        #   folded ft_w * 255 in [-765, 765] -> 32 pieces + bias << 32767 (i16)
        #   out_w * 256 in [-507, 507] -> exact 4*q + r SIMD madd_epi16 overflow-proof up to H=1024
        if self.ft_base is not None:
            self.ft.weight.clamp_(-1.5, 1.5)
            self.ft_base.weight.clamp_(-1.5, 1.5)
        else:
            self.ft.weight.clamp_(-1.98, 1.98)
        self.ft_bias.clamp_(-1.98, 1.98)
        self.out_w.clamp_(-1.98, 1.98)
        self.out_b.clamp_(-4.0, 4.0)

    @torch.no_grad()
    def folded_ft_weight(self) -> torch.Tensor:
        if self.ft_base is None:
            return self.ft.weight.detach().cpu()
        base = self.ft_base.weight.detach().cpu().repeat(self.king_buckets, 1)
        return (self.ft.weight.detach().cpu() + base).clamp(-3.0, 3.0)


def export_quantized(model: KetmonNNUE, out_path: str, eval_scale: float, qa: int = DEFAULT_QA, qb: int = DEFAULT_QB):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    max_w = 127 if qb == 64 else 511
    with torch.no_grad():
        ft_w = torch.round(model.folded_ft_weight() * qa).clamp(-32767, 32767).to(torch.int16).numpy()
        ft_b = torch.round(model.ft_bias.detach().cpu() * qa).clamp(-32767, 32767).to(torch.int16).numpy()
        out_w = torch.round(model.out_w.detach().cpu() * qb).clamp(-max_w, max_w).to(torch.int16).numpy()
        out_b = torch.round(model.out_b.detach().cpu() * (qa * qb)).to(torch.int32).numpy()

    if model.pairwise:
        magic = b"KTNNUE04"
        header = struct.pack(
            "<8sIIiiiHH",
            magic,
            model.input_size,
            model.hidden,
            qa,
            qb,
            int(round(eval_scale)),
            model.buckets,
            model.king_buckets,
        )
    elif model.king_buckets > 1:
        magic = b"KTNNUE03"
        header = struct.pack(
            "<8sIIiiiHH",
            magic,
            model.input_size,
            model.hidden,
            qa,
            qb,
            int(round(eval_scale)),
            model.buckets,
            model.king_buckets,
        )
    else:
        magic = b"KTNNUE02" if model.buckets > 1 or model.hidden != 256 else b"KTNNUE01"
        header = struct.pack(
            "<8sIIiiiI",
            magic,
            model.input_size,
            model.hidden,
            qa,
            qb,
            int(round(eval_scale)),
            model.buckets,
        )
    assert len(header) == 32

    with open(out_path, "wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(ft_w, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(ft_b, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(out_w, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(out_b, dtype="<i4").tobytes())

    size = os.path.getsize(out_path)
    return ft_w, ft_b, out_w, out_b, size


def eval_quantized_reference(
    ft_w, ft_b, out_w, out_b, stm_feat, ntm_feat, offsets, buckets, eval_scale: float, pairwise: bool = False, qa: int = DEFAULT_QA, qb: int = DEFAULT_QB
):
    """Exact mirror of Rust's quantized forward pass for verification."""
    n = len(offsets)
    ends = np.append(offsets[1:], len(stm_feat))
    preds = np.empty(n, dtype=np.int32)
    h = ft_b.shape[0]
    half = h // 2 if pairwise else h
    scale_i = int(round(eval_scale))
    for i in range(n):
        s_idx = stm_feat[offsets[i] : ends[i]]
        n_idx = ntm_feat[offsets[i] : ends[i]]
        b = int(buckets[i])
        acc_s = ft_b.astype(np.int32) + ft_w[s_idx].sum(axis=0, dtype=np.int32)
        acc_n = ft_b.astype(np.int32) + ft_w[n_idx].sum(axis=0, dtype=np.int32)
        vs = np.clip(acc_s, 0, qa)
        vn = np.clip(acc_n, 0, qa)
        if pairwise:
            sum_s = int((vs[:half] * vs[half:] * out_w[b, :half].astype(np.int32)).sum(dtype=np.int64))
            sum_n = int((vn[:half] * vn[half:] * out_w[b, half:].astype(np.int32)).sum(dtype=np.int64))
        else:
            sum_s = int((vs * vs * out_w[b, :h].astype(np.int32)).sum(dtype=np.int64))
            sum_n = int((vn * vn * out_w[b, h:].astype(np.int32)).sum(dtype=np.int64))
        out = (sum_s + sum_n) // qa + int(out_b[b])
        preds[i] = int((out * scale_i) // (qa * qb))
    return preds


class MultiFileDataset:
    """Supports single or multiple Bullet .data files, either RAM-loaded (fast global shuffle) or memmap-streamed."""

    def __init__(self, paths, max_ram_gb: float = 4.0):
        self.mmaps = []
        self.lengths = []
        total_bytes = 0
        for p in paths:
            sz = os.path.getsize(p)
            assert sz % 32 == 0, f"Invalid .data file size {sz} in {p}"
            cnt = sz // 32
            self.mmaps.append(np.memmap(p, dtype=BULLET_DTYPE, mode="r", shape=(cnt,)))
            self.lengths.append(cnt)
            total_bytes += sz

        self.total = sum(self.lengths)
        self.cum = np.cumsum([0] + self.lengths)
        self.in_ram = total_bytes <= int(max_ram_gb * (1024**3))
        if self.in_ram:
            self.data = np.empty(self.total, dtype=BULLET_DTYPE)
            off = 0
            for m, cnt in zip(self.mmaps, self.lengths):
                self.data[off : off + cnt] = m
                off += cnt
            self.mmaps = []
        else:
            self.data = None

    def slice(self, lo: int, hi: int) -> np.ndarray:
        if self.in_ram:
            return self.data[lo:hi]
        parts = []
        cur = lo
        while cur < hi:
            f_idx = int(np.searchsorted(self.cum, cur, side="right") - 1)
            f_start = int(self.cum[f_idx])
            f_end = int(self.cum[f_idx + 1])
            take_hi = min(hi, f_end)
            parts.append(np.array(self.mmaps[f_idx][cur - f_start : take_hi - f_start], copy=True))
            cur = take_hi
        return parts[0] if len(parts) == 1 else np.concatenate(parts)


def main():
    parser = argparse.ArgumentParser(description="Train Ketmon NNUE on GPU from Bullet .data files")
    parser.add_argument("--data", nargs="+", required=True, help="One or more Bullet 32-byte .data files")
    parser.add_argument("--out", default="engine-rs/nnue/ketmon.nnue", help="Output .nnue weights path")
    parser.add_argument("--hidden", type=int, default=768, choices=[256, 384, 512, 768, 1024], help="Hidden layer width")
    parser.add_argument("--buckets", type=int, default=8, choices=[1, 8], help="Output material buckets (1 or 8)")
    parser.add_argument("--king-buckets", type=int, default=16, choices=[1, 8, 16], help="Input king buckets (1=Gen1/2, 8=Gen3, 16=Gen5 HM)")
    parser.add_argument("--qa", type=int, default=181, choices=[181, 255], help="Accumulator quantization scale (181=fast 1-pass AVX2 + full QB=256 precision)")
    parser.add_argument("--qb", type=int, default=256, choices=[64, 256], help="Output weight quantization scale (256=high precision)")
    parser.add_argument("--pairwise", action="store_true", help="Use Pairwise CReLU multiplication (KTNNUE04)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16384, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1.0e-3, help="Peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay for base/output weights")
    parser.add_argument("--ft-wd", type=float, default=2e-3, help="Stronger AdamW weight decay on king-bucket residual ft weights")
    parser.add_argument("--eval-scale", default="auto", help="WDL logistic scale in cp, or 'auto'")
    parser.add_argument("--wdl-weight", type=float, default=0.30, help="Blend weight on game WDL (0=eval only, 1=WDL only)")
    parser.add_argument("--val-size", type=int, default=131072, help="Validation set size (tail of dataset)")
    parser.add_argument("--max-ram-gb", type=float, default=4.0, help="Max dataset GB to load into RAM for global shuffle")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = MultiFileDataset(args.data, max_ram_gb=args.max_ram_gb)
    val_n = min(args.val_size, max(4096, ds.total // 20))
    train_n = ds.total - val_n

    val_records = ds.slice(train_n, ds.total).copy()

    if str(args.eval_scale).lower() == "auto":
        sample_n = min(500_000, train_n)
        sample_rec = ds.slice(0, sample_n)
        eval_scale = fit_optimal_eval_scale(sample_rec)
    else:
        eval_scale = float(args.eval_scale)

    act_tag = f"Pairwise({args.hidden // 2})" if args.pairwise else "SCReLU"
    arch_tag = (
        f"(768x{args.king_buckets} HM+Fact -> {args.hidden})x2 -> {act_tag} -> {args.buckets}"
        if args.king_buckets > 1
        else f"(768 -> {args.hidden})x2 -> {act_tag} -> {args.buckets}"
    )
    print(f"=== Ketmon NNUE Trainer {arch_tag} | QA={args.qa} QB={args.qb} ===")
    print(
        f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
        + f" | scale={eval_scale:.0f} cp | wdl_weight={args.wdl_weight:.2f} | wd={args.weight_decay:.1e} | ft_wd={args.ft_wd:.1e}"
    )
    print(
        f"Dataset: {len(args.data)} file(s) | Total: {ds.total:,} | Train: {train_n:,} | Val: {val_n:,} "
        f"| Mode: {'RAM global shuffle' if ds.in_ram else 'Streaming superbatch memmap'}"
    )

    val_stm, val_ntm, val_off, val_bkt, val_scores, val_wdl = unpack_bullet_chunk(
        val_records, args.buckets, args.king_buckets
    )
    val_stm_t = torch.from_numpy(val_stm).to(device)
    val_ntm_t = torch.from_numpy(val_ntm).to(device)
    val_off_t = torch.from_numpy(val_off).to(device)
    val_bkt_t = torch.from_numpy(val_bkt).to(device)
    val_eval_prob = torch.sigmoid(torch.from_numpy(val_scores).to(device) / eval_scale)
    val_wdl_t = torch.from_numpy(val_wdl).to(device)
    val_target = (1.0 - args.wdl_weight) * val_eval_prob + args.wdl_weight * val_wdl_t

    model = KetmonNNUE(args.hidden, args.buckets, args.king_buckets, pairwise=args.pairwise).to(device)
    if args.king_buckets > 1:
        param_groups = [
            {"params": [model.ft.weight], "weight_decay": args.ft_wd},
            {"params": [model.ft_base.weight, model.out_w], "weight_decay": args.weight_decay},
            {"params": [model.ft_bias, model.out_b], "weight_decay": 0.0},
        ]
    else:
        param_groups = [
            {"params": [model.ft.weight, model.out_w], "weight_decay": args.weight_decay},
            {"params": [model.ft_bias, model.out_b], "weight_decay": 0.0},
        ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    steps_per_epoch = max(1, train_n // args.batch_size)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_steps * 0.02))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_loss = float("inf")
    best_state = None
    t_start = time.time()

    superbatch = args.batch_size * 64  # 1,048,576 positions per streaming chunk
    use_pin = device.type == "cuda"

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        train_loss_sum = 0.0
        train_batches = 0

        if ds.in_ram:
            perm = np.arange(train_n, dtype=np.int32)
            np.random.shuffle(perm)
            for b_lo in range(0, train_n, args.batch_size):
                idx = perm[b_lo : b_lo + args.batch_size]
                if len(idx) < 64:
                    continue
                sub = ds.data[idx]
                s_f, n_f, off, bkt, sc, wdl = unpack_bullet_chunk(sub, args.buckets, args.king_buckets)
                s_t = torch.from_numpy(s_f).to(device, non_blocking=True)
                n_t = torch.from_numpy(n_f).to(device, non_blocking=True)
                o_t = torch.from_numpy(off).to(device, non_blocking=True)
                b_t = torch.from_numpy(bkt).to(device, non_blocking=True)
                sc_t = torch.from_numpy(sc).to(device, non_blocking=True)
                wdl_t = torch.from_numpy(wdl).to(device, non_blocking=True)

                target = (1.0 - args.wdl_weight) * torch.sigmoid(sc_t / eval_scale) + args.wdl_weight * wdl_t
                optimizer.zero_grad(set_to_none=True)
                pred = torch.sigmoid(model(s_t, n_t, o_t, b_t))
                loss = torch.mean((pred - target).square())
                loss.backward()
                optimizer.step()
                scheduler.step()
                model.clamp_for_quantization()

                train_loss_sum += float(loss.item())
                train_batches += 1
        else:
            num_chunks = (train_n + superbatch - 1) // superbatch
            chunk_order = np.random.permutation(num_chunks)
            q = queue.Queue(maxsize=4)
            err_box = []

            def producer():
                try:
                    for c_idx in chunk_order:
                        lo = int(c_idx * superbatch)
                        hi = int(min(lo + superbatch, train_n))
                        chunk = ds.slice(lo, hi)
                        np.random.shuffle(chunk)
                        for b_lo in range(0, len(chunk), args.batch_size):
                            sub = chunk[b_lo : b_lo + args.batch_size]
                            if len(sub) < 64:
                                continue
                            s_f, n_f, off, bkt, sc, wdl = unpack_bullet_chunk(sub, args.buckets, args.king_buckets)
                            t_tuple = (
                                torch.from_numpy(s_f),
                                torch.from_numpy(n_f),
                                torch.from_numpy(off),
                                torch.from_numpy(bkt),
                                torch.from_numpy(sc),
                                torch.from_numpy(wdl),
                            )
                            if use_pin:
                                t_tuple = tuple(t.pin_memory() for t in t_tuple)
                            q.put(t_tuple)
                except Exception as exc:
                    err_box.append(exc)
                finally:
                    q.put(None)

            t_prod = threading.Thread(target=producer, daemon=True)
            t_prod.start()

            while True:
                item = q.get()
                if item is None:
                    break
                s_h, n_h, o_h, b_h, sc_h, wdl_h = item
                s_t = s_h.to(device, non_blocking=True)
                n_t = n_h.to(device, non_blocking=True)
                o_t = o_h.to(device, non_blocking=True)
                b_t = b_h.to(device, non_blocking=True)
                sc_t = sc_h.to(device, non_blocking=True)
                wdl_t = wdl_h.to(device, non_blocking=True)

                target = (1.0 - args.wdl_weight) * torch.sigmoid(sc_t / eval_scale) + args.wdl_weight * wdl_t
                optimizer.zero_grad(set_to_none=True)
                pred = torch.sigmoid(model(s_t, n_t, o_t, b_t))
                loss = torch.mean((pred - target).square())
                loss.backward()
                optimizer.step()
                scheduler.step()
                model.clamp_for_quantization()

                train_loss_sum += float(loss.item())
                train_batches += 1

            t_prod.join()
            if err_box:
                raise err_box[0]

        model.eval()
        with torch.no_grad():
            val_pred = torch.sigmoid(model(val_stm_t, val_ntm_t, val_off_t, val_bkt_t))
            val_loss = float(torch.mean((val_pred - val_target).square()).item())

        ep_dt = time.time() - ep_t0
        pos_per_s = train_n / max(ep_dt, 1e-3)
        lr_now = scheduler.get_last_lr()[0]
        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            export_quantized(model, args.out, eval_scale, qa=args.qa, qb=args.qb)
            marker = " *saved*"

        print(
            f"Epoch {epoch:2d}/{args.epochs} | train_loss={train_loss_sum / max(1, train_batches):.6f} "
            f"| val_loss={val_loss:.6f} | lr={lr_now:.2e} | {pos_per_s:,.0f} pos/s ({ep_dt:.1f}s){marker}"
        )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    ft_w, ft_b, out_w, out_b, out_size = export_quantized(model, args.out, eval_scale, qa=args.qa, qb=args.qb)

    with torch.no_grad():
        sample_n = min(1024, val_n)
        s_f, n_f, off, bkt, _, _ = unpack_bullet_chunk(
            val_records[:sample_n], args.buckets, args.king_buckets
        )
        float_cp = (
            model(
                torch.from_numpy(s_f).to(device),
                torch.from_numpy(n_f).to(device),
                torch.from_numpy(off).to(device),
                torch.from_numpy(bkt).to(device),
            )
            .cpu()
            .numpy()
            * eval_scale
        )
    quant_cp = eval_quantized_reference(
        ft_w, ft_b, out_w, out_b, s_f, n_f, off, bkt, eval_scale, pairwise=args.pairwise, qa=args.qa, qb=args.qb
    )
    mae = float(np.mean(np.abs(float_cp - quant_cp)))
    max_err = float(np.max(np.abs(float_cp - quant_cp)))

    total_dt = time.time() - t_start
    print(
        f"\nTraining complete in {total_dt:.1f}s! Best val_loss={best_val_loss:.6f}"
        f"\nExported: {args.out} ({out_size:,} bytes, hidden={args.hidden}, buckets={args.buckets}, kbuckets={args.king_buckets}, qa={args.qa}, qb={args.qb}, pairwise={args.pairwise}, scale={eval_scale:.0f}cp)"
        f"\nQuantization error vs float: MAE={mae:.2f} cp, Max={max_err:.2f} cp"
    )


if __name__ == "__main__":
    main()
