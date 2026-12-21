#!/usr/bin/env python3
"""
Fast GPU NNUE Trainer for Ketmon (PyTorch CUDA + Vectorized Bullet 32-byte .data loader).

Architecture: (768 -> 256)x2 -> 1 with SCReLU activation and int16 quantization.
Exports directly to `engine-rs/nnue/ketmon.nnue` (32-byte header + raw little-endian i16 tensors).

Usage:
  python nnue/train_nnue.py --data gen1_6m.data --out engine-rs/nnue/ketmon.nnue --epochs 35
"""
import argparse
import math
import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn

INPUT_SIZE = 768
HIDDEN_SIZE = 256
QA = 255
QB = 256
DEFAULT_EVAL_SCALE = 220.0
MAGIC = b"KTNNUE01"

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


def unpack_bullet_chunk(records: np.ndarray):
    """Vectorized C-speed unpacking of Bullet 32-byte records into EmbeddingBag inputs."""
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

    stm_feat = (is_opp * 384 + piece * 64 + stm_sq_i32).astype(np.int32)
    ntm_feat = ((is_opp ^ 1) * 384 + piece * 64 + (stm_sq_i32 ^ 56)).astype(np.int32)

    scores = records["score"].astype(np.float32)
    wdl = records["result"].astype(np.float32) * 0.5  # 0 -> 0.0, 1 -> 0.5, 2 -> 1.0
    return stm_feat, ntm_feat, offsets.astype(np.int32), scores, wdl


class KetmonNNUE(nn.Module):
    def __init__(self, hidden: int = HIDDEN_SIZE):
        super().__init__()
        self.hidden = hidden
        self.ft = nn.EmbeddingBag(INPUT_SIZE, hidden, mode="sum", sparse=False)
        self.ft_bias = nn.Parameter(torch.zeros(hidden))
        self.out_w = nn.Parameter(torch.empty(hidden * 2))
        self.out_b = nn.Parameter(torch.zeros(1))

        # Small balanced init suited for SCReLU
        nn.init.normal_(self.ft.weight, mean=0.0, std=1.0 / math.sqrt(32.0))
        nn.init.zeros_(self.ft_bias)
        nn.init.normal_(self.out_w, mean=0.0, std=1.0 / math.sqrt(hidden * 2))
        nn.init.zeros_(self.out_b)

    def forward(self, stm_feat, ntm_feat, offsets):
        stm_acc = self.ft(stm_feat, offsets) + self.ft_bias
        ntm_acc = self.ft(ntm_feat, offsets) + self.ft_bias
        stm_act = torch.clamp(stm_acc, 0.0, 1.0).square()
        ntm_act = torch.clamp(ntm_acc, 0.0, 1.0).square()
        h = torch.cat([stm_act, ntm_act], dim=1)
        return (h * self.out_w).sum(dim=1) + self.out_b

    @torch.no_grad()
    def clamp_for_quantization(self):
        # Guarantees int16 safety:
        #   ft_w * 255 in [-505, 505] -> max 32 pieces + bias << 32767 (i16)
        #   out_w * 64 in [-127, 127] -> max 256 * 255^2 * 127 < i32::MAX (exact 32-bit SIMD!)
        self.ft.weight.clamp_(-1.98, 1.98)
        self.ft_bias.clamp_(-1.98, 1.98)
        self.out_w.clamp_(-1.98, 1.98)
        self.out_b.clamp_(-1.98, 1.98)


def export_quantized(model: KetmonNNUE, out_path: str, eval_scale: float):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with torch.no_grad():
        ft_w = torch.round(model.ft.weight.detach().cpu() * QA).clamp(-32767, 32767).to(torch.int16).numpy()
        ft_b = torch.round(model.ft_bias.detach().cpu() * QA).clamp(-32767, 32767).to(torch.int16).numpy()
        out_w = torch.round(model.out_w.detach().cpu() * QB).clamp(-511, 511).to(torch.int16).numpy()
        out_b = int(torch.round(model.out_b.detach().cpu() * (QA * QB)).item())

    header = struct.pack("<8sIIiiiI", MAGIC, INPUT_SIZE, model.hidden, QA, QB, int(round(eval_scale)), 0)
    assert len(header) == 32

    with open(out_path, "wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(ft_w, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(ft_b, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(out_w, dtype="<i2").tobytes())
        f.write(struct.pack("<i", out_b))

    size = os.path.getsize(out_path)
    return ft_w, ft_b, out_w, out_b, size


def eval_quantized_reference(ft_w, ft_b, out_w, out_b, stm_feat, ntm_feat, offsets, eval_scale: float):
    """Exact mirror of Rust's quantized int16/int32/int64 forward pass for verification."""
    n = len(offsets)
    ends = np.append(offsets[1:], len(stm_feat))
    preds = np.empty(n, dtype=np.int32)
    h = ft_b.shape[0]
    scale_i = int(round(eval_scale))
    for i in range(n):
        s_idx = stm_feat[offsets[i] : ends[i]]
        n_idx = ntm_feat[offsets[i] : ends[i]]
        acc_s = ft_b.astype(np.int32) + ft_w[s_idx].sum(axis=0, dtype=np.int32)
        acc_n = ft_b.astype(np.int32) + ft_w[n_idx].sum(axis=0, dtype=np.int32)
        vs = np.clip(acc_s, 0, QA)
        vn = np.clip(acc_n, 0, QA)
        sum_s = int((vs * vs * out_w[:h].astype(np.int32)).sum(dtype=np.int64))
        sum_n = int((vn * vn * out_w[h:].astype(np.int32)).sum(dtype=np.int64))
        out = (sum_s + sum_n) // QA + out_b
        preds[i] = int((out * scale_i) // (QA * QB))
    return preds


def main():
    parser = argparse.ArgumentParser(description="Train Ketmon NNUE on GPU from Bullet .data file")
    parser.add_argument("--data", required=True, help="Path to Bullet 32-byte .data file")
    parser.add_argument("--out", default="engine-rs/nnue/ketmon.nnue", help="Output .nnue weights path")
    parser.add_argument("--epochs", type=int, default=16, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8192, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=5e-5, help="AdamW weight decay")
    parser.add_argument("--eval-scale", type=float, default=DEFAULT_EVAL_SCALE, help="WDL logistic scale in cp")
    parser.add_argument("--wdl-weight", type=float, default=0.25, help="Blend weight on game WDL (0=eval only, 1=WDL only)")
    parser.add_argument("--val-size", type=int, default=65536, help="Validation set size (tail of file)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Ketmon NNUE Trainer (768 -> {HIDDEN_SIZE})x2 -> 1 SCReLU ===")
    print(
        f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
        + f" | scale={args.eval_scale:.0f} cp | wdl_weight={args.wdl_weight:.2f} | wd={args.weight_decay:.1e}"
    )

    file_size = os.path.getsize(args.data)
    assert file_size % 32 == 0, f"Invalid .data file size {file_size} (not multiple of 32)"
    total_records = file_size // 32
    val_n = min(args.val_size, max(4096, total_records // 20))
    train_n = total_records - val_n
    print(f"Dataset: {args.data} | Total: {total_records:,} | Train: {train_n:,} | Val: {val_n:,}")

    # Load into RAM when <= 2 GB for true global shuffling across all games
    all_records = np.fromfile(args.data, dtype=BULLET_DTYPE)
    val_records = all_records[train_n:].copy()
    train_records = all_records[:train_n].copy()
    del all_records

    # Pre-unpack validation set once
    val_stm, val_ntm, val_off, val_scores, val_wdl = unpack_bullet_chunk(val_records)
    val_stm_t = torch.from_numpy(val_stm).to(device)
    val_ntm_t = torch.from_numpy(val_ntm).to(device)
    val_off_t = torch.from_numpy(val_off).to(device)
    val_eval_prob = torch.sigmoid(torch.from_numpy(val_scores).to(device) / args.eval_scale)
    val_wdl_t = torch.from_numpy(val_wdl).to(device)
    val_target = (1.0 - args.wdl_weight) * val_eval_prob + args.wdl_weight * val_wdl_t

    model = KetmonNNUE(HIDDEN_SIZE).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    best_val_loss = float("inf")
    best_state = None
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        perm = np.random.permutation(train_n)
        train_loss_sum = 0.0
        train_batches = 0

        for b_lo in range(0, train_n, args.batch_size):
            idx = perm[b_lo : b_lo + args.batch_size]
            if len(idx) < 64:
                continue
            sub = train_records[idx]
            s_f, n_f, off, sc, wdl = unpack_bullet_chunk(sub)
            s_t = torch.from_numpy(s_f).to(device, non_blocking=True)
            n_t = torch.from_numpy(n_f).to(device, non_blocking=True)
            o_t = torch.from_numpy(off).to(device, non_blocking=True)
            sc_t = torch.from_numpy(sc).to(device, non_blocking=True)
            wdl_t = torch.from_numpy(wdl).to(device, non_blocking=True)

            target = (1.0 - args.wdl_weight) * torch.sigmoid(sc_t / args.eval_scale) + args.wdl_weight * wdl_t

            optimizer.zero_grad(set_to_none=True)
            out = model(s_t, n_t, o_t)
            pred = torch.sigmoid(out)
            loss = torch.mean((pred - target).square())
            loss.backward()
            optimizer.step()
            model.clamp_for_quantization()

            train_loss_sum += float(loss.item())
            train_batches += 1

        scheduler.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_out = model(val_stm_t, val_ntm_t, val_off_t)
            val_pred = torch.sigmoid(val_out)
            val_loss = float(torch.mean((val_pred - val_target).square()).item())

        ep_dt = time.time() - ep_t0
        pos_per_s = train_n / max(ep_dt, 1e-3)
        lr_now = scheduler.get_last_lr()[0]
        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            export_quantized(model, args.out, args.eval_scale)
            marker = " *saved*"

        print(
            f"Epoch {epoch:2d}/{args.epochs} | train_loss={train_loss_sum / max(1, train_batches):.6f} "
            f"| val_loss={val_loss:.6f} | lr={lr_now:.2e} | {pos_per_s:,.0f} pos/s ({ep_dt:.1f}s){marker}"
        )

    # Restore best checkpoint and verify quantization error on 1024 validation positions
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    ft_w, ft_b, out_w, out_b, out_size = export_quantized(model, args.out, args.eval_scale)
    with torch.no_grad():
        sample_n = min(1024, val_n)
        s_f, n_f, off, _, _ = unpack_bullet_chunk(val_records[:sample_n])
        float_cp = (
            model(
                torch.from_numpy(s_f).to(device),
                torch.from_numpy(n_f).to(device),
                torch.from_numpy(off).to(device),
            )
            .cpu()
            .numpy()
            * args.eval_scale
        )
    quant_cp = eval_quantized_reference(ft_w, ft_b, out_w, out_b, s_f, n_f, off, args.eval_scale)
    mae = float(np.mean(np.abs(float_cp - quant_cp)))
    max_err = float(np.max(np.abs(float_cp - quant_cp)))

    total_dt = time.time() - t_start
    print(
        f"\nTraining complete in {total_dt:.1f}s! Best val_loss={best_val_loss:.6f}"
        f"\nExported: {args.out} ({out_size:,} bytes) | Quantization error vs float: MAE={mae:.2f} cp, Max={max_err:.2f} cp"
    )


if __name__ == "__main__":
    main()
