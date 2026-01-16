import os
import time
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm

# -----------------------
# Load meta
# -----------------------
meta = np.load("dataset_meta.npy", allow_pickle=True).item()
ROW_LEN = meta["row_len"]
VOCAB_SIZE = int(meta["vocab_size"])

TRAIN_PATH = "train_tokens.uint16.memmap"
VAL_PATH   = "val_tokens.uint16.memmap"

# -----------------------
# Config
# -----------------------
EMBED = 256
HEADS = 8
LAYERS = 6
DROPOUT = 0.1

BATCH = 512
EPOCHS = 20           # push this up
LR = 3e-4
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0

NUM_WORKERS = 2
CKPT = "rhythm_gpt_ckpt.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True

# -----------------------
# Dataset (memmap)
# -----------------------
class MemmapDataset(Dataset):
    def __init__(self, path, n_rows, row_len):
        self.data = np.memmap(path, dtype=np.uint16, mode="r", shape=(n_rows, row_len))
        self.n_rows = n_rows
        self.row_len = row_len

    def __len__(self):
        return self.n_rows

    def __getitem__(self, i):
        seq = torch.from_numpy(self.data[i].astype(np.int64))
        x = seq[:-1]
        y = seq[1:]
        return x, y

train_ds = MemmapDataset(TRAIN_PATH, meta["n_train"], ROW_LEN)
val_ds   = MemmapDataset(VAL_PATH,   meta["n_val"],   ROW_LEN)

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# -----------------------
# Model
# -----------------------
class GPT(nn.Module):
    def __init__(self, vocab_size, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.tok = nn.Embedding(vocab_size, EMBED)
        self.pos = nn.Embedding(seq_len, EMBED)
        self.drop = nn.Dropout(DROPOUT)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=EMBED,
            nhead=HEADS,
            dim_feedforward=EMBED*4,
            dropout=DROPOUT,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=LAYERS)
        self.ln = nn.LayerNorm(EMBED)
        self.out = nn.Linear(EMBED, vocab_size)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok(x) + self.pos(pos)
        h = self.drop(h)
        h = self.tr(h)
        h = self.ln(h)
        return self.out(h)

seq_len = ROW_LEN - 1
model = GPT(VOCAB_SIZE, seq_len).to(device)

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))
scaler = GradScaler("cuda")

def eval_loss():
    model.eval()
    total = 0.0
    n = 0
    loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with autocast("cuda"):
                logits = model(x)
                loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
            total += loss.item()
            n += 1
    model.train()
    return total / max(1, n)

start_epoch = 0
best_val = float("inf")

if os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    start_epoch = ck["epoch"] + 1
    best_val = ck.get("best_val", best_val)
    print(f"Resumed from epoch {start_epoch}, best_val={best_val:.4f}")

loss_fn = nn.CrossEntropyLoss()

for epoch in range(start_epoch, EPOCHS):
    model.train()
    t0 = time.time()
    total = 0.0

    loop = tqdm(train_loader, desc=f"epoch {epoch}")
    for x, y in loop:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with autocast("cuda"):
            logits = model(x)
            loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(opt)
        scaler.update()

        total += loss.item()
        loop.set_postfix(loss=loss.item())

    train_avg = total / len(train_loader)
    val_avg = eval_loss()
    dt = time.time() - t0

    print(f"epoch={epoch} train={train_avg:.4f} val={val_avg:.4f} time={dt:.1f}s")

    if val_avg < best_val:
        best_val = val_avg
        tag = "BEST"
    else:
        tag = ""

    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "best_val": best_val,
        "meta": meta,
    }, CKPT)

    print(f"Saved ckpt. {tag} best_val={best_val:.4f}")

print("Done.")
