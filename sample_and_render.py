import os
import math
import random
import wave
import numpy as np
import torch
import torch.nn as nn

meta = np.load("dataset_meta.npy", allow_pickle=True).item()

VOCAB_SIZE = int(meta["vocab_size"])
ROW_LEN = meta["row_len"]
N_STEPS = meta["n_steps"]
STEPS_PER_BAR = meta["steps_per_bar"]

TOK_STYLE_BASE   = meta["tok_style_base"]
TOK_DENSITY_BASE = meta["tok_density_base"]
TOK_SWING_BASE   = meta["tok_swing_base"]
TOK_STEP_BASE    = meta["tok_step_base"]

STYLES = meta["styles"]
DENSITIES = meta["densities"]
SWINGS = meta["swings"]

# -----------------------
# Model config must match train_rhythm_gpt2.py
# -----------------------
EMBED = 256
HEADS = 8
LAYERS = 6
DROPOUT = 0.1

CKPT = "rhythm_gpt_ckpt.pt"
OUT_DIR = "out_wav"
os.makedirs(OUT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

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

ck = torch.load(CKPT, map_location=device, weights_only=False)
model.load_state_dict(ck["model"])
model.eval()

def top_p_sample(probs, top_p=0.95):
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)
    mask = cum <= top_p
    mask[..., 0] = True
    filtered = sorted_probs * mask
    filtered = filtered / filtered.sum(dim=-1, keepdim=True)
    choice = torch.multinomial(filtered, 1)
    return sorted_idx.gather(-1, choice)

@torch.no_grad()
def sample_sequence(style_idx, density_idx, swing_idx, temperature=1.0, top_p=0.95):
    prompt = [
        TOK_STYLE_BASE + style_idx,
        TOK_DENSITY_BASE + density_idx,
        TOK_SWING_BASE + swing_idx,
    ]
    x = torch.tensor([prompt], device=device, dtype=torch.long)

    for _ in range(N_STEPS):
        logits = model(x)[:, -1, :]
        logits = logits / max(1e-6, temperature)
        probs = torch.softmax(logits, dim=-1)
        tok = top_p_sample(probs, top_p=top_p)
        x = torch.cat([x, tok], dim=1)

    # return step masks
    toks = x[0].cpu().tolist()
    steps_tok = toks[3:]
    steps = [t - TOK_STEP_BASE for t in steps_tok]
    steps = [s & 0b11111 for s in steps]
    return steps

def print_grid(steps):
    lanes = ["K", "S", "H", "O", "C"]
    for li, name in enumerate(lanes):
        row = []
        for s in steps:
            row.append("x" if ((s >> li) & 1) else "-")
        print(f"{name}: " + " ".join(row))

# -----------------------
# Simple drum synth
# -----------------------
SR = 44100

def env_exp(n, tau=0.02):
    t = np.arange(n) / SR
    return np.exp(-t / tau)

def kick(n):
    t = np.arange(n) / SR
    # pitch drops
    f0, f1 = 120.0, 50.0
    f = f0 * ((f1 / f0) ** (t / max(t[-1], 1e-6)))
    phase = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(phase) * env_exp(n, tau=0.15) * 0.9

def snare(n):
    noise = np.random.randn(n) * env_exp(n, tau=0.06)
    tone = np.sin(2*np.pi*200*np.arange(n)/SR) * env_exp(n, tau=0.08)
    return (0.75*noise + 0.25*tone) * 0.7

def hat(n, open_hat=False):
    noise = np.random.randn(n)
    # crude highpass-ish by differencing
    noise = noise - np.roll(noise, 1)
    tau = 0.03 if not open_hat else 0.12
    return noise * env_exp(n, tau=tau) * (0.35 if not open_hat else 0.30)

def clap(n):
    # 3 quick bursts
    out = np.zeros(n)
    bursts = [0, int(0.008*SR), int(0.016*SR)]
    for b in bursts:
        m = n - b
        if m <= 0: continue
        out[b:] += np.random.randn(m) * env_exp(m, tau=0.03) * 0.35
    return out

def write_wav(path, audio):
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

def render_steps_to_audio(steps, style_idx, swing_idx, bpm=None):
    # tempo per style (reasonable defaults)
    if bpm is None:
        bpm = {0: 92, 1: 140, 2: 125, 3: 110}[style_idx]

    swing_amt = {0: 0.0, 1: 0.08, 2: 0.16}[swing_idx]  # fraction of 16th

    sec_per_beat = 60.0 / bpm
    sec_per_step = sec_per_beat / 4.0  # 16th notes
    step_samps = int(sec_per_step * SR)

    total_samps = step_samps * len(steps) + int(0.5*SR)
    audio = np.zeros(total_samps, dtype=np.float32)

    hit_len = int(0.20 * SR)

    for i, m in enumerate(steps):
        # swing: delay off-16ths (odd indices)
        t = i * sec_per_step
        if (i % 2 == 1):
            t += swing_amt * sec_per_step

        start = int(t * SR)
        if start >= total_samps: continue

        n = min(hit_len, total_samps - start)

        if (m >> 0) & 1: audio[start:start+n] += kick(n)
        if (m >> 1) & 1: audio[start:start+n] += snare(n)
        if (m >> 2) & 1: audio[start:start+n] += hat(n, open_hat=False)
        if (m >> 3) & 1: audio[start:start+n] += hat(n, open_hat=True)
        if (m >> 4) & 1: audio[start:start+n] += clap(n)

    # gentle limiter
    mx = np.max(np.abs(audio)) + 1e-9
    if mx > 0.95:
        audio = audio * (0.95 / mx)
    return audio

def main():
    N = 12  # number of samples to generate
    for idx in range(N):
        style_idx = random.randrange(len(STYLES))
        density_idx = random.randrange(len(DENSITIES))
        swing_idx = random.randrange(len(SWINGS))

        steps = sample_sequence(style_idx, density_idx, swing_idx, temperature=0.9, top_p=0.92)

        print(f"\n=== sample {idx} ===")
        print("style:", STYLES[style_idx], "density:", DENSITIES[density_idx], "swing:", SWINGS[swing_idx])
        print_grid(steps)

        audio = render_steps_to_audio(steps, style_idx, swing_idx)
        out = os.path.join(OUT_DIR, f"{idx:03d}_{STYLES[style_idx]}_{DENSITIES[density_idx]}_{SWINGS[swing_idx]}.wav")
        write_wav(out, audio)
        print("wrote:", out)

if __name__ == "__main__":
    main()
