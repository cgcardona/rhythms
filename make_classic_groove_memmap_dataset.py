import os
import math
import random
import argparse
import numpy as np
from tqdm import tqdm

# ----------------------------
# Token layout (keep stable)
# ----------------------------
TOK_STYLE_BASE   = 0      # 0..(n_styles-1)
TOK_DENSITY_BASE = 8      # 8..(8+n_density-1)
TOK_SWING_BASE   = 16     # 16..(16+n_swing-1)
TOK_STEP_BASE    = 32     # 32+ (step bitmasks)

LANES = ["K", "S", "H", "O", "C"]  # kick, snare, closed hat, open hat, clap
K, S, H, O, C = range(5)

STYLES    = ["hiphop", "trap", "house", "break"]
DENSITIES = ["low", "med", "high"]
SWINGS    = ["none", "light", "heavy"]

# 5 lanes -> 32 possible step masks
VOCAB_SIZE = TOK_STEP_BASE + (1 << len(LANES))

# Rhythm grid
BARS = 4
STEPS_PER_BAR = 16
N_STEPS = BARS * STEPS_PER_BAR


# ----------------------------
# Helpers
# ----------------------------
def bit(*lanes):
    m = 0
    for l in lanes:
        m |= (1 << l)
    return m

def set_hit(pat, step, lane):
    pat[step] |= (1 << lane)

def maybe(prob):
    return random.random() < prob

def choose_density_probs(density):
    """
    Controls how busy the *supporting* layers get.
    (Kick/snare anchors are handled separately.)
    """
    if density == "low":
        return dict(hat=0.70, ghost=0.08, extra_kick=0.10, clap=0.15, openhat=0.08, fill=0.15)
    if density == "high":
        return dict(hat=1.00, ghost=0.20, extra_kick=0.35, clap=0.30, openhat=0.20, fill=0.45)
    return dict(hat=0.90, ghost=0.12, extra_kick=0.20, clap=0.22, openhat=0.12, fill=0.30)

def swing_amount(swing):
    # used only for conditioning token; audio renderer can interpret it
    if swing == "light":
        return 0.08
    if swing == "heavy":
        return 0.16
    return 0.0


# ----------------------------
# Core groove generators (role-based)
# ----------------------------

def groove_house(density):
    """
    Classic 4-on-the-floor + offbeat hat, clap on 2/4.
    """
    p = [0] * 16
    probs = choose_density_probs(density)

    # Kick: 4-on-the-floor
    for s in [0, 4, 8, 12]:
        set_hit(p, s, K)

    # Clap: 2 and 4
    for s in [4, 12]:
        set_hit(p, s, C)

    # Hats: offbeat (or 16ths at high density)
    if density == "high":
        for s in range(16):
            if maybe(probs["hat"]):
                set_hit(p, s, H)
    else:
        for s in [2, 6, 10, 14]:
            if maybe(probs["hat"]):
                set_hit(p, s, H)

    # Open hat: often just before clap (e.g., 3, 11)
    for s in [3, 11]:
        if maybe(probs["openhat"]):
            set_hit(p, s, O)

    # Small kick variations (tasteful)
    for s in [7, 15]:
        if maybe(probs["extra_kick"] * 0.6):
            set_hit(p, s, K)

    return p


def groove_hiphop(density):
    """
    Boom-bap-ish: snare on 2/4, kick syncopation, hats 8ths/16ths depending on density.
    """
    p = [0] * 16
    probs = choose_density_probs(density)

    # Snare: 2 and 4
    for s in [4, 12]:
        set_hit(p, s, S)

    # Kick: anchor + syncopation
    set_hit(p, 0, K)
    if maybe(0.6): set_hit(p, 10, K)
    if maybe(0.45): set_hit(p, 6, K)
    if maybe(probs["extra_kick"]): set_hit(p, 15, K)
    if maybe(probs["extra_kick"] * 0.7): set_hit(p, 7, K)

    # Hats:
    if density == "low":
        # 8ths
        for s in [0, 2, 4, 6, 8, 10, 12, 14]:
            if maybe(probs["hat"]):
                set_hit(p, s, H)
    elif density == "high":
        # 16ths (but allow tiny gaps)
        for s in range(16):
            if maybe(0.90):
                set_hit(p, s, H)
    else:
        # mostly 16ths with some gaps
        for s in range(16):
            if maybe(0.75):
                set_hit(p, s, H)

    # Clap can double snare sometimes
    if maybe(probs["clap"]):
        set_hit(p, 12, C)

    # Ghost notes (light snares around 3/7/11/15)
    for s in [3, 7, 11, 15]:
        if maybe(probs["ghost"]):
            set_hit(p, s, S)

    return p


def groove_trap(density):
    """
    Trap: half-time snare (often on 3), fast hats, rolling kicks.
    """
    p = [0] * 16
    probs = choose_density_probs(density)

    # Snare: often on 3 (step 8), sometimes also a pickup
    set_hit(p, 8, S)
    if maybe(0.25): set_hit(p, 15, S)

    # Kicks: anchor + rolls
    set_hit(p, 0, K)
    if maybe(0.7): set_hit(p, 6, K)
    if maybe(0.6): set_hit(p, 12, K)
    # extra kicks
    for s in [10, 11, 14, 15, 3, 4]:
        if maybe(probs["extra_kick"] * 0.6):
            set_hit(p, s, K)

    # Hats: dense 16ths, with occasional gaps
    base_hat_prob = 0.85 if density != "low" else 0.65
    for s in range(16):
        if maybe(base_hat_prob):
            set_hit(p, s, H)

    # occasional open hat
    for s in [7, 15]:
        if maybe(probs["openhat"]):
            set_hit(p, s, O)

    # clap often doubles snare in trap
    if maybe(0.75):
        set_hit(p, 8, C)

    return p


def groove_break(density):
    """
    Breakbeat-ish: more syncopation, busier snare placements, hats with movement.
    """
    p = [0] * 16
    probs = choose_density_probs(density)

    # Snare anchors
    set_hit(p, 4, S)
    set_hit(p, 12, S)

    # additional breaky snares (tasteful)
    for s in [10, 14]:
        if maybe(0.35 if density != "low" else 0.15):
            set_hit(p, s, S)

    # Kick syncopation
    set_hit(p, 0, K)
    for s in [3, 6, 9, 10, 13, 15]:
        if maybe(0.45 if density != "low" else 0.25):
            set_hit(p, s, K)

    # Hats: moving pattern, not constant
    hat_steps = [0, 2, 3, 6, 8, 10, 11, 14]  # common “broken” hat feel
    for s in hat_steps:
        if maybe(probs["hat"]):
            set_hit(p, s, H)

    if density == "high":
        for s in range(16):
            if maybe(0.25):
                set_hit(p, s, H)

    # Clap on 2/4 sometimes
    if maybe(probs["clap"]):
        set_hit(p, 12, C)

    # Open hat punctuations
    for s in [2, 6, 14]:
        if maybe(probs["openhat"] * 0.7):
            set_hit(p, s, O)

    return p


STYLE_FUNCS = {
    "hiphop": groove_hiphop,
    "trap": groove_trap,
    "house": groove_house,
    "break": groove_break,
}


def add_end_fill(pattern16, density):
    ""  Adds a small fill in last 2 steps, *mostly on hats/snare*, rarely kick.
    """
    probs = choose_density_probs(density)
    if not maybe(probs["fill"]):
        return pattern16

    p = pattern16[:]  # copy
    for s in [14, 15]:
        # hat fill is most common
        if maybe(0.60):
            set_hit(p, s, H)
        # occasional snare/clap
        if maybe(0.25):
            set_hit(p, s, S)
        if maybe(0.20):
            set_hit(p, s, C)
        # rare kick in fill
        if maybe(0.10):
            set_hit(p, s, K)

    return p


def lightly_mutate(pattern16, density):
    """
    Very conservative mutation: remove/add a few supporting hits.
    Avoid wrecking kick/snare anchors.
    """
    probs = choose_density_probs(density)
    p = pattern16[:]

    for s in range(16):
        # avoid touching strong anchors often
        is_anchor = ((p[s] >> S) & 1 and s in [4, 8, 12]) or ((p[s] >> K) & 1 and s in [0, 4, 8, 12])
        if is_anchor:
            continue

        # sometimes remove a support hit to create space
        if maybe(0.03):
            # clear one of H/O/C with some chance
            for lane in [H, O, C]:
                if ((p[s] >> lane) & 1) and maybe(0.6):
                    p[s] &= ~(1 << lane)

        # sometimes add an extra hat/offbeat
        if maybe(0.04 if density != "low" else 0.02):
            set_hit(p, s, H)

    return p


def make_sequence():
    style = random.choice(STYLES)
    density = random.choice(DENSITIES)
    swing = random.choice(SWINGS)

    tokens = [
        TOK_STYLE_BASE + STYLES.index(style),
        TOK_DENSITY_BASE + DENSITIES.index(density),
        TOK_SWING_BASE + SWINGS.index(swing),
    ]

    # 4 bars
    for b in range(BARS):
        bar = STYLE_FUNCS[style](density)
        bar = lightly_mutate(bar, density)
        if b == (BARS - 1):
            bar = add_end_fill(bar, density)

        for step_mask in bar:
            tokens.append(TOK_STEP_BASE + step_mask)

    return tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="number of sequences (4-bar grooves)")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    n_rows = args.n
    row_len = 3 + N_STEPS  # (style,density,swing) + steps

    # Generate as 2D uint16 [n_rows, row_len] then flatten for memmap layout.
    rows = np.empty((n_rows, row_len), dtype=np.uint16)

    for i in tqdm(range(n_rows), desc="generating"):
        seq = make_sequence()
        rows[i, :] = np.array(seq, dtype=np.uint16)

    # Shuffle rows
    idx = np.arange(n_rows)
    np.random.shuffle(idx)
    rows = rows[idx]

    n_val = max(1, int(n_rows * args.val_frac))
    n_train = n_rows - n_val

    train_rows = rows[:n_train]
    val_rows = rows[n_train:]

    # Flatten to 1D token streams (row-major)
    train_tokens = train_rows.reshape(-1)
    val_tokens = val_rows.reshape(-1)

    # Write memmaps
    train_mm = np.memmap("train_tokens.uint16.memmap", dtype=np.uint16, mode="w+", shape=train_tokens.shape)
    val_mm   = np.memmap("val_tokens.uint16.memmap", dtype=np.uint16, mode="w+", shape=val_tokens.shape)
    train_mm[:] = train_tokens[:]
    val_mm[:] = val_tokens[:]
    train_mm.flush()
    val_mm.flush()

    meta = {
        "version": "classic_groove_v1",
        "row_len": int(row_len),
        "vocab_size": int(VOCAB_SIZE),

        "n_steps": int(N_STEPS),
        "steps_per_bar": int(STEPS_PER_BAR),
        "bars": int(BARS),

        "tok_style_base": int(TOK_STYLE_BASE),
        "tok_density_base": int(TOK_DENSITY_BASE),
        "tok_swing_base": int(TOK_SWING_BASE),
        "tok_step_base": int(TOK_STEP_BASE),

        "styles": STYLES,
        "densities": DENSITIES,
        "swings": SWINGS,
        "lanes": LANES,

        "n_train": int(n_train),
        "n_val": int(n_val),

        "seed": int(args.seed),
    }

    np.save("dataset_meta.npy", meta)
    print("\nWrote:")
    print(" - train_tokens.uint16.memmap  (tokens:", train_tokens.shape[0], ") rows:", n_train)
    print(" - val_tokens.uint16.memmap    (tokens:", val_tokens.shape[0], ") rows:", n_val)
    print(" - dataset_meta.npy keys:", list(meta.keys()))
    print("row_len:", row_len, "vocab:", VOCAB_SIZE)


if __name__ == "__main__":
    main()

