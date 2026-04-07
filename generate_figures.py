"""
Generate and save all figures for the Model-1 mechanistic interpretability report.
Outputs PNGs to ./figures/
"""

import json, importlib, random
from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")          # headless — no GUI needed
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download

# ── Paths ─────────────────────────────────────────────────────────────────────
FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

# ── Load model ────────────────────────────────────────────────────────────────
device = "cpu"
model_py_path = hf_hub_download("andyrdt/04_2026_puzzle_1a", "model.py")
spec = importlib.util.spec_from_file_location("model", model_py_path)
model_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_module)
AttentionOnlyTransformer = model_module.AttentionOnlyTransformer

config = json.loads(Path(hf_hub_download("andyrdt/04_2026_puzzle_1a", "config.json")).read_text())
model  = AttentionOnlyTransformer.from_config(config["model"])
model.load_state_dict(
    torch.load(hf_hub_download("andyrdt/04_2026_puzzle_1a", "model.pt"),
               map_location=device, weights_only=True)
)
model.eval()

# ── Vocab constants ───────────────────────────────────────────────────────────
BOS, SEP, ANS_TOK = 10, 11, 12
VOCAB_LABELS = [str(i) for i in range(10)] + ["BOS", "SEP", "ANS", "EOS"]

# ── Helpers ───────────────────────────────────────────────────────────────────
def tokenize(nums):
    t = [BOS]
    for i, n in enumerate(nums):
        t.append(n)
        if i < len(nums) - 1:
            t.append(SEP)
    t.append(ANS_TOK)
    return t

def token_labels(nums):
    tok_names = {10: "BOS", 11: "SEP", 12: "ANS", 13: "EOS"}
    return [tok_names.get(t, str(t)) for t in tokenize(nums)]

def forward_residuals(nums):
    """Return (initial_residual, final_residual, logit_matrix) for a given input."""
    x    = torch.tensor([tokenize(nums)])
    s    = x.shape[1]
    pos  = torch.arange(s).unsqueeze(0)
    mask = torch.tril(torch.ones(s, s)).unsqueeze(0)
    with torch.no_grad():
        tok_emb = model.tok_embed(x)
        pos_emb = model.pos_embed(pos)
        init    = tok_emb + pos_emb
        aout, _ = model.layers[0](init, mask)
        final   = init + aout
        logits  = model.unembed(final)
    return init[0].cpu(), final[0].cpu(), logits[0].cpu()

def get_final_ans_vec(nums):
    _, final, _ = forward_residuals(nums)
    return final[-1]   # (64,)

# ── Unembed matrix ────────────────────────────────────────────────────────────
W_unembed = model.unembed.weight.detach().cpu()   # (14, 64)
W_norms   = W_unembed.norm(dim=1)                  # (14,)
W_hat     = F.normalize(W_unembed, dim=1)          # (14, 64) unit rows

# ── Bar-colour helper ─────────────────────────────────────────────────────────
def _bar_colors(vals, correct):
    am = int(vals.argmax())
    return ["saddlebrown" if (t == correct and t == am) else
            "red"         if t == am      else
            "green"       if t == correct else
            "steelblue"   for t in range(14)], am


# ══════════════════════════════════════════════════════════════════════════════
# Figure 0: residual stream heatmaps (initial vs final) for a single example
# ══════════════════════════════════════════════════════════════════════════════
DEMO_NUMS  = [3, 7, 2, 5, 1]
init_r, final_r, _ = forward_residuals(DEMO_NUMS)
tok_lab = token_labels(DEMO_NUMS)
d_cols  = [str(i) for i in range(64)]

fig, axes = plt.subplots(1, 2, figsize=(18, 5))
for ax, mat, title in zip(
    axes,
    [init_r.numpy(), final_r.numpy()],
    ["Initial residual stream  (tok_embed + pos_embed)",
     "Final residual stream  (initial + attn_out)"]
):
    abs_max = max(abs(mat.min()), abs(mat.max()))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-abs_max, vmax=abs_max, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.015, pad=0.02)
    ax.set_yticks(range(len(tok_lab)))
    ax.set_yticklabels(tok_lab, fontsize=8)
    ax.set_xticks(range(0, 64, 8))
    ax.set_xticklabels(range(0, 64, 8), fontsize=7)
    ax.set_xlabel("d_model dimension", fontsize=8)
    ax.set_title(title, fontsize=10)
    # Highlight ANS row
    ax.axhline(len(tok_lab) - 1 - 0.5, color="orange", linewidth=1.5, linestyle="--")
    ax.axhline(len(tok_lab) - 0.5,     color="orange", linewidth=1.5, linestyle="--")

fig.suptitle(f"Residual streams for input {DEMO_NUMS}  (max={max(DEMO_NUMS)})\n"
             "Orange dashes mark the ANS row — the only position whose logit matters",
             fontsize=11)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig0_residual_streams.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved fig0_residual_streams.png")


# ══════════════════════════════════════════════════════════════════════════════
# Figures 1–3: systematic examples — CORRECT_ANS placed at each of 5 positions
# ══════════════════════════════════════════════════════════════════════════════
CORRECT_ANS = 8
OTHER_NUMS  = [1, 1, 1, 1]
examples_by_max_pos = []
for _pos in range(5):
    _ex = OTHER_NUMS.copy()
    _ex.insert(_pos, CORRECT_ANS)
    examples_by_max_pos.append(_ex)

ans_vectors = [get_final_ans_vec(ex) for ex in examples_by_max_pos]
correct_tok = CORRECT_ANS

# ── Figure 1: Magnitude product ───────────────────────────────────────────────
fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)
for i, ex_nums in enumerate(examples_by_max_pos):
    v      = ans_vectors[i]
    prods  = (v.norm().item() * W_norms).numpy()
    colors, am = _bar_colors(torch.tensor(prods), correct_tok)
    ax = axes[i]
    ax.bar(range(14), prods, color=colors)
    ax.set_ylabel("|v| · |W_t|", fontsize=8)
    ax.set_title(f"max={CORRECT_ANS} at pos {i}:  {ex_nums}", fontsize=9)
    ax.text(correct_tok, prods[correct_tok] + 1,
            f"{prods[correct_tok]:.1f}", ha="center", fontsize=8, color="green", fontweight="bold")
    ax.annotate(f"argmax → tok {am}", xy=(am, prods[am]),
                xytext=(am + 0.5, prods[am] - 10), fontsize=7, color="gray")
axes[-1].set_xticks(range(14))
axes[-1].set_xticklabels(VOCAB_LABELS, fontsize=9)
axes[-1].set_xlabel("Token")
fig.suptitle("|final_residual[ANS]| × |W_unembed[t]|  — magnitude product only (no direction)\n"
             f"Green = correct ({CORRECT_ANS}), Red = argmax, Brown = both", fontsize=11)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig1_magnitude_product.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved fig1_magnitude_product.png")

# ── Figure 2: Cosine similarity ───────────────────────────────────────────────
fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)
for i, ex_nums in enumerate(examples_by_max_pos):
    v      = ans_vectors[i]
    v_hat  = F.normalize(v.unsqueeze(0), dim=1)
    cos_t  = (v_hat @ W_hat.T).squeeze(0)
    colors, _ = _bar_colors(cos_t, correct_tok)
    cos_np = cos_t.numpy()
    ax = axes[i]
    ax.bar(range(14), cos_np, color=colors)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylim(-1.1, 1.1)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_ylabel("cos similarity", fontsize=8)
    ax.set_title(f"max={CORRECT_ANS} at pos {i}:  {ex_nums}", fontsize=9)
    ax.text(correct_tok, cos_np[correct_tok] + 0.05,
            f"{cos_np[correct_tok]:.2f}", ha="center", fontsize=8, color="green", fontweight="bold")
axes[-1].set_xticks(range(14))
axes[-1].set_xticklabels(VOCAB_LABELS, fontsize=9)
axes[-1].set_xlabel("Token")
fig.suptitle(f"cos( final_residual[ANS],  W_unembed[t] )  — direction alignment\n"
             f"Green = correct ({CORRECT_ANS}), Red = argmax, Brown = both", fontsize=11)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig2_cosine_similarity.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved fig2_cosine_similarity.png")

# ── Figure 3: Full logit ──────────────────────────────────────────────────────
fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)
for i, ex_nums in enumerate(examples_by_max_pos):
    v         = ans_vectors[i]
    logits    = (v.unsqueeze(0) @ W_unembed.T).squeeze(0)
    colors, _ = _bar_colors(logits, correct_tok)
    logits_np = logits.numpy()
    ax = axes[i]
    ax.bar(range(14), logits_np, color=colors)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylabel("logit", fontsize=8)
    ax.set_title(f"max={CORRECT_ANS} at pos {i}:  {ex_nums}", fontsize=9)
    ax.text(correct_tok, logits_np[correct_tok] + 1,
            f"{logits_np[correct_tok]:.1f}", ha="center", fontsize=8, color="green", fontweight="bold")
axes[-1].set_xticks(range(14))
axes[-1].set_xticklabels(VOCAB_LABELS, fontsize=9)
axes[-1].set_xlabel("Token")
fig.suptitle("Full dot product (logit) = |v| · |W_t| · cos(θ)  — what the model uses\n"
             f"Green = correct ({CORRECT_ANS}), Red = argmax, Brown = both", fontsize=11)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig3_full_logit.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved fig3_full_logit.png")

# ── Figure 4: Unembed row norms ───────────────────────────────────────────────
W_norms_all = W_norms.numpy()
bar_colors  = ["green" if VOCAB_LABELS[t] == str(correct_tok) else "steelblue"
               for t in range(14)]
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.bar(range(14), W_norms_all, color=bar_colors)
for t, val in enumerate(W_norms_all):
    ax.text(t, val + 0.01, f"{val:.3f}", ha="center", fontsize=7)
ax.set_xticks(range(14))
ax.set_xticklabels(VOCAB_LABELS, fontsize=9)
ax.set_ylabel("||W_unembed[t]||")
ax.set_title(f"Row norms of the unembed matrix  —  Green = correct answer token ({CORRECT_ANS})\n"
             "Larger norm → token gets a bigger logit for the same residual direction")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig4_unembed_norms.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved fig4_unembed_norms.png")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5: Cosine vs logit correctness — 20 random + exhaustive k=0..9
# ══════════════════════════════════════════════════════════════════════════════
random.seed(42)
examples_rand = [[random.randint(0, 9) for _ in range(5)] for _ in range(20)]

cos_results   = []
logit_results = []
labels_rand   = []

for nums in examples_rand:
    correct = max(nums)
    v       = get_final_ans_vec(nums)
    v_hat   = F.normalize(v.unsqueeze(0), dim=1)
    cos_am  = int((v_hat @ W_hat[:10].T).squeeze(0).argmax())
    log_am  = int((v.unsqueeze(0) @ W_unembed[:10].T).squeeze(0).argmax())
    cos_results.append(1 if cos_am == correct else 0)
    logit_results.append(1 if log_am == correct else 0)
    labels_rand.append(f"max={correct}")

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Left: 20 random examples
ax = axes[0]
x  = range(20)
ax.bar([i - 0.2 for i in x], cos_results,   width=0.35, label="cosine argmax", color="steelblue", alpha=0.8)
ax.bar([i + 0.2 for i in x], logit_results, width=0.35, label="logit argmax",  color="darkorange", alpha=0.8)
ax.set_xticks(range(20))
ax.set_xticklabels(labels_rand, rotation=45, ha="right", fontsize=7)
ax.set_yticks([0, 1])
ax.set_yticklabels(["wrong", "correct"])
ax.set_title(f"20 random examples  (cosine: {sum(cos_results)}/20, logit: {sum(logit_results)}/20)")
ax.legend()
ax.set_ylim(-0.2, 1.4)

# Right: exhaustive k=0..9, others=[0,0,0,0]
cos_exh   = []
logit_exh = []
for k in range(10):
    nums    = [k, 0, 0, 0, 0]
    v       = get_final_ans_vec(nums)
    v_hat   = F.normalize(v.unsqueeze(0), dim=1)
    cos_am  = int((v_hat @ W_hat[:10].T).squeeze(0).argmax())
    log_am  = int((v.unsqueeze(0) @ W_unembed[:10].T).squeeze(0).argmax())
    cos_exh.append(1 if cos_am == k else 0)
    logit_exh.append(1 if log_am == k else 0)

ax = axes[1]
x  = range(10)
ax.bar([i - 0.2 for i in x], cos_exh,   width=0.35, label="cosine argmax", color="steelblue", alpha=0.8)
ax.bar([i + 0.2 for i in x], logit_exh, width=0.35, label="logit argmax",  color="darkorange", alpha=0.8)
ax.set_xticks(range(10))
ax.set_xticklabels([f"k={k}" for k in range(10)], fontsize=9)
ax.set_yticks([0, 1])
ax.set_yticklabels(["wrong", "correct"])
ax.set_title(f"Exhaustive k=0..9, others=[0,0,0,0]  (cosine: {sum(cos_exh)}/10, logit: {sum(logit_exh)}/10)")
ax.legend()
ax.set_ylim(-0.2, 1.4)

fig.suptitle("Cosine argmax vs Full Logit argmax — which correctly predicts the maximum?",
             fontsize=12)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig5_cosine_vs_logit.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved fig5_cosine_vs_logit.png")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 6: ANS row — initial vs final residual, and the attn_out contribution
# ══════════════════════════════════════════════════════════════════════════════
# Show for 5 examples (max at each position) how much attn_out moves the ANS vector
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

dim = torch.arange(64).numpy()

# pick example: max at position 2
ex_nums = [1, 1, 8, 1, 1]
x    = torch.tensor([tokenize(ex_nums)])
s    = x.shape[1]
pos  = torch.arange(s).unsqueeze(0)
mask = torch.tril(torch.ones(s, s)).unsqueeze(0)
with torch.no_grad():
    tok_emb = model.tok_embed(x)
    pos_emb = model.pos_embed(pos)
    init    = tok_emb + pos_emb
    aout, _  = model.layers[0](init, mask)
    final   = init + aout

init_ans  = init[0, -1, :].cpu().numpy()    # initial ANS row
aout_ans  = aout[0, -1, :].cpu().numpy()    # attention output at ANS
final_ans = final[0, -1, :].cpu().numpy()   # final ANS row

ax = axes[0]
ax.bar(dim, init_ans, color="steelblue", alpha=0.8)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_ylabel("activation", fontsize=9)
ax.set_title(f"Initial residual[ANS]  (tok_embed[ANS] + pos_embed[ANS])  |  input: {ex_nums}", fontsize=9)

ax = axes[1]
ax.bar(dim, aout_ans, color="darkorange", alpha=0.8)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_ylabel("activation", fontsize=9)
ax.set_title("Attention output at ANS  (what W_O · A adds to the residual)", fontsize=9)

norm_init = torch.tensor(init_ans).norm().item()
norm_aout = torch.tensor(aout_ans).norm().item()
norm_final = torch.tensor(final_ans).norm().item()
ax = axes[2]
ax.bar(dim, final_ans, color="seagreen", alpha=0.8)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_ylabel("activation", fontsize=9)
ax.set_title(f"Final residual[ANS]  =  initial + attn_out    "
             f"||init||={norm_init:.2f}, ||attn_out||={norm_aout:.2f}, ||final||={norm_final:.2f}", fontsize=9)

axes[-1].set_xlabel("d_model dimension", fontsize=9)
fig.suptitle(f"Decomposing final_residual[ANS] into initial + attn_out  |  {ex_nums}  (max=8 at pos 2)",
             fontsize=11)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig6_ans_decomposition.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved fig6_ans_decomposition.png")

print("\nAll figures saved to", FIG_DIR)
