# Model 1 — Mechanistic Interpretability Report
## Monthly Algorithmic Challenge April 2026: Max of List

**Model**: 1-layer, 4-head attention-only transformer, d_model = 64, vocab = 14  
**Task**: Given 5 numbers (0–9), predict the maximum at the `[ANS]` token position.  
**Status**: 100% test accuracy.

---

## 1. Architecture and Notation

### 1.1 Residual Stream Definitions

The model's computation is purely sequential additions (no MLP, no LayerNorm):

```
initial_residual[t]  =  tok_embed[t]  +  pos_embed[t]          (1)

final_residual[t]    =  initial_residual[t]  +  attn_out[t]    (2)

                     =  initial_residual[t]  +  W_O · (A · V)  (3)

logits               =  W_unembed  @  final_residual.T          (4)
```

where:
- `tok_embed ∈ ℝ^{seq × 64}` — learned token embeddings
- `pos_embed ∈ ℝ^{seq × 64}` — learned positional embeddings
- `A ∈ ℝ^{seq × seq}` — (causal) attention weight matrix, summed over all 4 heads
- `V = X · W_V` — value projections of the residual stream
- `W_O ∈ ℝ^{64 × 64}` — the output projection matrix
- `W_unembed ∈ ℝ^{14 × 64}` — the unembedding matrix (one row per vocab token)

### 1.2 Input Format

For a list of 5 numbers the input token sequence is:

```
[BOS]  n1  [SEP]  n2  [SEP]  n3  [SEP]  n4  [SEP]  n5  [ANS]
  10        11         11         11         11       12
```

The model must output the maximum value at the `[ANS]` position (index −1 of the sequence).  
The sequence length is always **11 tokens** for 5-number inputs.

---

## 2. Residual Stream — Initial vs Final

![Residual streams side by side](figures/fig0_residual_streams.png)

**Observation:**  
- Each token's residual stream is a 64-dimensional vector.
- The initial residual is essentially a lookup table: `tok_embed[token_id] + pos_embed[position]`.
- After the single attention layer, the final residual is noticeably different — especially for the `[ANS]` token (bottom row, marked with orange dashes).
- The `[ANS]` token has no "number content" in its initial embedding; **the attention layer is entirely responsible for writing the max information into it**.

---

## 3. Why Only the ANS Row Matters

The model predicts the correct number by taking `argmax` over the logits at position `[ANS]`:

```
logit[t]  =  final_residual[ANS]  ·  W_unembed[t]      (dot product with t-th row of W_unembed)
```

Every other token position is ignored at inference. **The entire question reduces to: what is in `final_residual[ANS]` and why does its dot product with `W_unembed[correct_tok]` come out largest?**

---

## 4. Decomposing the ANS Vector

The ANS row decomposes cleanly into initial + attention output:

```
final_residual[ANS]  =  initial_residual[ANS]  +  attn_out[ANS]
```

![ANS vector decomposition](figures/fig6_ans_decomposition.png)

**Observation:**  
- The initial residual at ANS is small and structurally the same for every input (it encodes the `[ANS]` token identity + position, neither of which varies).
- `attn_out[ANS]` is much larger in magnitude and is **input-dependent** — this is where the max information enters.
- The norms confirm: `||attn_out|| >> ||initial||`, so the attention output dominates.

> **Takeaway**: `attn_out[ANS]` ≈ `W_O · Σ_h A_h[ANS, :] · V_h`, i.e. a weighted sum of value vectors. The model must be learning to attend predominantly to the position holding the maximum value, and the value vectors + W_O must be encoding "write token k into the residual" for large values of k.

---

## 5. The Unembed Dot Product — Decomposed into Magnitude × Direction

The logit for token `t` factors as:

$$
\text{logit}(t) = \underbrace{\|\mathbf{v}\|}_{\text{magnitude of ANS vec}} \cdot \underbrace{\|W_t\|}_{\text{norm of unembed row}} \cdot \underbrace{\cos(\mathbf{v},\, W_t)}_{\text{alignment}}
$$

We tested each factor independently across 5 examples with `max = 8` placed at each of the 5 input positions (to rule out positional artefacts).

### 5.1 Unembed Row Norms — Magnitude of W_unembed[t]

![Unembed row norms](figures/fig4_unembed_norms.png)

**Observation:**  
- Token 0 has the **largest norm** (≈ 1.225). This means that for *any* residual vector, token 0 will receive a boosted logit purely from the |W_0| factor.
- Number tokens decrease roughly from `tok0 (1.225) → tok5 (0.713)`, then recover: `tok6 (0.893), tok7 (0.875)`.
- This non-monotone pattern becomes crucial later.

### 5.2 Factor 1 — Magnitude Product |v| × |W_t|

![Magnitude product](figures/fig1_magnitude_product.png)

**Observation:**  
- The magnitude product is **identical across all 5 examples** (same input → same `||v||`; W norms are fixed). The bars differ only by a constant scale, matching the unembed row norms exactly.
- **argmax is always token 0** — never the correct answer.
- Magnitude alone contains **zero information** about which number is the maximum.

### 5.3 Factor 2 — Cosine Similarity cos(v, W_t)

![Cosine similarity](figures/fig2_cosine_similarity.png)

**Observation:**  
- The cosine similarity **does vary across the 5 positions**, confirming the attention layer writes direction information into `final_residual[ANS]`.
- However, for `max = 8`, the correct token (green) has the highest cosine in all 5 examples here.
- **But this is not generally true** — see Section 6 below.

### 5.4 The Full Logit — What the Model Actually Uses

![Full logit](figures/fig3_full_logit.png)

**Observation:**  
- The full dot product (logit = `v @ W_unembed.T`) correctly selects token 8 in all 5 examples.
- The correct token (brown = argmax & correct for most panels) wins despite not having the largest cosine or the largest norm individually.
- **The two factors jointly determine the winner.**

---

## 6. Is Direction (Cosine) Alone Sufficient? — Empirical Test

We ran two tests to check whether `cos_argmax == correct_token` always holds.

![Cosine vs logit correctness](figures/fig5_cosine_vs_logit.png)

### 6.1 Random Examples (20 samples, seed=42)

| Metric | Correct predictions |
|---|---|
| Cosine argmax | **14 / 20  (70%)** |
| Logit argmax  | **20 / 20 (100%)** |

Failures all had the same pattern: correct answer ∈ {6, 7} → cosine argmax was **5** instead.

### 6.2 Exhaustive Test (k = 0 … 9, others = [0,0,0,0])

| k | cos_am | cos ✓/✗ | logit_am | logit ✓/✗ |
|---|---|---|---|---|
| 0 | 1 | ✗ | 0 | ✓ |
| 1 | 2 | ✗ | 1 | ✓ |
| 2 | 3 | ✗ | 2 | ✓ |
| 3 | 3 | ✓ | 3 | ✓ |
| 4 | 4 | ✓ | 4 | ✓ |
| 5 | 5 | ✓ | 5 | ✓ |
| 6 | 5 | ✗ | 6 | ✓ |
| 7 | 5 | ✗ | 7 | ✓ |
| 8 | 8 | ✓ | 8 | ✓ |
| 9 | 9 | ✓ | 9 | ✓ |

Cosine fails for k ∈ {0,1,2,6,7}. Logit is correct for all k.

### 6.3 Why Cosine Fails for 6 and 7

- Token 5 has the *smallest* unembed norm (0.713). Its direction is "popular" — many ANS residual vectors point close to it.
- For max = 6 or 7: `cos(v, W_5) > cos(v, W_{6 or 7})`, so cosine picks 5.
- But `||W_6|| = 0.893 > ||W_5|| = 0.713`, so the magnitude factor compensates: the full logit `||v|| · ||W_6|| · cos(v, W_6)` beats `||v|| · ||W_5|| · cos(v, W_5)`.
- **The non-monotone unembed norms are not a flaw — they are load-bearing.**

> **Summary**: Neither magnitude nor direction alone is sufficient. The model relies on the **full dot product** as the decision criterion. Both factors are jointly tuned during training to produce the correct ordering.

---

## 7. Summary of Findings So Far

| Component | Role | Consistent? |
|---|---|---|
| `initial_residual[ANS]` | Constant (ANS token + position) | n/a |
| `attn_out[ANS]` | Writes max-number direction into ANS row | Varies per input ✓ |
| `||final_residual[ANS]||` | Magnitude of ANS vector | ~constant across examples, changes with input values |
| `cos(v, W_t)` | Alignment with unembed rows | Varies, but argmax ≠ correct in 30% of cases |
| `||W_unembed[t]||` | Per-token scale factor | Fixed, non-monotone |
| Full logit `v · W_t` | Product of all above | Argmax always = correct ✓ |

---

## 8. Next Steps — Going Backwards Through the Attention Layer

We have established *what* the model writes into `final_residual[ANS]`. The next question is *how*:

### 8.1 Per-Head Contribution to attn_out[ANS]

The attention output is a sum over heads:

```
attn_out[ANS]  =  Σ_h  A_h[ANS, :]  @  (X · W_V_h) · W_O_h
```

- Decompose by head: which head(s) dominate the ANS logit?
- Visualize `A_h[ANS, :]` — the attention weight from ANS to each position. Does a head learn to attend to the **maximum token** position?

### 8.2 OV Circuit per Head

For each head h:
```
OV_h  =  W_V_h  @ W_O_h        (64 × 64, restricted to head h subspace)
```
Project `W_unembed @ OV_h @ W_unembed.T` to see how each head transforms input token embeddings into output logit space. If the model is doing something like "copy the max token's embedding into the residual", this matrix should have high values on the diagonal (or near it).

### 8.3 QK Circuit per Head

```
QK_h  =  W_Q_h.T  @ W_K_h      (restricted to head h subspace)
```
Project `W_unembed[ANS] @ W_Q_h.T @ W_K_h @ tok_embed.T` to see which key (input position) the ANS query prefers. If ANS attends to "whoever has the largest token id", the QK scores should be monotone in token value.

### 8.4 Direct Logit Attribution (DLA)

Decompose `final_residual[ANS] @ W_unembed[correct_tok]` by head:

```
logit[correct]  =  init_residual[ANS] @ W_U[correct]
                +  Σ_h  (A_h[ANS,:] @ V_h @ W_O_h) @ W_U[correct]
```

This directly tells us how much each head contributes to the correct logit — a cleaner summary than raw attention patterns.

---

*All figures generated from `generate_figures.py`. Code and analysis notebook: `copy_of_starter_notebook.py`.*
