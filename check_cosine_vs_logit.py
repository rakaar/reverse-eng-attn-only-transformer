import json, importlib, random, torch
import torch.nn.functional as F
from pathlib import Path
from huggingface_hub import hf_hub_download

device = "cpu"
model_py_path = hf_hub_download("andyrdt/04_2026_puzzle_1a", "model.py")
spec = importlib.util.spec_from_file_location("model", model_py_path)
model_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_module)
raw_model_1 = model_module.AttentionOnlyTransformer.from_config(
    json.loads(Path(hf_hub_download("andyrdt/04_2026_puzzle_1a", "config.json")).read_text())["model"]
)
raw_model_1.load_state_dict(
    torch.load(hf_hub_download("andyrdt/04_2026_puzzle_1a", "model.pt"), map_location=device, weights_only=True)
)
raw_model_1.eval()

BOS, SEP, ANS = 10, 11, 12

def tokenize(nums):
    t = [BOS]
    for i, n in enumerate(nums):
        t.append(n)
        if i < len(nums) - 1:
            t.append(SEP)
    t.append(ANS)
    return t

def get_ans_vec(nums):
    x    = torch.tensor([tokenize(nums)])
    s    = x.shape[1]
    pos  = torch.arange(s).unsqueeze(0)
    mask = torch.tril(torch.ones(s, s)).unsqueeze(0)
    with torch.no_grad():
        h = raw_model_1.tok_embed(x) + raw_model_1.pos_embed(pos)
        out, _ = raw_model_1.layers[0](h, mask)
        return (h + out)[0, -1, :].cpu()

W     = raw_model_1.unembed.weight.detach().cpu()  # (14, 64)
W_hat = F.normalize(W, dim=1)                      # unit rows — cosine basis

random.seed(42)
examples = [[random.randint(0, 9) for _ in range(5)] for _ in range(20)]

print(f"{'#':>2}  {'nums':<22}  {'correct':>7}  {'cos_am':>6}  {'cos_ok':>6}  {'logit_am':>8}  {'logit_ok':>8}")
print("-" * 72)

cos_ok_count   = 0
logit_ok_count = 0

for idx, nums in enumerate(examples):
    correct = max(nums)
    v       = get_ans_vec(nums)
    v_hat   = F.normalize(v.unsqueeze(0), dim=1)

    cos_scores = (v_hat @ W_hat[:10].T).squeeze(0)   # cosine sim over tokens 0-9
    cos_am     = int(cos_scores.argmax())
    cos_ok     = cos_am == correct

    logits    = (v.unsqueeze(0) @ W[:10].T).squeeze(0)  # full dot product over tokens 0-9
    logit_am  = int(logits.argmax())
    logit_ok  = logit_am == correct

    cos_ok_count   += cos_ok
    logit_ok_count += logit_ok

    mark_cos   = "✓" if cos_ok   else "✗"
    mark_logit = "✓" if logit_ok else "✗"
    print(f"{idx+1:>2}  {str(nums):<22}  {correct:>7}  {cos_am:>6}  {mark_cos:>6}  {logit_am:>8}  {mark_logit:>8}")

n = len(examples)
print()
print(f"Cosine argmax == correct:  {cos_ok_count}/{n}  ({100*cos_ok_count/n:.0f}%)")
print(f"Logit  argmax == correct:  {logit_ok_count}/{n}  ({100*logit_ok_count/n:.0f}%)")
print()

# Also test exhaustively: all 10 possible correct answers, each with 4 zeros
print("=" * 52)
print("Exhaustive check: max=k, others=[0,0,0,0]  (k=0..9)")
print(f"{'k':>3}  {'cos_am':>6}  {'cos_ok':>6}  {'logit_am':>8}  {'logit_ok':>8}")
print("-" * 40)
for k in range(10):
    nums    = [k, 0, 0, 0, 0]
    v       = get_ans_vec(nums)
    v_hat   = F.normalize(v.unsqueeze(0), dim=1)
    cos_am  = int((v_hat @ W_hat[:10].T).squeeze(0).argmax())
    logit_am = int((v.unsqueeze(0) @ W[:10].T).squeeze(0).argmax())
    print(f"{k:>3}  {cos_am:>6}  {'✓' if cos_am==k else '✗':>6}  {logit_am:>8}  {'✓' if logit_am==k else '✗':>8}")
