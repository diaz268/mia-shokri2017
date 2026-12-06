"""Dummy end-to-end pipeline (owner: Hadiya). Random data + tiny MLP, so everyone can see the final shape.
Random LABELS force the model to memorise, so the attack should clearly beat 50%.
Run from the repo root:  python dummy_pipeline.py"""
import numpy as np
from src.common import set_seed, get_paths, make_splits, make_shadow_split, save_records
from src.shadow import train_target, train_shadow, build_records, accuracy
from src.attack import train_attack, predict_membership

set_seed()
paths = get_paths()
N, D, C = 8000, 20, 5
X = np.random.randn(N, D).astype(np.float32)
y = np.random.randint(0, C, N)

sp = make_splits(N, target_train=1000, target_out=1000)           # 3 disjoint blocks
cfg = dict(arch="mlp", in_dim=D, n_classes=C, hidden=[128, 64],
           epochs=150, lr=1e-3, batch_size=64, seed=0, weight_decay=0.0)

# 1) target
t_in, t_out = sp["target_train"], sp["target_out"]
target = train_target(X[t_in], y[t_in], cfg)
print("target train acc", accuracy(target, X[t_in], y[t_in]), "| test acc", accuracy(target, X[t_out], y[t_out]))
target_rec = build_records(target, X[t_in], y[t_in], X[t_out], y[t_out])
save_records(f"{paths['results']}/dummy_target.npz", **target_rec, meta=cfg)

# 2) shadows (data only from the shadow pool)
shadow_recs = []
for k in range(3):
    s_in, s_out = make_shadow_split(sp["shadow_pool"], 1000, 1000, k)
    sh = train_shadow(X[s_in], y[s_in], {**cfg, "seed": 100 + k})
    shadow_recs.append(build_records(sh, X[s_in], y[s_in], X[s_out], y[s_out]))
shadow_all = {key: np.concatenate([r[key] for r in shadow_recs]) for key in ("probs", "labels", "member")}

# 3) per-class attack models, trained ONLY on shadow records
attack = train_attack(shadow_all, C)

# 4) attack the target (Rabya's eval.py will replace this block)
pred = predict_membership(attack, target_rec)
m = target_rec["member"]
tp = ((pred == 1) & (m == 1)).sum()
precision = tp / max((pred == 1).sum(), 1)
recall = tp / (m == 1).sum()
print(f"attack accuracy {(pred == m).mean():.3f} | precision {precision:.3f} | recall {recall:.3f}  (random guess ~0.5)")
