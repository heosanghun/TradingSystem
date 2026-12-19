"""
Teacher Signal Conversion & Temporal Alignment (Ch. V Sec 2 & Sec 4.4, Eqs. V.2–V.4).

1. Soft Target Policy Distribution (`P_teacher^τ`, Eqs. V.2–V.3):
     `z_i^(T) = -(w_t^* - w(a_i))^2 / (2 * σ_w^2)`,   `σ_w = 0.25`
     `P_teacher^τ = softmax(z^(T) / τ)`,               `τ = 2.0`
2. Reasoning Latent Vector (`E_reasoning ∈ R^768`, Eq. V.4):
     `FinBERT_CLS(C_t)` from `ProsusAI/finbert`
3. Temporal Broadcast Alignment (Sec 4.4):
     Copies each hourly bar `t`'s Teacher signal across `10` sampled `(40, 100)` LOB windows
     strictly inside bar `t`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from ts.study1.ppo_expert import ACTION_WEIGHTS


@dataclass
class TeacherSignalPack:
    lob_windows: np.ndarray        # (N_pairs, 40, 100) float32
    teacher_logits: np.ndarray     # (N_pairs, 5) float32 — raw z^(T) prior to division by tau
    teacher_probs: np.ndarray      # (N_pairs, 5) float32 — softmax(z^(T) / tau)
    teacher_reasoning: np.ndarray  # (N_pairs, 768) float32
    bar_returns: np.ndarray        # (N_pairs,) float32 — next-bar asset return for L_task
    cost_rates: np.ndarray         # (N_pairs,) float32 — bar friction rate for L_task
    bar_indices: np.ndarray        # (N_pairs,) int64 — originating 1h bar index


def compute_teacher_soft_logits_and_probs(
    w_final: np.ndarray | float,
    sigma_w: float = 0.25,
    tau: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Implements Eqs. (V.2)-(V.3).
    Returns `(z_logits, probs_tau)` of shapes `(..., 5)`.
    `z_logits` is returned prior to division by `tau` because `ReasoningDistillationLoss`
    applies the temperature scaling once.
    """
    #합의 비중을 행동 확률로 변환 | z_logits, probs  [논문] PDF 69쪽(본문 51쪽) | V.1·2 | 49~58행 |
    w_arr = np.asarray(w_final, dtype=np.float64)[..., None]  # (..., 1)
    grid = ACTION_WEIGHTS[None, :] if w_arr.ndim == 2 else ACTION_WEIGHTS
    denom = 2.0 * (sigma_w ** 2)  # 2 * 0.25^2 = 0.125
    z_logits = -((w_arr - grid) ** 2) / denom

    scaled = z_logits / tau
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_s = np.exp(scaled)
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    return z_logits.astype(np.float32), probs.astype(np.float32)


class FinBERTReasoningEncoder:
    """
    Extracts `768-d` `[CLS]` embeddings from Meta PM consensus text `C_t` (Eq. V.4)
    using `ProsusAI/finbert` on GPU or CPU.
    """

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        max_length: int = 256,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from transformers import AutoModel, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name).to(self.device)
            self._model.eval()

    #합의문 임베딩 추출 | hidden, out  [논문] PDF 70쪽(본문 52쪽) | V.3 | 87~107행 |
    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        n = len(texts)
        out = np.empty((n, 768), dtype=np.float32)
        if n == 0:
            return out

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None

        for s in range(0, n, batch_size):
            batch_txt = [str(t) for t in texts[s : s + batch_size]]
            enc = self._tokenizer(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            hidden = self._model(**enc).last_hidden_state[:, 0, :]  # [CLS] (B, 768)
            out[s : s + batch_size] = hidden.cpu().numpy().astype(np.float32)
        return out


def build_aligned_distillation_dataset(
    per_bar_lob_windows: Sequence[Sequence[np.ndarray]],
    w_final_per_bar: np.ndarray,
    consensus_texts_per_bar: Sequence[str],
    next_bar_returns: np.ndarray,
    one_way_cost_rates: np.ndarray,
    finbert_encoder: FinBERTReasoningEncoder,
    sigma_w: float = 0.25,
    tau: float = 2.0,
    source_rows: Optional[np.ndarray] = None,
) -> TeacherSignalPack:
    """
    Implements Chapter V Sec 4.4 Step 3:
    Copies each 1-hour bar `t`'s `(P_teacher, E_reasoning)` across all `M` (default 10)
    sampled `(40, 100)` LOB windows within bar `t`.
    """
    n_bars = len(w_final_per_bar)
    bar_z, bar_p = compute_teacher_soft_logits_and_probs(w_final_per_bar, sigma_w=sigma_w, tau=tau)
    bar_e = finbert_encoder.encode_texts(consensus_texts_per_bar)

    lob_list: List[np.ndarray] = []
    #교사 신호와 학습 표본 결합 | z_list, r_list  [논문] PDF 78쪽(본문 60쪽) | 교사 정렬 | 131~157행 |
    z_list: List[np.ndarray] = []
    p_list: List[np.ndarray] = []
    e_list: List[np.ndarray] = []
    r_list: List[float] = []
    c_list: List[float] = []
    idx_list: List[int] = []

    for t in range(n_bars):
        wins = per_bar_lob_windows[t]
        for w_arr in wins:
            lob_list.append(np.asarray(w_arr, dtype=np.float32))
            z_list.append(bar_z[t])
            p_list.append(bar_p[t])
            e_list.append(bar_e[t])
            r_list.append(float(next_bar_returns[t]))
            c_list.append(float(one_way_cost_rates[t]))
            idx_list.append(t if source_rows is None else int(source_rows[t]))

    return TeacherSignalPack(
        lob_windows=np.stack(lob_list, axis=0),
        teacher_logits=np.stack(z_list, axis=0),
        teacher_probs=np.stack(p_list, axis=0),
        teacher_reasoning=np.stack(e_list, axis=0),
        bar_returns=np.asarray(r_list, dtype=np.float32),
        cost_rates=np.asarray(c_list, dtype=np.float32),
        bar_indices=np.asarray(idx_list, dtype=np.int64),
    )


def two_action_policy(target, actions):
    """Linear interpolation on adjacent actions, including exact endpoints."""
    x=np.asarray(target,float)
    a=np.asarray(actions,float)
    if len(a)!=5 or not np.all(np.diff(a)>0) or not np.isfinite(x).all() or np.any((x<a[0])|(x>a[-1])):
        raise ValueError("invalid target or action grid")
    hi=np.searchsorted(a,x).clip(1,len(a)-1)
    frac=((x-a[hi-1])/(a[hi]-a[hi-1]))[...,None]
    result=(1-frac)*np.eye(len(a))[hi-1]+frac*np.eye(len(a))[hi]
    if not np.allclose(result.sum(-1),1) or not np.allclose(result@a,x,atol=1e-7):
        raise RuntimeError("policy interpolation failed")
    return result.astype("float32")


def rev3_teacher(fold,clock,seed,alpha,q,target,actions,hidden=None):
    times=clock[fold.all]+pd.Timedelta(hours=1)
    n=len(times)
    if alpha.shape!=(n,3) or q.shape!=(n,) or not np.allclose(alpha.sum(-1),1,atol=1e-5):
        raise ValueError("invalid probabilities")
    if not np.isfinite(q).all() or np.any((q<0)|(q>1)) or not np.isfinite(alpha).all():
        raise ValueError("non-finite teacher")
    pack=dict(time=times.as_unit("ns").asi8,window=np.full(n,fold.number),split=fold.parts(),
              seed=np.full(n,seed),w_star=target,p_teacher=two_action_policy(target,actions),
              p_alpha=alpha,q_risk=q)
    if hidden is not None:
        if hidden.shape!=(n,128) or not np.isfinite(hidden).all():
            raise ValueError("invalid teacher representation")
        pack["h_teacher"]=hidden
    return pack
