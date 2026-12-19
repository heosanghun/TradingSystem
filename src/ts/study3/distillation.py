"""
Dual-Process Tri-Objective Reasoning Distillation and Property 5.1 Verifier (Ch. V Sec 4).

Implements Eqs. (V.7)-(V.11) and Appendix C.2-C.3 with end-to-end PyTorch autograd:
  `L_total = lambda_1 * L_task + lambda_2 * L_policy + lambda_3 * L_reasoning`
  Default `(lambda_1, lambda_2, lambda_3) = (0.4, 0.4, 0.2)`, global grad clip `0.5`, AdamW `50` epochs.

Supports `lambda_3 in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}` sensitivity sweeps (setting
`lambda_1 = lambda_2 = (1 - lambda_3) / 2` so `lambda_1 + lambda_2 + lambda_3 == 1.0`) for Table 6.11.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ts.study1.ppo_expert import ACTION_WEIGHTS
from ts.study3.student_model import Student1DCNN
from ts.study3.teacher_signal import TeacherSignalPack


class ReasoningDistillationLoss(nn.Module):
    """Tri-objective distillation loss from Eqs. (V.7)-(V.11) and Appendix C.2."""

    def __init__(
        self,
        lambda_task: float = 0.4,
        lambda_policy: float = 0.4,
        lambda_reason: float = 0.2,
        tau: float = 2.0,
        c_v: float = 0.5,
        c_e: float = 0.01,
    ) -> None:
        super().__init__()
        if abs((lambda_task + lambda_policy + lambda_reason) - 1.0) > 1e-5:
            raise ValueError("Distillation weights (lambda_1, lambda_2, lambda_3) must sum to 1.0")
        self.lambda_task = lambda_task
        self.lambda_policy = lambda_policy
        self.lambda_reason = lambda_reason
        self.tau = tau
        self.c_v = c_v
        self.c_e = c_e
        self.kl_div = nn.KLDivLoss(reduction="batchmean")
        self.cosine_sim = nn.CosineSimilarity(dim=-1, eps=1e-8)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_projected: torch.Tensor,
        teacher_reasoning: torch.Tensor,
        ppo_actor_loss: torch.Tensor,
        ppo_critic_loss: torch.Tensor,
        policy_entropy: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Eq. (V.6): Task Loss (PPO clip + c_v * value_mse - c_e * entropy)
        #과제 손실 계산 | loss_task  [논문] PDF 74쪽(본문 56쪽) | V.6 | 62행 |
        loss_task = ppo_actor_loss + self.c_v * ppo_critic_loss - self.c_e * policy_entropy

        # 2. Eq. (V.7): Policy Distillation Loss (τ^2 * KL(P_teacher^τ || P_student^τ))
        #온도로 보정한 정책 분포의 KL 손실 | teacher_probs, loss_policy  [논문] PDF 74쪽(본문 56쪽) | V.7 | 66~68행 |
        student_log_probs = F.log_softmax(student_logits / self.tau, dim=-1)
        teacher_probs = F.softmax(teacher_logits / self.tau, dim=-1)
        loss_policy = (self.tau ** 2) * self.kl_div(student_log_probs, teacher_probs)

        # 3. Eq. (V.8): Reasoning Cosine Distance Loss (1 - cos(E_reasoning, H'_student))
        #근거 벡터 코사인 손실 | cosine_score, loss_reasoning  [논문] PDF 74쪽(본문 56쪽) | V.8 | 72~73행 |
        cosine_score = self.cosine_sim(student_projected, teacher_reasoning)
        loss_reasoning = 1.0 - cosine_score.mean()

        #과제·정책·근거 손실 결합 | total_loss  [논문] PDF 76쪽(본문 58쪽) | V.10 | 76~81행 |
        total_loss = (
            self.lambda_task * loss_task
            + self.lambda_policy * loss_policy
            + self.lambda_reason * loss_reasoning
        )
        return total_loss, loss_task, loss_policy, loss_reasoning


#직교성·상한 수치 점검 함수 | inner_prod, upper_bound  [논문] PDF 75쪽(본문 57쪽) | V.9 관련 | 85~114행 |
def verify_property_5_1_orthogonality(
    h_projected: torch.Tensor, e_reasoning: torch.Tensor
) -> Dict[str, float]:
    """
    Empirically & analytically verifies Revised Thesis Property 5.1 (p. 58, Eq. V.10):
      ∂L_reasoning / ∂H' = -(1 / (B * ||H'||_2)) * (E_hat - (E_hat · H_hat) H_hat)
      => H_hat · (∂L_reasoning / ∂H') == 0 (orthogonal rotation without radial norm explosion)
      => ||∂L_reasoning / ∂H'_b||_2 * B <= 1 / ||H'_b||_2
    """
    h = h_projected.detach().clone().requires_grad_(True)
    e = e_reasoning.detach()
    cos = F.cosine_similarity(h, e, dim=-1, eps=1e-12)
    loss = 1.0 - cos.mean()
    loss.backward()
    assert h.grad is not None

    b = h.shape[0]
    per_sample_grad = h.grad * b  # undo batch 1/B factor to match single-sample Eq. V.10
    h_norm = torch.norm(h.detach(), dim=-1, keepdim=True).clamp(min=1e-12)
    h_hat = h.detach() / h_norm

    inner_prod = torch.sum(h_hat * per_sample_grad, dim=-1).abs()
    grad_norm = torch.norm(per_sample_grad, dim=-1)
    upper_bound = (1.0 / h_norm.squeeze(-1)) + 1e-6

    return {
        "max_abs_dot_product": float(inner_prod.max().item()),
        "max_grad_norm_minus_bound": float((grad_norm - upper_bound).max().item()),
        "mean_cosine_similarity": float(cos.mean().item()),
    }


class StudentDistillationTrainer:
    """
    Implements the 8-step Offline Distillation Training Procedure (Ch. V Sec 4.4, p. 59).
    """

    def __init__(
        self,
        lambda_reasoning: float = 0.2,
        tau: float = 2.0,
        ppo_clip: float = 0.2,
        c_v: float = 0.5,
        c_e: float = 0.01,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        lr: float = 3e-4,
        batch_size: int = 256,
        epochs: int = 50,
        max_grad_norm: float = 0.5,
        seed: int = 42,
        device: Optional[torch.device] = None,
        task_objective: str = "ppo",
        net_sharpe_seq_len: int = 64,
        bars_per_year: float = 8760.0,
    ) -> None:
        if task_objective not in ("ppo", "net_sharpe"):
            raise ValueError(f"unknown task objective: {task_objective}")
        self.task_objective = task_objective
        self.net_sharpe_seq_len = int(net_sharpe_seq_len)
        self.bars_per_year = float(bars_per_year)
        self.lambda_reasoning = float(lambda_reasoning)
        self.lambda_task = 0.5 * (1.0 - self.lambda_reasoning)
        self.lambda_policy = 0.5 * (1.0 - self.lambda_reasoning)
        self.tau = tau
        self.ppo_clip = ppo_clip
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.max_grad_norm = max_grad_norm
        self.seed = seed
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.loss_fn = ReasoningDistillationLoss(
            lambda_task=self.lambda_task,
            lambda_policy=self.lambda_policy,
            lambda_reason=self.lambda_reasoning,
            tau=tau,
            c_v=c_v,
            c_e=c_e,
        )

    def _fit_net_sharpe(self, pack: TeacherSignalPack) -> Tuple[Student1DCNN, List[Dict[str, float]]]:
        """
        Task loss = minus the net-of-cost Sharpe ratio of the expected position, computed on
        contiguous runs of bars (turnover-regularised Sharpe loss of Lim, Zohren & Roberts 2019):

          pi_t = sum_a softmax(z_t)(a) * w(a)
          R_t  = pi_t * r_{t+1} - c_t * |pi_t - pi_{t-1}|
          L_task = - mean(R) / std(R) * sqrt(bars_per_year)

        The turnover term links neighbouring bars, so the gradient rewards positions that are
        stable over time. The student stays stateless: it does not receive its previous
        position. The policy and reasoning distillation terms and their weights are unchanged.
        The value and entropy terms of the PPO task loss are not used because no action is
        sampled. Each batch holds `batch_size // seq_len` runs of `seq_len + 1` bars; the first
        bar of a run only supplies the previous position. One of the bar's windows is drawn at
        random per bar. An epoch has the same number of steps as the PPO objective.
        """
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        model = Student1DCNN().to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)

        n = len(pack.lob_windows)
        lob_t = torch.as_tensor(pack.lob_windows, dtype=torch.float32, device=self.device)
        t_logits_t = torch.as_tensor(pack.teacher_logits, dtype=torch.float32, device=self.device)
        t_reason_t = torch.as_tensor(pack.teacher_reasoning, dtype=torch.float32, device=self.device)
        aw_t = torch.as_tensor(np.asarray(ACTION_WEIGHTS), dtype=torch.float32, device=self.device)

        row_ids, first, counts = np.unique(pack.bar_indices, return_index=True, return_counts=True)
        n_bars = len(first)
        r_bar = torch.as_tensor(pack.bar_returns[first], dtype=torch.float32, device=self.device)
        c_bar = torch.as_tensor(pack.cost_rates[first], dtype=torch.float32, device=self.device)

        seq = max(2, min(self.net_sharpe_seq_len, n_bars - 1))
        runs = max(1, self.batch_size // seq)
        steps = max(1, n // self.batch_size)
        offsets = np.arange(seq + 1)
        starts_ok = np.flatnonzero(row_ids[seq:] - row_ids[:-seq] == seq)
        if not len(starts_ok):
            raise ValueError("No continuous window for Sharpe training")
        zero = torch.zeros((), dtype=torch.float32, device=self.device)
        scale = float(np.sqrt(self.bars_per_year))
        history: List[Dict[str, float]] = []

        for epoch in range(self.epochs):
            model.train()
            ep_tot, ep_tsk, ep_pol, ep_rsn = 0.0, 0.0, 0.0, 0.0
            for _ in range(steps):
                starts = rng.choice(starts_ok, size=runs)
                bars = starts[:, None] + offsets[None, :]
                win = first[bars] + rng.integers(0, counts[bars])
                flat = torch.as_tensor(win.reshape(-1), dtype=torch.long, device=self.device)
                bars_t = torch.as_tensor(bars, dtype=torch.long, device=self.device)

                optimizer.zero_grad()
                s_logits, _s_val, h_proj = model(lob_t[flat])
                pi = (F.softmax(s_logits, dim=-1) @ aw_t).reshape(runs, seq + 1)
                net = pi[:, 1:] * r_bar[bars_t[:, 1:]] - c_bar[bars_t[:, 1:]] * (pi[:, 1:] - pi[:, :-1]).abs()
                net = net.reshape(-1)
                sharpe_loss = -(net.mean() / (net.std() + 1e-8)) * scale

                tot_l, tsk_l, pol_l, rsn_l = self.loss_fn(
                    student_logits=s_logits,
                    teacher_logits=t_logits_t[flat],
                    student_projected=h_proj,
                    teacher_reasoning=t_reason_t[flat],
                    ppo_actor_loss=sharpe_loss,
                    ppo_critic_loss=zero,
                    policy_entropy=zero,
                )
                tot_l.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=self.max_grad_norm)
                optimizer.step()

                ep_tot += float(tot_l.item())
                ep_tsk += float(tsk_l.item())
                ep_pol += float(pol_l.item())
                ep_rsn += float(rsn_l.item())

            history.append(
                {
                    "epoch": float(epoch + 1),
                    "total_loss": ep_tot / steps,
                    "task_loss": ep_tsk / steps,
                    "policy_loss": ep_pol / steps,
                    "reasoning_loss": ep_rsn / steps,
                }
            )

        model.eval()
        return model, history

    def fit(self, pack: TeacherSignalPack) -> Tuple[Student1DCNN, List[Dict[str, float]]]:
        if self.task_objective == "net_sharpe":
            return self._fit_net_sharpe(pack)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        rev = getattr(self, "revision", None)
        model = (Student1DCNN(input_dim=pack.lob_windows.shape[1],llm_dim=128) if rev is not None
                 else Student1DCNN()).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)

        n = len(pack.lob_windows)
        lob_t = torch.as_tensor(pack.lob_windows, dtype=torch.float32, device=self.device)
        t_logits_t = torch.as_tensor(pack.teacher_logits, dtype=torch.float32, device=self.device)
        t_reason_t = torch.as_tensor(pack.teacher_reasoning, dtype=torch.float32, device=self.device)

        action_weights_np = ACTION_WEIGHTS if rev is None else rev["actions"]
        history: List[Dict[str, float]] = []

        for epoch in range(self.epochs):
            # Collect fresh on-policy Student rollout rewards & GAE targets on the LOB dataset
            model.eval()
            with torch.no_grad():
                all_logits_list = []
                all_vals_list = []
                for s in range(0, n, self.batch_size):
                    e = min(n, s + self.batch_size)
                    lg, vl, _ = model(lob_t[s:e])
                    all_logits_list.append(lg)
                    all_vals_list.append(vl.squeeze(-1))
                all_logits = torch.cat(all_logits_list, dim=0)
                all_vals = torch.cat(all_vals_list, dim=0)
                dist = torch.distributions.Categorical(logits=all_logits)
                sampled_actions = dist.sample()
                old_log_probs = dist.log_prob(sampled_actions)

            #학생의 보상과 TD·GAE 계산 | step_rewards, delta, gae  [논문] PDF 74쪽(본문 56쪽) | 학생 PPO | 294~314행 |
            act_np = sampled_actions.cpu().numpy()
            val_np = all_vals.cpu().numpy()
            w_chosen = action_weights_np[act_np]
            prev_w = np.roll(w_chosen, 1)
            connected = np.r_[np.isin(np.diff(pack.bar_indices), [0, 1]), False]
            prev_w[np.r_[True, ~connected[:-1]]] = 0.0
            step_rewards = (
                w_chosen * pack.bar_returns
                - pack.cost_rates * np.abs(w_chosen - prev_w)
            ).astype(np.float32)

            if rev is not None:
                connected = np.r_[np.diff(pack.bar_indices)==1, False]
                step_rewards = student_rewards(w_chosen,pack.bar_returns,rev["context"],connected)
            advantages = np.zeros(n, dtype=np.float32)
            gae = 0.0
            for i in reversed(range(n)):
                if not connected[i]:
                    gae = 0.0
                next_v = val_np[i + 1] if connected[i] else 0.0
                delta = step_rewards[i] + self.gamma * next_v - val_np[i]
                gae = delta + self.gamma * self.gae_lambda * gae
                advantages[i] = gae

            returns_np = advantages + val_np
            adv_std = float(np.std(advantages))
            norm_adv = (advantages - float(np.mean(advantages))) / max(adv_std, 1e-6)

            adv_t = torch.as_tensor(norm_adv, dtype=torch.float32, device=self.device)
            ret_t = torch.as_tensor(returns_np, dtype=torch.float32, device=self.device)

            # Mini-batch SGD over all 3 losses
            model.train()
            perm = rng.permutation(n)
            ep_tot, ep_tsk, ep_pol, ep_rsn = 0.0, 0.0, 0.0, 0.0
            n_batches = 0

            for s in range(0, n, self.batch_size):
                b_idx = torch.as_tensor(perm[s : s + self.batch_size], dtype=torch.long, device=self.device)
                optimizer.zero_grad()

                #학생 손실 역전파와 학습 갱신 | optimizer, h_proj  [논문] PDF 77쪽(본문 59쪽) | 가중치 갱신 | 330~353행 |
                s_logits, s_val, h_proj = model(lob_t[b_idx])
                cur_dist = torch.distributions.Categorical(logits=s_logits)
                new_lp = cur_dist.log_prob(sampled_actions[b_idx])
                ratio = torch.exp(new_lp - old_log_probs[b_idx])

                surr1 = ratio * adv_t[b_idx]
                surr2 = torch.clamp(ratio, 1.0 - self.ppo_clip, 1.0 + self.ppo_clip) * adv_t[b_idx]
                ppo_actor_loss = -torch.min(surr1, surr2).mean()
                ppo_critic_loss = F.mse_loss(s_val.squeeze(-1), ret_t[b_idx])
                entropy = cur_dist.entropy().mean()

                tot_l, tsk_l, pol_l, rsn_l = self.loss_fn(
                    student_logits=s_logits,
                    teacher_logits=t_logits_t[b_idx],
                    student_projected=h_proj,
                    teacher_reasoning=t_reason_t[b_idx],
                    ppo_actor_loss=ppo_actor_loss,
                    ppo_critic_loss=ppo_critic_loss,
                    policy_entropy=entropy,
                )
                tot_l.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=self.max_grad_norm)
                #학생 신경망의 매개변수 갱신 | optimizer.step  [논문] PDF 76쪽(본문 58쪽) | V.10 구현 | 353행 |
                optimizer.step()

                ep_tot += float(tot_l.item())
                ep_tsk += float(tsk_l.item())
                ep_pol += float(pol_l.item())
                ep_rsn += float(rsn_l.item())
                n_batches += 1

            denom = max(1, n_batches)
            history.append(
                {
                    "epoch": float(epoch + 1),
                    "total_loss": ep_tot / denom,
                    "task_loss": ep_tsk / denom,
                    "policy_loss": ep_pol / denom,
                    "reasoning_loss": ep_rsn / denom,
                }
            )

        model.eval()
        return model, history


class RevisionLoss(nn.Module):
    def __init__(self,weights,smoothing=.05):
        super().__init__()
        if min(weights)<0 or not np.isclose(sum(weights),1) or len(weights)!=3:
            raise ValueError("invalid loss mixture")
        self.weights=weights
        self.smoothing=smoothing

    def forward(self,student_logits,teacher_logits,student_projected,teacher_reasoning,
                ppo_actor_loss,ppo_critic_loss,policy_entropy):
        # In rev3 the compatibility argument teacher_logits carries probabilities.
        task=ppo_actor_loss+.5*ppo_critic_loss-.01*policy_entropy
        a,b,c=self.weights
        zero=student_logits.new_zeros(())
        policy=feat=zero
        if b:
            target=(1-self.smoothing)*teacher_logits+self.smoothing/5
            policy=-(target*F.log_softmax(student_logits,dim=-1)).sum(-1).mean()
        if c:
            feat=1-F.cosine_similarity(student_projected,teacher_reasoning,dim=-1).mean()
        return a*task+b*policy+c*feat,task,policy,feat


def ablations(cfg):
    loss=cfg["study3"]["loss"]
    choices=dict(S0=(1,0,0),S1=(.5,.5,0),S2=(.8,0,.2),S3=loss["weights"],
                 S4=loss["weights"],XGB_policy=(.5,.5,0))
    for z in loss["lambda3_grid"]:
        choices[f"sensitivity_{z:.1f}"]=((1-z)/2,(1-z)/2,z)
    return choices


def student_rewards(current, next_ret, context, connected):
    """Independent, chronological portfolios for each of the ten offsets."""
    from ts.eval.cost_model import compute_phase2_step_cost_rate
    close,atr,volume,capital,cost,*availability=context
    equity=capital
    output=np.empty(len(current),np.float32)
    for i,w in enumerate(current):
        if i==0 or not connected[i-1]:
            prev=0.
            equity=capital
        if availability and not availability[0][i]:
            w=prev
        delta=abs(w-prev)
        rate=compute_phase2_step_cost_rate(close[i],atr[i],volume[i],delta,equity,
                       cost["fee"],cost["kappa"],cost["eta"],cost["impact_cap"])
        output[i]=w*next_ret[i]-rate*delta
        equity*=1+output[i]
        prev=w
    return output
