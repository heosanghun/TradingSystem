"""Fold-local model training. Test outcomes are never arguments to model selection."""
from contextlib import contextmanager
import random
import numpy as np
import torch
from ts.eval.cost_model import compute_phase2_bar_base_cost_rates,compute_wilder_atr
from ts.eval.splits_rev3 import Standardizer
from ts.eval.execution import choose,execute
from ts.study1 import ensemble,ppo_expert
from ts.study1.encoders import MultimodalStateEncoder
from ts.study1.regime_classifier import XGBoostRegimeClassifier
from ts.study1.regime_labeling import TrendScanningLabeler


def seed_all(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False


@contextmanager
def actions_scope(cfg):
    # The legacy PPO implementation binds the grid at module level. One process per run.
    from ts.baselines import models
    modules=(ppo_expert,ensemble,models)
    before=[(m,m.ACTION_WEIGHTS,getattr(m,"NEUTRAL_ACTION_INDEX",None)) for m in modules]
    try:
        for m,_,neutral in before:
            m.ACTION_WEIGHTS=np.array(cfg["trading"]["actions"],dtype=float)
            if neutral is not None:
                m.NEUTRAL_ACTION_INDEX=int(np.argmin(abs(m.ACTION_WEIGHTS)))
        yield
    finally:
        for m,old,neutral in before:
            m.ACTION_WEIGHTS=old
            if neutral is not None:
                m.NEUTRAL_ACTION_INDEX=neutral


def returns_costs(btc,cfg):
    c=cfg["cost"]
    ret=btc.close.pct_change(fill_method=None).shift(-1).fillna(0).to_numpy()
    costs=compute_phase2_bar_base_cost_rates(btc,c["fee"],c["atr"],c["kappa"])
    return ret,costs


def study1(btc,chart,tech,news,fold,mode,seed,cfg,device):
    seed_all(seed)
    s=cfg["study1_encoders"]
    p=cfg["study1_ppo"]
    labels=TrendScanningLabeler(horizon_min=s["trend_scan_min_horizon"],
        horizon_max=s["trend_scan_max_horizon"],trend_quantile=s["trend_quantile"],
        unit_root_scale=s["trend_scan_unit_root_scale"]).fit_label_train_fold(btc.close.iloc[fold.train])
    tr=fold.labeled("train",cfg["split"]["trend_embargo"])
    y=labels[:len(tr)]
    if set(y)!={0,1,2}:
        raise ValueError("invalid regime labels")
    enc=MultimodalStateEncoder(senti_in_dim=news.shape[1],modality_mode=mode,pretrained_resnet=True)
    enc.freeze_imagenet=True
    enc.pretrain_on_fold_regimes(chart,tech,news,y,indices=tr,device=device,
                                epochs=cfg["study1"]["pretrain_epochs"])
    states,_=enc.encode_dataset(chart,tech,news,indices=fold.all,device=device)
    clf=XGBoostRegimeClassifier(n_estimators=s["xgb_n_estimators"],max_depth=s["xgb_max_depth"],
         learning_rate=s["xgb_learning_rate"],switch_threshold=s["regime_switch_threshold"],
         confirm_bars=s["regime_confirm_bars"],balance_classes=s["xgb_balance_classes"],
         random_state=42+fold.number+seed)
    clf.fit(states[:len(tr)],y)
    active,regime=clf.predict_regimes_causal(states,initial_regime=2)
    ret,cost=returns_costs(btc,cfg)
    keys=("hidden_dims","lr_actor","lr_critic","gamma","gae_lambda","clip_eps","entropy_coef",
          "value_coef","per_alpha","per_beta_start","per_beta_end","minibatch_size",
          "ppo_epochs","include_prev_weight","respect_segment_boundaries")
    with actions_scope(cfg):
        ens=ensemble.DynamicRegimeEnsemble(experts_per_regime=p["experts_per_regime"],
            rolling_sharpe_window_bars=p["rolling_sharpe_window_bars"],base_seed=fold.number*1000+seed,
            ppo_kwargs=dict(device=device,**{k:p[k] for k in keys}))
        ens.train_all_pools(states[:len(tr)],active[:len(tr)],ret[tr],cost[tr],
                   total_rollouts=p["default_rollouts_per_fold"],source_rows=tr,
                   sideways_turnover_penalty=p["sideways_turnover_penalty"])
        policy,_,_=ens.rollout_causal_policy(states,active,ret[fold.all],cost[fold.all],
               temperature=p["ensemble_temperature"],initial_action=cfg["trading"]["actions"].index(0))
    for prob in (regime,policy):
        if not np.allclose(prob.sum(1),1,atol=1e-5) or np.any(prob<0):
            raise ValueError("non-probability signal")
    return dict(regime=regime,policy=policy,states=states,active=active,indices=fold.all,split=fold.parts())


def positions(fold,btc,predictions,cfg):
    """Tune only on validation, then generate a single test path from flat."""
    n=len(fold.train)
    v=fold.labeled("val",cfg["split"]["embargo_bars"])
    k,b,sr=choose(btc.iloc[v],{k:x[n:n+len(v)] for k,x in predictions.items()},cfg)
    y=execute(predictions[k][-len(fold.test):],cfg["trading"]["actions"],b)
    return dict(weights=y,band=b,kappa=k,val_sharpe=sr)


def baseline(name,fold,btc,signals,seed,cfg,device):
    from ts.baselines.models import SinglePPOBaseline,StaticEnsembleBaseline,MAMLMetaPPOBaseline
    seed_all(seed)
    x=signals["states"]
    r,c=returns_costs(btc,cfg)
    t=fold.labeled("train",cfg["split"]["trend_embargo"])
    oos=np.r_[fold.val,fold.test]
    xp=x[len(fold.train):]
    ec=cfg["eval"]
    with actions_scope(cfg):
        if name=="Reptile":
            model=MAMLMetaPPOBaseline(x.shape[1],seed=seed,device=device)
            model.expected_actions=np.array(cfg["trading"]["actions"])
            model.fit(x[:len(t)],signals["active"][:len(t)],r[t],c[t],ec["meta_iterations"],ec["inner_rollouts"])
            out=model.predict_weights_causal(xp,r[oos],c[oos])
        else:
            model=(SinglePPOBaseline(x.shape[1],seed=seed,device=device) if name=="PPO"
                   else StaticEnsembleBaseline(x.shape[1],base_seed=seed,device=device))
            model.expected_actions=np.array(cfg["trading"]["actions"])
            model.fit(x[:len(t)],r[t],c[t],ec["baseline_rollouts"])
            out=model.predict_weights(xp)
    return positions(fold,btc,{0:np.r_[np.zeros(len(fold.train)),out]},cfg)


def study2(fold,btc,nodes,prop,news,signals,mode,seed,cfg,device):
    from ts.study2.labels import scale_nodes,labels
    from ts.study2.train_hgnn import train,combine,classification
    seed_all(seed)
    s=cfg["study2"]
    i=fold.all
    horizon=s["labels"]["horizon"]
    tr=fold.labeled("train",horizon)-i[0]
    va=fold.labeled("val",horizon)-i[0]
    te=fold.labeled("test",horizon)-i[0]
    a,d,theta,threshold=labels(btc.close,btc.low,fold,**s["labels"])
    X,scaler=scale_nodes(nodes[i],tr)
    inputs=(X,prop,news[i],signals["regime"],signals["policy"])
    y=(a[i],d[i])
    alpha,q,h,state=train(inputs,y,tr,va,s,mode,seed,device)
    coefficients=s["combine"]["kappa_r"]
    if s["combine"]["mode"]=="learned":
        from ts.study2.train_hgnn import learned_risk_coefficient
        coefficients=[learned_risk_coefficient(alpha[tr],q[tr],y[0][tr],cfg["trading"]["allow_short"])]
    candidates={k:combine(alpha,q,k,cfg["trading"]["allow_short"]) for k in coefficients}
    policy=positions(fold,btc,candidates,cfg)
    out=dict(**policy,alpha=alpha,q=q,target=candidates[policy["kappa"]],theta=theta,
             threshold=threshold,indices=i,mean=scaler.mean,std=scaler.std,
             **classification(alpha,q,y,te))
    if h is not None:
        out.update(hidden=h,risk_lambda=state["lambda_risk"],epoch=state["epoch"],loss=state["loss"])
    return out,state,inputs


def study3(fold,btc,windows,teacher,name,seed,cfg,device):
    from ts.study3.distillation import StudentDistillationTrainer,RevisionLoss,ablations
    from ts.study3.teacher_signal import TeacherSignalPack
    seed_all(seed)
    s=cfg["study3"]
    p=s["train"]
    weights=ablations(cfg)[name]
    ix=fold.all
    if not (np.all(teacher["window"]==fold.number) and np.all(teacher["seed"]==seed)
            and np.array_equal(teacher["time"],btc.index[ix].as_unit("ns").asi8+3600*10**9)
            and np.array_equal(teacher["split"],fold.parts())):
        raise ValueError("teacher misalignment")
    tr=fold.labeled("train",cfg["split"]["embargo_bars"])
    rows=tr-ix[0]
    count=windows.shape[1]
    norm=Standardizer.fit(windows[tr],axis=(0,1,3))
    train_x=norm.transform(windows[tr])
    # Treat offsets as parallel trajectories. Each ends before its teacher time.
    x=train_x.transpose(1,0,2,3).reshape(-1,*windows.shape[2:])
    target=np.tile(teacher["p_teacher"][rows],(count,1))
    hidden=teacher["h_teacher"][rows] if weights[2] else np.zeros((len(rows),128),np.float32)
    if name=="S4":
        hidden=np.random.default_rng(seed).permutation(hidden)
    ids=np.tile(tr,count)
    r,c=returns_costs(btc,cfg)
    atr=compute_wilder_atr(btc.high,btc.low,btc.close,cfg["cost"]["atr"])
    pack=TeacherSignalPack(x,target,target,np.tile(hidden,(count,1)),r[ids],c[ids],ids)
    trainer=StudentDistillationTrainer(epochs=p["epochs"],lr=p["lr"],seed=seed,device=device,
                                      batch_size=p["batch"],max_grad_norm=p["grad_clip"])
    actions=np.asarray(cfg["trading"]["actions"])
    trainer.revision=dict(actions=actions,context=(btc.open.to_numpy()[ids+1],atr[ids],
        btc.volume.to_numpy()[ids],cfg["trading"]["capital"],cfg["cost"]))
    if "tradable" in btc:
        trainer.revision["context"]+= (btc.tradable.to_numpy()[ids+1],)
    trainer.loss_fn=RevisionLoss(weights,s["loss"]["label_smooth"])
    model,history=trainer.fit(pack)
    ev=norm.transform(windows[np.r_[fold.val,fold.test],:1])[:,0]
    with torch.inference_mode():
        probs=np.concatenate([model.act_online(torch.as_tensor(block,device=device))[1].cpu().numpy()
                              for block in np.array_split(ev,int(np.ceil(len(ev)/p["batch"])))])
    policy=positions(fold,btc,{0:np.r_[np.zeros(len(fold.train)),probs@actions]},cfg)
    return dict(**policy,mean=norm.mean,std=norm.std,loss=history[-1]["total_loss"]),model,history
