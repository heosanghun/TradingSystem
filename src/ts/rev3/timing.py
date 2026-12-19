import platform
import numpy as np
import torch
from ts.eval.latency_benchmark import benchmark_staged_pipeline
from ts.study2.hgnn import HGNN
from ts.study3.student_model import Student1DCNN
from ts.study2.train_hgnn import combine
from ts.study3.teacher_signal import two_action_policy


@torch.inference_mode()
def benchmark(run):
    """Warm up models and synchronize before recording a completed online decision."""
    fold=run.folds[0]
    hardware=dict(cpu=platform.processor(),os=platform.platform(),torch=str(torch.__version__),
                  cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.cuda.device_count()>0 else None)
    times={}
    with np.load(run.folder(6)/"latency.npz") as z:
        inputs=[z[f"arr_{k}"] for k in range(5)]
        k=float(z["k"])
    raw=np.load(run.folder(8)/"latency.npy")
    info=run.load(8,"S3",0,fold)
    actions=np.array(run.cfg["trading"]["actions"])
    for device in ["cpu"]+(["cuda"] if hardware["cuda"] else []):
        teacher=HGNN(news_dim=inputs[2].shape[1])
        student=Student1DCNN(input_dim=raw.shape[1],llm_dim=128)
        for model,label,stage in ((teacher,"HGNN",6),(student,"S3",8)):
            path=run.file(stage,label,0,fold).with_suffix(".pt")
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            model.eval().to(device)

        def get_action(i,_):
            a=(raw[i%len(raw)]-info["mean"][0])/info["std"][0]
            _,prob=student.act_online(torch.as_tensor(a,device=device,dtype=torch.float32))
            return float(prob.cpu().numpy()[0]@actions)

        def get_signal(i,_):
            j=i%len(inputs[0])
            logits,q,h=teacher(*(torch.tensor(v[j:j+1],device=device,dtype=torch.float32) for v in inputs))
            w=combine(logits.softmax(1).cpu().numpy(),q.sigmoid().cpu().numpy(),k,actions[0]<0)
            return two_action_policy(w,actions),h.cpu().numpy()

        for name,fn in (("student",get_action),("teacher",get_signal)):
            for i in range(100):
                fn(i,None)
            n=run.cfg["eval"]["latency"]
            result=benchmark_staged_pipeline({name:fn},list(range(n)),device_name=device)
            if result.n_failed_items or result.total.n_runs!=n:
                raise ValueError("latency measurement failed")
            times[f"{name}_{device}/mean"]={key:getattr(result.total,key) for key in
                                             ("n_runs","mean_ms","median_ms","p99_ms")}
    return hardware,times
