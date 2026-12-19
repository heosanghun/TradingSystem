"""Reconstruct one teacher prediction and one actual L2 student decision. No trading API."""
import pandas as pd
import torch
import numpy as np
from xgboost import XGBRegressor
from student import Student
from policy import load,target

if __name__=="__main__":
    torch.set_num_threads(2)
    t=pd.Timestamp("2021-10-01",tz="UTC")
    x=pd.read_parquet("artifacts/inputs.parquet").loc[[t]].to_numpy()
    row=load().loc[[t]].copy()
    for key in ("alpha","risk"):
        m=XGBRegressor(n_jobs=2)
        m.load_model(f"artifacts/202110_XGB_graph_{key}.json")
        p=m.predict(x)[0]/10000
        np.testing.assert_allclose(p,row["XGB_graph_"+key].iloc[0],atol=1e-7)
        print(key,"bp",round(float(p*1e4),5))
    print("teacher allocation",target(row).iloc[0])
    z=np.load("artifacts/2021-10-01.npz")
    i=np.flatnonzero(z["t"]==(t+pd.Timedelta(hours=1)).value//1000)[0]
    model=Student(split=True).eval()
    model.load_state_dict(torch.load("artifacts/202110_split_student.pt",map_location="cpu",weights_only=True))
    with torch.inference_mode():
        a,_,p=model(torch.from_numpy(z["X"][i:i+1]))
        w=float(p.softmax(1)[0]@torch.tensor([0.,.5,1.]))
    report=pd.read_csv("results/student_predictions.csv")
    ref=report.query("arm=='split' and seed==42").iloc[0]
    assert pd.Timestamp(ref.utc)==t and abs(w-ref.w)<1e-5
    print("100 snapshots x 40 features | direction probabilities",a.softmax(1).numpy(),"student allocation",w)
    print("PASS: prediction ledger verified. No network, no orders.")
