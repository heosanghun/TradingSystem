"""Local evidence checks for the frozen model snapshots."""
from ts.data.seconds_fetcher import sha


def compare_weights(directory, sources):
    import torch
    from safetensors.torch import load_file
    entry,=[(path,row) for path,row in sources.items() if path.endswith(".safetensors")]
    path,row=entry
    base=directory/row["comparison_file"]
    if sha(base)!=row["comparison_sha256"] or sha(directory/path)!=row["sha256"]:
        raise ValueError("unregistered FinBERT snapshot")
    source=torch.load(base,map_location="cpu",weights_only=True)
    converted=load_file(str(directory/path))
    if not source or source.keys()!=converted.keys():
        raise ValueError("FinBERT keys differ")
    for key,x in source.items():
        if x.dtype!=converted[key].dtype or not torch.equal(x,converted[key]):
            raise ValueError("FinBERT mismatch "+key)
    return len(source)
