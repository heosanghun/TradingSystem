"""Offline test process and its Python children: prohibit network and external build helpers."""
import sys, os
from pathlib import Path
def offline_guard(event,args):
    if event in ("socket.connect","socket.getaddrinfo","socket.sendto","socket.gethostbyname","socket.gethostbyaddr","os.system","os.startfile"):
        raise PermissionError("offline local validation")
    if event=="subprocess.Popen":
        import shlex
        command=shlex.split(args[1],posix=False) if isinstance(args[1],str) else args[1]
        file=Path(args[0] or command[0].strip('"')).name.lower()
        if file not in ("python.exe","git.exe","git") or (file=="python.exe" and not any(name in str(args[1]) for name in ("run_study3.py","make_latent_figure.py"))):
            raise PermissionError("no external processes during offline test: "+file)
sys.addaudithook(offline_guard)
os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TRANSFORMERS_OFFLINE="1",WANDB_MODE="disabled",MPLBACKEND="Agg",TORCHDYNAMO_DISABLE="1",PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
