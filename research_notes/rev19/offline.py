"""Offline launcher for local result verification. No connections permitted via Python sockets."""
import os,sys
from pathlib import Path
for v in ('DOTNET_CLI_TELEMETRY_OPTOUT','VSCODE_DISABLE_TELEMETRY','VSCMD_SKIP_SENDTELEMETRY','HF_HUB_DISABLE_TELEMETRY','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','DO_NOT_TRACK'):
    os.environ[v]='1'
os.environ['OTEL_SDK_DISABLED']='true'
def guard(action,args):
    if action in ('socket.connect','socket.getaddrinfo','socket.sendto','socket.bind'):
        raise PermissionError('Network access disabled')
sys.addaudithook(guard)
if __name__=='__main__':
    import study19 as s
    for p in ('scratch','forward_scratch'):(s.H/p).mkdir(exist_ok=True)
    if sys.argv[1:]==['dry']:
        s.verify()
        s.fw.R17=s.H/'scratch'
        ix,u=s.fw.package('nov',*s.fw.build('2026-11-01','2026-12-01'))
        old,v=s.e.load_data('nov')
        assert old.equals(ix)
        for field in v:s.np.testing.assert_allclose(u[field],v[field],atol=1e-9,rtol=0)
        tmp=s.H/'drycheck';tmp.mkdir(exist_ok=True)
        s.write([s.run('nov',ix,u,tmp)],tmp)
        reference=s.H/'dry/nov.parquet'
        if reference.is_file():s.np.testing.assert_allclose(s.pd.read_parquet(reference),s.pd.read_parquet(tmp/'nov.parquet'),atol=1e-12,rtol=0)
        print('Validated raw November replay versus archive')
    else:s.main()

