"""Calibration only, never feed the model. Apply existing snapshot sweeps to the revised BTC sleeve."""
from portfolio22 import *
import depth20
def check():
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    depth20.R=R/'btc_dev';depth20.D=R
    depth20.scan()
if __name__=='__main__':check()

