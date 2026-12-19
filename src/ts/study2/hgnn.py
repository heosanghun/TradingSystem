import torch
from torch import nn


class HGNN(nn.Module):
    def __init__(self,n_nodes=49,news_dim=768,dropout=.3,variant="HGNN",btc=0):
        super().__init__()
        self.variant=variant
        self.btc=btc
        if variant=="MLP":
            self.flat=nn.Sequential(nn.Flatten(),nn.Linear(n_nodes*6,64),nn.ReLU())
        else:
            self.g1=nn.Linear(6,32,bias=False)
            self.g2=nn.Linear(32,64,bias=False)
            self.drop=nn.Dropout(dropout)
        self.news=nn.Sequential(nn.Linear(news_dim,32),nn.ReLU())
        self.fusion=nn.Sequential(nn.Linear(104,128),nn.ReLU(),nn.LayerNorm(128))
        self.alpha=nn.Linear(128,3)
        self.risk=nn.Linear(128,1)

    def forward(self,x,p,news,regime,policy):
        if self.variant=="MLP":
            z=self.flat(x)
        else:
            z=self.drop(self.g1(p@x).relu())
            z=self.g2(p@z).relu()[:,self.btc]
        if self.variant=="no_news":
            news=torch.zeros_like(news)
        h=self.fusion(torch.cat((z,self.news(news),regime,policy),dim=1))
        return self.alpha(h),self.risk(h).squeeze(-1),h
