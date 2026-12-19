import numpy as np
from sklearn.decomposition import PCA
from xgboost import XGBClassifier


def tabular_inputs(inputs,train,seed):
    x,p,news,r,policy=inputs
    px=p@x
    pca=PCA(n_components=min(16,news.shape[1]),random_state=seed).fit(news[train])
    z=np.column_stack([x[:,0],px[:,0],(p@px)[:,0],pca.transform(news),r,policy])
    return z,pca


def fit_xgb(inputs,y,train,seed):
    x,pca=tabular_inputs(inputs,train,seed)
    models=[]
    for label,n in zip(y,[3,2]):
        targets=label[train]
        if len(np.unique(targets))!=n:
            raise ValueError("missing training class")
        weight=1/np.bincount(targets)[targets]
        model=XGBClassifier(n_estimators=300,max_depth=4,learning_rate=.05,
                            random_state=seed,n_jobs=1)
        model.fit(x[train],targets,sample_weight=weight/weight.mean())
        models.append(model)
    return models[0].predict_proba(x),models[1].predict_proba(x)[:,1],None,(models,pca)
