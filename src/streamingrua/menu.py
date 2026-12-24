"""Empirical finite controller menus for discrete report outcomes."""
import numpy as np

class ContinuationMenu:
    """Predict per-prefix per-outcome contract probabilities from public features."""
    def __init__(self, *, trees=128, leaf=4, seed=918):
        from sklearn.ensemble import ExtraTreesRegressor
        self.model=ExtraTreesRegressor(n_estimators=trees,min_samples_leaf=leaf,
            random_state=seed,n_jobs=1)

    def fit(self, X, outcomes):
        x=np.asarray(X,float); y=np.asarray(outcomes,float)
        if (x.ndim!=2 or y.ndim!=3 or len(x)!=len(y) or not np.isfinite(x).all()
            or not np.isfinite(y).all() or y.min()<0 or y.max()>1):
            raise ValueError("Expected features [layout,feature] and grades [layout,prefix,report]")
        self.shape=y.shape[1:]
        self.model.fit(x,y.reshape(len(y),-1))
        return self

    def predict(self,X):
        x=np.atleast_2d(X)
        if not np.isfinite(x).all():raise ValueError("Non-finite public feature")
        return self.model.predict(x).reshape((len(x),*self.shape))

    @staticmethod
    def choose(values,prior):
        y=np.asarray(values,float);p=np.asarray(prior,float)
        if y.ndim!=3 or not np.isfinite(y).all():raise ValueError("Need finite menu tensor")
        p=np.broadcast_to(p,(len(y),y.shape[-1]))
        if not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1):
            raise ValueError("Invalid report prior")
        return np.einsum("nap,np->na",y,p).argmax(axis=1)
