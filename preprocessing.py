import pandas as pd

class Preprocessor:
    def transform(self, X):
        X = X.copy()
        for c in self.num:
            if c in X.columns:
                X[c] = pd.to_numeric(X[c], errors="coerce").fillna(self.medians_.get(c, 0))
        for c in self.cat:
            if c in X.columns:
                X[c] = X[c].fillna("Unknown").astype(str)
        return X
