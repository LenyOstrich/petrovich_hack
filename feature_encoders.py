import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def _share_bucket(share, t):
    if share >= t[3]: return "very_high"
    if share >= t[2]: return "high"
    if share >= t[1]: return "mid"
    if share >= t[0]: return "low"
    return "single"


class SingleCategoryEncoder:
    """Одиночная категория: share + top-K флаги + бакет по доле."""
    def __init__(self, col, prefix, top_ks=(1, 5, 10),
                 share_thresholds=(0.005, 0.01, 0.02, 0.04),
                 special=("unknown",)):
        self.col = col
        self.prefix = prefix
        self.top_ks = top_ks
        self.share_thresholds = share_thresholds
        self.special = set(special)

    def fit(self, X, y=None):
        s = X[self.col]
        vc = s.value_counts()
        vc = vc[~vc.index.isin(self.special)]
        total = len(s)
        self.share_map_ = (vc / total).to_dict()
        self.default_share_ = 1.0 / total
        self.top_sets_ = {k: set(vc.index[:k]) for k in self.top_ks}
        return self

    def transform(self, X):
        X = X.copy()
        p = self.prefix
        X[f"{p}_share"] = X[self.col].map(self.share_map_).fillna(self.default_share_)
        for k, names in self.top_sets_.items():
            X[f"is_{p}_top{k}"] = X[self.col].isin(names).astype(int)
        X[f"{p}_bucket"] = X[f"{p}_share"].apply(lambda v: _share_bucket(v, self.share_thresholds))
        for sp in self.special:
            X[f"{p}_is_{sp}"] = (X[self.col] == sp).astype(int)
        return X.drop(columns=[self.col])


class SystemEncoder:
    """Мульти-лейбл: one-hot по топ-N систем + other + n_systems."""
    def __init__(self, col="Information System", top_n=10, prefix="sys"):
        self.col = col
        self.top_n = top_n
        self.prefix = prefix

    def fit(self, X, y=None):
        counter = {}
        for xs in X[self.col]:
            for s in xs:
                counter[s] = counter.get(s, 0) + 1
        self.top_systems_ = sorted(
            counter,
            key=lambda s: (-counter[s], str(s))
        )[:self.top_n]
        return self

    def transform(self, X):
        X = X.copy()
        p = self.prefix
        for s in self.top_systems_:
            X[f"{p}_{s}"] = X[self.col].apply(lambda xs: int(s in xs))
        X[f"{p}_other"] = X[self.col].apply(
            lambda xs: int(any(s not in self.top_systems_ for s in xs))
        )
        X["n_systems"] = X[self.col].apply(len)
        return X.drop(columns=[self.col])


class SklearnOneHot:
    """Обёртка над sklearn OneHotEncoder для нескольких колонок сразу."""
    def __init__(self, cols, prefix_sep="_"):
        self.cols = cols
        self.prefix_sep = prefix_sep

    def fit(self, X, y=None):
        self.ohe_ = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=int,
        )
        self.ohe_.fit(X[self.cols])
        self.feature_names_ = self.ohe_.get_feature_names_out(self.cols)
        return self

    def transform(self, X):
        arr = self.ohe_.transform(X[self.cols])
        out = pd.DataFrame(arr, columns=self.feature_names_, index=X.index)
        return pd.concat([X.drop(columns=self.cols), out], axis=1)


def build_features(X_train, X_test, y_train=None):
    encoders = [
        SingleCategoryEncoder("performer", "performer",
                              top_ks=(1, 5, 10),
                              share_thresholds=(0.005, 0.01, 0.02, 0.04),
                              special=("unknown",)),
        SingleCategoryEncoder("team_performer", "team",
                              top_ks=(1, 5, 10),
                              share_thresholds=(0.005, 0.01, 0.02, 0.04),
                              special=("multiteam", "unknown")),
        SingleCategoryEncoder("client", "client",
                              top_ks=(1, 5, 10),
                              share_thresholds=(0.005, 0.01, 0.02, 0.04),
                              special=("unknown",)),
        SystemEncoder("Information System", top_n=10, prefix="sys"),
        SklearnOneHot(["Stream", "lead_team"]),
    ]

    for e in encoders:
        e.fit(X_train, y_train)

    def _apply(X):
        X = X.copy()
        for e in encoders:
            X = e.transform(X)
        return X.drop(columns=["Key"], errors="ignore")

    return _apply(X_train), _apply(X_test), encoders