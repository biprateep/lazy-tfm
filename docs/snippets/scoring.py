"""Cross-validate and search models with proper scoring and legacy CDE loss."""

import numpy as np
from sklearn import model_selection

import lazy
from lazy import metrics

rng = np.random.default_rng(0)
X = rng.normal(size=(60, 3))
y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.4 * rng.normal(size=60)

# v3.5-fast is not the default (v3.5); it runs on a CPU.
model = lazy.LazyModel(
    "tabpfn", version="v3.5-fast", n_estimators=1, progress=False
)
cv = model_selection.KFold(n_splits=2)

# Default score is minus the task's proper score (native CRPS for regression).
scores = model_selection.cross_val_score(model, X, y, cv=cv)
print(f"default CV score (minus CRPS): {scores.mean():.4f}")

# GridSearchCV maximizes the same default score.
search = model_selection.GridSearchCV(model, {"n_estimators": [1, 2]}, cv=cv)
search.fit(X, y)
print(f"best params: {search.best_params_}, score: {search.best_score_:.4f}")

# Legacy CDE loss on a shared grid.
grid = lazy.Grid.linear(float(y.min()) - 1.0, float(y.max()) + 1.0, 200)
cde_scores = model_selection.cross_val_score(
    model, X, y, cv=cv, scoring=metrics.density_scorer("cde_loss", grid)
)
print(f"legacy CDE CV score (minus CDE loss): {cde_scores.mean():.4f}")
