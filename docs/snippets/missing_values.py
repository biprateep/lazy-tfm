"""Predict missing values in one column while keeping their distributions."""

import numpy as np
import pandas as pd

import lazy
from lazy import metrics

rng = np.random.default_rng(0)
x0 = rng.normal(size=160)
x1 = 0.7 * x0 + 0.7 * rng.normal(size=160)
mass = 2.0 + 1.5 * x0 - 0.8 * x1 + 0.4 * rng.normal(size=160)
x1[rng.random(160) < 0.08] = np.nan
mass[rng.random(160) < 0.15] = np.nan
table = pd.DataFrame(
    {"x0": x0, "x1": x1, "mass": mass, "mass_x0": mass + x0},
    index=["obs_0", "obs_0", *(f"obs_{i}" for i in range(2, 160))],
)
train, query = table.iloc[:120].copy(), table.iloc[120:].copy()
# Ensure the duplicate label "obs_0" has one observed and one missing row.
query.index = ["obs_0", "obs_0", *(f"q_{i}" for i in range(2, len(query)))]
query.iloc[0, query.columns.get_loc("mass")] = 2.0
query.iloc[1, query.columns.get_loc("mass")] = np.nan

column, drop = "mass", ("mass_x0",)
features = [c for c in train.columns if c not in (column, *drop)]

# Fit on training rows with an observed target, dropping target and derived.
observed = train[column].notna()
model = lazy.LazyModel(
    "tabpfn",
    version="v3.5-fast",
    n_estimators=2,
    random_state=0,
    progress=False,
)
model.fit(train.loc[observed, features], train.loc[observed, column])

# Predict distributions only for query rows missing the target.
missing = query[column].isna()
positions = np.flatnonzero(missing.to_numpy())
dist = model.predict_distribution(query.iloc[positions][features])
lo, hi = dist.interval(0.9)[0]
print(
    f"row {positions[0]} ({query.index[positions[0]]}): "
    f"median={dist.median()[0]:.2f}, 90% interval=[{lo:.2f}, {hi:.2f}]"
)

# Fill a copy by integer position so duplicate labels leave observed intact.
filled = query.copy()
filled.iloc[positions, filled.columns.get_loc(column)] = dist.median()
same = filled.iloc[0][column] == query.iloc[0][column]
print(f"observed row 0 unchanged: {same}")

# Evaluate by masking known held-out rows against an empirical histogram.
eval_obs = query[column].notna()
truth = query.loc[eval_obs, column].to_numpy()
grid = lazy.Grid.linear(
    float(train[column].min()) - 1.0,
    float(train[column].max()) + 1.0,
    200,
    normalization="trapezoid",
)
model_pdfs = model.predict_distribution(query.loc[eval_obs, features]).on_grid(
    grid
)
hist, _ = np.histogram(
    train.loc[observed, column], bins=grid.edges, density=True
)
base_pdfs = np.broadcast_to(
    hist / np.trapezoid(hist, grid.centers), model_pdfs.shape
)
print(
    f"masked CRPS: model={metrics.crps(truth, grid, model_pdfs):.3f} "
    f"vs baseline={metrics.crps(truth, grid, base_pdfs):.3f}"
)
