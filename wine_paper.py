"""Replication of Cortez et al. (2009), Decision Support Systems 47, 547-553."""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

warnings.filterwarnings("ignore", category=ConvergenceWarning)

BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/"
RUNS = int(os.environ.get("RUNS", 20))               # paper: 20 runs of 5-fold CV
GAMMAS = [2.0 ** k for k in range(3, -16, -2)]       # paper: {2^3, 2^1, ..., 2^-15}
HIDDEN = range(0, 12)                                # paper: H in {0, ..., 11}
LEVELS = np.linspace(-1.0, 1.0, 5)                   # paper: L = 5
TOLS = (0.25, 0.50, 1.00)


def load(colour):
    local = f"winequality-{colour}.csv"
    return pd.read_csv(local if os.path.exists(local) else BASE + local, sep=";")


def fit_model(kind, X, y, param, seed):
    """X and y are already standardized."""
    if kind == "MR" or (kind == "NN" and param == 0):
        return LinearRegression().fit(X, y)
    if kind == "NN":
        return MLPRegressor(hidden_layer_sizes=(param,), activation="logistic", solver="lbfgs",
                            alpha=0.0, max_iter=100, random_state=seed).fit(X, y)
    # SVM: C = 3 and the Cherkassky-Ma epsilon from a 3-nearest-neighbour fit
    resid = y - KNeighborsRegressor(3).fit(X, y).predict(X)
    sigma = np.sqrt(1.5 / len(y) * np.sum(resid ** 2))
    return SVR(kernel="rbf", C=3.0, gamma=param, epsilon=sigma / np.sqrt(len(y))).fit(X, y)


def importance(model, n_inputs):
    """Sensitivity analysis: vary one input, hold the others at their mean (0)."""
    v = np.zeros(n_inputs)
    for a in range(n_inputs):
        grid = np.zeros((len(LEVELS), n_inputs))
        grid[:, a] = LEVELS
        v[a] = np.var(model.predict(grid), ddof=1)
    return v / v.sum() if v.sum() > 0 else np.full(n_inputs, 1 / n_inputs)


def search_param(kind, X_fit, y_fit, X_val, y_val, seed):
    """Walk through the range until the validation MAD gets worse."""
    values = {"MR": [None], "NN": HIDDEN, "SVM": GAMMAS}[kind]
    best = (np.inf, None, None)
    for p in values:
        model = fit_model(kind, X_fit, y_fit, p, seed)
        mad = np.mean(np.abs(model.predict(X_val) - y_val))
        if mad >= best[0]:
            break
        best = (mad, p, model)
    return best


def select(kind, X, y, seed):
    """Backward input selection and parameter search on a 2/3 - 1/3 holdout."""
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=1 / 3, random_state=seed)
    inputs = list(range(X.shape[1]))
    best_mad, best_inputs, best_param, stale = np.inf, inputs, None, 0
    while True:
        mad, param, model = search_param(kind, X_fit[:, inputs], y_fit, X_val[:, inputs], y_val, seed)
        if mad < best_mad:
            best_mad, best_inputs, best_param, stale = mad, list(inputs), param, 0
        else:
            stale += 1
        if stale == 2 or len(inputs) == 1:
            return best_inputs, best_param
        del inputs[int(np.argmin(importance(model, len(inputs))))]


def run_fold(X, y, train, test, seed):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)   # also needed in worker processes
    mx, sx = X[train].mean(0), X[train].std(0, ddof=1)
    my, sy = y[train].mean(), y[train].std(ddof=1)
    X_tr, X_te = (X[train] - mx) / sx, (X[test] - mx) / sx
    y_tr = (y[train] - my) / sy
    result = {}
    for kind in ("MR", "NN", "SVM"):
        inputs, param = select(kind, X_tr, y_tr, seed)
        model = fit_model(kind, X_tr[:, inputs], y_tr, param, seed)   # refit on the whole training fold
        imp = np.zeros(X.shape[1])
        imp[inputs] = importance(model, len(inputs)) * 100
        result[kind] = (model.predict(X_te[:, inputs]) * sy + my, imp, len(inputs), param)
    return test, result


def tolerance_class(y_true, y_pred, t):
    """A prediction within t of the true grade counts as that grade."""
    nearest = np.clip(np.round(y_pred), 0, 10).astype(int)
    return np.where(np.abs(y_true - y_pred) <= t, y_true, nearest)


def mean_ci(values, d):
    half = 1.984 * np.std(values, ddof=1) / np.sqrt(len(values))     # t-student, 95%
    return f"{np.mean(values):.{d}f} ± {half:.{d}f}"


def evaluate(colour):
    df = load(colour)
    names = list(df.columns[:-1])
    X, y = df[names].to_numpy(float), df["quality"].to_numpy(int)
    splits = RepeatedKFold(n_splits=5, n_repeats=RUNS, random_state=42).split(X)
    folds = Parallel(n_jobs=-1)(delayed(run_fold)(X, y, tr, te, i) for i, (tr, te) in enumerate(splits))

    table, extra = {}, {}
    for kind in ("MR", "NN", "SVM"):
        scores = {k: [] for k in ["MAD", *TOLS, "Kappa"]}
        for test, res in folds:
            pred, truth = res[kind][0], y[test]
            scores["MAD"].append(np.mean(np.abs(truth - pred)))
            for t in TOLS:
                scores[t].append(np.mean(np.abs(truth - pred) <= t) * 100)
            scores["Kappa"].append(cohen_kappa_score(truth, tolerance_class(truth, pred, 0.5)) * 100)
        column = {"MAD": mean_ci(scores["MAD"], 2)}
        column.update({f"Accuracy T={t:.2f} (%)": mean_ci(scores[t], 1) for t in TOLS})
        column["Kappa T=0.50 (%)"] = mean_ci(scores["Kappa"], 1)
        column["Inputs (mean)"] = f"{np.mean([r[kind][2] for _, r in folds]):.1f}"
        if kind == "NN":
            column["H (mean)"] = f"{np.mean([r[kind][3] for _, r in folds]):.1f}"
        if kind == "SVM":
            column["log2 gamma (mean)"] = f"{np.mean([np.log2(r[kind][3]) for _, r in folds]):.2f}"
        table[kind] = column

        # REC curve and confusion matrix, averaged over the runs
        tols = np.linspace(0, 2, 81)
        curve = np.mean([[np.mean(np.abs(y[te] - r[kind][0]) <= t) * 100 for t in tols]
                         for te, r in folds], axis=0)
        extra[kind] = (tols, curve)

    labels = sorted(np.unique(y))
    matrices = {t: sum(confusion_matrix(y[te], tolerance_class(y[te], r["SVM"][0], t), labels=range(11))
                       for te, r in folds) / RUNS for t in (0.5, 1.0)}
    imp = pd.Series(np.mean([r["SVM"][1] for _, r in folds], axis=0), index=names)
    return y, pd.DataFrame(table).fillna("-"), extra, labels, matrices, imp.sort_values(ascending=False)


def main():
    results = {c: evaluate(c) for c in ("red", "white")}

    fig1, ax1 = plt.subplots(1, 2, figsize=(10, 4))
    fig3, ax3 = plt.subplots(1, 2, figsize=(10, 4))
    fig4, ax4 = plt.subplots(2, 1, figsize=(7, 9))
    for i, (colour, (y, table, rec, labels, matrices, imp)) in enumerate(results.items()):
        print(f"\n===== {colour.upper()} WINE =====\n\nTable 2\n{table.to_string()}")
        for t, m in matrices.items():
            shown = pd.DataFrame(np.rint(m).astype(int), index=range(11), columns=range(11))
            print(f"\nTable 3: SVM confusion matrix, T={t} (rows = actual)\n{shown.loc[labels, labels].to_string()}")
        print(f"\nFigure 4: SVM input importance (%)\n{imp.round(1).to_string()}")

        ax1[i].hist(y, bins=np.arange(2.5, 10.5), rwidth=0.9, color="white", edgecolor="black")
        ax1[i].set(title=f"{colour.title()} wine", xlabel="Sensory preference", ylabel="Frequency")
        for kind, style in (("SVM", "k-"), ("NN", "0.6"), ("MR", "k--")):
            ax3[i].plot(*rec[kind], style, label=kind)
        ax3[i].set(title=f"{colour.title()} wine", xlabel="Tolerance", ylabel="Accuracy (%)")
        ax3[i].legend()
        ax4[i].barh(imp.index[::-1], imp.values[::-1], color="white", edgecolor="black")
        ax4[i].set(title=f"{colour.title()} wine", xlabel="Importance (%)")

    for fig, name in ((fig1, "figure1_histograms"), (fig3, "figure3_rec"), (fig4, "figure4_importance")):
        fig.tight_layout()
        fig.savefig(f"{name}.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
