"""Reproduce the initialization sensitivity analysis in ESM Section S4."""
import csv, json
from scipy.special import gammaln, logsumexp
import numpy as np
from study import MAIN, CANDIDATES, ROOT, sample
from em_core import initializations, fit_em


def compare(name):
    # Use the original sample, or regenerate it from the Experiment 1 seed.
    path = ROOT / "data" / f"{name}.csv"
    x = np.loadtxt(path, skiprows=1) if path.exists() else sample(name)
    folder = ROOT / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "initial_fits.json"
    runs = json.loads(archive.read_text()) if archive.exists() else []
    fits = {(a["fit"]["L"], a["start"]): a["fit"] for a in runs
            if a["stage"] == "initial"}
    sizes = np.array(CANDIDATES)
    scores = np.empty((len(sizes), 6))
    for i, L in enumerate(CANDIDATES):
        # Give each start the same iteration budget before any continuation.
        for j, (rate, weights) in enumerate(initializations(x, L)):
            if (L, j+1) not in fits:
                fit = fit_em(x, L, rate, weights)
                fit["weights"] = fit["weights"].tolist()
                fits[L, j+1] = fit
                runs.append(dict(stage="initial", start=j+1, fit=fit))
                archive.write_text(json.dumps(runs, default=lambda v: v.item()))

            # Evaluate the observed log-likelihood before any extra iterations.
            fit = fits[L, j+1]
            k = np.arange(1, L+1)
            r = fit["rate"]
            with np.errstate(divide="ignore"):
                terms = np.log(fit["weights"]) + k*np.log(r) + (k-1)*np.log(x[:, None]) - gammaln(k)
            ll = (logsumexp(terms, axis=1) - r*x).sum()
            if abs(ll - fit["loglik"]) > 1e-6:
                raise ValueError(f"Check the sample and saved fits for {name}.")
            scores[i, j] = L*np.log(len(x)) - 2*ll
        print(f"{name}: completed L={L}", flush=True)

    # Minimize BIC over all sizes and starts, then omit one start at a time.
    best = scores.min()
    for j in range(6):
        single = scores[:, j]
        rest = np.delete(scores, j, axis=1).min(axis=1)
        yield [name, j+1, sizes[single.argmin()], single.min()-best,
               sizes[rest.argmin()], rest.min()-best]


if __name__ == "__main__":
    rows = [row for name in MAIN for row in compare(name)]
    with (ROOT / "results" / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample", "start", "single_L", "single_delta_BIC",
                         "omit_L", "omit_delta_BIC"])
        writer.writerows(rows)
