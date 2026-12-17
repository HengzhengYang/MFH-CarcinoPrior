"""Exploratory CYP1A1 pocket analyses from the fixed distance matrices (S67–S68)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, confusion_matrix,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from diagnostics import inefficiency
from verify import HERE, SOURCE


def load_arrays():
    frames = pd.read_csv(SOURCE / "CYP1A1_production.csv.gz")
    frames = frames.sort_values(["condition", "repeat", "time_ns"]).reset_index(drop=True)
    residues = pd.read_csv(SOURCE / "Table_S67.csv").query('feature == "CA22"').iloc[0].residues
    names = np.array(residues.split(","))
    i, j = np.triu_indices(len(names), 1)
    keep = ~np.isin(names, ["ASN222", "LEU254"])
    with np.load(HERE / "cluster_features.npz", allow_pickle=False) as archive:
        ca, side = archive["ca"].astype(float), archive["side"].astype(float)
    if ca.shape != side.shape or ca.shape != (len(frames), 231) or len(frames) != 7650:
        raise ValueError("Unexpected distance matrix shape")
    width = ca[:, (names[i] == "ASN222") & (names[j] == "LEU254")].ravel()
    np.testing.assert_allclose(width, frames.width, rtol=1e-6)
    return frames, ca, ca[:, keep[i] & keep[j]], side


def kmeans(x, k):
    return KMeans(k, n_init=5, random_state=20260921).fit_predict(x)


def assign_classes(frames, ca, reduced):
    # The CA22 k=2 solution has ARI 1 with the original assignments (S67).
    # Recover the label convention using one published class count. Check all
    # reported counts before using the reconstructed labels for the bootstrap.
    labels = kmeans(np.ascontiguousarray(ca - ca.mean(0)), 2)
    reported = pd.read_csv(SOURCE / "Table_S68.csv")
    counts = reported.query('metric == "d222" and repeat != "equal_repeat"')
    anchor = counts.query('condition == "HJJ" and feature == "original" and repeat == "1"')
    mask = (frames.condition == "HJJ") & (frames.repeat == 1)
    n1 = int(anchor.iloc[0].n_state1)
    frames["original"] = labels + 1 if (labels[mask] == 0).sum() == n1 else 2 - labels
    alt = kmeans(reduced - reduced.mean(0), 2)
    a, b = linear_sum_assignment(-confusion_matrix(frames.original - 1, alt))
    mapping = dict(zip(b, a + 1))
    frames["leave_two_out"] = [mapping[v] for v in alt]
    for r in counts.itertuples():
        subset = frames[(frames.condition == r.condition) & (frames.repeat == int(r.repeat))]
        if (subset[r.feature] == 1).sum() != int(r.n_state1):
            raise ValueError(f"Partition differs from S68 for {r.condition} {r.feature} {r.repeat}")


def grid(ca, reduced, side, truth):
    pca = PCA(n_components=0.95, svd_solver="full").fit_transform(ca)
    for name, data in [("CA22", ca), ("CA20", reduced), ("CA22_PCA95", pca),
                       ("sidechain_heavy_centroids", side)]:
        x = np.ascontiguousarray(data - data.mean(0))
        sample = np.arange(0, len(x), 10)
        distances = squareform(pdist(x[sample]))
        tree = linkage(x, method="ward")
        for k in range(2, 7):
            labels = {
                "kmeans": kmeans(x, k),
                "Ward": cut_tree(tree, n_clusters=[k])[:, 0],
                "GMM_diagonal": GaussianMixture(k, covariance_type="diag", n_init=2, max_iter=200,
                                                random_state=20260921).fit_predict(x),
            }
            for method, lab in labels.items():
                yield dict(feature=name, k=k, algorithm=method, n=len(x), dimensions=x.shape[1],
                           silhouette=silhouette_score(distances, lab[sample], metric="precomputed"),
                           CH=calinski_harabasz_score(x, lab), DB=davies_bouldin_score(x, lab),
                           ARI_original=adjusted_rand_score(truth, lab),
                           cluster_sizes=",".join(map(str, np.bincount(lab))))


def interval(draws):
    valid = draws[np.isfinite(draws)]
    bounds = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
    return dict(valid_draws=len(valid), ci025=bounds[0], ci975=bounds[1])


def resample(state2, hits, rng):
    n = len(state2)
    g = max(inefficiency(state2.astype(float)), inefficiency(hits))
    b = max(5, min(425, int(np.ceil(2*g))))
    start = rng.integers(n, size=(2000, (n+b-1)//b, 1))
    indices = ((start + np.arange(b)) % n).reshape(2000, -1)[:, :n]
    flag = state2[indices]
    count = flag.sum(1)
    v = hits[indices]
    draws = np.full(len(indices), np.nan)
    ok = (count > 0) & (count < n)
    draws[ok] = ((v * flag).sum(1)[ok] / count[ok]
                 - (v * ~flag).sum(1)[ok] / (n - count[ok]))
    return b, draws


def contacts(frames):
    rng = np.random.default_rng(20261211)
    for condition, subset in frames[frames.condition != "Apo"].groupby("condition"):
        for feature in ["original", "leave_two_out"]:
            metrics = ["d222", "d254"] + (["hbond222"] if condition == "HJJ" else [])
            for metric in metrics:
                key = dict(condition=condition, feature=feature, metric=metric)
                points, draws = [], []
                for repeat, run in subset.groupby("repeat"):
                    state2 = run[feature].to_numpy() == 2
                    values = run[metric].to_numpy()
                    hits = (values <= 4.5).astype(float) if metric.startswith("d") else values
                    block, sample = resample(state2, hits, rng)
                    rate1 = hits[~state2].mean() if (~state2).any() else np.nan
                    rate2 = hits[state2].mean() if state2.any() else np.nan
                    points.append(rate2 - rate1)
                    draws.append(sample)
                    yield dict(**key, repeat=repeat, n_state1=(~state2).sum(), n_state2=state2.sum(),
                               state1_rate=rate1, state2_rate=rate2, delta=rate2-rate1,
                               block_frames=block, **interval(sample))
                # Propagate invalid draws. All three repeats must have both classes.
                yield dict(**key, repeat="equal_repeat", delta=np.mean(points),
                           **interval(np.mean(draws, axis=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--grid", action="store_true", help="Also fit all 60 S67 configurations")
    args = parser.parse_args()
    frames, ca, reduced, side = load_arrays()
    with threadpool_limits(limits=1):
        assign_classes(frames, ca, reduced)
        args.output.mkdir(parents=True, exist_ok=False)
        pd.DataFrame(contacts(frames)).to_csv(args.output / "contact_intervals.csv", index=False)
        if args.grid:
            scores = grid(ca, reduced, side, frames.original)
            pd.DataFrame(scores).to_csv(args.output / "clustering.csv", index=False)


if __name__ == "__main__":
    main()
