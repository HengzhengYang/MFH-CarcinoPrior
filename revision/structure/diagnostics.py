"""Compare the archived time series with Tables S64-S66. No raw trajectory is needed."""
import numpy as np
import pandas as pd
from scipy.signal import correlate
from scipy.stats import skew

from verify import HERE, SOURCE


def inefficiency(x):
    """Positive paired autocorrelations with a monotone truncation."""
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    if x @ x == 0:
        return 1.0
    acf = correlate(x, x, mode="full", method="fft")[n-1:] / (x @ x)
    pairs = acf[1:1+2*((n-1)//2)].reshape(-1, 2).sum(1)
    end = next((i for i, y in enumerate(pairs) if y <= 0), len(pairs))
    return min(n, max(1.0, 1 + 2 * np.minimum.accumulate(pairs[:end]).sum()))


def diagnostics(x):
    g = inefficiency(x)
    b = min(len(x) // 2, max(1, int(np.ceil(2 * g))))
    blocks = len(x) // b
    means = x[:blocks*b].reshape(blocks, b).mean(1)
    return dict(mean=x.mean(), sd=x.std(ddof=1), g=g, Neff=len(x)/g, block_length=b,
                n_blocks=blocks, block_SE=means.std(ddof=1)/np.sqrt(blocks))


def boost_statistics(potential, dihedral):
    """Original two-channel calculation for users with the per-frame boost series (kcal/mol)."""
    for name, x in (("boost_P", potential), ("boost_D", dihedral), ("boost_total", potential + dihedral)):
        counts, edges = np.histogram(x, bins=30)
        prob = counts[counts > 0] / len(x)
        entropy = -(prob * np.log(prob / np.diff(edges)[0])).sum()
        row = diagnostics(x)
        row.update(metric=name, skew=skew(x, bias=False),
                   gamma=0.5 * np.log(2*np.pi*np.e*x.var()) - entropy)
        if name == "boost_total":
            exponent = x / (0.00198720425864083 * 310)
            weights = np.exp(exponent - exponent.max())
            weights /= weights.sum()
            row.update(weight_ESS=1/(weights @ weights), max_weight=weights.max())
        yield row


def pyrene_geometry(carbons, iron, nitrogens, adjacency):
    """Geometry kernel for aligned arrays of 16 carbons, Fe and four porphyrin N atoms.

    Pass a (16, 16) carbon adjacency matrix in topology order. The carbon and
    nitrogen arrays have shape (frame, atom, 3), and iron has shape (frame, 3).
    The first alpha carbon in the trajectory topology is C2.
    """
    ch = adjacency.sum(1) == 2
    middle = ch & ((adjacency @ ch.astype(int)) == 2)
    alpha = ch & ((adjacency @ middle.astype(int)) > 0)
    k_region = ch & ~middle & ~alpha
    if (alpha.sum(), k_region.sum(), middle.sum()) != (4, 4, 2):
        raise ValueError("Unexpected pyrene carbon connectivity")
    distances = np.linalg.norm(carbons - iron[:, None, :], axis=-1)

    def normals(x):
        return np.linalg.svd(x - x.mean(1, keepdims=True), full_matrices=False)[2][:, -1, :]

    cosine = np.abs((normals(carbons) * normals(nitrogens)).sum(1))
    return dict(alpha_min=distances[:, alpha].min(1), K_min=distances[:, k_region].min(1),
                alpha_single=distances[:, alpha][:, 0], tilt_deg=np.rad2deg(np.arccos(np.clip(cosine, 0, 1))))


def compare(row, values, tolerance=1e-8):
    for key, actual in values.items():
        expected = getattr(row, key)
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance,
                                   err_msg=f"{row.metric}, repeat {row.repeat}, {key}")


def check_geometry(frames):
    for row in pd.read_csv(SOURCE / "Table_S64.csv").itertuples():
        if row.window != "production":
            continue  # The single static pyrene pose is separate from the control panel.
        run = frames.get_group(("CYP1A1", "Pyrene", row.repeat))
        x = run.loc[run.time_ns > 15, row.metric].to_numpy(dtype=np.float32)
        values = dict(mean=x.mean(), sd=x.std(ddof=1), median=np.median(x),
                      q25=np.quantile(x, 0.25), q75=np.quantile(x, 0.75))
        if row.metric != "tilt_deg":
            values.update(fraction_le4p5=(x <= 4.5).mean(), fraction_le5=(x <= 5).mean())
        compare(row, values, tolerance=2e-6)


def check_windows(frames):
    for row in pd.read_csv(SOURCE / "Table_S65.csv").itertuples():
        run = frames.get_group((row.target, row.condition, row.repeat))
        x = run[row.metric]
        if row.metric.startswith("d") and row.metric[1:].isdigit():
            x = (x <= 4.5).astype(float)
        early, prod = x[run.time_ns <= 5], x[run.time_ns > 15]
        compare(row, dict(mean_cmd=early.mean(), sd_cmd=early.std(), mean_prod=prod.mean(),
                          sd_prod=prod.std(), prod_minus_cmd=prod.mean()-early.mean()))


def check_series(frames):
    curves = pd.read_csv(HERE / "cumulative_traces.csv.gz")
    traces = curves.groupby(["target", "condition", "repeat", "metric"])
    for row in pd.read_csv(SOURCE / "Table_S66.csv").itertuples():
        if row.metric.startswith("boost_"):
            continue  # Boost logs are separate from the public cumulative traces.
        key = row.target, row.condition, row.repeat
        curve = traces.get_group((*key, row.metric)).sort_values("time_ns")
        if row.metric.endswith("_endpoint"):
            # Invert running means. Floating-point roundoff can affect the last digits.
            sums = np.arange(1, len(curve)+1) * curve.cumulative_mean.to_numpy()
            x = np.diff(sums, prepend=0.0)
        else:
            run = frames.get_group(key)
            x = run.loc[run.time_ns > 15, row.metric].to_numpy()
            np.testing.assert_allclose(np.cumsum(x) / np.arange(1, len(x)+1), curve.cumulative_mean)
        values = diagnostics(x)
        values["integrated_autocorrelation_time_ns"] = 0.5 * values["g"] * row.dt_ns
        compare(row, values)


if __name__ == "__main__":
    frames = pd.read_csv(HERE / "frame_geometry.csv.gz").groupby(["target", "condition", "repeat"])
    check_geometry(frames)
    check_windows(frames)
    check_series(frames)
    print("S64-S66: 12 production geometry summaries, 84 window comparisons and 54 series verified.")
