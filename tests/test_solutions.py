"""Cross-check the from-scratch solutions against scikit-learn, SciPy and PyTorch on random inputs."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import scipy.stats
import sklearn.calibration  # noqa: F401
import sklearn.decomposition
import sklearn.isotonic
import sklearn.linear_model
import sklearn.metrics
import sklearn.naive_bayes
import sklearn.preprocessing
import torch
import torch.nn.functional as F
import torchvision.ops

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(5)


def solution(folder, function, file=None):
    path = ROOT / folder / (file or f"{folder}.py")
    spec = importlib.util.spec_from_file_location(folder.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, function)


def close(actual, expected, atol=1e-6):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), rtol=1e-6, atol=atol)


def t(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64)


@pytest.fixture(params=SEEDS)
def rng(request):
    return np.random.default_rng(request.param)


# --- classification and ranking metrics ----------------------------------------------------------------------------------------------
def test_roc_curve_and_auc(rng):
    labels, scores = np.r_[0, 1, rng.integers(0, 2, 40)], rng.random(42)
    fpr, tpr = solution("roc-curve", "roc_curve")(labels, scores)[:2]
    close(solution("auc", "auc")(fpr, tpr), sklearn.metrics.roc_auc_score(labels, scores))


@pytest.mark.parametrize("fpr, tpr", [([0, 0.5, 1], [0, 1]), ([0], [0])])
def test_auc_refuses_bad_input(fpr, tpr):
    assert solution("auc", "auc")(fpr, tpr) is None


@pytest.mark.parametrize("average", ["micro", "macro", "weighted", "binary"])
def test_classification_metrics(rng, average):
    true, predicted = rng.integers(0, 2 if average == "binary" else 4, (2, 60))
    result = solution("classification-metrics", "classification_metrics")(true, predicted, average=average)
    expected = sklearn.metrics.precision_recall_fscore_support(true, predicted, average=average, zero_division=0)[:3]
    close([result[k] for k in ("precision", "recall", "f1")], expected)
    close(result["accuracy"], np.mean(true == predicted))


def test_micro_f1_and_kappa(rng):
    a, b = rng.integers(0, 3, (2, 50))
    close(solution("metrics-f1-micro", "f1_micro")(a, b), sklearn.metrics.f1_score(a, b, average="micro"))
    close(solution("cohens-kappa", "cohens_kappa")(a, b), sklearn.metrics.cohen_kappa_score(a, b))


def test_silhouette(rng):
    x, labels = rng.normal(size=(30, 3)), np.arange(30) % 3
    close(solution("silhouette-score", "silhouette_score")(x, labels), sklearn.metrics.silhouette_score(x, labels))


def test_r2(rng):
    a, b = rng.normal(size=(2, 20))
    close(solution("r2-score", "r2_score")(a, b), sklearn.metrics.r2_score(a, b))


# --- losses --------------------------------------------------------------------------------------------------------------------------
def test_huber(rng):
    a, b = rng.normal(size=(2, 20)) * 3
    close(solution("huber-loss", "huber_loss")(a, b, delta=1.5), F.huber_loss(t(a), t(b), delta=1.5))


def test_cross_entropy(rng):
    p, y = rng.dirichlet(np.ones(4), size=10), rng.integers(0, 4, 10)
    close(solution("cross-entropy-loss", "cross_entropy_loss")(y, p), F.nll_loss(t(p).log(), torch.tensor(y)))


def test_kl_divergence(rng):
    p, q = rng.dirichlet(np.ones(6), size=2)
    close(solution("kl-divergence", "kl_divergence")(p, q), scipy.stats.entropy(p, q))


def test_hinge(rng):
    y, s = rng.choice([-1, 1], 20), rng.normal(size=20)
    close(solution("hinge-loss", "hinge_loss")(y, s), np.maximum(0, 1 - y * s).mean())


# --- activations and layers ----------------------------------------------------------------------------------------------------------
def test_activations(rng):
    x = rng.normal(size=12) * 3
    close(solution("gelu", "gelu")(x), F.gelu(t(x)))
    close(solution("elu-activation", "elu")(x.tolist(), 0.7), F.elu(t(x), 0.7), atol=1e-4)
    close(solution("selu-activation", "selu")(x.tolist()), F.selu(t(x)), atol=1e-4)
    close(solution("softmax-function", "softmax")(x.reshape(3, 4) * 300), F.softmax(t(x.reshape(3, 4) * 300), dim=1))


def test_convolution(rng):
    image, kernel = rng.normal(size=(7, 9)), rng.normal(size=(3, 3))
    actual = solution("conv2d-image-filtering", "conv2d")(image.tolist(), kernel.tolist(), stride=2, padding=1)
    close(actual, F.conv2d(t(image)[None, None], t(kernel)[None, None], stride=2, padding=1)[0, 0], atol=1e-4)


def test_pooling(rng):
    x = rng.normal(size=(6, 8))
    close(solution("max-pooling-2d", "max_pooling_2d")(x.tolist(), 2), F.max_pool2d(t(x)[None], 2)[0], atol=1e-4)
    close(solution("average-pooling-2d", "average_pooling_2d")(x.tolist(), 2), F.avg_pool2d(t(x)[None], 2)[0], atol=1e-4)
    close(solution("maxpool-forward", "maxpool_forward")(x, 3, 1), F.max_pool2d(t(x)[None], 3, 1)[0], atol=1e-4)


@pytest.mark.parametrize("shape", [(8, 5), (4, 3, 6, 6)])
def test_batch_norm(rng, shape):
    x, gamma, beta = rng.normal(size=shape), rng.normal(size=shape[1]), rng.normal(size=shape[1])
    close(solution("batch-normalization", "batch_norm_forward")(x, gamma, beta), F.batch_norm(t(x), None, None, t(gamma), t(beta), True))


def test_rnn_step(rng):
    x, h, b = rng.normal(size=3), rng.normal(size=4), rng.normal(size=4)
    w, u = rng.normal(size=(4, 3)), rng.normal(size=(4, 4))
    new_h = solution("rnn-step-forward", "rnn_step_forward")(x, h, w.T, u.T, b)  # this problem stores its matrices as (in, out)
    leaves = [t(a).requires_grad_() for a in (x, h, w, u, b)]
    expected = torch.tanh(leaves[2] @ leaves[0] + leaves[3] @ leaves[1] + leaves[4])
    close(new_h, expected.detach())

    dh = rng.normal(size=4)
    expected.backward(t(dh))
    actual = solution("rnn-step-backward", "rnn_step_backward")(dh, (x, h, new_h, w, u, b))
    for gradient, leaf in zip(actual, leaves):
        close(gradient, leaf.grad)


# --- optimisers: several steps on the same gradients as torch.optim ------------------------------------------------------------------
def run_torch(optimizer_class, start, gradients, **options):
    w = torch.nn.Parameter(t(start))
    optimizer = optimizer_class([w], **options)
    for g in gradients:
        w.grad = t(g)
        optimizer.step()
    return w.detach().numpy()


def test_adam(rng):
    w, gradients = rng.normal(size=5), rng.normal(size=(6, 5))
    expected = run_torch(torch.optim.Adam, w, gradients, lr=0.01)
    m = v = np.zeros(5)
    for i, g in enumerate(gradients, 1):
        w, m, v = solution("adam-optimizer", "adam_step")(w, g, m, v, i, lr=0.01)
    close(w, expected)


def test_adagrad_and_adadelta_and_rmsprop(rng):
    start, gradients = rng.normal(size=5), rng.normal(size=(6, 5))
    w, state = start, np.zeros(5)
    for g in gradients:
        w, state = solution("adagrad-optimizer", "adagrad_step")(w, g, state, lr=0.1)
    close(w, run_torch(torch.optim.Adagrad, start, gradients, lr=0.1, eps=1e-8), atol=1e-3)  # sqrt(G + eps) here, sqrt(G) + eps in PyTorch

    w, square, update = start, np.zeros(5), np.zeros(5)
    for g in gradients:
        w, square, update = solution("adadelta-optimizer", "adadelta_step")(w, g, square, update)
    close(w, run_torch(torch.optim.Adadelta, start, gradients, lr=1.0))

    w, state = start, np.zeros(5)
    for g in gradients:
        w, state = solution("rmsprop-optimizer", "rmsprop_step")(w, g, state, lr=0.01)
    close(w, run_torch(torch.optim.RMSprop, start, gradients, lr=0.01, alpha=0.9), atol=1e-3)


# --- classical machine learning and statistics ---------------------------------------------------------------------------------------
def test_regressions(rng):
    x, y = rng.normal(size=(30, 4)), rng.normal(size=30)
    close(solution("linear-regression-closed-form", "linear_regression_closed_form")(x, y), np.linalg.lstsq(x, y, rcond=None)[0])
    ridge = sklearn.linear_model.Ridge(alpha=0.5, fit_intercept=False).fit(x, y)
    close(solution("ridge-regression", "ridge_regression")(x, y, 0.5), ridge.coef_)


def test_pca_up_to_sign(rng):
    x = rng.normal(size=(20, 5)) * [5, 4, 3, 2, 1]
    close(np.abs(solution("pca-projection", "pca_projection")(x, 2)), np.abs(sklearn.decomposition.PCA(2).fit_transform(x)))


def test_naive_bayes(rng):
    y = np.arange(40) % 2
    x, new = rng.normal(size=(40, 3)) + y[:, None], rng.normal(size=(20, 3)) + 0.5
    predicted = solution("gaussian-naive-bayes", "gaussian_naive_bayes")(x.tolist(), y.tolist(), new.tolist())
    assert list(predicted) == list(sklearn.naive_bayes.GaussianNB().fit(x, y).predict(new))


def test_scaling_and_statistics(rng):
    x = rng.normal(size=(15, 3))
    close(solution("zscore-standardization", "zscore_standardize")(x), sklearn.preprocessing.StandardScaler().fit_transform(x))
    close(solution("covariance-matrix", "covariance_matrix")(x), np.cov(x.T))
    close(solution("pearson-correlation", "pearson_correlation")(x), np.corrcoef(x.T))
    close(solution("percentiles", "percentiles")(x[:, 0], [10, 50, 90]), np.percentile(x[:, 0], [10, 50, 90]))
    close(solution("t-test-one-sample", "t_test_one_sample")(x[:, 0], 0.2), scipy.stats.ttest_1samp(x[:, 0], 0.2).statistic)


def test_distributions():
    close(solution("poisson-pmf-cdf", "poisson_pmf_cdf")(3.5, 4), [scipy.stats.poisson.pmf(4, 3.5), scipy.stats.poisson.cdf(4, 3.5)])
    close(solution("binomial-pmf-cdf", "binomial_pmf_cdf")(12, 0.3, 5), [scipy.stats.binom.pmf(5, 12, 0.3), scipy.stats.binom.cdf(5, 12, 0.3)])


def test_chi2(rng):
    table = rng.integers(5, 40, (3, 4))
    statistic, expected = solution("chi2-independence", "chi2_independence")(table)
    reference = scipy.stats.chi2_contingency(table, correction=False)
    close(statistic, reference.statistic)
    close(expected, reference.expected_freq)


def test_isotonic_calibration(rng):
    labels, p, new = rng.integers(0, 2, 30), rng.random(30), rng.random(10)
    reference = sklearn.isotonic.IsotonicRegression(out_of_bounds="clip").fit(p, labels).predict(new)
    close(solution("isotonic-calibration", "calibrate_isotonic")(labels.tolist(), p.tolist(), new.tolist()), reference, atol=1e-4)


# --- detection -----------------------------------------------------------------------------------------------------------------------
def test_iou_and_nms(rng):
    corner = rng.random((12, 2)) * 10
    boxes, scores = np.hstack([corner, corner + 2 + rng.random((12, 2)) * 6]), rng.random(12)
    close(solution("iou-bounding-box", "iou")(boxes[0].tolist(), boxes[1].tolist()), torchvision.ops.box_iou(t(boxes[:1]), t(boxes[1:2]))[0, 0])
    kept = solution("non-maximum-suppression", "nms")(boxes.tolist(), scores.tolist(), 0.3)
    assert list(kept) == torchvision.ops.nms(t(boxes), t(scores), 0.3).tolist()
