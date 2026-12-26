"""NB72 score and gradient parity with scikit-learn away from vote boundaries."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from skin_disease.api.rbf_head import RbfHead, pool_tokens


def test_rbf_ovr_and_gradient():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 16)).astype("float32")
    y = rng.integers(0, 5, size=len(x))
    scaler = StandardScaler()
    svm = SVC(kernel="rbf", gamma="scale", C=1).fit(scaler.fit_transform(x), y)
    head = RbfHead(
        mean=scaler.mean_,
        scale=scaler.scale_,
        gamma=svm._gamma,
        sv=svm.support_vectors_,
        dual=svm.dual_coef_,
        intercept=svm.intercept_,
        counts=svm.n_support_,
    )
    z = rng.normal(size=(80, 16)).astype("float32")
    expected = svm.decision_function(scaler.transform(z))
    features = torch.tensor(z, requires_grad=True)
    scores = head(features)
    np.testing.assert_allclose(scores.detach().numpy(), expected, atol=1e-10)
    target = int(expected[0].argmax())
    grad = torch.autograd.grad(scores[0, target], features)[0][0].numpy()
    assert np.isfinite(grad).all() and np.linalg.norm(grad) > 0
    direction = grad / np.linalg.norm(grad)
    eps = 1e-3
    offsets = z[0] + np.stack([eps * direction, -eps * direction])
    hi, lo = svm.decision_function(scaler.transform(offsets))[:, target]
    np.testing.assert_allclose((hi - lo) / (2 * eps), grad @ direction, rtol=0.002)


def test_cls_and_average_pool():
    tokens = torch.tensor([[[1.0, 2.0], [2.0, 4.0], [6.0, 8.0]]])
    torch.testing.assert_close(pool_tokens(tokens), torch.tensor([[1.0, 2.0, 4.0, 6.0]]))
