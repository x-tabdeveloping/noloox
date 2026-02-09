import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax.scipy.special import softmax
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from tqdm import tqdm

EPS = np.finfo("float32").eps


def cond_z(means, cov_mats, theta, x, doc_labels):
    cond_lik = jax.vmap(
        lambda mu, cov_mat: dist.MultivariateNormal(
            mu, covariance_matrix=cov_mat
        ).log_prob(x)
    )(means, cov_mats)
    p = theta[doc_labels].T * cond_lik + EPS
    p = (p / p.sum(axis=0)).T
    return dist.CategoricalProbs(p)


def cond_theta(z, doc_labels, n_components, n_docs, alpha=1.0):
    onehot_topic_label = jax.nn.one_hot(z, num_classes=n_components)
    onehot_doc_label = jax.nn.one_hot(doc_labels, num_classes=n_docs)
    doc_topic_token_count = onehot_doc_label.T @ onehot_topic_label
    alphas = doc_topic_token_count + alpha
    return dist.Dirichlet(alphas)


def cond_means(z, cov_mats, x):
    n_components = cov_mats.shape[0]
    onehot_z = jax.nn.one_hot(z, num_classes=n_components)
    N = jnp.sum(onehot_z, axis=0)
    xsum = onehot_z.T @ x
    xbar = (xsum.T / N).T
    n_dims = cov_mats.shape[-1]
    # V_k^-1 = V_0^-1 + N_k*Sigma_k^-1
    means_cov = jax.vmap(
        lambda cov, n: jnp.linalg.pinv(jnp.eye(n_dims) + n * jnp.linalg.pinv(cov))
    )(cov_mats, N)
    # m_k = V_k(Sigma_k^-1 N_k xbar_k + V_0^-1 m_0)
    means_loc = jax.vmap(
        lambda sigma, n, xb, V: V
        @ (n * jnp.linalg.pinv(sigma) @ xb + jnp.eye(n_dims) @ jnp.zeros(n_dims))
    )(cov_mats, N, xbar, means_cov)
    return dist.MultivariateNormal(means_loc, covariance_matrix=means_cov)


def get_S_k(mu_k, z_k, x):
    # S_k = np.eye(n_dims)
    # for ind, x_i in zip(indicator, x):
    #     S_k += z_ki * (x_i - mu_k) @ (x_i - mu_k).T
    def step(S_k, data):
        x_i, z_ki = data
        diff = x_i - mu_k
        return S_k + z_ki * jnp.outer(diff, diff), None

    n_dims = mu_k.shape[0]
    S_k, _ = jax.lax.scan(step, jnp.eye(n_dims), (x, z_k))
    return S_k


def cond_cov(z, means, x):
    n_components, n_dims = means.shape
    onehot_z = jax.nn.one_hot(z, num_classes=n_components)
    N = jnp.sum(onehot_z, axis=0)
    # S_k = S_0 + Sum(I(z_i=k)(x_i-mu_k)(x_i-mu_k)^T)
    # S = jax.vmap(
    #    lambda mu_k, indicator: jnp.eye(n_dims)
    #    + jnp.sum(
    #        indicator[:, None, None]
    #        * ((x - mu_k)[:, :, None] @ (x - mu_k)[:, None, :]),
    #        axis=0,
    #    )
    # )(means, onehot_z.T)
    S = jax.vmap(
        lambda mu_k, z_k: get_S_k(mu_k, z_k, x),
    )(means, onehot_z.T)
    # v_k = v_0 + N_k
    v = jnp.full(n_components, n_dims) + N
    return dist.InverseWishart(concentration=v, scale_matrix=S)


def gibbs_step(rng_key, params, x, doc_labels, alpha=1.0):
    z = params["z"]
    theta = params["theta"]
    means = params["means"]
    cov_mats = params["cov_mats"]
    n_docs, n_components = theta.shape
    rng_key, subkey = jax.random.split(rng_key)
    theta = cond_theta(z, doc_labels, n_components, n_docs, alpha=alpha).sample(subkey)
    rng_key, subkey = jax.random.split(rng_key)
    z = cond_z(means, cov_mats, theta, x, doc_labels).sample(subkey)
    rng_key, subkey = jax.random.split(rng_key)
    means = cond_means(z, cov_mats, x).sample(subkey)
    rng_key, subkey = jax.random.split(rng_key)
    cov_mats = cond_cov(z, means, x).sample(subkey)
    return {"z": z, "means": means, "cov_mats": cov_mats, "theta": theta}


def init_params(x, n_docs, n_components):
    n_tokens, n_dims = x.shape
    kmeans = KMeans(n_components)
    z_init = kmeans.fit_predict(x)
    means_init = kmeans.cluster_centers_
    covs_init = jnp.stack([jnp.eye(n_dims) for _ in range(n_components)])
    theta_init = jnp.ones((n_docs, n_components)) / n_components
    return {
        "z": z_init,
        "means": means_init,
        "cov_mats": covs_init,
        "theta": theta_init,
    }


def fit_gibbs(
    X,
    doc_labels,
    n_components: int,
    n_samples: int = 200,
    n_burnin: int = 100,
    random_state: int = 0,
    trace_posterior: bool = True,
    alpha: float = 1.0,
) -> dict:
    key = jax.random.key(random_state)
    keys = jax.random.split(key, n_samples + n_burnin)

    @jax.jit
    def step(params, key):
        params = gibbs_step(key, params, X, doc_labels, alpha=alpha)
        return params, params

    samples = []
    params = init_params(
        x=X, n_docs=len(jnp.unique(doc_labels)), n_components=n_components
    )
    for key in tqdm(keys, desc="Sampling..."):
        params, _ = jax.block_until_ready(step(params, key))
        if trace_posterior:
            samples.append(params)
        else:
            samples = [params]
    if (n_burnin > 0) and (len(samples) > 1):
        samples = samples[n_burnin:]
    samples = jax.tree.map(lambda *xs: jnp.stack(xs), *samples)
    return samples


class GaussianLDA(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        n_components: int,
        n_iter: int = 200,
        n_burnin: int = 0,
        trace_posterior: bool = False,
        random_state: int = 0,
        alpha: float = 1.0,
    ):
        self.n_components = n_components
        self.n_iter = n_components
        self.n_burnin = n_burnin
        self.trace_posterior = trace_posterior
        self.random_state = random_state
        self.alpha = alpha

    def fit_transform(self, X: list[np.ndarray], y=None):
        x = np.concatenate(X, axis=0)
        doc_labels = []
        for i_doc, doc_X in enumerate(X):
            doc_labels.extend([i_doc] * len(doc_X))
        doc_labels = np.array(doc_labels)
        self.samples_ = fit_gibbs(
            x,
            doc_labels,
            n_components=self.n_components,
            n_samples=self.n_iter,
            n_burnin=self.n_burnin,
            random_state=self.random_state,
            trace_posterior=self.trace_posterior,
            alpha=self.alpha,
        )
        self.mean_posterior_ = {
            key: jnp.mean(val, axis=0) for key, val in self.samples_.items()
        }
        self.means_ = self.mean_posterior_["means"]
        self.covariances_ = self.mean_posterior_["cov_mats"]
        self.labels_ = self.mean_posterior_["z"]
        self.theta_ = self.mean_posterior_["theta"]
        return self.theta_

    def fit(self, X: list[np.ndarray], y=None):
        self.fit_transform(X, y)
        return self

    def predict_proba(self, X: list[np.ndarray]) -> list[np.ndarray]:
        res = []

        @jax.jit
        def _predict(x):
            return jax.vmap(
                lambda mu, cov: dist.MultivariateNormal(mu, cov).log_prob(x)
            )(self.means_, self.covariances_).T

        for doc_X in X:
            log_probs = _predict(doc_X)
            probs = softmax(log_probs, axis=1)
            res.append(np.array(probs))
        return res

    def predict(self, X: list[np.ndarray]) -> list[np.ndarray]:
        probs = self.predict_proba(X)
        res = []
        for token_probs in probs:
            res.append(np.argmax(token_probs, axis=1))
        return res

    def score_samples(self, X: list[np.ndarray]) -> np.ndarray:
        res = []
        for doc_X in X:
            log_probs = dist.MultivariateNormal(
                self.means_, covariance_matrix=self.covariances_
            ).log_prob(doc_X)
            res.append(jnp.sum(log_probs))
        return np.array(res)

    def score(self, X: list[np.ndarray]) -> float:
        sample_scores = self.score_samples(X)
        return float(np.mean(sample_scores))

    def transform(self, X: list[np.ndarray]) -> list[np.ndarray]:
        key = jax.random.key(self.random_state)
        keys = jax.random.split(key, self.n_iter + self.n_burnin)
        flat_x = np.concatenate(X, axis=0)
        doc_labels = []
        for i_doc, doc_X in enumerate(X):
            doc_labels.extend([i_doc] * len(doc_X))
        doc_labels = np.array(doc_labels)
        means = jnp.array(self.means_)
        covariances = jnp.array(self.covariances_)

        @jax.jit
        def _step(z, theta, rng_key):
            n_docs, n_components = theta.shape
            rng_key, subkey = jax.random.split(rng_key)
            theta = cond_theta(
                z, doc_labels, n_components, n_docs, alpha=self.alpha
            ).sample(subkey)
            rng_key, subkey = jax.random.split(rng_key)
            z = cond_z(means, covariances, theta, flat_x, doc_labels).sample(subkey)
            return z, theta

        z = jnp.array(np.concatenate(self.predict(X)))
        rng_key, subkey = jax.random.split(key)
        theta = cond_theta(
            z,
            doc_labels,
            self.n_components,
            n_docs=len(jnp.unique(doc_labels)),
            alpha=self.alpha,
        ).sample(subkey)
        for key in tqdm(keys, desc="Sampling..."):
            z, theta = jax.block_until_ready(_step(z, theta, key))
        return np.array(theta)
