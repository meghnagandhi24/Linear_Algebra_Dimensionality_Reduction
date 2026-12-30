# Linear Algebra & Dimensionality Reduction

**Meghana Gandhi | AI Architecture · AI Engineering**

Mathematical foundations, computational optimisation and applied AI research.

How can mathematical transformations reduce dimensionality while preserving meaningful information, improving numerical reliability and supporting downstream AI engineering decisions? This project progresses from IIT Delhi AI/ML for Industry coursework (Milestones 01–03) to four independent experimental investigations beyond the programme (Milestone 04).

## Selected Independent Research Findings

| Research investigation | Recorded outcome |
| --- | --- |
| [Computational Efficiency](#a-pca--svd--computational-efficiency) | **18.4×** randomised SVD fit speedup versus covariance PCA on the tested wide matrix |
| [Image Denoising](#b-pca-based-image-denoising) | **53.99%** lower reconstruction MSE versus noisy MNIST input |
| [RAG Embedding Optimisation](#c-embedding-dimensionality-optimisation-for-rag-systems) | **384 → 128** dimensions; mean precision and recall preserved |
| [Nonlinear Dimensionality Reduction](#d-comparative-analysis-of-pca--kernel-pca) | **75.5% → 99%** two-moons test classification accuracy using Kernel PCA instead of PCA |

[Explore Independent Research — Milestone 04](#milestone-04--independent-research--experimental-analysis)

## Milestones 01–03 — Mathematical Foundations

<details>
<summary><strong>Milestone 01 — Computational Exploration of Linear Algebra</strong></summary>

Vector operations, projection, linear independence, matrix rank, vector spaces and orthogonality were implemented and visualised with Python.

| Mathematical concept | Formula |
| --- | --- |
| Orthogonal projection onto nonzero vector $w$ | $\operatorname{proj}_w(v)=\frac{v^Tw}{w^Tw}w$ |
| Orthogonality | $v^Tw=0$ |
| Linear dependence | $\sum_i a_i v_i=0$ with some $a_i\ne0$ |

Recorded results: projection of (1,2) onto (3,4) is (1.32,1.76); introducing a dependent column reduces matrix rank from 4 to 3.

</details>

<details>
<summary><strong>Milestone 02 — Mathematical Implementation of PCA & SVD</strong></summary>

Implemented centring, covariance eigendecomposition, principal directions and inverse projection using NumPy. In a separate illustrative example, covariance-based PCA and SVD reconstruction agreed to a maximum absolute difference of approximately 1.41 × 10⁻¹⁵.

| Mathematical concept | Formula |
| --- | --- |
| Centred data | $X_c=X-\mathbf{1}\mu^T$ |
| Sample feature covariance | $C=\frac{X_c^TX_c}{n-1}$ |
| Singular value decomposition | $X_c=U\Sigma V^T$ |
| PCA coordinates | $Z=X_cW_k$ |
| Reconstruction | $\widehat X=ZW_k^T+\mathbf{1}\mu^T$ |

Here $n$ is the number of observations, $\mu$ is the training feature mean and $W_k$ contains the leading $k$ orthonormal principal directions.

</details>

<details>
<summary><strong>Milestone 03 — Applied Dimensionality Reduction & Data Reconstruction</strong></summary>

| Dataset | Recorded coursework outcome |
| --- | --- |
| Wine | 13 → 2 features; 55.41% variance retained |
| MNIST | 784 → 500 components; qualitative image reconstruction |

The Wine visualisation illustrates class structure, not classification accuracy. MNIST reconstruction illustrates compression; component count is not explained variance. Earlier alternative reconstruction calculations were not treated as equivalent when centring and inverse transformation differed.

</details>

## Milestone 04 — Independent Research & Experimental Analysis

### A. PCA & SVD — Computational Efficiency

**Objective:** Compare covariance eigendecomposition and SVD for mathematical equivalence, numerical stability and computational efficiency across matrix geometries.

**Inputs & assumptions**

| Parameter | Experimental setting |
| --- | --- |
| Equivalence data | 1,000 × 20 synthetic matrix; five latent directions and additive noise |
| Conditioning sweep | 1,000 × 20 matrices with prescribed condition numbers 10²–10¹² |
| Runtime matrices | Tall 10,000 × 50; square 500 × 500; wide 300 × 2,000 |
| Benchmark | 20 latent directions, 20 retained components; single-threaded median fit time |

**Design rationale:** Synthetic data isolate the effects of conditioning and matrix shape; direct SVD does not require covariance formation.

| Mathematical concept | Formula |
| --- | --- |
| Eigenvalues from singular values | $\lambda_i=\sigma_i^2/(n-1)$ |
| Condition number | $\kappa_2(X_c)=\sigma_{\max}/\sigma_{\min}$ |
| Covariance conditioning | $\kappa_2(C)=\kappa_2(X_c)^2$ |
| Optimal rank-$k$ approximation error | $\lVert X_c-X_{c,k}\rVert_F^2=\sum_{i>k}\sigma_i^2$ |

The conditioning identity assumes full column rank, or refers to the nonzero spectrum for rank-deficient data. $\sigma_i$ are ordered singular values.

**Expected outcome:** The principal subspaces agree in exact arithmetic, but covariance formation can amplify numerical error. Relative speed is an empirical question.

**Recorded output:**

- Five components retained **99.85%** of variance; reconstructions agreed within approximately 2 × 10⁻¹⁴ maximum absolute difference.
- At data condition number 10⁸, the individual example recorded maximum relative eigenvalue error of **22.12%** for covariance PCA versus **3.53 × 10⁻⁸%** for direct SVD. The separate plotted sweep uses a different eigensolver.

[![Condition-number sweep](docs/images/p10-stability.png)](docs/images/p10-stability.png)

| Matrix shape | Covariance PCA | Direct SVD | Randomised SVD | Incremental PCA |
| --- | ---: | ---: | ---: | ---: |
| 10,000 × 50 | **4.75 ms** | 52.86 ms | 111.11 ms | 164.32 ms |
| 500 × 500 | 87.24 ms | 141.20 ms | **16.81 ms** | 73.01 ms |
| 300 × 2,000 | 2,441.37 ms | 302.90 ms | **132.62 ms** | 460.37 ms |

[![Wide matrix benchmark](docs/images/p10-speed-wide.png)](docs/images/p10-speed-wide.png)

**Theory versus experiment:** Equivalence and degradation of covariance accuracy under ill-conditioning were supported. Covariance PCA was fastest for the tested tall matrix; randomised SVD was fastest for the square and wide matrices. The wide matrix fit was approximately **18.4× faster** than covariance PCA, with comparable reconstruction error.

**Engineering implications:** Algorithm selection should account for conditioning, shape and component count. The timings are specific to synthetic low-rank data and one execution environment; peak memory and out-of-core execution were not benchmarked.

<details>
<summary><strong>View Python implementation — Randomised SVD</strong></summary>

```python
from sklearn.utils.extmath import randomized_svd

def randomized_svd_pca(X, k):
    mean_vector = X.mean(axis=0)
    X_centered = X - mean_vector
    U, singular_values, Vt = randomized_svd(
        X_centered,
        n_components=k,
        n_oversamples=10,
        n_iter=5,
        random_state=42
    )
    components = Vt.T
    return mean_vector, components
```

</details>

### B. PCA-based Image Denoising

**Objective:** Determine whether PCA suppresses image noise while preserving meaningful digit structure and quantify the reconstruction/compression trade-off.

**Inputs & assumptions**

| Parameter | Experimental setting |
| --- | --- |
| Training data | 5,000 clean MNIST images |
| Held-out test data | 500 images; 28 × 28 pixels (784 features) |
| Corruption | Gaussian noise, standard deviation 0.20; clipped to [0,1] |
| Components tested | 10, 25, 50, 100, 200 |
| Reference | Clean held-out images; noisy input as baseline |

**Design rationale:** Fit PCA only on clean training digits; corrupt the held-out images and use the same training mean and basis for reconstruction.

| Mathematical concept | Formula |
| --- | --- |
| Noise model | $\widetilde{x}=\operatorname{clip}(x+\epsilon,0,1),\quad\epsilon\sim\mathcal{N}(0,0.2^2I)$ |
| PCA reconstruction | $\widehat{x}=\mu+W_kW_k^T(\widetilde{x}-\mu)$ |
| Mean squared error | $\mathrm{MSE}=\frac{1}{N}\sum_{i=1}^N(x_i-\widehat{x}_i)^2$ |
| Peak signal-to-noise ratio | $\mathrm{PSNR}=10\log_{10}(1/\mathrm{MSE})$ |

MSE is measured against clean reference pixels; PSNR uses peak intensity 1. Reconstruction is clipped to the valid pixel range after projection.

**Expected outcome:** Dominant clean-image directions may suppress noise; excessive compression may remove useful signal.

**Recorded output:**

| Representation | PSNR |
| --- | ---: |
| Noisy input | 16.74 dB |
| 100 components | 19.78 dB |
| 200 components | **20.11 dB** |

At 200 components, MSE decreased **53.99%** relative to the noisy input. At 100 components, the representation used 87.24% fewer dimensions than the original 784.

[![Clean, noisy and reconstructed MNIST digits across component counts](docs/images/p10-denoise.png)](docs/images/p10-denoise.png)

[![PSNR by retained component count](docs/images/p10-denoise-psnr.png)](docs/images/p10-denoise-psnr.png)

**Theory versus experiment:** Denoising improved with a suitable component count, whereas 10 and 25 components performed worse than the noisy baseline. The hypothesis was supported conditionally, not universally.

**Engineering implications:** Choose representation size using reconstruction quality and cost; 200 components was the best tested setting, not a global optimum.

<details>
<summary><strong>View Python implementation — Projection and reconstruction</strong></summary>

```python
for k in component_counts:
    W = pca.components_[:k].T
    Z = X_noisy_centered @ W
    X_reconstructed = Z @ W.T + pca.mean_
    X_reconstructed = np.clip(X_reconstructed, 0, 1)
    reconstructed_images[k] = X_reconstructed
    mse = calculate_mse(X_test, X_reconstructed)
    psnr = calculate_psnr(mse)
```

</details>

### C. Embedding Dimensionality Optimisation for RAG Systems

Independent extension of the text retrieval component of [Multimodal RAG & Agentic Food Recommendation System](https://github.com/meghnagandhi24/Restaurant_Recommender_Public_Showcase).

**Objective:** Assess whether PCA can compress semantic embeddings while preserving retrieval quality, accounting for vector storage, PCA overhead and query-time computation.

**Inputs & assumptions**

| Parameter | Experimental setting |
| --- | --- |
| Corpus | 209 restaurant documents; all-MiniLM-L6-v2 embeddings |
| Original vectors | 209 × 384, float32 |
| Evaluation | 10 cuisine/location queries; exact cosine top-5 retrieval |
| Reduced dimensions | 128, 64, 32, 16 |
| Method | PCA fitted on document corpus; shared query/document transform, L2 normalisation; metadata-derived relevance |

**Design rationale:** Isolate text embedding compression using the original retrieval corpus; include the stored PCA basis and mean and total measured retrieval time.

```mermaid
flowchart LR
    A["384-d text embeddings"] --> B["Fitted PCA basis"]
    B --> C["Reduced vectors"]
    C --> D["L2 normalisation"]
    D --> E["Cosine top-5"]
    classDef default fill:#FFFFFF,stroke:#075B47,color:#142B25,stroke-width:3px;
    linkStyle default stroke:#23775F,stroke-width:2.5px;
```

| Mathematical concept | Formula |
| --- | --- |
| Embedding projection | $z(e)=W_k^T(e-\mu)$ |
| Cosine similarity | $s(q,d)=\frac{q^Td}{\lVert q\rVert_2\lVert d\rVert_2}$ |
| Precision@5 | $\frac{\lvert R\cap T_5\rvert}{5}$ |
| Recall@5 | $\frac{\lvert R\cap T_5\rvert}{\lvert R\rvert}$ |
| Net float32 array storage | $4(nk+dk+d)$ bytes |

$R$ is the relevant document set and $T_5$ is the retrieved set. In the storage formula $n=209$, $d=384$ and $k$ is the reduced dimension; it includes vectors, basis and mean. Baseline storage is $4nd$ bytes.

**Expected outcome:** Moderate compression may preserve mean retrieval quality, though ranking differences and fixed projection overhead may offset savings.

**Recorded output:**

| Dimensions | Mean Precision@5 | Mean Recall@5 | Net array storage reduction |
| ---: | ---: | ---: | ---: |
| 384 | 78% | 59.39% | 0% |
| **128** | **78%** | **59.39%** | 4.94% |
| 64 | 76% | 58.28% | 52.23% |
| 32 | 74% | 57.69% | 75.88% |
| 16 | 68% | 55.33% | 87.70% |

[![Retrieval quality and top-five overlap](docs/images/p10-rag-quality.png)](docs/images/p10-rag-quality.png)

| Storage including PCA overhead | Retrieval latency |
| :---: | :---: |
| [![Embedding array storage](docs/images/p10-rag-storage.png)](docs/images/p10-rag-storage.png) | [![Measured search-only and total retrieval time](docs/images/p10-rag-latency.png)](docs/images/p10-rag-latency.png) |

**Theory versus experiment:** At 128 dimensions, mean precision and recall were preserved, but average top-five overlap was 88%, not identical retrieval. Despite 66.67% dimensionality reduction, net storage fell only 4.94% because of PCA overhead. At 64 dimensions, search-only latency fell 26.96%, but total measured retrieval latency increased.

**Engineering implications:** Compression selection depends on corpus size, storage overhead and quality tolerance. These are exact-search microbenchmarks, not production vector database or end-to-end RAG benchmarks; relevance labels are metadata proxies. Image embedding compression and multimodal fusion were not evaluated.

<details>
<summary><strong>View Python implementation — Shared PCA projection</strong></summary>

```python
for k in component_counts:
    W = pca.components_[:k].T
    X_reduced = (X - pca.mean_) @ W
    Q_reduced = (query_embeddings - pca.mean_) @ W
    X_reduced = normalize(X_reduced, norm="l2", axis=1)
    Q_reduced = normalize(Q_reduced, norm="l2", axis=1)
    reduced_embeddings[k] = {
        "documents": X_reduced,
        "queries": Q_reduced
    }
```

</details>

### D. Comparative Analysis of PCA & Kernel PCA

**Objective:** Investigate whether nonlinear feature transformation preserves class-relevant structure more effectively than linear PCA when reducing two features to one.

**Inputs & assumptions**

| Parameter | Experimental setting |
| --- | --- |
| Nonlinear datasets | Concentric circles and two moons |
| Linear control | Two Gaussian clusters |
| Samples | 1,000 per dataset; 800 training / 200 test |
| Representation | PCA and RBF Kernel PCA, 2 → 1 component |
| Evaluation | Logistic Regression; five RBF gamma values compared on validation data |

**Design rationale:** Nonlinear data challenge linear projection; Gaussian clusters provide a control where nonlinear complexity may be unnecessary.

| Mathematical concept | Formula |
| --- | --- |
| RBF kernel | $K_{ij}=\exp(-\gamma\lVert x_i-x_j\rVert_2^2)$ |
| Centred Gram matrix | $K_c=HKH$ |
| Centring matrix | $H=I_n-\frac{1}{n}\mathbf{1}\mathbf{1}^T$ |
| Kernel eigenproblem | $K_ca_j=\lambda_ja_j$ |
| Classification accuracy | $\frac{\text{correct predictions}}{\text{total predictions}}$ |

$\gamma$ controls kernel width; $a_j$ is a unit eigenvector with positive eigenvalue. Test kernels are centred using training statistics.

**Expected outcome:** Kernel PCA can reveal nonlinear structure, but one unsupervised component cannot guarantee class separation; linear PCA may be sufficient for the control.

**Recorded output:**

| Dataset | PCA test accuracy | Kernel PCA test accuracy |
| --- | ---: | ---: |
| Two moons | 75.5% | **99%** |
| Concentric circles | 49.5% | 55% |
| Gaussian clusters (control) | 100% | 100% |

| Two moons — projected distributions | Concentric circles — projected distributions |
| :---: | :---: |
| [![Two moons linear and nonlinear representations](docs/images/p10-moons.png)](docs/images/p10-moons.png) | [![Concentric circles linear and nonlinear representations](docs/images/p10-circles.png)](docs/images/p10-circles.png) |

[![Downstream test classification accuracy](docs/images/p10-kernel-comparison.png)](docs/images/p10-kernel-comparison.png)

**Theory versus experiment:** Kernel PCA improved two-moons test accuracy by 23.5 percentage points, but both methods struggled with circles. The Gaussian control reached 100% with either method.

**Engineering implications:** Variance retention alone is insufficient for algorithm selection; task-relevant structure and kernel complexity matter. The circles refinement was exploratory after initial test inspection. Findings are limited to these synthetic datasets, one component and the evaluated classifier.

<details>
<summary><strong>View Python implementation — Validation-selected Kernel PCA</strong></summary>

```python
best_gamma_moons = gamma_df_moons.loc[
    gamma_df_moons["Validation Accuracy (%)"].idxmax(),
    "Gamma"
]
kernel_pca_moons = KernelPCA(
    n_components=1,
    kernel="rbf",
    gamma=best_gamma_moons
)
X_train_kpca_moons = kernel_pca_moons.fit_transform(
    X_train_moons
)
X_test_kpca_moons = kernel_pca_moons.transform(
    X_test_moons
)
```

</details>

## Technology Stack

Python · NumPy · Scikit-learn · Matplotlib · PCA · SVD · Kernel PCA · ChromaDB · Sentence Transformers

## Engineering Conclusion

Representation quality depends on preserving information relevant to the downstream task, not simply retaining more features. Numerical conditioning, reconstruction error, retrieval quality, computational cost and class separability each require different evaluation criteria.

Potential applications include large-scale embedding compression, edge AI, industrial anomaly detection and signal processing. These are prospective uses, not completed experiments.

## About This Repository

Public showcase of IIT Delhi coursework and independent research experiments, with selected mathematical formulations, recorded results, original figures and notebook excerpts. The code excerpts illustrate actual implementation but are not standalone runnable notebooks; supporting definitions and other stages are omitted. Full notebooks and datasets are not distributed.

[LinkedIn](https://linkedin.com/in/meghana-gandhi24) · [GitHub](https://github.com/meghnagandhi24)
