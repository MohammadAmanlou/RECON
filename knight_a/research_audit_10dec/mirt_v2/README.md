# Six-dimensional Q-constrained MIRT baseline

A logistic 2PL with six continuous independent standard-normal latent traits, approximated by 729 tensor Gauss-Hermite nodes. Q-masked positive discrimination parameters and item-specific intercepts learned by penalized marginal-likelihood EM from 24,000 observed development responses. Binary mastery is mapped from each trait using a supervised logistic mapping fitted to development truth (Brier objective). Acquisition is information gain about the latent trait vector, not joint binary mastery. This differs in capacity, prior and target from the CDMs. The comparison is not an unrestricted or optimally calibrated MIRT benchmark.

## Run

Python with NumPy and SciPy (see parent requirements_v2.txt). Use a new directory:

```bash
python -m unittest -v test_mirt
python mirt.py tune --out new_run
python mirt.py fresh --out new_run
```

The actual run used Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, single OpenBLAS thread requested. Five tests passed. Protocol committed before fitting; actual fitted manifest committed at 4f380b536249b958d6cd6575cce97b86bd4621b2 before evaluating new seeds. The fit hashes its code and dependency data. Do not overwrite or retune on evaluated worlds.

## Fit diagnostics

Penalized log likelihood increased from -16307.6447 to -16185.4371 over 30 iterations. Reached iteration cap, **not demonstrated converged**. Two M-step optimizer status warnings (iteration 7/item 19, iteration 13/item 10); both accepted only after checking non-increasing conditional loss, and the full penalized objective remained monotone. All six mapping slopes hit the predeclared upper bound 5; no retuning. These warnings constrain interpretation. Three-point quadrature is coarse and the independent latent prior cannot directly model prerequisite dependence.

## Fresh results

60 independent new world seeds (20 each regime), 100 learners/world, five methods, 300 world-method rows. Equal eight-item budget and family exclusions, shared potential answers, paired world bootstrap. Batched numerical near-ties can differ from the original scalar implementation.

| Method | Matched Hamming | Noisy Hamming | Mismatch Hamming |
|---|---:|---:|---:|
| Pairwise IG | .15392 | .22583 | .22325 |
| Hyperedge IG | .15167 | .22417 | .21733 |
| Compensatory IG | .15967 | .23250 | .21275 |
| Static BKT-style | .15017 | .21692 | .21558 |
| MIRT IG | .24733 | .29642 | .29733 |

Primary mismatch MIRT-minus-Hyperedge +8.00 pp, paired 95% CI [+6.766,+9.192]. The fitted MIRT pipeline performs worse in this synthetic evaluation; this is **not** evidence that MIRT generally fails, nor proof of a hyperedge-specific advantage: the pairwise, BKT-style and compensatory comparators also outperform MIRT descriptively. Plausible contributors include coarse quadrature, independent prior, sparse response histories, synthetic binary-label mapping, distinct acquisition target, and incomplete EM convergence. These causes have not been independently isolated. Keep all outcomes and optimizer diagnostics. A stronger future MIRT study should preregister development-only convergence and quadrature sensitivity, alternative priors and aligned acquisition before fresh evaluation.
