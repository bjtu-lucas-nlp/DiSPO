# Method-to-code map

## Scores and preference learning

For a prompt `x`, the slate `S(x)` contains the chosen item and every real displayed candidate. Let `s_theta(x,y)` be the sum of response-token log probabilities, including terminal EOS. It is not divided by response length.

The base preference reward is `r_theta = beta * (s_theta - s_ref)`, with a frozen SFT reference. Softmax-DPO minimizes the negative log softmax of the chosen reward against K frozen negative rewards. With K=1 this reduces to the pairwise DPO loss.

- [Base loss](../dehallucination_sdpo/losses.py): `sdpo_loss`.
- [Shared sequence scorer](../dehallucination_sdpo/scoring.py).
- [Baseline training](../scripts/train.py) and [baseline trainer](../dehallucination_sdpo/trainer.py).

## Three support-aware components

**LPR.** Use raw policy scores, not reference-relative rewards:

```text
L_LPR = -log softmax(s_theta / tau)[chosen], over all real slate items.
```

This directly supervises conditional candidate ordering but remains invariant to a common score shift.

**Dual Mass.** For distinct canonical EOS-terminated item sequences:

```text
Z_S = sum_{y in S(x)} exp(s_theta(x,y))
L_mass = -log Z_S
constraint: E_train[L_mass] <= epsilon
mu <- clip(mu + dual_lr * (mean_batch(L_mass) - epsilon), 0, dual_max)
```

The budget `epsilon` is calibrated from the frozen SFT model on validation prompts. The implementation aggregates the residual across the effective training batch and updates the multiplier once per completed optimizer step, not independently per microbatch. Held-out feasibility is measured, not guaranteed by the update.

**Prefix support.** Roll out the current policy without differentiating through the sampled tokens. At each selected still-valid prefix `p`, differentiably rescore the original policy and compute the total probability `m_theta(p)` of trie-allowed next tokens; minimize `-log m_theta(p)`. The default trajectory-sum reduction includes alive prefixes through the boundary at which an invalid continuation can be selected.

The combined per-example objective has the form:

```text
L = L_SDPO + lambda_rank * L_LPR + lambda_support * L_prefix
    + mu * (L_mass - epsilon)
```

- [Sequence objectives and dual projection](../dehallucination_sdpo/losses_v2.py).
- [v2 trainer and optimizer-step state](../dehallucination_sdpo/trainer_v2.py).
- [Inherited on-policy prefix implementation](../dehallucination_sdpo/trainer.py).
- [Catalog trie and alive-prefix states](../dehallucination_sdpo/trie.py).
- [Full-slate data and masked padding](../dehallucination_sdpo/data_v2.py), [collator](../dehallucination_sdpo/collator_v2.py).
- [Calibration](../scripts/calibrate_slate_mass.py) and [v2 entry point](../scripts/train_v2.py).

## Risk interpretation and evaluation

Under full-policy ancestral sampling, `1 - Z_S` is the probability of not producing one of the canonical complete slate sequences. Since the slate is a subset of the catalog, this is an upper bound on outside-catalog sequence probability, not the same event. For a finite evaluation horizon, unfinished prefixes and decoded-string aliases must be handled explicitly.

The expected alive-prefix support loss upper-bounds finite-horizon first-exit probability under the corresponding full-policy ancestral distribution. This interprets the statistic; it is not a convergence guarantee for detached, nucleus-sampled training rollouts. An unfinished still-valid prefix at the horizon is not a first exit.

- [Unified evaluation](../inference.py).
- [Canonical sequence-mass versus empirical sampling check](../scripts/validate_slate_mass_sampling.py).
- [Numerical objective tests](../tests/test_v2_objectives.py), [dual-state tests](../tests/test_v2_trainer_state.py), and [trie tests](../tests/test_trie.py).

Keep catalog scope, split, decoding parameters, frozen initialization, and model-selection rules explicit when comparing experiments. Neither the source release nor the framework image asserts results for experiments that have not been evaluated.
