# Lab #8 — AI Output Quality Investigation

> Before submitting: replace every **[TODO]**. The results table in Section 3 must contain the numbers from the **successful GitHub Actions run**. They should match the local run below closely (same seed), but always copy them from the run Summary.

## 1. Team and evaluation goal

| Field | Details |
|---|---|
| Team / student(s) and GitHub handle(s) | [TODO Full name] — [@MeriemBchini](https://github.com/MeriemBchini) (individual) |
| Fork / `semester-investigation` branch | https://github.com/MeriemBchini/recommenders/tree/semester-investigation |
| Evaluated system, source component link | TensorFlow Recommenders (TFRS) v0.7.7. Component: the retrieval task [`tensorflow_recommenders/tasks/retrieval.py`](https://github.com/MeriemBchini/recommenders/blob/semester-investigation/tensorflow_recommenders/tasks/retrieval.py), its top-K metric [`metrics/factorized_top_k.py`](https://github.com/MeriemBchini/recommenders/blob/semester-investigation/tensorflow_recommenders/metrics/factorized_top_k.py), and the model base class [`models/base.py`](https://github.com/MeriemBchini/recommenders/blob/semester-investigation/tensorflow_recommenders/models/base.py), used to train a two-tower movie-retrieval model |
| Source revision (commit SHA) | [TODO SHA of the successful run's commit] |
| Stakeholder concern | Maya (AI quality lead): the Lab 7 checks are green, but they only prove the top-K retrieval *runs* on toy data. Before approving the feature she needs to know whether a *learned* retrieval model actually puts the movies users really watch near the top, and whether a reasonable alternative setting would be better. Retrieval matters because a movie missed at this stage can never be recommended. |
| GQM goal | Analyze **the TFRS two-tower retrieval model** for the purpose of **evaluation**, with respect to **top-K retrieval accuracy on held-out user–movie interactions**, from the viewpoint of **the AI quality lead (Maya)**, in the context of **MovieLens 100K on a GitHub-hosted Ubuntu 24.04 CPU runner, using the fork's code**. |

| ID | Focused question | Metric(s) and why appropriate |
|---|---|---|
| **Q1** | How often does the trained model (tutorial setting, embedding 32) place the movie a user actually watched in its top 10 / top 100 of all movies? | **Top-10 categorical accuracy** (primary) and Top-100 (complementary), computed with TFRS `FactorizedTopK` on the test set. This is the share of held-out (user, movie) pairs whose true movie is ranked in the top K out of all 1,664 candidates. **Higher is better.** It directly measures whether retrieval finds what users really watched. Comparing with chance (K/1,664) shows whether the model learned anything. |
| **Q2** | Does a larger embedding dimension (64 instead of 32) give better retrieval quality on the same test set? | The same Top-K accuracies for both settings, **on test vs train**. The test value answers "is it better?". The train–test gap shows overfitting (the tutorial warns that larger dimensions may overfit). |

## 2. Evaluation data and procedure

| Item | Your investigation |
|---|---|
| Dataset and official source link | MovieLens 100K, GroupLens Research, University of Minnesota: https://grouplens.org/datasets/movielens/100k/ (Harper & Konstan, *ACM TiiS* 2015). Loaded with TensorFlow Datasets `movielens/100k-ratings` and `movielens/100k-movies`. Downloaded at run time, not committed. Procedure follows the official TFRS tutorial: https://www.tensorflow.org/recommenders/examples/basic_retrieval |
| Reference outcome / ground truth and its limitations | Real (user, movie) rating events: a test pair means "this user actually watched and rated this movie" (implicit feedback, as in the tutorial). **Limitations:** (1) the rating value is ignored, so a movie rated 1★ also counts as a positive; (2) unwatched movies are treated as negatives although the user might like them, so accuracy underestimates usefulness; (3) movies the user already watched in training are *not* excluded and can crowd test movies out of the top K. |
| Size evaluated (users/items, ratings, queries or images) | 100,000 ratings, 943 users, 1,664 candidate movie titles (1,682 movie IDs; a few titles are shared and are merged by the tutorial's title-based vocabulary). **Test set: 20,000 (user, movie) pairs**; training set: 80,000. |
| Train/validation/test split or held-out selection; leakage safeguards | Random 80/20 split as in the tutorial: `shuffle(100_000, seed=42, reshuffle_each_iteration=False)`, then `take(80_000)` / `skip(80_000).take(20_000)`. The fixed seed and `reshuffle_each_iteration=False` keep the two sets disjoint and identical for both configurations. Metrics are switched off during training and computed in evaluation only. **Remaining risk:** the split is random, not by time, so the model may learn from ratings made *after* some test ratings. |
| Model/weights, software version, metric settings (e.g., K, thresholds, label mapping) | Two-tower model trained from scratch (no pretrained weights): user-ID tower and movie-title tower (`StringLookup` + `Embedding`), `tfrs.tasks.Retrieval` loss with in-batch negatives, Adagrad lr 0.1, batch 8192, 3 epochs, seed 42. Python 3.11, tensorflow-cpu 2.15.1, tensorflow-datasets 4.9.4, TFRS v0.7.7 installed from the fork with `pip install -e . --no-deps`. Metric: `tfrs.metrics.FactorizedTopK` over all movie embeddings, K = 1, 5, 10, 50, 100. **Denominator: the 20,000 test pairs.** |
| Baseline and comparison configuration (or justified alternative analysis) | **Baseline:** the tutorial setting, embedding dimension 32. **Comparison:** embedding dimension 64, with everything else identical (same split, seed, epochs, optimizer, candidates and metric). **Reference point:** random ranking gives Top-K ≈ K/1,664 (Top-10 ≈ 0.006, Top-100 ≈ 0.060). |

## 3. GitHub execution and measured results

**Evaluation script/source URL:** https://github.com/MeriemBchini/recommenders/blob/semester-investigation/lab8/eval_retrieval.py (workflow: https://github.com/MeriemBchini/recommenders/blob/semester-investigation/.github/workflows/lab8.yml)
**GitHub Actions run URL(s):** successful run: [TODO]. First, failed run (see below): https://github.com/MeriemBchini/recommenders/actions/runs/47115992836
**Runner / runtime / relevant versions:** `ubuntu-24.04` GitHub-hosted CPU runner, Python 3.11, tensorflow-cpu 2.15.1, tensorflow-datasets 4.9.4, tensorflow-metadata 1.15.0, protobuf 4.25.x, TFRS v0.7.7 (editable install of the fork; the log prints the TFRS file path inside the checkout)
**Result artifact or report URL (if available):** `lab8-results` artifact of run [TODO] (results.md, results.json). The numbers are copied below because artifacts expire.

**Full results** [TODO replace with the GitHub run's table; the values below are from the identical local run on Windows, TF 2.15.1, seed 42]:

| Embedding dim | Set | Top-1 | Top-5 | Top-10 | Top-50 | Top-100 |
|---|---|---|---|---|---|---|
| 32 | train | 0.0056 | 0.0336 | 0.0635 | 0.2278 | 0.3628 |
| 32 | **test** | 0.0014 | 0.0095 | **0.0216** | 0.1247 | **0.2394** |
| 64 | train | 0.0068 | 0.0411 | 0.0773 | 0.2630 | 0.4060 |
| 64 | **test** | 0.0003 | 0.0047 | **0.0122** | 0.1019 | **0.2134** |

| Evaluation | Cases evaluated | Primary metric (name, value, units) | Complementary metric / observation |
|---|---:|---|---|
| Baseline (dim 32, tutorial setting) | 20,000 test pairs | Top-10 accuracy = **0.0216** (≈ 432 pairs; 3.6× chance, 0.006) | Top-100 = 0.2394 (4× chance, 0.060). Train Top-100 = 0.3628 |
| Comparison (dim 64) | 20,000 test pairs (same) | Top-10 accuracy = **0.0122** (≈ 244 pairs) | Top-100 = 0.2134. Train Top-100 = 0.4060 (higher than dim 32) |

**One meaningful difference or observed failure:**
- **Difference:** dim 64 scores **higher on training data** at every K (Top-100 0.406 vs 0.363) but **lower on test data** at every K (Top-10 0.012 vs 0.022). The train–test gap grows from 0.12 to 0.19 at Top-100. The larger model memorises the training interactions and generalises worse, which is overfitting.
- **Execution issue:** the first Actions run failed after 46 s (run 47115992836) in the evaluation step, because the workflow pushed was an older version without the dependency pin. `tensorflow-datasets` 4.9.4 pulled the newest `tensorflow-metadata`, which needs protobuf ≥ 5 (`ImportError: cannot import name 'runtime_version' from 'google.protobuf'`), while TF 2.15.1 requires protobuf < 5. The same error happened locally. Fixed by pinning `tensorflow-metadata==1.15.0` and `protobuf>=4.25.2,<5`. TF 2.15 itself is pinned because newer TF uses Keras 3, which TFRS v0.7.7 rejects.

## 4. Interpretation and engineering decision

**Answer to Q1 (supported by your numbers):** The tutorial model (dim 32) puts the watched movie in its top 10 for **2.2%** of the 20,000 test pairs and in its top 100 for **23.9%**. That is about 3.6–4× better than random ranking, so the model clearly learned user preferences from the data. In absolute terms, retrieval quality is still low: for about 76% of test pairs the true movie is not even in the top 100 of 1,664. As a first-stage retriever feeding a ranking stage, it would need to return many more than 10 candidates.

**Answer to Q2 (supported by your comparison or alternative evidence):** No, the larger embedding is **worse**. On the same test pairs, dim 64 reaches Top-10 = 0.0122 vs 0.0216 (−44%) and Top-100 = 0.2134 vs 0.2394, although it is *better* on the training set. The gain on training data plus the loss on test data shows overfitting, which the tutorial warns about. A higher training metric does not mean better quality for users.

**Main limitation / validity concern:**
- Each configuration was trained **once (seed 42)**, so part of the difference could be training randomness. The gap (≈ 432 vs 244 hits on the same 20,000 pairs, and consistent at every K) makes a pure-chance explanation unlikely, but variance across seeds was not measured.
- The tutorial protocol is also pessimistic: a random rather than time-based split, already-watched movies not excluded, and every watched movie counted as relevant regardless of rating.
- So the numbers support a **relative** conclusion (32 > 64 in this setup), not a claim about real-world accuracy.

**Engineering decision and next useful investigation:** **Keep embedding dimension 32**: it gives better test quality at lower cost. Do **not** increase capacity without regularisation. Next steps:
1. Repeat both settings with 3–5 seeds to confirm the difference.
2. Evaluate with already-watched movies excluded and a time-based split, for a more realistic score.
3. Try regularisation or adding movie features (genres) before larger embeddings.

## 5. Final GitHub evidence and contributions

| Item | Link / contribution |
|---|---|
| Final `LAB8_ANALYSIS.md` URL | https://github.com/MeriemBchini/recommenders/blob/semester-investigation/LAB8_ANALYSIS.md |
| Pull request URL | [TODO] |
| Merged-commit URL | [TODO] |
| Student 1 — meaningful contribution and commit link(s) | Meriem Bchini: evaluation script and workflow ([b8e382a](https://github.com/MeriemBchini/recommenders/commit/b8e382ae46fa46752d3add02e96b8650922079d9)), CI dependency fix ([TODO commit link]), analysis record ([TODO commit link]) |
| Student 2 — meaningful contribution and commit link(s), if applicable | N/A (individual work) |
| LLM assistance used (if any), and how its output was checked | Claude (Anthropic) helped adapt the official TFRS retrieval tutorial into an evaluation script and GitHub workflow, diagnose the protobuf/tensorflow-metadata conflict, and draft this record. 