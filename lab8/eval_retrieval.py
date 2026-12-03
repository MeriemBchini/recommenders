"""Lab 8 - Quality evaluation of the TFRS retrieval model (follows the official TFRS
"Recommending movies: retrieval" tutorial: https://www.tensorflow.org/recommenders/examples/basic_retrieval).

Same as the tutorial: MovieLens 100K, random 80/20 split (seed 42), user_id + movie_title,
two-tower model, tfrs.tasks.Retrieval, FactorizedTopK metric, Adagrad lr 0.1, batch 8192, 3 epochs.

Added for Lab 8 (the controlled comparison): the same model is trained twice, with
embedding_dimension = 32 (tutorial value) and 64, and evaluated on the SAME test set.
The results are written to lab8/results/results.md and results.json.

Run:  python lab8/eval_retrieval.py
"""
import json
import os
import subprocess
from typing import Dict, Text

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_recommenders as tfrs

OUT_DIR = "lab8/results"
DIMENSIONS = [32, 64]   # 32 = tutorial setting, 64 = alternative setting
EPOCHS = 3
SEED = 42

# ----------------------------------------------------------------- Preparing the dataset
ratings = tfds.load("movielens/100k-ratings", split="train")
movies = tfds.load("movielens/100k-movies", split="train")

ratings = ratings.map(lambda x: {
    "movie_title": x["movie_title"],
    "user_id": x["user_id"],
})
movies = movies.map(lambda x: x["movie_title"])

tf.random.set_seed(SEED)
shuffled = ratings.shuffle(100_000, seed=SEED, reshuffle_each_iteration=False)
train = shuffled.take(80_000)
test = shuffled.skip(80_000).take(20_000)

movie_titles = movies.batch(1_000)
user_ids = ratings.batch(1_000_000).map(lambda x: x["user_id"])
unique_movie_titles = np.unique(np.concatenate(list(movie_titles)))
unique_user_ids = np.unique(np.concatenate(list(user_ids)))


# ----------------------------------------------------------------- The full model
class MovielensModel(tfrs.Model):

  def __init__(self, embedding_dimension):
    super().__init__()
    # Query tower
    self.user_model = tf.keras.Sequential([
        tf.keras.layers.StringLookup(vocabulary=unique_user_ids, mask_token=None),
        tf.keras.layers.Embedding(len(unique_user_ids) + 1, embedding_dimension)
    ])
    # Candidate tower
    self.movie_model = tf.keras.Sequential([
        tf.keras.layers.StringLookup(vocabulary=unique_movie_titles, mask_token=None),
        tf.keras.layers.Embedding(len(unique_movie_titles) + 1, embedding_dimension)
    ])
    # Metrics + loss
    metrics = tfrs.metrics.FactorizedTopK(
        candidates=movies.batch(128).map(self.movie_model)
    )
    self.task = tfrs.tasks.Retrieval(metrics=metrics)

  def compute_loss(self, features: Dict[Text, tf.Tensor], training=False) -> tf.Tensor:
    user_embeddings = self.user_model(features["user_id"])
    positive_movie_embeddings = self.movie_model(features["movie_title"])
    # The tutorial advises turning metrics off during training (slow); they are still
    # computed during evaluation.
    return self.task(user_embeddings, positive_movie_embeddings,
                     compute_metrics=not training)


# ----------------------------------------------------------------- Fitting and evaluating
def run(embedding_dimension):
  tf.keras.utils.set_random_seed(SEED)
  model = MovielensModel(embedding_dimension)
  model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.1))

  cached_train = train.shuffle(100_000, seed=SEED).batch(8192).cache()
  cached_test = test.batch(4096).cache()

  model.fit(cached_train, epochs=EPOCHS, verbose=2)
  train_result = model.evaluate(cached_train, return_dict=True, verbose=0)
  test_result = model.evaluate(cached_test, return_dict=True, verbose=0)

  # Small example output (as in the tutorial's "Making predictions" section)
  index = tfrs.layers.factorized_top_k.BruteForce(model.user_model)
  index.index_from_dataset(
      tf.data.Dataset.zip((movies.batch(100), movies.batch(100).map(model.movie_model))))
  _, titles = index(tf.constant(["42"]))
  example = [t.decode() for t in titles[0, :3].numpy()]
  return train_result, test_result, example


def main():
  os.makedirs(OUT_DIR, exist_ok=True)
  commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip() or "unknown"
  print("Commit:", commit)
  print("TFRS loaded from:", tfrs.__file__)
  print("TF:", tf.__version__, "| TFRS:", tfrs.__version__)
  print(f"Train examples: 80000 | Test examples: 20000 | "
        f"Users: {len(unique_user_ids)} | Movies: {len(unique_movie_titles)}")

  ks = [1, 5, 10, 50, 100]
  results = {}
  for dim in DIMENSIONS:
    print(f"\n===== embedding_dimension = {dim} =====")
    tr, te, example = run(dim)
    results[dim] = {"train": tr, "test": te, "example_user_42_top3": example}
    print("TEST:", {k: round(v, 4) for k, v in te.items()})
    print("Example recommendations for user 42:", example)

  key = lambda k: f"factorized_top_k/top_{k}_categorical_accuracy"
  lines = [
      "## Lab 8 results (TFRS retrieval tutorial setup)", "",
      f"Commit `{commit}` · TF {tf.__version__} · TFRS {tfrs.__version__} "
      f"from `{tfrs.__file__}`", "",
      "Data: MovieLens 100K, random 80/20 split (seed 42): 80,000 train / 20,000 test ratings, "
      f"{len(unique_user_ids)} users, {len(unique_movie_titles)} candidate movies. "
      f"Epochs {EPOCHS}, batch 8192, Adagrad lr 0.1.", "",
      "Metric: top-K categorical accuracy = share of test (user, movie) pairs whose true movie "
      "is in the model's top K out of all movies.", "",
      "| Embedding dim | Set | " + " | ".join(f"Top-{k}" for k in ks) + " | Loss |",
      "|---|---|" + "---|" * len(ks) + "---|",
  ]
  for dim, r in results.items():
    for split in ["train", "test"]:
      d = r[split]
      lines.append(f"| {dim} | {split} | " +
                   " | ".join(f"{d[key(k)]:.4f}" for k in ks) +
                   f" | {d['loss']:.1f} |")
  lines += ["", "Example top-3 for user 42: " +
            "; ".join(f"dim {d}: {r['example_user_42_top3']}" for d, r in results.items())]
  md = "\n".join(lines) + "\n"

  with open(os.path.join(OUT_DIR, "results.md"), "w") as f:
    f.write(md)
  with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
    json.dump({"commit": commit, "results": {str(k): v for k, v in results.items()}},
              f, indent=2, default=float)
  print("\n" + md)


if __name__ == "__main__":
  main()