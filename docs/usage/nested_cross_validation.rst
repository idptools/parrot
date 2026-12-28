Repeated nested group cross-validation
======================================

For small datasets, ``parrot-optimize --nested-cv K`` estimates accuracy with
held-out groups, then trains a separate final model on **all input measurements**.
This is opt-in. Ordinary ``parrot-train`` and ``parrot-optimize`` behavior is
unchanged. The existing ``--cv-folds`` alone tunes within the development
partition; nested CV adds outer folds for evaluating the entire selection
procedure.

Example: two related measurements
---------------------------------

.. code-block:: bash

    parrot-optimize conditioned_mlp \
        --input-file paired.tsv --output-network final.pt \
        --split groups --group-file groups.txt \
        --regression --target-names PBS Triton \
        --nested-cv 3 --cv-folds 3 --cv-repeats 3 \
        --trials 20 --epochs 100 --seed 824 --include-figs

``paired.tsv`` has the usual paired-target rows::

    protein1 ACDEFGHIKLMNPQRSTVWY 0.35 0.72
    protein2 ACDEFGHIKLMNPQRSTVWA 0.40 0.75
    protein3 KKKAAADDDEEEFFFGG 0.60 0.83

``groups.txt`` has exactly one group label per input data row, in the same
order (blank/comment lines in either file are excluded)::

    parent1
    parent1
    parent2

Provide a real dataset with enough independent groups for all outer and inner
folds; the three-row illustration is insufficient. Groups should capture
related proteins, parent/variant relationships, technical replicates and any
other dependency that must stay on one side of a held-out evaluation.
Every measurement is retained, including duplicate sequence measurements.
Exact duplicate sequences always stay together, merging conflicting supplied
groups transitively.

``--nested-cv`` specifies the number of outer folds; ``--cv-folds`` specifies
inner folds (default 3 in nested mode). ``--cv-repeats`` defaults to 1; choose
more repeats to examine variation across random group-fold assignments.
``--trials 1`` uses the search's default configuration (and any hyperparameters
you fixed), while still selecting the training duration with inner CV.
Any usual encoding, including PLM embeddings, can be used. Frozen encodings
are prepared once and reused; learned preprocessing stays inside each fit.

Grouping alternatives
----------------------

* ``--split groups --group-file groups.txt`` uses your biological groups plus
  exact duplicate links.
* ``--split kmer`` or ``--split mmseqs`` forms connected components of all
  similarity links detected by that search, plus exact duplicates. An optional
  ``--group-file`` adds your parent/family groups before merging links.
* ``--split jaccard`` derives groups directly from sequences using binary
  k-mer Jaccard similarity. Defaults are ``--jaccard-k 3`` and
  ``--jaccard-threshold 0.3``: link a pair when the intersection of its distinct
  overlapping k-mers divided by their union is at least 0.3, then keep full
  connected components together. Repeated k-mers count once, and low-complexity
  sequence is not masked. An optional ``--group-file`` is merged transitively.
  This composition-based grouping differs from the alignment-based ``kmer``
  search and is not evidence of homology separation. No prior study or group
  file is required. These two tuning options apply only to nested Jaccard mode;
  ``--jaccard-k`` is between 1 and 8, and ``--jaccard-threshold`` above 0 and at
  most 1.
* ``--split random`` groups exact duplicates; with ``--group-file`` it also
  preserves supplied groups. Without biological grouping, this estimates
  transfer to unseen sequences under that weaker separation criterion.

Unlike ordinary similarity splitting, nested mode keeps full connected
components together and removes no measurements. Chained links can form very
large groups. If there are too few independent groups for an outer or inner
fold, PARROT stops before training. The saved grouping description records the
search criterion; k-mer grouping is a similarity proxy, not proof of homology
separation. Partition split-files do not apply to this all-row workflow.

What is estimated and what is fitted
------------------------------------

For each repeat and outer fold:

1. Hold out whole groups. Those rows never enter that fold's fitting or selection.
2. Search hyperparameters on group-separated inner folds of the remaining rows.
   All fitted feature/target statistics belong to each inner training partition.
3. Lock the chosen hyperparameters, median best inner epoch count (rounded half
   upward), and per-epoch median learning rates from the chosen trial's inner
   runs. These decisions use inner validation only.
4. Initialize a fresh model and fit **every outer-training row** for the locked
   schedule. No outer-test label is used for stopping or selecting a checkpoint.
5. Predict the held-out outer groups once.

Each measurement receives exactly one outer-held-out prediction per repeat.
Metrics are computed over the complete out-of-fold predictions within each
repeat, then summarized by their mean and sample SD across repeats. The SD
describes split variability. Repeats reuse the same measurements and are not
independent experimental replicates; the SD is not a confidence interval.
Per-row metrics weight measurements equally, so multiply measured proteins
contribute multiple rows, while their whole group is held out together.

After outer accuracy reports have been written, a **fresh inner group-CV search
on all measurements** selects the final recipe. A fresh model then trains on
every row for that locked schedule. For a 4,140-row input, the final model uses
all 4,140 measurements. The accuracy estimates describe models predicting
excluded groups, trained on smaller outer-training partitions. The final
all-data weights have no independent test score. No outer-fold score is used
to pick the final hyperparameters or model seed.

With three repeats, three outer folds and three inner folds, this runs ten
separate three-fold searches (nine outer evaluations plus final selection),
followed by ten locked refits. Cost grows with folds, repeats and trials.

Files and prediction
---------------------

The usual ``--output-network final.pt`` is the all-data model and works with
``parrot-predict`` and Python ``Predictor`` as usual. Its metadata and
``final_info.txt`` explicitly identify its role and link the accuracy report.
No training-set accuracy is presented as an independent test estimate.

``final_nested_cv/`` contains:

* ``manifest.json``: input/group-file checksums, seed, environment, encoding,
  options, group counts and every outer/inner split in zero-based row indices.
  It records running, complete or failed status (a run stopped with Ctrl-C is
  recorded as failed).
* ``groups.tsv``: final group identity for each measurement (one-based data row).
* ``oof_predictions.tsv``: every repeat/fold/row/group and its true/predicted
  values as JSON scalars or arrays; paired arrays follow saved target order.
* ``fold_metrics.tsv``, ``repeat_metrics.tsv`` and ``accuracy_summary.json``:
  outer accuracy only, with paired targets reported separately in original units.
  Undefined statistics are ``null`` in JSON; the number of defined repeats is
  reported for each metric.
* ``repeat_N/oof_*``: standard PARROT prediction reports, statistics and optional
  figures for the complete out-of-fold predictions in that repeat.
* ``repeat_N/fold_K/``: outer model, locked selection, search trials, inner epoch
  records and locked-refit training history.
* ``final_refit/``: separate all-data inner selection and final training records.

``--no-stats`` suppresses the optional per-repeat statistics tables; nested
accuracy summaries and audit files are always written. Existing output paths
are refused to avoid mixing evaluations. A failed run retains completed fold
artifacts and a failed manifest; use a new output name to restart.

Supported scope
----------------

Nested mode supports sequence and residue regression/classification, including
``conditioned_mlp`` and the classical sequence models. Optimizer, weight decay,
gradient clipping, finite checks, equal-protein weighting for residue tasks and
supported CUDA AMP settings apply. Inner learning-rate schedules are replayed
during locked refits; outer-test losses never drive them.

Matrix targets, measurement uncertainties, recovery after nonfinite epochs,
epoch checkpoint/resume and ``--training-log`` are currently unsupported in
nested mode and are rejected explicitly. ``--set-fractions`` and ``--save-splits``
do not apply: every row is evaluated and refitted, and the complete plan is
already saved. Inner and refit epoch records are written per fold.
