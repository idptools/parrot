Conditioned neural/kernel blending
========================================

``conditioned_mlp_blend`` is an optional architecture for two continuous
sequence targets. It contains the existing ``conditioned_mlp`` plus one RBF
kernel-ridge model per target. Each target has its own convex blend weight:

.. math::

    \hat y_j = w_j\hat y_{\mathrm{neural},j}+(1-w_j)\hat y_{\mathrm{kernel},j},
    \qquad 0\le w_j\le1.

The original neural architecture, its loss and defaults, and all other PARROT
architectures retain their behavior. The first neural prediction still feeds
the second neural head; kernel blending is applied to the two final outputs.

Usage
-----

The input is the same ``ID sequence first_value second_value`` format as
:doc:`conditioned_mlp`. A headered ``.csv`` is also accepted: include a
``sequence`` column and columns matching ``--target-names``, with an optional
``ID`` column. Both measurements must be present and finite.

.. code-block:: bash

    parrot-optimize conditioned_mlp_blend \
        --input-file paired.tsv --output-network blended.pt \
        --split groups --group-file groups.txt \
        --regression --target-names PBS Triton \
        --encode esm2_t30_150M_UR50D \
        --nested-cv 3 --cv-folds 3 --cv-repeats 3 \
        --kernel-link logit --trials 12 --epochs 100 --seed 824

See :doc:`nested_cross_validation` for the group-file format and evaluation
roles. The cached embeddings of an existing neural-only run can be reused
through ``--embedding-cache``.

To run the complete search, evaluation and final all-data training directly
from a CSV with sequence-derived groups:

.. code-block:: bash

    parrot-optimize conditioned_mlp_blend \
        --input-file measurements.csv --output-network best.pt \
        --regression --target-names y1 y2 \
        --encode esm2_t30_150M_UR50D \
        --split jaccard --jaccard-k 3 --jaccard-threshold 0.3 \
        --nested-cv 3 --cv-folds 3 --cv-repeats 3 \
        --trials 12 --epochs 100 --min-epochs 10 --batch 256 \
        --optimizer adamw --weight-decay 0.02 \
        --lr-schedule plateau --lr-patience 3 --lr-factor 0.1 \
        --kernel-link logit --seed 824 --device cpu --check-finite-gradients

This selects neural hyperparameters, training duration, kernel parameters and
blend weights within the inner folds, evaluates the complete procedure on
excluded outer groups, then performs a separate final selection and fits one
production model on all measurements. ``best.pt`` is the final model;
``best_nested_cv/accuracy_summary.json`` contains the outer-fold accuracy.
No settings are loaded from a previous study. The logit link assumes both
targets are fractions in ``[0,1]``.

For a conventional training/validation/test split:

.. code-block:: bash

    parrot-train conditioned_mlp_blend \
        --input-file paired.tsv --output-network blended.pt \
        --split kmer --regression --target-names first second \
        --epochs 100 --seed 824

``parrot-train`` trains the neural component on training rows, selects its
checkpoint on validation rows, fits kernels on training rows, and selects
kernel parameters/weights on validation predictions. It retains that neural
model and training pool. The test partition is used only for reporting.

Ordinary ``parrot-optimize`` also works, with or without ``--cv-folds``. After
selection, it refits both components on the combined training/validation
development pool for the locked recipe, then evaluates the reserved test set.
In nested mode the final production refit uses every input row, separately
from the outer-fold models that estimate accuracy.

To train one final model from explicit settings and a datafile alone:

.. code-block:: bash

    parrot-train conditioned_mlp_blend \
        --input-file measurements.csv --output-network final.pt \
        --regression --target-names first second --fit-all \
        --encode esm2_t30_150M_UR50D \
        --hidden-size 58 --dropout 0.34 \
        --learning-rate 0.0006 --epochs 24 --batch 256 \
        --optimizer adamw --weight-decay 0.02 \
        --kernel-alpha 0.1 --kernel-gamma 0.5 --kernel-link logit \
        --blend-weights 0.46 0.42 --seed 824

``--fit-all`` replaces ``--split``. It trains on every input measurement for
exactly ``--epochs`` epochs at the supplied fixed learning rate. Both kernels
use the supplied alpha and gamma exactly. ``--blend-weights FIRST SECOND``
sets each target's neural contribution: 1 means neural-only and 0 means
kernel-only. Weights must be finite and within ``[0,1]``. Set them using prior
held-out calibration or a deliberate fixed choice; this mode performs no
weight selection, validation, hyperparameter search or accuracy estimation.
All preprocessing and model coefficients are fitted afresh on the input.

This mode requires no prior model, study directory, recipe, group file or
embedding cache. The encoder computes embeddings when necessary and can
optionally reuse ``--embedding-cache``. Any compatible dataset can be used;
there is no requirement to match a previous input fingerprint. The resulting
checkpoint is self-contained. ``<output>_fit.json`` records all explicit
settings and the input fingerprint, and ``<output>_training_history.tsv``
records the final training run. Other architectures and ordinary split-based
training retain their existing behavior.

To train just one final model using an already selected production recipe:

.. code-block:: bash

    parrot-train conditioned_mlp_blend \
        --input-file paired.tsv --output-network retrained.pt \
        --regression --refit-from blended_nested_cv \
        --embedding-cache embeddings

``--refit-from`` takes the completed ``<model>_nested_cv`` directory. It replaces
``--split`` and restores the encoder, target names, optimizer, weight decay,
batching, selected epoch count and learning-rate schedule, kernel parameters,
and calibrated blend weights. It fits one fresh model on every input row,
without cross-validation, search, calibration or an accuracy report. The
default seed is the original production-refit seed; ``--seed`` can explicitly
select a different initialization. Other training-setting overrides are
rejected rather than ignored. Device, cache and output paths can be supplied
for the new run.

The input file must have the same SHA-256 as the study's input, but its path and
the study directory may change. Old absolute data, group and model paths in
the study do not need to exist. Context-encoding files, if used, must remain
available at their saved paths. Choose a new output name to preserve existing
artifacts. ``<output>_refit.json`` records the restored recipe and provenance;
``<output>_training_history.tsv`` records the single final training run.

How selection works
-------------------

1. Run the existing neural hyperparameter search and lock its recipe, including
   epoch count and learning-rate schedule.
2. Refit that recipe within each inner training fold and predict its held-out
   groups. Fit kernel feature/target scaling and kernel regressors on those
   same training rows, then predict the held-out groups.
3. For each target, choose a kernel configuration and its optimal convex blend
   weight by MSE over the pooled inner held-out predictions. The endpoints
   include neural-only and kernel-only predictions. Calibration MSE is a
   selection diagnostic, not an independent accuracy estimate.
4. Lock all choices and refit on the complete outer-training pool. Outer-test
   groups affect neither preprocessing, neural recipe selection, calibration,
   kernel settings nor blend weights.

The neural recipe was selected within the inner stage before calibration;
inner validation labels participate in that selection. The outer folds are
the independent assessment of the complete procedure. The final all-data
refit follows a fresh inner selection on all rows and has no independent
test score for its fitted weights.

Kernel options
--------------

These options appear only on ``conditioned_mlp_blend``:

* ``--kernel-alpha``: ridge penalty/grid center (default 0.1).
* ``--kernel-gamma``: RBF coefficient/grid center (default 0.5). The kernel is
  ``exp(-gamma * squared_distance / feature_width)`` after training-only
  feature standardization.
* ``--kernel-search-off``: use exactly the supplied alpha/gamma. By default,
  inner calibration tries all nine combinations of 0.1x, 1x and 10x each
  center, selecting separately for each target.
* ``--kernel-link identity|logit``: default ``identity`` supports general real
  targets. Explicit ``logit`` requires fractions in ``[0,1]`` and uses the
  smoothed transform ``log(y+0.001)-log(1.001-y)`` with its saved inverse.
  Each kernel's transformed targets are standardized using training rows.

Logit kernel predictions are clipped to ``[0,1]`` after inversion. The neural
predictions and combined output remain unbounded, so enabling this option
does not silently impose bounds on the existing neural model.

Both kernels currently share the neural model's fixed global mean, population
SD and log-length features. This addition uses one encoder and one neural
initialization; it does not add quarter-position pooling or the original
solubility predictor's multi-encoder/multi-seed ensemble.

Prediction and saved state
--------------------------

``parrot-predict sequences.txt blended.pt predictions.tsv`` and Python
``Predictor`` work as usual. The single PARROT checkpoint contains neural
weights, CPU float64 kernel reference features and coefficients, target and
feature transforms, selected kernel settings, and blend weights. State uses
only tensors and primitive values; no pickled estimator class is required.
Kernel state remains on CPU when the neural head moves to CUDA or MPS.

Kernel models retain training-derived reference features and grow with the
number of rows. For 4,099 rows a full float64 kernel matrix occupies about
128 MiB; fitting needs additional working memory. The two targets share their
stored reference feature matrix. Inference evaluates queries in chunks.

Selection files record each target's alpha, gamma, neural weight and calibration
MSE. Nested selection files also record calibration fold membership and seeds.
Conventional ``--include-figs`` training curves describe the neural stage;
test reports and predictions describe the combined model.

Epoch checkpoint/resume and ``--training-log`` are currently unsupported for
this staged architecture. Neural/kernel selection and refit records are saved
separately:

* ``<network>_blend_selection.json``: the selected neural and kernel settings and
  blend weights.
* ``<network>_neural_train_val_loss.png`` (``parrot-train --include-figs``): the
  neural network's training and validation loss per epoch.
* ``<network>_hyperparameter_trials.tsv``, ``<network>_inner_training_history.tsv``
  and ``<network>_refit_training_history.tsv`` (``parrot-optimize``): every trial of
  the search, the epochs of its inner fits, and those of the final refit.

``<network>_info.txt`` describes the run as for every architecture, and gives each
target's kernel settings and blend weights. The low-level neural-only ``parrot.train`` interface rejects this
architecture; Python workflows can use
``parrot.conditioned_blending.select_recipe`` / ``fit_locked`` with explicit
selection folds. Sequence paired regression only is supported.

``parrot-optimize conditioned_mlp_blend`` rejects ``--recover-nonfinite``
before loading data or preparing encodings: its calibration and final locked
refits do not support recovery. Conventional split-based ``parrot-train``
continues to support recovery during its neural training stage.
