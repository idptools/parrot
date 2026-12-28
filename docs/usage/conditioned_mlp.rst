Joint prediction of two sequence values
========================================

``conditioned_mlp`` is an opt-in architecture for two related continuous
measurements of the same sequence, such as solubility in two buffers. Each
sequence needs both measured values. Existing architectures retain their
defaults and input formats.

Training
--------

Write four whitespace-separated columns: ID, sequence, first target, second
target. Comment lines begin with ``#``::

    # ID sequence PBS Triton
    protein1 ACDEFGHIKLMNPQRSTVWY 0.35 0.72
    protein2 KKKAAADDDEEEFFFGG 0.60 0.83
    protein3 MLKDEAAKKLLDE 0.42 0.68

A comma-separated file whose name ends in ``.csv`` also works, with a header
line naming a ``sequence`` column, a column for each of ``--target-names`` and,
optionally, an ``ID`` column.

A real dataset needs enough independent sequences for training, validation
and testing. Both targets must be finite numbers in their original units.
Missing targets, classification, residue/matrix targets and measurement
uncertainties are unsupported for this architecture.

.. code-block:: bash

    parrot-train conditioned_mlp \
        --input-file paired.tsv --output-network paired.pt \
        --split kmer --regression --target-names PBS Triton \
        --encode esm2_t30_150M_UR50D \
        --hidden-size 32 --dropout 0.2 --epochs 100 --stop auto \
        --seed 2020 --include-figs

The PLM example requires PARROT's ``plm`` extra. Any PARROT encoding works;
omit ``--encode`` for one-hot encoding. ``--target-names`` defaults to
``target1 target2`` and is offered only for this architecture and
:doc:`conditioned_mlp_blend`. Names must be distinct (ignoring case), start with
a letter, and contain only letters, digits and underscores.
The first name identifies the first value column. ``--exclude-seq-id`` accepts
``sequence first_value second_value`` rows.

Use the usual similarity-aware split methods or a supplied split file to keep
related sequences together. ``parrot-optimize conditioned_mlp`` also supports
this data, including ``--cv-folds``: it searches ``--hidden-size`` (8-128),
``--dropout`` (0-0.5) and the initial learning rate. Preprocessing is fitted
separately within each fold's training partition. Training controls, ``--checkpoint``,
``--training-log`` and ``--resume`` apply as usual.

Architecture and objective
--------------------------

The network pools encoded residues into their per-feature mean, population
standard deviation, and log sequence length, excluding padding. Training-only
statistics standardize these features. A two-layer MLP with GELU activations
produces shared features (default width 32, dropout 0.2 after the first activation).

The first prediction head is linear. The second receives the shared features
plus the **predicted standardized first target**, followed by a hidden GELU
layer, dropout and a scalar output. Measured targets never enter either head.
Both errors update the shared trunk, and the second error also updates the
first head through its prediction. Swapping value columns reverses conditioning.
Outputs are converted back to their original target units.

Training and checkpoint selection minimize:

.. math::

    L = \frac{1}{2N}\sum_{i=1}^{N}\sum_{j=1}^{2}
        \left(\frac{\hat y_{ij}-y_{ij}}{s_j}\right)^2

Here ``s_j`` is the target's population SD on training data, floored by
``--target-scale-floor`` (default 0.01, in target units). Choose a floor suited
to your measurement units. Feature means/scales and target means/scales use
training data only and are saved in the model. Validation/test data use those
saved statistics. Constant features receive scale 1, and constant targets use
the target scale floor. ``--regression-loss mse`` is accepted; MAE and Huber
are rejected for this architecture.

This implements the solubility predictor's shared, conditioned neural head.
Its kernel models, ensemble, encoder combination and exact feature-extraction
recipe are separate. Predictions are unconstrained real numbers: fractions
are not clipped to ``[0,1]`` and the second target need not exceed the first.
With fixed residue encodings, mean/std pooling is order independent; PLM
embeddings themselves contain sequence context.

Predictions and reports
-----------------------

.. code-block:: bash

    parrot-predict sequences.txt paired.pt predictions.tsv

Each prediction row contains ``ID sequence predicted_first predicted_second``
(omitting ID when requested). A comment header identifies the saved target
names and order. Test predictions keep alternating ``_TRUE`` and ``_PRED`` rows,
with both values on each row.

Statistics report Pearson/Spearman correlation, MAE, RMSE, signed error and
R2 separately for each target, in original units. Length and per-protein
tables also separate targets; correlations and R2 are undefined for a single
protein. ``--include-figs`` writes the training and validation loss per epoch,
and a scatterplot and a density plot for each target. The info file
records conditioning order, fitted target means/scales and the joint loss.

.. code-block:: python

    from parrot import Predictor

    predictor = Predictor('paired.pt', device='cpu')
    first, second = predictor.predict('ACDEFGHIKLMNPQRSTVWY')
    names = predictor.network.task.target_names  # ('PBS', 'Triton')

For direct Python training, use
``Task('sequence', 1, target_names=('PBS', 'Triton'))`` and two-value targets in
``SequenceDataset``. ``parrot.train`` fits preprocessing automatically. Low-level
callers of ``train_epoch`` must first call ``network.prepare_training(train_loader)``.
Loading, continuing or resuming a trained model retains its fitted preprocessing.
