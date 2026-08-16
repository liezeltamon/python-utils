# Python utilities

An incubator for reusable Python functions developed across analysis projects.
Code is grouped by purpose while it is refined, tested, and prepared for
possible promotion into a stable package.

## Collections

| Folder | Intended contents and examples |
| --- | --- |
| `linear_modelling/` | Linear and mixed models, model checks, and diagnostics; for example, fitting a mixed model with GPBoost. |
| `normalisation/` | Normalisation and transformation methods; for example, normalising antibody-derived tag measurements. |
| `feature_preprocessing/` | Feature filtering and preparation before analysis; for example, filtering by missingness and observed variation. |
| `distribution_testing/` | Tests and diagnostics for feature distributions; for example, estimating mixture, density-valley, or quantile cutoffs. |
| `summarisation/` | Reusable data summaries; for example, grouped counts, proportions, aggregation, and robust central tendency. |
| `data_integration/` | Combining datasets, feature tables, and metadata while preserving identifiers and alignment. |
| `data_conversion/` | Conversion between analysis-specific and reusable tabular representations. |
| `cell_annotation/` | Cell-label assignment, categorisation, cleanup, and annotation diagnostics. |
| `immune_repertoire/` | Immune-receptor clonotype calling, summaries, and visualisation. |
| `clustering/` | Clustering, cluster assessment, and related visualisation helpers. |
| `machine_learning/` | Prediction, model evaluation, and reusable machine-learning helpers. |
| `plotting/` | General plotting and visualisation helpers; for example, displaying distribution cutoffs. |
| `sequence_analysis/` | Validation and analysis of biological sequences. |
| `trajectory_analysis/` | Trajectory and pseudotime analysis, including changepoint detection. |
| `examples/` | Executable demonstrations kept separate from reusable utility code. |

## Current contents

The initial collections cover statistical modelling, normalisation, feature
preprocessing, distribution testing, grouped summaries, data integration and
conversion, cell annotation, immune-repertoire analysis, clustering,
prediction, plotting, sequence validation, and trajectory analysis. Mixed
scripts remain intact until their functions can be reviewed and separated
without changing behaviour.

Interfaces in this repository may change while utilities are being developed.
Projects consuming them should pin a known Git commit or submodule revision.
