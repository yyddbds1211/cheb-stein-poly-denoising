# Polynomial Spectral Denoising With Few Matrix Products

This repository contains the benchmark implementations and recorded NVIDIA A100 results for the study by Zhuohang He. The CPU workflow reconstructs the seven numerical tables and Figures 2–5. It also checks the polynomial identities, product counts, and paired experiment records. Figure 1 is a schematic of the method.

## Quick start

Use Python 3.10 in a clean virtual environment **outside this directory**. Run the following commands from the directory containing this file.

```sh
python -m pip install -r requirements.txt
python -X utf8 -B reproduce.py
```

The second command runs offline. It uses the recorded trials and requires neither a GPU nor a TeX installation. The program verifies the SHA-256 manifest, works in a temporary directory, and prints the path of a fresh output folder under `generated/`. A nonzero exit status indicates failure. Keep Python assertions enabled.

For an integrity check alone, run `python -X utf8 -B verify_manifest.py`. The manifest covers the distributed files except the manifest itself. The checker skips repository metadata at the root, generated output, and Python bytecode caches. Keep the original file bytes when checking out the repository. The included `.gitattributes` disables line-ending conversion.

## Results

| Output | Contents |
| --- | --- |
| `summary.json` | Completed checks and counts for the tables and plotted curves |
| `tables/table_1.csv` through `tables/table_7.csv` | Table rows at the precision displayed in the study |
| `tables/formatted_rows.json` | The formatted data rows used in the tables |
| `figures/*.pdf` | The four experimental figures |
| `audit/data_*.json` | Coordinates of the plotted series |
| `audit/metrics.json`, `audit/intervals.json` | Summary measurements, bounds, and their sources |
| `logs/` | Output from the individual numerical and algebraic checks |

The reconstruction computes the values from the archived data before comparing them with the records under `expected/`. The checks include 624 comparisons involving table entries and timing notes, plus 27 labeled curves with 166 points. A negative control changes one timing entry and checks that the validator rejects the change. The curve comparison uses coordinates because rendering can vary with the available fonts.

The CSV files give paired differences and their standard errors in separate columns. A double dash indicates an unavailable or inapplicable entry. The timing ratios in Table 4 use the six-product degree-16 realization as the baseline.

## Experiment map

The primary runs and the extension are under `experiments/results/v9_a100_3k/`. The paired dataset and second-stage supplement are under `experiments/r3_paired/results/`.

| Study item | Archived results |
| --- | --- |
| Table 1 and Fig. 2 | Runtime and precision, including the large-matrix timing extension |
| Table 2 | Real matrices at noise power 0.1, including the 6144-square extension |
| Table 3 and Fig. 4 | Real-valued noise sweep |
| Table 4 | Paired degree-16 comparisons and the second-stage timing summaries |
| Table 5 | Correlated complex channels and the large-channel timing extension |
| Table 6 | Heavy-tailed noise and signal spikes |
| Table 7 | Ridge regularization on a narrow spectrum |
| Fig. 3 | Probe-count scaling and polynomial families |
| Fig. 5 | Noise-power mismatch and effective rank |

## Scope and provenance

- The two source directories, `experiments/src/` and `experiments/r3_paired/src/`, preserve all 23 archived source paths. The original records contain source hashes for 22 of them. The root and paired release manifests cover the remaining script, `r3_supplement_a100.py`. Historical names and table numbers in the benchmark code refer to development versions.
- Stage 2 stores timing summaries for Table 4. The individual repeats cannot be recovered from those summaries. The large paired cells have one exact-trace pair each, so their standard errors are undefined. The paired audit reports this as JSON `null`. The original diagnostic for `probe-45-006` is retained.
- The CPU workflow reuses recorded timing samples. Measuring new GPU runtimes is a separate experiment. The archived runners assume CUDA and may write to Colab paths. For new runs, work outside this checkout and use a fresh output directory. Run `bench_v9_a100_3k.py` first and then `bench_v9_a100_80gb_ext.py` with the same explicit `--out` directory in full mode.
- This distribution is limited to the computational results. It omits the manuscript, publisher templates, and font files. Manuscript compilation and citation checks are outside the scope of this workflow.
