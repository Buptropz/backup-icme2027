# Which Shots Came First?

The supplement PDF describes the calculations. The study directory holds executable code. The results directory contains measurements from classifier fits on public embeddings. Primary metrics give all 144 dataset, model, head and shot combinations equal weight. No image files, pretrained weights or third-party feature arrays are redistributed.

## Inspect or regenerate the results

For the full run, use Python 3.10, curl, Bash and the Python dependencies in study/requirements.txt. The recorded run used Python 3.10.12, NumPy 1.26.4, pandas 2.3.3, Matplotlib 3.10.9 and PyTorch 2.7.0 with CUDA 12.8 on an RTX 4090. The scripts automatically select CUDA if available. The CPU path is slower. Use a clean extracted directory for a fresh run. Set PYTHON to an interpreter path if needed.

To recompute summaries, tables, bootstrap intervals and figures from the included records without fetching features, install the three packages other than PyTorch. Liberation Sans gives the original plot typography. From the root directory run

    bash study/reproduce.sh summary

The script writes table rows and plots to paper/ and the intervals to results/. The optional unit tests use PyTorch but do not require CUDA or network access.

    python3 study/test_checks.py -v

To fetch the inputs, repeat the experiments and regenerate the outputs run

    bash study/reproduce.sh full

The full run downloads about 2.32 GB and needs about 3 GB of working space beyond the Python environment. Download hashes are checked against the public release manifest. All results are overwritten in the extracted directory. To resume interrupted classifier fits, the runner reuses completed arrays in cache/runs/ and cache/more/. Use a new output directory for any custom experiment with different parameters. The final digits can vary with hardware and numerical libraries. Output filenames ending in .csv.gz can be read directly using pandas.read_csv.

The source features are [CLIPBench-Blending](https://huggingface.co/datasets/Liangzhi-Li/clipbench-blending) by Li et al., revision 699f3ba7039321aaa7e463b89cef9e6adbd776e2. See [the release paper](https://arxiv.org/abs/2608.23634) for extraction details. The frozen encoders are reused as released. This artifact evaluates new classifiers and histories. It does not reconstruct the image encoding pipeline.

## File guide

| File below results/ | Contents |
|---|---|
| main-cells.csv | 408 settings averaged over 64 draws, including controls |
| main-draws.csv.gz | One record per setting and draw. Filter group=feats and head in {blend,ridge} for the primary 9,216 rows |
| raw-cells.csv | Same 408 settings before removing cross-split feature matches |
| more-cells.csv, more-draws.csv.gz | Sensitivity to 64 histories, using 32 draws |
| order.csv.gz | 32 draws, 16 independent histories, seven simulated acquisition policies |
| paths.csv.gz | 64 nested paths with common initial and final classifiers for all four weights |
| data-check.csv, exclude.json | Feature hashes summarized per encoder and excluded test indices, zero based |
| intervals.csv | Paired dataset bootstrap limits and Monte Carlo errors where independent-draw formulas apply |
| cpu-verification.csv | Independent float64 calculation of 70 scalar results from ten sampled fits of the history panel |

For main-cells.csv and main-draws.csv.gz, k is the old per-class budget, h the number of histories and n the retained test row count. All accuracy and flip columns are on a 0 to 100 scale. A value of 1 means one percentage point. The three suffixed weights 10, 25 and 50 denote the percentage assigned to the old classifier.

| Field | Meaning |
|---|---|
| old, full, gain | Earlier and refitted accuracy, and their difference |
| loss, rescue, redraw, gap | Negative and positive flips for the full refit, negative flips using independent sets, and the increase over nested sampling |
| lower, slack, dual | Bound at refit accuracy, full-refit loss minus that bound, and fixed-threshold lower bound |
| low2, low4, low8, ... | Bound computed with the indicated number of histories |
| acc25, drop25, net25 | Interpolated accuracy, cost relative to the full refit and gain relative to the predecessor |
| neg25, rand25, floor25 | Matched and shuffled negative flips and the bound at interpolated accuracy |
| effect25, below25, dualbelow25, save25 | Shuffled, lower bound, fixed-threshold bound and full-refit rates, each minus matched flips |

The main seeds use the integer vector (20261215, dataset index, k, draw). Path seeds use (20261216, dataset index, draw) and arrival seeds use (20261217, dataset index, k, draw). These constants identify independent streams. Dataset order is in fetch.py. Bootstrap counts use seed 82738. Within an arrival experiment, bias is the signed probability of choosing the deterministic half. Positive means high margin and negative means low margin. The first four columns after weight in paths.csv.gz give successive accuracies. The three transition counts sum to total. Direct uses only the endpoints, and excess subtracts direct from total.

OpenAI Codex (GPT-6) generated the experimental design, code, documentation and manuscript. All tabulated measurements were computed from the cited arrays.
