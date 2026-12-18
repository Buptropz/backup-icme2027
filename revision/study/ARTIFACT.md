# The Cost of Discarding Model History in Few-Shot Image Classification

The accompanying Supplement.pdf gives the derivations, sample definitions and numerical checks. The study directory holds the executable code. The results directory holds measurements and integer counts. All directions below assume a clean extraction of this ZIP. It contains no images, model weights, third-party feature arrays, photographer accounts or private metadata.

## Inspect the evidence offline

For the quickest numerical check, open results/pooled-frontier.csv at weight 25. The accuracy requirement is the minimum accuracy needed by an ideal rule that ignores the identity of the predecessor to match the observed negative flip rate. An actual trained classifier may need more accuracy. The column above_refit gives its distance from the measured full refit. The derivation uses unrounded values. The 16-history primary calculation and the fixed-threshold experiment on fresh supports have different targets.

To regenerate figures, table rows, intervals and the one-sided limit without a network connection, use Bash and Python 3.10 with NumPy, pandas and Matplotlib. The tested environment uses NumPy 1.26.4, pandas 2.3.3, Matplotlib 3.10.9 and Liberation Sans for the vector plots. Run from the root of the extracted directory.

    python3 -m pip install numpy==1.26.4 pandas==2.3.3 matplotlib==3.10.9
    bash study/reproduce.sh summary

This reads the supplied measurements, writes plots and numeric TeX rows to paper/ and refreshes summaries in results/. The plots have embedded fonts. Some files include additional diagnostics. The complete typesetting project is separate from this review artifact.

To verify the two aggregate formulas with independent linear programs, install SciPy and run

    python3 -m pip install scipy==1.15.3
    python3 study/verify_lp.py

The next checks need PyTorch. They run on CPU and require no network or cached data.

    python3 study/test_checks.py -v
    python3 study/test_revision.py -v

## Recompute all classifier fits

Use a separate extraction to preserve the archived records. The full path uses Bash, curl, Python 3.10 and the packages in study/requirements.txt. The reference fits used Python 3.10.12, PyTorch 2.7.0 with CUDA 12.8 and an NVIDIA GeForce RTX 4090. Install a matching PyTorch build for the local platform. Set PYTHON to the desired interpreter when invoking the shell script.

    python3 -m pip install -r study/requirements.txt
    bash study/reproduce.sh full

The full path retrieves about 6.3 GB of public inputs. Allow at least 10 GB of free working storage in addition to the Python environment and package cache. The image downloads require network access to Hugging Face and the LILA public Google Cloud bucket. All release revisions, file names and checksums are in the scripts, the public release manifest, study/clip-hashes.json and results/camera-sha256.txt. Availability is subject to the providers. If a verified download fails, retry in the same directory. Delete only a corrupt cached input before requesting it again.

The fitting programs use CUDA when available, falling back to the CPU. The reference dated features were extracted in float32 on CPU and the dated classifiers fitted on GPU. Setting IMAGE_DEVICE=cuda accelerates that extraction. The CUDA path disables TF32 for matrix products and convolutions. The final digits and occasional near-tie decisions may vary across backends. All CPU execution is available by setting CUDA_VISIBLE_DEVICES to an empty string. Allow substantial time for the three support samples and the two image archives. Completed fit blocks in cache/ can be reused after interruption. Changing seeds, draw counts or model specifications requires fresh cache directories.

An optional cross-device check recomputes the primary 144 settings on CPU at the original seeds. It uses the supplied primary records and the verified feature inputs. It can run after full or from a separate extraction.

    bash study/reproduce.sh cpu

This refreshes results/cpu-all.csv. It does not replace the archived primary measurements. The independent float64 checks in recheck.py and repeat.py are also part of full mode. To regenerate just the fresh fixed-threshold sample after feature retrieval and check_data.py, use

    python3 study/fixed_threshold.py --fit

## Map from the paper to the records

| Files below results/ | Contents |
|---|---|
| main-cells.csv, main-draws.csv.gz | 408 settings including controls. Select group = feats and head = blend or ridge for the primary 144 settings, 64 draws each |
| raw-cells.csv, data-check.csv, exclude.json | Before exact-feature filtering, the split audit and zero-based exclusions |
| history-counts.csv.gz | Per-draw histograms of the number of predecessors correct on each retained image |
| pooled-frontier.csv, inverse-by-setting.csv | Aggregate lower bound and inverse, then per-dataset and per-setting comparisons |
| intervals.csv, frontier-intervals.csv, rank-intervals.csv | Paired dataset resampling and Monte Carlo summaries |
| linear-program-check.csv | Both formulas versus 17-variable linear programs |
| policy-cells.csv | Endpoint mixtures fitted in hindsight at each setting |
| policies.csv.gz, policy-summary.csv | Fixed predecessor and refit, margin deferral, ranking and top-label edit counts |
| expected-accuracy-mixtures.csv | Descriptive two-policy mixtures chosen after looking at aggregate outcomes |
| panels.csv.gz, panel-counts.csv.gz, panel-summary.csv | Nested panel prefixes of 2 through 64 histories on every primary draw |
| similarity.csv | Four cross-split filtering conditions, including the primary mask |
| order.csv.gz | Seven simulated first-batch policies, with independent histories |
| paths.csv.gz | Three releases per nested path, with common initial and final classifiers |
| dated-counts.csv, dated-draws.csv.gz, dated-cells.csv, dated-sampling.csv | Adjacent upload or capture periods, alternative query populations and simulation error |
| camera-sha256.txt, case-pair.csv | Public CCT file hashes, selected examples and true-class margins |
| cpu-verification.csv, cpu-all.csv | Ten independent float64 fits and the complete same-seed CPU comparison |
| repeat.csv.gz, repeat-summary.csv | Independent NumPy float64 calculation on 64 new draws per setting |
| fixed-threshold.csv.gz, fixed-threshold-summary.csv, fixed-by-dataset.csv | Integer counts for 256 further draws per setting, one-sided aggregate limit and descriptive dataset means |

All rates and accuracies in the output summaries are percentages. Differences are percentage points. The fixed-threshold records store counts. Each row has n retained images, refit_ok correct refit predictions, capped_hits equal to the sum of the predecessor success counts capped at seven per image, and lost matched regressions across the 16 histories. Group the six fits on each shared draw before computing the product. These 6,144 draws are independent conditional on fixed archives and sampling rules.

In main-draws.csv.gz, k is the earlier per-class budget and h is the history count. Old and full are accuracies. Loss and rescue count negative and positive flips. Redraw pairs independently sampled supports. The suffixes 10, 25 and 50 give the old score weight in percent. Neg25, rand25 and floor25 give the matched rate, independently paired rate and ideal lower bound at each enlarged set's own accuracy. Effect25 and below25 are I and B in the paper. Net25 gives the gain over the previous classifier. Drop25 is the cost versus refitting.

The primary, path, simulated-order, dated, independent-repeat and fixed-threshold streams have seed prefixes 20261215 through 20261220 respectively. These are stream identifiers. Dataset, shot and draw indices are appended as specified in the scripts. The dataset list is in fetch.py. The paired dataset bootstrap uses seed 82738. The three support samples share the same fixed test images, so they measure sensitivity to support selection. The 50%, 75% and 90% disagreement budgets are exploratory. The target-matched random reference uses evaluation summaries. Neither was selected using an independent validation population.

## Public inputs and attribution

* The eight main benchmarks use [CLIPBench-Blending](https://huggingface.co/datasets/Liangzhi-Li/clipbench-blending) by Li et al., revision 699f3ba7039321aaa7e463b89cef9e6adbd776e2. Its [release paper](https://arxiv.org/abs/2608.23634) describes the frozen features. The primary experiment starts at the released embedding arrays.
* We encode the two dated archives from their original images with [OpenAI CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16), revision 57c216476eefef5ab752ec549e440a49ae4ae5f3. The sampling and extraction code is in camera.py and dated_images.py. No human annotation times are observed.
* [CLEAR-10](https://clear-benchmark.github.io/) uses the [public image release](https://huggingface.co/datasets/elvishelvis6/CLEAR-Continual_Learning_Benchmark), revision b518a845a98f1c913497ab98a19727cb65b74e65. Training excludes contributors to the non-background query archive.
* [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps) uses the full image-level release and the public location split. The two original photographs used for illustration are credited to Erin Boydston and distributed under [CDLA-Permissive-1.0](https://cdla.dev/permissive-1-0/). The script case_pair.py verifies the predictions and copies those two unmodified public files into paper/ only during a full run.

OpenAI Codex (GPT-6) generated the study design, code, tables, diagrams and text throughout this artifact. Numerical measurements are from the public inputs identified above.
