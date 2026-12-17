# M009 — Macrel AMP classifier: FAIReR curation package

Santos-Junior, Pan, Zhao & Coelho 2020, *PeerJ* 8:e10555, doi:10.7717/peerj.10555 ·
original code: https://github.com/BigDataBiology/macrel (MIT), pinned to commit `d2b35eb`.
Curated by Nawal Babar & Washma Sajjad (SINES, NUST), 2026-12-15.

**Reproduction status: deviation.** The published Table 1 figure **cannot be reproduced from the
distributed model artifact, by construction** — not because of an environment problem. Retraining
the authors' way (Path A) reproduces their *method* and lands at accuracy **0.9337** against the
published 0.95. Running the shipped ONNX model directly (Path B) gives **0.9875**, which is *higher*
than published and is **not** a valid reproduction: 90.9% of the benchmark is inside that model's own
training set.

## What's here

| Path | FAIReR step | What it is |
|---|---|---|
| `src/train.py` | 1, 3, 4 | Path A — retrain (seed 12345) with the authors' out-of-bag substitution |
| `src/predict.py` | 5, 6 | Path B — score peptides with the shipped `AMP.onnx.gz` |
| `src/M009_Macrel_AMP_Reproduction-2.ipynb` | 1, 3 | Our Colab run, with outputs |
| `data/` (downloaded by Docker) | 2 | `AMP.train.faa.gz`, `AMP.test.faa.gz`, pinned + checksummed |
| `weights/` (downloaded by Docker) | 5 | Authors' shipped `AMP.onnx.gz`. The retrained forest is written to `out/train/weights/` |
| `Dockerfile.train`, `Dockerfile.predict` | 6 | Retrain; load the shipped model and predict |
| `examples/` | 6 | The authors' own `pep8.faa` + `expected_output.csv` |
| `results/metrics.json` | 3, 4 | Both paths, published figures, environment |
| `metadata.yaml` → `metadata.ttl`, `metadata.json` | 7 | DOME fields + RDF ontology annotation |

## Run

```bash
# predict with the shipped ONNX model (about 1 min to build)
docker build -f Dockerfile.predict -t m009-predict .
docker run --rm -v "$PWD/out:/out" m009-predict
diff out/predictions.csv examples/expected_output.csv

# retrain, Path A (about 20 s to run once built, ~2 GB RAM)
docker build -f Dockerfile.train -t m009-train .
docker run --rm -v "$PWD/out/train/weights:/model/weights" \
                -v "$PWD/out/train/results:/model/results" m009-train
```

To reproduce Path B's benchmark row, take the test set out of the train image (it is not
redistributed in this repo — see finding 6) and score it:

```bash
docker run --rm --entrypoint sh m009-train -c 'cat data/AMP.test.faa.gz' > out/AMP.test.faa.gz
docker run --rm -v "$PWD/out:/in:ro" -v "$PWD/out:/out" m009-predict \
    --model weights/AMP.onnx.gz --input /in/AMP.test.faa.gz \
    --output /out/test_predictions.csv --evaluate
```

## Metrics

Benchmark: Xiao et al. (2013), 920 AMP + 920 non-AMP.

| Metric | Published (Table 1) | Path A — retrain + OOB | Path B — shipped ONNX |
|---|---|---|---|
| Accuracy | 0.95 | 0.9337 | 0.9875 ⚠ |
| Sensitivity | 0.90 | 0.8696 | 0.9750 ⚠ |
| Specificity | 0.998 | 0.9978 | 1.0000 ⚠ |
| Precision | 0.998 | 0.9975 | 1.0000 ⚠ |
| MCC | 0.90 | 0.8746 | 0.9753 ⚠ |

⚠ Path B's figures are inflated by train/test overlap and must not be reported as a reproduction
of Table 1. See finding 2.

## Findings (for the failure-mode catalogue)

1. **Table 1 is unreproducible from the shipped artifact, by construction.** The authors do not
   evaluate by plain prediction. Because the benchmark overlaps their training set, `train-models.py`
   substitutes each overlapping sequence's **out-of-bag** prediction — information that exists only
   inside a live, just-trained `RandomForestClassifier`. A serialized ONNX graph cannot carry it.
   No amount of environment pinning fixes this; it is a property of what was distributed.

2. **Naive evaluation of the shipped model gives an inflated score, not a degraded one.** 1,672 of
   1,840 benchmark sequences (90.9%) are in the training set, so plain inference is largely scoring
   memorised data: 0.9875 accuracy, 0.9753 MCC, and perfect specificity and precision. The intuitive
   expectation — that dropping the OOB correction makes the model look *worse* — is backwards, and
   our own notebook (cell 15) predicted it the wrong way round before the numbers came in. A curator
   who reports Path B as "better than published" has reported a leak as a result.

3. **The shipped ONNX file post-dates the paper by four years.** `AMP.onnx.gz` was first committed
   on 2024-09-23 ("ENH Switch to ONNX for model storage") and last changed on 2025-06-19. The 2020
   paper therefore did not ship this artifact. Path B tests *a current re-export*, not the published
   model, and the README of the original repo does not say so.

4. **No pinned environment is recoverable from our Colab notebook.** The notebook never ran
   `pip freeze` or `python --version` (kit step 1), so `requirements.txt` here records versions
   resolved and verified locally on 2026-12-15, not the versions that produced the notebook's
   numbers. Future models should run the freeze cell before the session is lost.

5. **Path A is not bit-stable, and the gap to Table 1 is not the feature code — tested, not assumed.**
   Identical code, data and seed give accuracy 0.9348 / MCC 0.8766 in the Colab run and 0.9337 /
   0.8746 in this pinned Docker run, a handful of sequences classified differently, most likely from
   a scikit-learn change in Random Forest tie-breaking or node-splitting. Both sit ~1.6 accuracy
   points below published, so the obvious next suspect was the **feature** implementation (see
   finding 8): the paper's features came out of R, today's come out of Python. We tested it rather
   than asserting it. Rebuilding the 2020 stack (Debian R, `Peptides` 2.4.6, `rpy2` 3.5.16,
   Python 3.9, `macrel==0.6.1`) and comparing all 22 features over the 1,840 benchmark sequences:

   | Feature | Max abs. difference | Sequences affected |
   |---|---|---|
   | `pI` | 8.4e-05 | 1,840 (all) |
   | `instaindex` | 3.4e-02 | 273 |
   | the other 20 | 0 | 0 |

   Re-running Path A on those 2020 R-computed features under the **same** scikit-learn 1.10.0 gives
   **accuracy 0.9326 / MCC 0.8727**, against 0.9337 / 0.8746 from the Python features — a move of
   0.001, and in the wrong direction. **The feature reimplementation is not the cause.** The gap to
   Table 1 is therefore not attributable to the features, the seed, or the scikit-learn version, and
   remains unexplained. Remaining untested hypothesis: `train-models.py` may have been modified when
   the model was re-exported to ONNX in 2024 (finding 3), so the published number may come from code
   that is no longer in the repository.

6. **The benchmark data is not distributed as a usable file, and carries no licence.** The authors'
   `train/README.md` says the test set must be hand-extracted from two PDF supplements of a *third
   party's* paper (Xiao et al. 2013). We avoided that only because a pre-extracted copy survives in
   `macrel2020benchmark` under `homology_effects/old_files/` — a location the current README does not
   point to. Row counts match the paper exactly, which is strong but not conclusive evidence it is
   the real data. That repository has **no licence file**, so this package downloads the data at
   build time and never redistributes it.

7. **The kit's `make_metadata.py` cannot express a chemical-entity annotation.** `ChEBI:25903`
   ("peptide antibiotic") is the natural term for what this model predicts, but the generator's
   prefix table has no CHEBI entry, so the annotation is omitted rather than guessed. Worth adding
   to the kit before submission.

8. **The published pipeline needed R; the current one does not — and nothing says so.** In
   `macrel 0.6.1`, the version contemporaneous with the paper, `AMP_features.py` opens with
   `import rpy2` and computes 7 of the 22 features by calling R's `Peptides` package:

   ```r
   ch <- charge(seq=seq, pH=7, pKscale="EMBOSS");  pI <- pI(seq=seq, pKscale="EMBOSS")
   aIndex <- aIndex(seq=seq);  instaIndex <- instaIndex(seq=seq);  boman <- boman(seq=seq)
   hydrophobicity <- hydrophobicity(seq=seq, scale="Eisenberg")
   hmoment <- hmoment(seq=seq, angle=100, window=11)
   ```

   Current macrel reimplements all seven in pure Python, and the reimplementation is faithful — 20 of
   22 features match bit-for-bit (finding 5). The trap is that **a curator installing today's macrel
   is not running the paper's feature code**, even though the numbers agree closely enough to look
   like they are. Anyone claiming to have reproduced the 2020 feature pipeline must pin the macrel
   major version and provide an R environment; `pip install macrel` does not do it. Credit where due:
   a cross-language reimplementation agreeing to the bit on 20 of 22 features is unusually careful
   work, and finding this out required building the 2020 stack, not reading the changelog.

## Scope

Prediction starts from **peptide sequences**. The upstream half of the real macrel pipeline —
read QC, assembly, Pyrodigal small-ORF prediction and abundance mapping — is the authors' own CLI
and is not repackaged here. Hemolysis prediction, macrel's second model, is out of scope for M009.

**One deliberate deviation from the M007 layout:** M007 commits its retrained weights
(`gmwi2_retrained.joblib`, 413 KB). The retrained forest here is **35 MB**, so it is written to the
git-ignored `out/train/weights/` instead of being committed. It is fully regenerable in about 20
seconds by `Dockerfile.train`, and the run is deterministic — two separate runs gave 0.9337 /
0.8746 identically. Raise this at the next checkpoint if BioModels wants the binary submitted.

The example file `examples/pep8.faa` is the authors' own, and `src/predict.py`'s output was
cross-checked against the authors' `macrel peptides` CLI inside the same container: Query0 0.673,
Query4 0.574, Query5 0.604, agreeing to the CLI's printed precision.
