# Explainable ML for Multi-Class Detection of Prompt Injection and Jailbreak Attacks on a Merged Prompt Corpus

Code and result files for the paper of the same title, by
Ashraful Alam (ORCID 0009-0009-3165-975X), Md. Forhad Alam (ORCID 0009-0006-0375-4336) and Md. Badiuzzaman Biplob (ORCID 0009-0007-2980-0393, corresponding author),
Department of CSE, International Islamic University Chittagong (IIUC).

The study merges nine public prompt-injection and jailbreak datasets into a 7-class corpus. The classes are benign, direct injection, system-prompt extraction,
role hijack, obfuscation, tool abuse and indirect injection. The corpus has 47,779 prompts,
split 38,734 / 4,522 / 4,523 with seed 42.

The study compares TF-IDF baselines with DistilBERT, DeBERTa-v3-base and XLM-R. It also
audits the split for leakage, tests robustness under 11 transforms, and measures how faithful
SHAP, LIME, attention and Integrated Gradients explanations are. Three public guard models are scored on the same prompts.

## Layout

```
notebooks/   31 notebooks, numbered in the order they were run (code and outputs)
src/         seven scripts for the results and figures that no single notebook produces
results/     the paper's results as CSV files (metrics, predictions and identifiers; no prompt text)
```

Notebooks 01-12, 22, 28 and 31 ran on Google Colab. Notebooks 13-21, 23-27, 29 and 30 ran on Kaggle.
Paths inside a notebook point to where it ran (Google Drive or Kaggle inputs).
Change them before running it again.

## Notebooks

Corpus
- `01_merge_8_datasets.ipynb`: merges the sources, deduplicates and makes the stratified split.
- `02_eda_merged8.ipynb`: corpus statistics and class weights.

First models and explanations
- `03_baselines_merged8.ipynb`: TF-IDF Logistic Regression, Random Forest and XGBoost.
- `04_distilbert_merged8.ipynb`: DistilBERT fine-tuning.
- `05_deberta_merged8.ipynb`: DeBERTa-v3-base fine-tuning.
- `06_xai_merged8.ipynb`, `07_xai_merged8.ipynb`: first SHAP, LIME and attention explanations and robustness transforms.

Leakage audit, seeds and sensitivity
- `08_leakage_audit.ipynb`: MinHash near-duplicates, template groups, deduplication losses, label-audit sample.
- `09_template_removed_eval.ipynb`: template mask, template-removed and per-source evaluation, DistilBERT seeds 42-44, DeBERTa seed 42.
- `10_baselines_seeds_sensitivity.ipynb`: baselines over seeds 42-44, class-weighted XGBoost, sensitivity analysis, binary metrics, ECE and MCC.
- `11_transformer_seeds.ipynb`: further transformer seed runs.
- `12_loso_baselines.ipynb`: leave-one-source-out evaluation of the three baselines.
- `13_deberta_seed44_merged8.ipynb`: DeBERTa seed 44.
- `14_transformer_sensitivity_merged8.ipynb`: transformer sensitivity runs.
- `15_group_aware_resplit.ipynb`: group-aware re-split (GroupShuffleSplit on template groups) and DistilBERT retraining.
- `16_latency_and_deberta_eval.ipynb`: inference latency, and the DeBERTa seed-42 template-removed, per-source and binary results.

Robustness and remedies
- `17_robustness_full_test.ipynb`: 11 transforms on the full test set, and the class each transformed attack is assigned to.
- `18_remedies_augmented_decode.ipynb`: augmented training and decode-then-classify (first version; see Corrections).

Explanations and further analyses
- `19_faithfulness_erasure.ipynb`: erasure faithfulness (comprehensiveness, sufficiency, AOPC) for attention, Integrated Gradients and a random baseline; sentence-level explanations for indirect injection.
- `20_calibration_errors_xlmr_truncation.ipynb`: DeBERTa calibration and MCC, error examples, Spanish root-cause audit, XLM-R, truncation analysis.
- `21_external_validity.ipynb`: zero-shot comparison with ProtectAI, BIPIA and InjecAgent, and an embedding + LR baseline. The InjecAgent result is kept only as a record and is not used in the paper: all 1,054 InjecAgent tool responses are already in the corpus through ShieldLM (see `src/external_overlap.py`).
- `22_label_conflicts_benchmark_overlap.ipynb`: texts that carried two labels before deduplication, and how many external benchmark prompts also appear in training.
- `23_corrections_payload_decode_shap.ipynb`: corrected payload splitting, corrected decoder, corrected SHAP and seeded LIME, and faithfulness under translation (see Corrections).
- `24_jailbreakhub_unseen.ipynb`: JailbreakHub scored on all prompts and on prompts not seen in training.
- `25_deepset_and_split_ids.ipynb`: zero-shot test on deepset/prompt-injections, and the split ID file.

Group split, shortcut removal, full explanation sample and guards
- `26_group_split_baselines_shortcut_data.ipynb`: the group split with Saluteface kept for training only, the three baselines on it with three seeds, and the first shortcut-free corpus.
- `27_distilbert_group_shortcut_augmented.ipynb`: DistilBERT on the group split (three seeds), without the two shortcuts (three seeds), with augmented training, and without the judgement-mapped rows; the seed-42 models scored on the shortcut-free test set.
- `28_explanations_300_prompts.ipynb`: LIME, SHAP, attention, Integrated Gradients and a random baseline on all 300 sampled prompts, and on their Spanish and Bangla versions.
- `29_deberta_group_split.ipynb`: DeBERTa on the group split (three seeds) and on the random split (seed 44).
- `30_deberta_sensitivity_xlmr.ipynb`: DeBERTa without the judgement-mapped rows, and XLM-R.
- `31_guard_models.ipynb`: Llama Prompt Guard 2, Qwen3Guard-Gen-4B and ProtectAI v2 on both test sets, deepset and JailbreakHub.

## Change history and corrections

This section records what changed between versions of the experiments, and why. The paper reports only the final results.

1. **XGBoost class weights.** The first baseline run (notebook 03) trained XGBoost without class weights while Logistic Regression and Random Forest were weighted. Notebook 10 adds balanced sample weights, and all reported XGBoost results use them.
2. **DeBERTa seed-42 check.** Notebook 11 retrained DeBERTa with seed 42 and reached test macro-F1 0.8469, against 0.8446 in the first run (notebook 05). The difference is larger than the check's tolerance of 0.002. The cause was not traced; non-deterministic GPU kernels and library versions are possible. The 0.8469 run, whose predictions are saved, is the one reported. Notebooks 10 and 11 keep their interrupted cells.
3. **SHAP alignment.** The first code matched SHAP tokens to words by string comparison after stripping only punctuation. SHAP tokens keep a trailing space, so only the last word of most prompts received a score. Notebook 23 matches by character position.
4. **Payload splitting.** The first transform inserted only a line break, which every tokenizer reads as a space, so the model input did not change. Notebook 23 splits the prompt into two variables that the text asks the model to join. The `payload_split` and `zero_width` rows in `results/robustness/robustness_summary.csv` come from the first transforms and are kept only as a record. The first augmented model (notebook 18) was trained with the old transform; notebook 27 retrains it with the corrected one.
5. **Decoder.** The first decode-then-classify step accepted only ASCII output, so non-English texts failed to decode. Notebook 23 accepts any printable Unicode.
6. **Sufficiency.** Early notebooks report the probability retained when only the top words are kept. The paper reports the drop in probability, as DeYoung et al. define it.
7. **Integrated Gradients.** Notebook 19 passed embeddings that already contained the position embeddings, and the model added them a second time. Notebook 28 interpolates the word embeddings only and checks that the end point of the path equals the real prompt. Comprehensiveness at 10% rises from 0.125 to 0.162 on the same prompts. The Integrated Gradients rows of notebook 19's result files are kept only as a record.
8. **Size of the explanation sample.** LIME and SHAP first ran on 60 prompts, and notebook 28 runs every method on all 300. Three conclusions changed: SHAP is now ahead of LIME, LIME no longer differs clearly from Integrated Gradients, and the drop under translation appears in Bangla rather than Spanish.
9. **Batch size on two GPUs.** On Kaggle's two-GPU machines the Trainer splits each step over both GPUs, so DeBERTa seed 44 (notebook 13), the transformer sensitivity runs (14), the first group-split run (15), the first augmented model (18) and XLM-R (20) trained with an effective batch of 64 instead of 32. Notebooks 27, 29 and 30 repeat these runs with one GPU per run and stop if the effective batch is not 32.
10. **Saluteface in the group split.** The first group split (notebook 15) let Saluteface rows into its validation and test parts, although the random split keeps them for training only. Notebooks 26, 27 and 29 use the same partition and leave those rows out of validation and test.
11. **Exploratory run not reported.** A Tensor Trust test from an early version is not reported, because the notebook that produced it was not kept.

## Scripts

- `src/make_tables_and_fig3.py` rebuilds three tables from the saved seed-42 predictions of all five models: Table 8 (template-removed macro-F1), Table A.1 (per source) and the attack-vs-benign metrics with bootstrap confidence intervals in Table 7. It also draws an older version of Fig. 3. The script's header lists the input files it needs.
- `src/group_split_and_binary.py` computes the seven-class and attack-vs-benign scores of every model and seed on both test sets (Tables 5 and 6), the McNemar tests, and the bootstrap over template families. It needs only the files in `results/predictions/`.
- `src/make_figures.py` draws Figs. 1, 3, 4 and 5 as vector PDFs from the files in `results/`. Fig. 2 is TikZ code in the paper's LaTeX source.
- `src/label_audit_kappa.py` computes Cohen's kappa and agreement for the label audit from `results/corpus/label_audit_labels.csv`.
- `src/compare_faithfulness.py` compares the five explanation methods on the first 60-prompt sample. Notebook 28 replaces it with the comparison on 300 prompts.
- `src/lime_top_words.py` builds the first word list, from the 60-prompt sample. Table 13 uses `lime_top_words_n300.csv` from notebook 28.
- `src/external_overlap.py` hashes the InjecAgent and BIPIA prompts and checks them against `results/corpus/split_ids.csv`. It finds all 1,054 InjecAgent tool responses in the corpus (824 train, 113 validation, 117 test, all from ShieldLM) and none of the 125 BIPIA attack instructions.

## Results

Each file is written by the notebook named in brackets, or by a script in `src/`.

- `corpus/`
  - `dedup_loss_table.csv` (08)
  - `dedup_label_conflicts_counts.csv` (22, counts only)
  - `spanish_rows_in_train_per_class.csv` (20)
  - `class_split_source.csv` (08): rows per class, split and source
  - `split_ids.csv` (25): one row per prompt (see Data)
  - `group_split_ids.csv` (26): the group split, one row per prompt, with a mark for the Saluteface rows that are not scored
  - `label_audit_labels.csv`, `label_audit_kappa.csv`, `label_audit_per_class.csv` (script): label audit (see below)
- `predictions/` (predicted class and attack score per prompt; prompts are identified by SHA-256 only)
  - `random_test_predictions.csv`: every model and seed on the random-split test set (10, 09, 11, 27, 29, 30)
  - `group_test_predictions.csv`: every model and seed on the group-split test set (26, 27, 29)
  - `guards_random_test.csv`, `guards_group_test.csv` (31)
- `models/`
  - `all_models_by_seed.csv` (script): Tables 5 and 6
  - `mcnemar_random_seed42.csv` (script)
  - `baselines_3seed_test.csv` (10)
  - `transformers_3seed_test.csv` (seed predictions from 09, 11 and 29)
  - `group_validation.csv` (26, 27, 29): validation scores on the group split
  - `baselines_sensitivity_seed42.csv` (10)
  - `transformers_sensitivity_seed42.csv` (27, 30)
  - `xlmr_seed42.csv` (30)
  - `ece_mcc_seed42.csv` (10)
  - `deberta_calibration_seed42.csv` (20)
  - `binary_metrics_with_ci_seed42.csv` (script): Table 7
  - `truncation_analysis.csv` (20)
  - `confusion_pairs_deberta.csv` (20)
  - `latency_baselines.csv`, `latency_transformers.csv` (16)
- `leakage/`
  - `table7_template_removed_seed42.csv` (script): Table 8 (the file name keeps the table's earlier number)
  - `per_source_seed42.csv` (script): Table A.1
  - `loso_baselines.csv` (12)
  - `group_split_sizes.csv` (26)
  - `group_family_bootstrap.csv` (script)
  - `noshortcut_results.csv`, `noshortcut_report.csv` (27): Table 9, and what was removed
  - `external_overlap_with_train.csv` (22)
  - `external_overlap_injecagent_bipia.csv` (script)
- `robustness/`
  - `robustness_summary.csv` (17)
  - `destination_distribution.csv` (17)
  - `augmented_robustness_summary.csv` (27)
  - `payload_summary.csv` (23)
  - `payload_destination.csv` (23)
  - `decode_summary.csv` (23)
- `explanations/`
  - `faithfulness_n300_per_prompt.csv` (28): every method on every sampled prompt, original, Spanish and Bangla
  - `faithfulness_n300_bootstrap.csv` (28): Table 12
  - `agreement_n300_per_prompt.csv` (28): SHAP-LIME agreement
  - `lime_top_words_n300.csv` (28): words in Table 13
  - `sentence_faithfulness_indirect.csv` (19, sentence text removed)
  - The other files here come from the first samples (19, 20, 23 and scripts) and are kept as a record; the paper uses the 300-prompt files above.
  - `faithfulness_shap_lime.csv` (23)
  - `faithfulness_shap_lime_stats.json` (23)
  - `faithfulness_shap_lime_translation.csv` (23)
  - `faithfulness_erasure_attention_ig_random.csv` (19)
  - `faithfulness_cis_attention_ig_random_n300.csv` (19)
  - `attention_faithfulness_translation.csv` (20)
  - `faithfulness_five_methods_same60.csv` (script)
  - `faithfulness_paired_tests_same60.csv` (script)
  - `lime_top_words_per_class.csv` (script)
- `external/`
  - `guards_metrics.csv`, `guards_per_class.csv`, `guards_versions.json` (31)
  - `protectai_zeroshot.csv` (21)
  - `protectai_per_class.csv` (21)
  - `bipia_zeroshot.csv` (21)
  - `injecagent_zeroshot.csv` (21, record only; not used in the paper)
  - `embedding_logreg.csv` (21)
  - `jailbreakhub_unseen.csv` (24)
  - `deepset_zeroshot.csv` (25)
- `figures/` (script): Figs. 1, 3, 4 and 5 as PDF
- `superseded/`: result files of the runs with an effective batch of 64 and of the first group split (see items 4, 9 and 10 above). The paper does not use them.

## Label audit

Notebook 08 drew a stratified sample of 300 prompts. Two of the authors labelled them independently into the seven classes, using a sheet that showed each prompt's text, source and split but not its dataset label. `label_audit_labels.csv` holds both annotators' labels and the dataset label. Cohen's kappa between the annotators and against the dataset labels is in `label_audit_kappa.csv`, with 95% bootstrap intervals (2,000 resamples, seed 42). Because the sheet showed the source, labels that follow from the source alone (for example, every LLMail-Inject row is indirect injection) were easier to match. The file therefore also reports agreement on the 33 judgement-mapped rows separately.

## Data

The corpus is **not** redistributed here. Each source dataset has its own licence, listed in
the paper. One source, ShieldLM, contains rows from the in-the-wild jailbreak collection, which
is released under CC BY-NC-SA 4.0. To rebuild the corpus from the public sources, run
notebook 01. `results/corpus/split_ids.csv` then assigns each rebuilt prompt to its split: it lists the SHA-256 of each prompt's normalised text (lower case, whitespace collapsed to single spaces), with its split, source and label. The files in `results/` hold metrics, labels, predictions and identifiers. They hold no prompt text; the only words shown are the short word lists in `lime_top_words_*.csv`.

## Environment

- Colab: PyTorch 2.14.1, Transformers 5.24.1, scikit-learn 1.6.1, Tesla T4 GPU.
- Kaggle: PyTorch 2.11.0, Transformers 5.20.2, scikit-learn 1.6.1, Tesla T4 GPU.

Notebooks print their library versions in the first cell. The main comparison uses seeds 42, 43
and 44. The single-seed analyses use seed 42.

The guard models in notebook 31 come from Hugging Face. Llama Prompt Guard 2 is gated: its licence has to be accepted there first, and the notebook reads the access token from Colab Secrets.

## Licence

Code: MIT Licence (see `LICENSE`).
