# Explainable ML for Multi-Class Detection of Prompt Injection and Jailbreak Attacks on a Merged Prompt Corpus

Code and result files for the paper of the same title, by
Ashraful Alam (ORCID 0009-0009-3165-975X) and Md. Forhad Alam (ORCID 0009-0006-0375-4336),
Department of CSE, International Islamic University Chittagong (IIUC).

The study merges nine public prompt-injection and jailbreak datasets into a 7-class corpus. The classes are benign, direct injection, system-prompt extraction,
role hijack, obfuscation, tool abuse and indirect injection. The corpus has 47,779 prompts,
split 38,734 / 4,522 / 4,523 with seed 42.

The study compares TF-IDF baselines with DistilBERT, DeBERTa-v3-base and XLM-R. It also
audits the split for leakage, tests robustness under 11 transforms, and measures how faithful
SHAP, LIME, attention and Integrated Gradients explanations are.

## Layout

```
notebooks/   25 notebooks, numbered in the order they were run (code and outputs)
src/         five scripts for the results that no single notebook produces
results/     the paper's results as small CSV files (metrics only, no prompt text)
```

Notebooks 01-12 and 22 ran on Google Colab. Notebooks 13-21 and 23-25 ran on Kaggle.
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

## Corrections

Notebook 23 replaces three sets of earlier numbers. Its first cell holds the corrected functions.
1. **SHAP alignment.** The earlier code stripped only punctuation when matching SHAP tokens to words. SHAP tokens keep a trailing space, so only each text's last word received a score. `shap_to_words` now matches tokens to words by character position.
2. **Payload splitting.** The earlier transform inserted only a newline, which leaves the model input unchanged. `to_payload_split` now splits the prompt into two variables that the text asks the model to join. The `payload_split` and `zero_width` rows in `results/robustness/robustness_summary.csv` come from the earlier transforms and are kept only as a record.
3. **Decoder.** The earlier decode-then-classify step accepted only ASCII output, so non-English texts failed to decode. It now accepts any printable Unicode.

## Scripts

- `src/make_tables_and_fig3.py` rebuilds four outputs from the saved seed-42 predictions of all five models: Table 7 (template-removed macro-F1), the per-source table, the attack-vs-benign metrics with bootstrap confidence intervals, and Fig. 3. The script's header lists the input files it needs.
- `src/label_audit_kappa.py` computes Cohen's kappa and agreement for the label audit from `results/corpus/label_audit_labels.csv`.
- `src/compare_faithfulness.py` compares the five explanation methods on the same 60 examples, with paired bootstrap tests. It needs only files that are already in `results/explanations/`.
- `src/lime_top_words.py` builds the word list of Table 11: the words with the largest summed positive LIME weight in the correctly classified prompts of each class.
- `src/external_overlap.py` hashes the InjecAgent and BIPIA prompts and checks them against `results/corpus/split_ids.csv`. It finds all 1,054 InjecAgent tool responses in the corpus (824 train, 113 validation, 117 test, all from ShieldLM) and none of the 125 BIPIA attack instructions.

## Results

Each file is a small CSV written by the notebook named in brackets, or by a script in `src/`.

- `corpus/`
  - `dedup_loss_table.csv` (08)
  - `dedup_label_conflicts_counts.csv` (22, counts only)
  - `spanish_rows_in_train_per_class.csv` (20)
  - `class_split_source.csv` (08): rows per class, split and source
  - `split_ids.csv` (25): one row per prompt (see Data)
  - `label_audit_labels.csv`, `label_audit_kappa.csv`, `label_audit_per_class.csv` (script): label audit (see below)
- `models/`
  - `baselines_3seed_test.csv` (10)
  - `transformers_3seed_test.csv` (seed predictions from 09, 11 and 13)
  - `baselines_sensitivity_seed42.csv` (10)
  - `transformers_sensitivity_seed42.csv` (14)
  - `ece_mcc_seed42.csv` (10)
  - `deberta_calibration_seed42.csv` (20)
  - `binary_metrics_with_ci_seed42.csv` (script)
  - `xlmr_seed42.csv` (20)
  - `truncation_analysis.csv` (20)
  - `confusion_pairs_deberta.csv` (20)
  - `latency_baselines.csv` (16)
  - `latency_transformers.csv` (16)
- `leakage/`
  - `table7_template_removed_seed42.csv` (script)
  - `per_source_seed42.csv` (script)
  - `loso_baselines.csv` (12)
  - `group_aware_split_sizes.csv` (15)
  - `external_overlap_with_train.csv` (22)
  - `external_overlap_injecagent_bipia.csv` (script)
- `robustness/`
  - `robustness_summary.csv` (17)
  - `destination_distribution.csv` (17)
  - `augmented_robustness_summary.csv` (18)
  - `payload_summary.csv` (23)
  - `payload_destination.csv` (23)
  - `decode_summary.csv` (23)
- `explanations/`
  - `faithfulness_shap_lime.csv` (23)
  - `faithfulness_shap_lime_stats.json` (23)
  - `faithfulness_shap_lime_translation.csv` (23)
  - `faithfulness_erasure_attention_ig_random.csv` (19)
  - `faithfulness_cis_attention_ig_random_n300.csv` (19)
  - `sentence_faithfulness_indirect.csv` (19, sentence text removed)
  - `attention_faithfulness_translation.csv` (20)
  - `faithfulness_five_methods_same60.csv` (script)
  - `faithfulness_paired_tests_same60.csv` (script)
  - `lime_top_words_per_class.csv` (script)
- `external/`
  - `protectai_zeroshot.csv` (21)
  - `protectai_per_class.csv` (21)
  - `bipia_zeroshot.csv` (21)
  - `injecagent_zeroshot.csv` (21, record only; not used in the paper)
  - `embedding_logreg.csv` (21)
  - `jailbreakhub_unseen.csv` (24)
  - `deepset_zeroshot.csv` (25)
- `figures/fig3_confusion_rownorm.png` (script)

## Label audit

Notebook 08 drew a stratified sample of 300 prompts. The two authors labelled them independently into the seven classes, using a sheet that showed each prompt's text, source and split but not its dataset label. `label_audit_labels.csv` holds both annotators' labels and the dataset label. Cohen's kappa between the annotators and against the dataset labels is in `label_audit_kappa.csv`, with 95% bootstrap intervals (2,000 resamples, seed 42). Because the sheet showed the source, labels that follow from the source alone (for example, every LLMail-Inject row is indirect injection) were easier to match. The file therefore also reports agreement on the 33 judgement-mapped rows separately.

## Data

The corpus is **not** redistributed here. Each source dataset has its own licence, listed in
the paper. One source, ShieldLM, contains rows from the in-the-wild jailbreak collection, which
is released under CC BY-NC-SA 4.0. To rebuild the corpus from the public sources, run
notebook 01. `results/corpus/split_ids.csv` then assigns each rebuilt prompt to its split: it lists the SHA-256 of each prompt's normalised text (lower case, whitespace collapsed to single spaces), with its split, source and label. The files in `results/` hold metrics, labels and identifiers only, no prompt text.

## Environment

- Colab: PyTorch 2.14.1, Transformers 5.24.1, scikit-learn 1.6.1, Tesla T4 GPU.
- Kaggle: PyTorch 2.11.0, Transformers 5.20.2, scikit-learn 1.6.1, Tesla T4 GPU.

Notebooks print their library versions in the first cell. The main comparison uses seeds 42, 43
and 44. The single-seed analyses use seed 42.

## Licence

Code: MIT Licence (see `LICENSE`).
