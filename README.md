# Abstractive Summarization of Clinical Notes

Code for the internship project report "Abstractive Summarization of Clinical Notes".

The project compares an extractive baseline (TextRank), a pretrained BART model used
without training (BART-large-CNN) and fine-tuned transformers (BART-base on MTS-Dialog,
LED on Kaggle discharge notes), evaluated with ROUGE, BERTScore, reference-free checks
and a manual review. This is a research prototype; it is not for clinical use.

## Contents
    src/data.py          loaders: MTS-Dialog, ACI-Bench, Kaggle notes (builds the pseudo-reference)
    src/extractive.py    TF-IDF and TextRank summarizers
    src/abstractive.py   load / generate / fine-tune seq2seq models (BART, T5, LED)
    src/evaluate.py      ROUGE, BERTScore, compression, novel bigrams, number consistency
    run_experiments.py   command-line runner for baselines and zero-shot models
    requirements.txt

## Data (not included)
- **MTS-Dialog / ACI-Bench** (synthetic): `git clone https://github.com/microsoft/clinical_visit_note_summarization_corpus data/corpus`
- **Kaggle "Clinical Notes"** (akashadesai): download from Kaggle and save as `data/kaggle/medical_data.csv`.
  It is de-identified clinical text; keep it private and follow its licence.

## How the reported results were produced
The numbers in the report come from the Google Colab notebook `Abstractive_Summarization.ipynb`
(free T4 GPU), which uses the modules in `src/`:
1. Upload this zip and the Kaggle CSV to Colab; run the first (setup) cell.
2. TextRank and BART-large-CNN (zero-shot) on MTS-Dialog and Kaggle.
3. Fine-tune `facebook/bart-base` on MTS-Dialog (4 epochs, section header prepended) and
   evaluate on the 200 test dialogues.
4. Fine-tune `allenai/led-base-16384` on 300 Kaggle notes (2 epochs, 4,096-token input) and
   evaluate on 30 held-out notes. Target = the "Brief Hospital Course" section; source = the
   note with that section removed.
The exact fine-tuning cells are listed in Appendix B of the report.

## run_experiments.py
A convenience runner for the baselines and zero-shot models. It was not used to produce the
numbers in the report and has not been run end-to-end, so treat it as a starting point.

    python run_experiments.py --dataset mts --root data/corpus --n 200
    python run_experiments.py --dataset aci --root data/corpus --n 40
    python run_experiments.py --dataset kaggle --root data/kaggle/medical_data.csv --n 30

## Limitations
MTS-Dialog is synthetic. The Kaggle task uses a pseudo-reference. Results are from single
runs on small samples; see Chapters 9 and 10 of the report.
