"""Dataset loaders. Each returns a DataFrame with columns: id, source, reference.

Verify column names after you download the data - they are auto-detected here
but you should print df.head() once to confirm.
"""
import glob, os, re
import pandas as pd

MTS = "data/mts-dialog/"
MTS_FILES = {"train": "MTS_Dataset_TrainingSet.csv",
             "valid": "MTS_Dataset_ValidationSet.csv",
             "test": "MTS_Dataset_Final_200_TestSet_1.csv"}
ACI = "data/aci-bench/challenge_data/"
ACI_FILES = {"train": "train.csv", "valid": "valid.csv",
             "test": "clinicalnlp_taskB_test1.csv"}

def _pick(df, options):
    low = {c.lower(): c for c in df.columns}
    for o in options:
        if o in low:
            return low[o]
    raise KeyError(f"None of {options} in columns {list(df.columns)}")

def load_mts_dialog(root, split="train"):
    """MTS-Dialog: short dialogue -> section text (e.g. HPI, ASSESSMENT)."""
    df = pd.read_csv(os.path.join(root, MTS + MTS_FILES[split]))
    print("MTS columns:", list(df.columns))
    return pd.DataFrame({"id": df[_pick(df, ["id"])],
                         "source": df[_pick(df, ["dialogue"])],
                         "reference": df[_pick(df, ["section_text", "note"])],
                         "section": df[_pick(df, ["section_header"])]})

def load_aci_bench(root, split="train"):
    """ACI-Bench: full visit dialogue -> full clinical note (long inputs)."""
    df = pd.read_csv(os.path.join(root, ACI + ACI_FILES[split]))
    print("ACI columns:", list(df.columns))
    return pd.DataFrame({"id": df[_pick(df, ["encounter_id", "id"])],
                         "source": df[_pick(df, ["dialogue"])],
                         "reference": df[_pick(df, ["note"])]})

def _section(text, name, next_names):
    """Return text of section `name` (up to the next known header)."""
    m = re.search(rf"\n{name}:\s*\n(.*?)(?=\n(?:{'|'.join(next_names)}):|\Z)", text, re.S)
    return m.group(1).strip() if m else None

def load_kaggle_notes(path, min_ref_words=30):
    """Kaggle 'Clinical Notes' = 744 MIMIC-III-style discharge summaries
    (columns: SUBJECT_ID, ROW_ID, HADM_ID, CATEGORY, ADMISSION_TYPE, DIAGNOSIS, TEXT).
    There are NO reference summaries, so we build a pseudo task:
      reference = 'Brief Hospital Course' section
      source    = the note with that section removed
    This is the 'hospital course generation' task. State it in your report."""
    df = pd.read_csv(path)
    heads = ["Brief Hospital Course", "Medications on Admission", "Discharge Medications",
             "Discharge Disposition", "Discharge Diagnosis", "Discharge Condition",
             "Discharge Instructions", "Followup Instructions", "Facility"]
    rows = []
    for rid, t in zip(df["ROW_ID"], df["TEXT"]):
        ref = _section(t, "Brief Hospital Course", heads[1:])
        if not ref or len(ref.split()) < min_ref_words:
            continue
        src = t.replace(ref, "")
        src = re.sub(r"\[\*\*.*?\*\*\]", "[X]", src)      # simplify de-id tags
        ref = re.sub(r"\[\*\*.*?\*\*\]", "[X]", ref)
        rows.append({"id": rid, "source": src, "reference": ref})
    out = pd.DataFrame(rows)
    print(f"Kaggle: kept {len(out)} of {len(df)} notes with a usable Brief Hospital Course")
    return out
