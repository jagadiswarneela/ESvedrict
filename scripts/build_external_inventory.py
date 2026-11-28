"""Build master inventory of all external audio test entries.
Read-only on existing files. Creates results/external_master_inventory.csv
"""
import hashlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external_audio"
RES = ROOT / "results"
OUT = RES / "external_master_inventory.csv"

if OUT.exists():
    raise SystemExit("external_master_inventory.csv already exists. "
                     "Not overwriting. Rename/move it first to rebuild.")

AUDIO_EXTS = [".ogg", ".oga", ".flac", ".mp3", ".m4a", ".wav"]

NOTES = {
    (2, "Helicopter_over_quiet_n.wav"): "User: mostly quiet after opening. Segment diagnostics: airplane early, ambient noise later.",
    (2, "Man_coughing.wav"): "User confirmed coughing present; predicted laughing at 45.49%.",
    (3, "Chinook_helicopter.wav"): "User confirmed clear helicopter sound.",
    (4, "Cough_1.wav"): "User confirmed clear coughing.",
    (5, "Door_knock.ogg"): "User: recording contains gaps between knocks.",
    (5, "Helicopter.ogg"): "User: ambiguous, resembles drilling/distant rotation. Not a confirmed model failure.",
    (6, "Chainsaw.ogg"): "User: extremely quiet, much silence. Questionable sample.",
    (6, "Glass.wav"): "User: only a tiny pop audible. Unsuitable as glass-breaking sample.",
    (6, "Rooster.ogg"): "User: only ~1 second of target sound. Excluded before classification.",
    (6, "Sheep.ogg"): "User confirmed recording is correct.",
    (6, "Thunder.ogg"): "Quality diagnostics healthy. All 7 segments predicted rain. Source content not yet verified.",
    (6, "Train.wav"): "Mixed recording. Segments 31-52 strongly train (97-100%). Overall car_horn from probability averaging.",
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def find_original(batch, filename):
    stem = Path(filename).stem
    if batch == 1:
        dirs = [EXT]
    elif batch in (2, 3, 4):
        dirs = [EXT / f"batch_{batch}" / "wav"]
    else:
        dirs = [EXT / f"batch_{batch}" / "originals"]
    for d in dirs:
        p = d / filename
        if p.is_file():
            return p
        for e in AUDIO_EXTS:
            p = d / (stem + e)
            if p.is_file():
                return p
    return None

def find_converted(batch, filename):
    stem = Path(filename).stem
    d = EXT / "wav" if batch == 1 else EXT / f"batch_{batch}" / "converted"
    p = d / (stem + ".wav")
    return p if p.is_file() else None

rows = []

b1p = pd.read_csv(RES / "external_audio_predictions.csv")
b1l = pd.read_csv(EXT / "labels.csv")
b1 = b1p.merge(b1l, on="filename", how="left", validate="one_to_one")
for r in b1.itertuples(index=False):
    rows.append(dict(batch=1, filename=r.filename, status="classified",
        expected_label=r.expected_label, expected_label_source="labels.csv",
        match_type=r.match_type, predicted_label=r.predicted_label,
        correct=(r.predicted_label == r.expected_label), confidence=r.confidence,
        duration_seconds=r.duration_seconds, segments=r.segments,
        label_check="labels.csv"))

for n in (2, 3, 4, 5, 6):
    df_b = pd.read_csv(RES / f"external_audio_batch{n}_predictions.csv")
    lab_path = EXT / f"batch_{n}" / "expected_labels.csv"
    lab = pd.read_csv(lab_path) if lab_path.is_file() else None
    for r in df_b.itertuples(index=False):
        check = "n/a"
        if lab is not None:
            m = lab[lab["filename"] == r.filename]
            check = "ok" if (len(m) == 1 and
                m.iloc[0]["expected_label"] == r.expected_label) else "CHECK"
        rows.append(dict(batch=n, filename=r.filename, status="classified",
            expected_label=r.expected_label,
            expected_label_source="predictions csv", match_type="",
            predicted_label=r.predicted_label, correct=r.correct,
            confidence=r.confidence,
            duration_seconds=getattr(r, "duration_seconds", None),
            segments=r.segments, label_check=check))

rows.append(dict(batch=6, filename="Rooster.ogg",
    status="excluded_before_classification", expected_label="rooster",
    expected_label_source="project notes", match_type="",
    predicted_label="", correct=None, confidence=None,
    duration_seconds=None, segments=None, label_check="n/a"))

df = pd.DataFrame(rows)

hash_cache = {}
def hashed(p):
    if p is None:
        return ""
    key = str(p)
    if key not in hash_cache:
        hash_cache[key] = sha256(p)
    return hash_cache[key]

orig_files, orig_sizes, orig_hashes, conv_files, conv_hashes = [], [], [], [], []
for r in df.itertuples(index=False):
    o = find_original(r.batch, r.filename)
    c = find_converted(r.batch, r.filename)
    orig_files.append(o.relative_to(ROOT).as_posix() if o else "")
    orig_sizes.append(round(o.stat().st_size / 1024, 1) if o else None)
    orig_hashes.append(hashed(o))
    conv_files.append(c.relative_to(ROOT).as_posix() if c else "")
    conv_hashes.append(hashed(c))

df["original_file"] = orig_files
df["original_size_kb"] = orig_sizes
df["original_sha256"] = orig_hashes
df["converted_file"] = conv_files
df["converted_sha256"] = conv_hashes

df["dup_group"] = ""
df["dup_members"] = ""
gid = 0
for h, g in df[df["original_sha256"] != ""].groupby("original_sha256"):
    if len(g) > 1:
        gid += 1
        members = "; ".join(f"{r.batch}:{r.filename}" for r in g.itertuples(index=False))
        df.loc[g.index, "dup_group"] = str(gid)
        df.loc[g.index, "dup_members"] = members

df["conv_dup_members"] = ""
for h, g in df[df["converted_sha256"] != ""].groupby("converted_sha256"):
    if len(g) > 1:
        members = "; ".join(f"{r.batch}:{r.filename}" for r in g.itertuples(index=False))
        df.loc[g.index, "conv_dup_members"] = members

df["notes_from_project_history"] = [
    NOTES.get((r.batch, r.filename), "") for r in df.itertuples(index=False)]

for col in ("source_url", "license", "human_verification",
            "quality_flag", "inclusion_decision"):
    df[col] = ""

cols = ["batch", "filename", "status", "expected_label",
    "expected_label_source", "match_type", "predicted_label", "correct",
    "confidence", "duration_seconds", "segments", "label_check",
    "original_file", "original_size_kb", "original_sha256",
    "converted_file", "converted_sha256", "dup_group", "dup_members",
    "conv_dup_members", "notes_from_project_history",
    "source_url", "license", "human_verification", "quality_flag",
    "inclusion_decision"]
df = df.reindex(columns=cols)
df.to_csv(OUT, index=False)

cls = df[df["status"] == "classified"]
print("========== MASTER INVENTORY SUMMARY ==========")
print(f"Total rows: {len(df)}  "
      f"(classified: {len(cls)}, excluded: {len(df) - len(cls)})")
print("\nPer-batch classified entries / correct:")
for b in sorted(cls["batch"].unique()):
    sub = cls[cls["batch"] == b]
    print(f"  Batch {b}: {len(sub)} entries, {int(sub['correct'].sum())} correct")

print("\nDuplicate groups (identical original file hash):")
groups = sorted(set(df.loc[df["dup_group"] != "", "dup_group"]))
if not groups:
    print("  none found")
for g in groups:
    print(f"  Group {g}: {df.loc[df['dup_group'] == g, 'dup_members'].iloc[0]}")

with_hash = cls[cls["original_sha256"] != ""]
print(f"\nUnique classified recordings (by original hash): "
      f"{with_hash['original_sha256'].nunique()}")
missing = df[df["original_file"] == ""]
if len(missing):
    print("\nWARNING - original file not found for:")
    for r in missing.itertuples(index=False):
        print(f"  Batch {r.batch}: {r.filename}")
bad = df[df["label_check"] == "CHECK"]
if len(bad):
    print("\nWARNING - expected label mismatch vs expected_labels.csv:")
    for r in bad.itertuples(index=False):
        print(f"  Batch {r.batch}: {r.filename}")
print(f"\nSaved: {OUT}")
