import argparse
import os
import re
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/processed")
GOLD_A1 = DATA_DIR / "gold_to_annotate.csv"
GOLD_A2 = DATA_DIR / "gold_annotator_2.csv"
PII_SAMPLE = DATA_DIR / "pii_audit_to_verify.csv"
PII_POSITIVES = DATA_DIR / "pii_positives_to_verify.csv"
CLEAN_PARQUET = DATA_DIR / "train_val_clean.parquet"
POOL_PARQUET = DATA_DIR / "train_val_pool.parquet"

LABELS = ["FIN_RISK", "TECH_RISK", "UI_SERVICE", "POSITIVE"]
LABEL_KEYS = {str(i + 1): label for i, label in enumerate(LABELS)}
PII_COLUMNS = ["review_id", "raw_text", "masked_text", "detected_pii_types", "missed_pii_flag", "false_positive_flag"]
PII_TYPES = ["EMAIL", "UPI_VPA", "UTR", "CARD_OR_ACC", "PHONE"]
PLACEHOLDER_RE = re.compile(r"<(" + "|".join(PII_TYPES) + r")>")
PII_KEYS = {"c": ("0", "0"), "m": ("1", "0"), "f": ("0", "1"), "x": ("1", "1")}
PII_KEY_NAMES = {"c": "clean", "m": "missed", "f": "false_pos", "x": "both"}

CODEBOOK = """\
[1] FIN_RISK   : money debited w/o credit, failed UPI/NEFT/IMPS, stuck refunds, unauthorized/hidden charges, fraud, frozen account
[2] TECH_RISK  : app crashes, login/MPIN/biometric failures, OTP not arriving, server down, freezing after updates, KYC errors
[3] UI_SERVICE : clunky design, missing features, ads/popups, slow/rude customer care, generic complaints w/o crash or money loss
[4] POSITIVE   : clear praise or smooth experience with no complaint
Tie-breaker: FIN_RISK > TECH_RISK > UI_SERVICE > POSITIVE | label text intent (incl. Hinglish sarcasm), not star rating"""
LABEL_CONTROLS = ("[1] FIN_RISK  [2] TECH_RISK  [3] UI_SERVICE  [4] POSITIVE  |  "
                  "[b] Back  [n] Next unlabeled  [g] Goto row  [q] Quit")
PII_CONTROLS = "[c] Clean  [m] Missed PII  [f] False positive  [x] Both  |  [b] Back  [q] Quit"
WRAP = 100


@dataclass
class CsvTable:
    """A CSV held entirely as strings so untouched columns round-trip byte-for-byte in value."""
    path: Path
    df: pd.DataFrame
    encoding: str
    line_ending: str
    save_error: str = field(default="")

    @classmethod
    def load(cls, path, required=()):
        raw = path.read_bytes()
        encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
        line_ending = "\r\n" if b"\r\n" in raw else "\n"
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=encoding)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise SystemExit(f"{path.as_posix()} is missing columns: {missing}")
        return cls(path, df, encoding, line_ending)

    def save(self):
        fd, tmp = tempfile.mkstemp(prefix=f".{self.path.stem}.", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding=self.encoding, newline="") as fh:
                self.df.to_csv(fh, index=False, lineterminator=self.line_ending)
            os.replace(tmp, self.path)
            self.save_error = ""
        except OSError as exc:
            # Typically the file is open in Excel on Windows; keep the label in memory and retry on the next save.
            self.save_error = f"SAVE FAILED ({exc.__class__.__name__}: {exc}); will retry on next label"
            if os.path.exists(tmp):
                os.remove(tmp)


def is_blank(value):
    return str(value).strip() == ""


def read_key(require_enter=False):
    if require_enter or not sys.stdin.isatty():
        try:
            return input("> ").strip()[:1].lower()
        except EOFError:
            return "q"
    if os.name == "nt":
        import msvcrt
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            msvcrt.getwch()
            return ""
    else:
        import termios
        import tty
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            ch = sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    if ch in ("\x03", "\x1b"):
        return "q"
    return ch.lower()


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def wrap(text):
    return "\n".join(textwrap.fill(p, width=WRAP) if p.strip() else "" for p in str(text).splitlines()) or "(empty)"


def fmt_duration(seconds):
    if seconds is None:
        return "--"
    minutes = int(round(seconds / 60))
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"


def prompt_row(n_rows):
    try:
        value = input(f"Goto row (0-{n_rows - 1}): ").strip()
    except EOFError:
        return None
    return int(value) if value.isdigit() and int(value) < n_rows else None


class LabelSession:
    def __init__(self, mode, table, column, args):
        self.mode, self.table, self.column, self.args = mode, table, column, args
        self.df = table.df
        self.started = time.monotonic()
        self.labeled_this_session = 0
        self.message = ""

    def unlabeled(self):
        return self.df.index[self.df[self.column].map(is_blank)].tolist()

    def next_unlabeled(self, after):
        todo = self.unlabeled()
        later = [i for i in todo if i > after]
        return later[0] if later else (todo[0] if todo else None)

    def header(self, idx):
        total = len(self.df)
        done = total - len(self.unlabeled())
        minutes = (time.monotonic() - self.started) / 60
        rate = self.labeled_this_session / minutes if minutes > 0 and self.labeled_this_session else 0.0
        eta = (total - done) / rate * 60 if rate > 0 else None
        counts = self.df[self.column].value_counts()
        dist = "  ".join(f"{label}={int(counts.get(label, 0))}" for label in LABELS)
        return (f"{self.mode} | {done} / {total} | {100 * done / total:.1f}% | {rate:.1f} rev/min | "
                f"ETA {fmt_duration(eta)} | {dist}")

    def render(self, idx):
        row = self.df.loc[idx]
        clear_screen()
        print(self.header(idx))
        print("-" * WRAP)
        print(CODEBOOK)
        print("-" * WRAP)
        meta = [f"row {idx}", f"review_id={row['review_id']}", f"bank={row['bank']}", f"sector={row['sector']}"]
        if self.args.show_rating:
            meta.append(f"rating={row['rating']}")
        if not is_blank(row[self.column]):
            meta.append(f"CURRENT LABEL={row[self.column]}")
        print(" | ".join(meta))
        print()
        print(wrap(row["raw_text"]))
        print()
        print(LABEL_CONTROLS)
        for note in (self.table.save_error, self.message):
            if note:
                print(note)
        self.message = ""

    def run(self):
        n = len(self.df)
        if self.args.start_index is not None:
            if not 0 <= self.args.start_index < n:
                raise SystemExit(f"--start-index must be in [0, {n - 1}]")
            idx = self.args.start_index
        else:
            idx = self.next_unlabeled(-1)
        if idx is None:
            print(f"{self.mode}: all {n} rows already labeled. Use --start-index to revisit.")
            return

        while True:
            self.render(idx)
            key = read_key(self.args.require_enter)
            if key in LABEL_KEYS:
                self.df.at[idx, self.column] = LABEL_KEYS[key]
                self.table.save()
                self.labeled_this_session += 1
                if self.args.limit and self.labeled_this_session >= self.args.limit:
                    break
                if idx + 1 < n:
                    idx += 1
                else:
                    nxt = self.next_unlabeled(idx)
                    if nxt is None:
                        break
                    idx = nxt
            elif key == "b":
                idx = max(0, idx - 1)
            elif key == "n":
                nxt = self.next_unlabeled(idx)
                if nxt is None:
                    self.message = "No unlabeled rows remain."
                else:
                    idx = nxt
            elif key == "g":
                target = prompt_row(n)
                if target is None:
                    self.message = "Invalid row number."
                else:
                    idx = target
            elif key == "q":
                break
            elif key:
                self.message = f"Unknown key '{key}'."

        clear_screen()
        if self.table.save_error:
            self.table.save()
        remaining = len(self.unlabeled())
        print(f"{self.mode}: labeled {self.labeled_this_session} this session; {len(self.df) - remaining} / "
              f"{len(self.df)} complete, {remaining} remaining.")
        if self.table.save_error:
            print(self.table.save_error)


def detected_types(masked):
    return ",".join(sorted(set(PLACEHOLDER_RE.findall(str(masked)))))


def import_mask_pii():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from text_pipeline import mask_pii
    return mask_pii


def pick_column(columns, candidates):
    return next((c for c in candidates if c in columns), None)


def extract_pii_positives(force=False):
    if PII_POSITIVES.exists() and not force:
        existing = CsvTable.load(PII_POSITIVES, PII_COLUMNS).df
        verified = ~(existing["missed_pii_flag"].map(is_blank) & existing["false_positive_flag"].map(is_blank))
        if verified.any():
            print(f"{PII_POSITIVES.as_posix()} already has {int(verified.sum())} verified rows; pass --force to overwrite.")
            return

    clean = pd.read_parquet(CLEAN_PARQUET)
    masked_col = pick_column(clean.columns, ["masked_text", "clean_text"])
    raw_col = pick_column(clean.columns, ["raw_text", "content", "text"])
    if raw_col is None:
        pool = pd.read_parquet(POOL_PARQUET)
        pool_raw = pick_column(pool.columns, ["raw_text", "content", "text"])
        if pool_raw is None or "review_id" not in pool.columns:
            raise SystemExit("No raw text column found in train_val_clean.parquet or train_val_pool.parquet")
        raw = pool[["review_id", pool_raw]].rename(columns={pool_raw: "raw_text"})
        raw["review_id"] = raw["review_id"].astype(str)
        raw = raw.drop_duplicates("review_id")
        clean["review_id"] = clean["review_id"].astype(str)
        clean = clean.merge(raw, on="review_id", how="left", validate="one_to_one")
        raw_col = "raw_text"

    if masked_col is None:
        mask_pii = import_mask_pii()
        clean["masked_text"] = clean[raw_col].map(lambda t: mask_pii(t)[0])
        masked_col = "masked_text"

    hits = clean[clean[masked_col].astype(str).map(lambda t: PLACEHOLDER_RE.search(t) is not None)]
    out = pd.DataFrame({
        "review_id": hits["review_id"].astype(str).to_numpy(),
        "raw_text": hits[raw_col].fillna("").astype(str).to_numpy(),
        "masked_text": hits[masked_col].astype(str).to_numpy(),
        "detected_pii_types": hits[masked_col].map(detected_types).to_numpy(),
        "missed_pii_flag": "",
        "false_positive_flag": "",
    })
    if (out["raw_text"] == "").any():
        print(f"Warning: {int((out['raw_text'] == '').sum())} positives have no raw text match in the pool.")
    CsvTable(PII_POSITIVES, out, "utf-8", "\r\n" if os.name == "nt" else "\n").save()
    print(f"Wrote {len(out)} PII-positive rows to {PII_POSITIVES.as_posix()}")


class PiiSession:
    def __init__(self, tables, args):
        self.tables = tables
        self.args = args
        self.items = [(name, t, i) for name, t in tables for i in t.df.index]
        self.judged = {}
        self.message = ""

    @staticmethod
    def unverified(table, i):
        row = table.df.loc[i]
        return is_blank(row["missed_pii_flag"]) or is_blank(row["false_positive_flag"])

    def next_unverified(self, after):
        for pos in range(after + 1, len(self.items)):
            _, table, i = self.items[pos]
            if self.unverified(table, i):
                return pos
        return None

    def tally(self):
        # Last judgment per row this session, so re-judging a row after [b] is not double counted.
        values = list(self.judged.values())
        return "  ".join(f"{name}={values.count(name)}" for name in PII_KEY_NAMES.values())

    def remaining(self):
        return sum(self.unverified(t, i) for _, t, i in self.items)

    def render(self, pos):
        name, table, i = self.items[pos]
        row = table.df.loc[i]
        clear_screen()
        tally = self.tally()
        print(f"pii | item {pos + 1} / {len(self.items)} | {self.remaining()} unverified | session: {tally}")
        print("-" * WRAP)
        meta = [f"{name} row {i}", f"review_id={row['review_id']}", f"detected={row['detected_pii_types'] or '(none)'}"]
        if not self.unverified(table, i):
            meta.append(f"CURRENT missed={row['missed_pii_flag']} false_pos={row['false_positive_flag']}")
        print(" | ".join(meta))
        print("\nRAW TEXT:")
        print(wrap(row["raw_text"]))
        print("\nMASKED TEXT:")
        print(wrap(row["masked_text"]))
        print()
        print(PII_CONTROLS)
        for note in (table.save_error, self.message):
            if note:
                print(note)
        self.message = ""

    def run(self):
        pos = self.next_unverified(-1)
        if pos is None:
            print("pii: nothing left to verify.")
            return
        history = []
        while True:
            self.render(pos)
            key = read_key(self.args.require_enter)
            if key in PII_KEYS:
                _, table, i = self.items[pos]
                table.df.at[i, "missed_pii_flag"], table.df.at[i, "false_positive_flag"] = PII_KEYS[key]
                table.save()
                self.judged[pos] = PII_KEY_NAMES[key]
                history.append(pos)
                nxt = self.next_unverified(pos)
                if nxt is None:
                    nxt = self.next_unverified(-1)
                if nxt is None:
                    break
                pos = nxt
            elif key == "b":
                if history:
                    pos = history.pop()
                elif pos > 0:
                    pos -= 1
            elif key == "q":
                break
            elif key:
                self.message = f"Unknown key '{key}'."

        clear_screen()
        for _, table in self.tables:
            if table.save_error:
                table.save()
                if table.save_error:
                    print(f"{table.path.as_posix()}: {table.save_error}")
        print(f"pii session tally: {self.tally()}")
        print(f"{self.remaining()} rows still unverified.")


def distribution(series, values):
    filled = series[~series.map(is_blank)]
    counts = filled.value_counts()
    parts = [f"{v}={int(counts.get(v, 0))}" for v in values]
    other = int((~filled.isin(values)).sum())
    if other:
        parts.append(f"INVALID={other}")
    return len(filled), "  ".join(parts)


def print_status():
    rows = []
    for path, column in ((GOLD_A1, "annotator_1_label"), (GOLD_A2, "annotator_2_label")):
        if not path.exists():
            rows.append((path.name, "missing", ""))
            continue
        df = CsvTable.load(path, [column]).df
        done, dist = distribution(df[column], LABELS)
        rows.append((path.name, f"{done} / {len(df)}", dist))
    for path in (PII_POSITIVES, PII_SAMPLE):
        if not path.exists():
            rows.append((path.name, "not extracted yet", ""))
            continue
        df = CsvTable.load(path, PII_COLUMNS).df
        done = int((~df["missed_pii_flag"].map(is_blank) & ~df["false_positive_flag"].map(is_blank)).sum())
        missed = int((df["missed_pii_flag"] == "1").sum())
        false_pos = int((df["false_positive_flag"] == "1").sum())
        rows.append((path.name, f"{done} / {len(df)}", f"missed_pii={missed}  false_positive={false_pos}"))
    width = max(len(r[0]) for r in rows)
    progress_width = max(len(r[1]) for r in rows)
    for name, progress, dist in rows:
        print(f"{name:<{width}}  {progress:<{progress_width}}  {dist}")


def parse_args():
    parser = argparse.ArgumentParser(description="1-key annotation and PII audit tool for the gold and PII sets.")
    parser.add_argument("--mode", required=True,
                        choices=["status", "annotator1", "annotator2", "extract-pii-positives", "pii"])
    parser.add_argument("--start-index", type=int, default=None, help="0-based row to start at")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many labels")
    parser.add_argument("--show-rating", action="store_true", help="show star rating (hidden by default)")
    parser.add_argument("--require-enter", action="store_true", help="read keys with input() instead of 1-key")
    parser.add_argument("--target", choices=["positives", "sample", "both"], default="both")
    parser.add_argument("--force", action="store_true", help="overwrite verified pii_positives_to_verify.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "status":
        print_status()
    elif args.mode == "annotator1":
        table = CsvTable.load(GOLD_A1, ["review_id", "raw_text", "bank", "sector", "rating", "annotator_1_label"])
        LabelSession("annotator1", table, "annotator_1_label", args).run()
    elif args.mode == "annotator2":
        table = CsvTable.load(GOLD_A2, ["review_id", "raw_text", "bank", "sector", "rating", "annotator_2_label"])
        LabelSession("annotator2", table, "annotator_2_label", args).run()
    elif args.mode == "extract-pii-positives":
        extract_pii_positives(force=args.force)
    elif args.mode == "pii":
        tables = []
        if args.target in ("positives", "both"):
            if not PII_POSITIVES.exists():
                extract_pii_positives()
            tables.append(("positives", CsvTable.load(PII_POSITIVES, PII_COLUMNS)))
        if args.target in ("sample", "both"):
            tables.append(("sample", CsvTable.load(PII_SAMPLE, PII_COLUMNS)))
        PiiSession(tables, args).run()


if __name__ == "__main__":
    main()
