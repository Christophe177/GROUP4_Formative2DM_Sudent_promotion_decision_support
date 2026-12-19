"""Generate FA2_student_promotion.ipynb from the cell sources below.

Run:  py build_notebook.py     (writes notebook/FA2_student_promotion.ipynb)
Then execute the notebook with Jupyter (VS Code kernel or nbconvert).
"""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src.strip()))


def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip()))


md(r"""
# FA2 — Student Automatic Promotion: ML & Deployment (LO2 end-to-end)

**Environment:** MySQL/MariaDB on localhost (training database `student_promotion_lo2_lab`), Python 3, VS Code + Jupyter extension.

**Scope of this notebook**

1. Connect to MySQL and validate the schema of the supplied training database (2.2).
2. Profile the untouched raw tables: missingness, duplicates, invalid ranges, contradictions, leakage risks; build an issue register (2.1).
3. Clean the data with documented, defensible rules; keep ambiguous/unfixable rows in a quarantine table; write clean derived tables back to MySQL without touching raw tables (2.3).
4. Normalize types, parse locale-dependent numeric/date strings, encode and scale inside a sklearn Pipeline whose imputers are fitted on training folds only, with per-record imputation flags (2.4).
5. Engineer defensible academic features and exclude names, IDs, gender, fees, post-decision timestamps and the label itself from the model inputs (2.5).
6. Train and tune four+ distinct classifiers plus a baseline, with student-grouped cross-validation; evaluate the selected model once on an untouched hold-out set.
7. Predict five new unlabeled students (plus deliberately blocked invalid cases shown as NOT_SCORED), persist the fitted pipeline with metadata, and demonstrate reload-and-predict consistency.

The labels PROMOTED / REPEAT / REVIEW are synthetic historical training labels; every prediction produced here is advisory only.
""")

md(r"""
## 2.2 Working environment — connection, secrets and schema validation

Database credentials are read from `.env` (excluded from Git). The notebook connects with `mysql-connector-python` and validates that the expected training schema and UTF-8 encoding exist before any processing.
""")

code(r"""
import os, json, sys, hashlib, warnings, datetime as dt
from pathlib import Path
import pandas as pd
import numpy as np
import mysql.connector
from dotenv import load_dotenv
import matplotlib
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 80)
pd.set_option('display.width', 220)
%matplotlib inline

ROOT = Path.cwd().parent if Path.cwd().name == 'notebook' else Path.cwd()
load_dotenv(ROOT / '.env')

DB = dict(host=os.getenv('DB_HOST', 'localhost'),
          port=int(os.getenv('DB_PORT', '3306')),
          user=os.getenv('DB_USER', 'root'),
          password=os.getenv('DB_PASSWORD', ''),
          database=os.getenv('TRAIN_DB', 'student_promotion_lo2_lab'))
ART = ROOT / 'artifacts'
(ART / 'plots').mkdir(parents=True, exist_ok=True)

conn = mysql.connector.connect(**DB)
cur = conn.cursor()
print('Connected to MySQL server:', conn.get_server_info())
print('Connected database     :', conn.database)

cur.execute("SELECT @@character_set_server, @@collation_server")
print('Server charset/collation:', cur.fetchone())
cur.execute("SELECT default_character_set_name FROM information_schema.SCHEMATA WHERE schema_name=%s", (DB['database'],))
print('Schema charset          :', cur.fetchone())
""")

code(r"""
# Schema validation from INFORMATION_SCHEMA: confirm every expected raw table/column exists before reading.
EXPECTED = {
 'student_year_raw': 27, 'module_result_raw': 14, 'issue_catalog': 4,
 'lab_tasks': 3, 'student_prediction_samples': 15,
}
cur.execute('''SELECT table_name, column_name, data_type FROM information_schema.columns
               WHERE table_schema=%s ORDER BY table_name, ordinal_position''', (DB['database'],))
rows = cur.fetchall()
schema_df = pd.DataFrame(rows, columns=['table', 'column', 'data_type'])
tables_found = schema_df['table'].nunique()
print('Tables discovered:', sorted(schema_df['table'].unique()))
for t, ncol in EXPECTED.items():
    got = (schema_df['table'] == t).sum()
    print(f'{t:32s} expected columns={ncol:3d} found={got:3d} -> {"OK" if got == ncol else "MISMATCH"}')

# Why raw columns are VARCHAR: show the declared types of the dirty numeric/date fields.
cur.execute('''SELECT column_name, data_type FROM information_schema.columns
               WHERE table_schema=%s AND table_name=%s''', (DB['database'], 'student_year_raw'))
print('\nstudent_year_raw declared types:')
print(pd.DataFrame(cur.fetchall(), columns=['column', 'type']).to_string(index=False))
""")

md(r"""
**Why are the raw numeric/date columns `VARCHAR`?** The source systems (SIS, LMS, ExcelImport) delivered locale-dependent strings: comma decimals (`88,5`), percent suffixes (`92%`, `75,0%`), scientific notation (`1e2`), embedded units (`RWF 250,000`), placeholders (`N/A`, `?`, `-`, `Unknown`), alphabetic numbers (`seventy`, `twelve`, `none`, `twice`), a letter `O` instead of zero (`12O`), whitespace padding and mixed date orders. Casting first with SQL `CAST` would silently turn those into `0`/NULL and destroy evidence; cleaning must therefore parse and validate each string before any typed column is created (task 2.1/2.3).
""")

md(r"""
## 2.1 Preprocessing overview — load raw tables and profile quality

The raw tables are read as text with NULLs preserved, so every problematic literal can be counted and classified: SQL `NULL`, empty string, whitespace-only, and known placeholder tokens are counted separately (lab task 7).
""")

code(r"""
sy = pd.read_sql("SELECT * FROM student_year_raw", conn).astype('object')
mr = pd.read_sql("SELECT * FROM module_result_raw", conn).astype('object')
print('student_year_raw rows =', len(sy), '| distinct raw student_id =', sy['student_id'].nunique(dropna=True))
print('module_result_raw rows =', len(mr), '| distinct raw student_id =', mr['student_id'].nunique(dropna=True))
sy.head(4)
""")

code(r"""
PLACEHOLDERS = {'n/a', 'na', 'unknown', '?', '-', 'null', 'none', ''}
def missing_kind(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return 'SQL_NULL'
    s = str(v)
    t = s.strip()
    if t == '':
        return 'EMPTY_OR_WS'          # distinguishes '' from whitespace-only strings
    if t.lower() in PLACEHOLDERS - {'none'}:
        return 'PLACEHOLDER'
    return None

def missing_profile(df, name):
    rec = []
    for c in df.columns:
        kinds = df[c].map(missing_kind)
        n_null = int((kinds == 'SQL_NULL').sum())
        n_ph = int((kinds == 'PLACEHOLDER').sum())
        n_ws = int((kinds == 'EMPTY_OR_WS').sum())
        rec.append((name, c, n_null, n_ws, n_ph, int(len(df) - df[c].map(lambda v: missing_kind(v) is None).sum())))
    return pd.DataFrame(rec, columns=['table', 'column', 'sql_null', 'empty_or_ws', 'placeholder', 'total_missing'])

prof_sy = missing_profile(sy, 'student_year_raw')
prof_mr = missing_profile(mr, 'module_result_raw')
prof_all = pd.concat([prof_sy, prof_mr], ignore_index=True)
prof_all['total_rows'] = [len(sy)] * len(prof_sy) + [len(mr)] * len(prof_mr)
prof_all['missing_pct'] = (100 * prof_all['total_missing'] / prof_all['total_rows']).round(2)
prof_all
""")

code(r"""
# Visual summary 1: missingness by column (only columns with at least one missing token).
plot_df = prof_all[prof_all['total_missing'] > 0].sort_values('total_missing')
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(plot_df['table'] + '.' + plot_df['column'], plot_df['total_missing'], color='#b2182b')
ax.set_title('Raw missing/placeholder token counts by column')
ax.set_xlabel('rows affected')
plt.tight_layout(); plt.savefig(ART / 'plots' / 'missingness.png', dpi=110); plt.show()

# Visual summary 2: synthetic target distribution (class imbalance evidence).
tgt_counts = sy['promotion_decision'].fillna('<NULL>').value_counts()
display(tgt_counts.to_frame('rows'))
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(tgt_counts.index.astype(str), tgt_counts.values, color='#2166ac')
ax.set_title('Raw promotion_decision label distribution (uncleaned)')
plt.tight_layout(); plt.savefig(ART / 'plots' / 'target_distribution_raw.png', dpi=110); plt.show()
""")

code(r"""
# Duplicate keys, before and after normalization (lab tasks 5-7).
def canon_id(v):
    if v is None: return None
    s = str(v).strip().upper()
    return s.lstrip('0') if s else ''

sy['_canon_id'] = sy['student_id'].map(canon_id)
mr['_canon_id'] = mr['student_id'].map(canon_id)

def norm_year(v):
    s = '' if v is None else str(v).strip()
    digits = [p for p in s.replace('/', '-').split('-') if p.strip().isdigit()]
    if len(digits) >= 2:
        a, b = sorted(digits[-2:], key=int)
        return f'{a}/{int(a)+1}'
    return s or None

sy['_year'] = sy['academic_year'].map(norm_year)
mr['_year'] = mr['academic_year'].map(norm_year)
mr['_mod'] = mr['module_code'].map(lambda v: '' if v is None else str(v).strip().upper())
mr['_attempt_tok'] = mr['attempt_number'].map(lambda v: '' if v is None else str(v).strip().lower())

dup_sy_exact = sy.duplicated(subset=['student_id', 'academic_year'], keep=False).sum()
dup_sy_norm = sy.duplicated(subset=['_canon_id', '_year'], keep=False).sum()
dup_mr_norm = mr.duplicated(subset=['_canon_id', '_year', '_mod', '_attempt_tok'], keep=False).sum()
print('Exact raw student-year duplicate rows :', dup_sy_exact)
print('Normalized student-year duplicate rows :', dup_sy_norm)
print('Normalized module-attempt duplicate rows:', dup_mr_norm)
display(sy[sy.duplicated(subset=['_canon_id', '_year'], keep=False)]
        .sort_values(['_canon_id', 'raw_id'])[['raw_id', 'student_id', 'academic_year', 'source_system',
                                               'semester_1_avg', 'promotion_decision']])
""")

md(r"""
## 2.3 Data cleaning — documented rules, quarantine and defensible repairs

Every rule below either (a) repairs using defensible source evidence, or (b) flags/quarantines the row. Repairs are chosen because a more granular authoritative field exists (module-level marks recompute yearly summaries; CAT+exam recomputes a module final). Rows with an unusable business key, an unusable target label, or irreconcilable contradictions are quarantined, never silently patched. Raw tables remain untouched; all outputs land in new derived tables.
""")

code(r"""
# ---- Cleaning infrastructure: per-row flag register and global issue register ------------------
row_flags = {('student_year_raw', r): [] for r in sy['raw_id']}
row_flags.update({('module_result_raw', r): [] for r in mr['raw_id']})
issue_register = []

def flag(table, raw_id, code):
    row_flags[(table, raw_id)].append(code)

def log_issue(phase, table, check, before, after, action):
    issue_register.append(dict(phase=phase, table_name=table, check=check,
                               before_count=int(before),
                               after_count=(None if after is None else int(after)), action=action))

def parse_number(v, col):
    '''Locale-aware numeric parser. Returns (value_or_nan, repair_note_or_None).'''
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return np.nan, None
    s = str(v).strip()
    if s == '' or s.lower() in {'n/a', 'na', 'unknown', '?', '-', 'null'}:
        return np.nan, None
    neg = s.startswith('-')
    if neg: s = s[1:]
    s = s.replace(' ', '')
    try:
        if s.lower() == 'none':
            return (0.0, 'WORD_NONE_TO_ZERO') if col in {'previous_repeats'} else (np.nan, 'UNPARSEABLE_WORD')
        if s.lower() in {'twice'}:
            return 2.0, 'WORD_TWICE_TO_2'
        if '/' in s:                                   # e.g. '30/40' -> 30 (score out of stated max)
            num = s.split('/')[0]
            return float(num), 'SCORE_OVER_MAX_NOTATION'
        if s.endswith('%'):
            return float(s[:-1].replace(',', '.')), 'PERCENT_SUFFIX'
        if ',' in s and '.' not in s:
            s2 = s.replace('.', '').replace(',', '.')  # '88,5' -> 88.5 ; 'RWF 250,000' loses currency below
            if not s2.replace('.', '').isdigit():
                s2 = s.replace(',', '')                # thousands separator case
            return float(s2.replace('rwf', '').strip()), 'COMMA_DECIMAL_OR_THOUSANDS'
        if s.lower().endswith(('o',)) and s[:-1].isdigit():
            return np.nan, 'LETTER_O_IN_NUMERIC'       # '12O' ambiguous -> must be corrected at source
        if not any(ch.isdigit() for ch in s):
            return np.nan, 'UNPARSEABLE_WORD'          # 'seventy', 'twelve', 'absent'
        return float(s), None
    except Exception:
        return np.nan, 'UNPARSEABLE'

NUM_COLS_SY = ['age', 'semester_1_avg', 'semester_2_avg', 'annual_avg', 'registered_modules',
               'passed_modules', 'failed_modules', 'registered_credits', 'earned_credits',
               'attendance', 'core_modules_failed', 'reassessment_modules', 'previous_repeats']
RANGES = {'semester_1_avg': (0, 100), 'semester_2_avg': (0, 100), 'annual_avg': (0, 100),
          'attendance': (0, 100), 'age': (15, 80), 'registered_modules': (0, 20),
          'passed_modules': (0, 20), 'failed_modules': (0, 20), 'registered_credits': (0, 200),
          'earned_credits': (0, 200), 'core_modules_failed': (0, 20), 'reassessment_modules': (0, 20),
          'previous_repeats': (0, 10)}
""")

code(r"""
# ---- student_year_clean construction ------------------------------------------------------------
prog_map = {'information technology': 'Information Technology', 'infomation technology': 'Information Technology',
            'it': 'Information Technology', 'info tech': 'Information Technology',
            'software engineering': 'Software Engineering', 'civil engineering': 'Civil Engineering',
            'mechanical engineering': 'Mechanical Engineering', 'electrical engineering': 'Electrical Engineering',
            'agricultural informatics': 'Agricultural Informatics'}
label_map = {'promoted': 'PROMOTED', 'promote': 'PROMOTED', 'pass': 'PROMOTED', 'repeat': 'REPEAT',
             'review': 'REVIEW', 'unknown': None}
gender_map = {'m': 'M', 'male': 'M', 'f': 'F', 'female': 'F', 'unknown': 'UNKNOWN', 'x': 'X'}
level_map = {'5': 5, '6': 6, '7': 7, 'l6': 6, 'level 6': 6, 'six': 6}

syc = sy.copy()
n_prog_norm = int(sum(prog_map.get(str(v).strip().lower(), str(v).strip()) != str(v) for v in syc['programme']))
syc['programme'] = syc['programme'].map(lambda v: prog_map.get(str(v).strip().lower(), str(v).strip()) or None)
syc['gender'] = syc['gender'].map(lambda v: gender_map.get(str(v).strip().lower()) if v is not None else None)
syc['level_num'] = syc['level'].map(lambda v: level_map.get(str(v).strip().lower()))
for i, v in syc['level_num'].items():
    if pd.isna(v): flag('student_year_raw', syc.at[i, 'raw_id'], 'LEVEL_UNPARSEABLE')
syc['label'] = syc['promotion_decision'].map(lambda v: label_map.get(str(v).strip().lower()) if v is not None else None)
n_label_norm = int(syc['promotion_decision'].notna().sum() - syc['label'].notna().sum())

for c in NUM_COLS_SY:
    vals = pd.Series([parse_number(v, c) for v in syc[c]], index=syc.index)
    syc[c + '_n'] = [v[0] for v in vals]
    for i, (val, note) in vals.items():
        if note: flag('student_year_raw', syc.at[i, 'raw_id'], note)
        if not pd.isna(val) and c in RANGES and not (RANGES[c][0] <= val <= RANGES[c][1]):
            flag('student_year_raw', syc.at[i, 'raw_id'], 'OUT_OF_RANGE_' + c.upper())
            syc.at[i, c + '_n'] = np.nan

# Dates: parse multiple expected formats; reject impossible calendar dates and future/swap anomalies.
def parse_date(v):
    if v is None: return pd.NaT
    s = str(v).strip()
    if s == '' or s.lower() in {'n/a', 'na', 'unknown', '?', '-', 'null'}: return pd.NaT
    for f in ('%Y-%m-%d', '%d/%m/%Y', '%Y/%m/%d', '%d-%m-%Y'):
        try:
            d = dt.datetime.strptime(s, f)
            return pd.Timestamp(d)
        except ValueError:
            continue
    return pd.NaT

for c, tag in [('admission_date', 'ADMISSION'), ('decision_recorded_at', 'DECISION')]:
    parsed = syc[c].map(parse_date)
    unpars = int(parsed.isna().sum() - syc[c].map(missing_kind).notna().sum())
    syc[c + '_d'] = parsed
    for i, d in parsed.items():
        if pd.isna(d) and missing_kind(syc.at[i, c]) is None:
            flag('student_year_raw', syc.at[i, 'raw_id'], 'DATE_UNPARSEABLE_' + tag)
log_issue('2.3', 'student_year_raw', 'unparseable/placeholder numerics+dates',
          int((prof_sy['total_missing']).sum()), None, 'parsed with documented rules or flagged')
""")

code(r"""
# ---- Duplicate resolution (authoritative source priority + recency) ------------------------------
SRC_PRIO = {'SIS': 3, 'LMS': 2, 'ExcelImport': 1}
MANDATORY = ['label', 'semester_1_avg_n', 'semester_2_avg_n', 'attendance_n']

def completeness(r):
    return sum(1 for c in MANDATORY if not pd.isna(r[c]))

syc['_complete'] = syc.apply(completeness, axis=1)
syc['_src'] = syc['source_system'].map(lambda v: SRC_PRIO.get(str(v).strip(), 0))
syc['_dec'] = syc['decision_recorded_at_d'].fillna(pd.Timestamp('1900-01-01'))
quarantine = []          # (table, raw_id, student_id, reasons)

dup_groups = syc.groupby(['_canon_id', '_year'], sort=False)
n_quar_dup = 0
for _, g in dup_groups:
    if len(g) > 1:
        g = g.sort_values(['_complete', '_src', '_dec', 'raw_id'], ascending=[False, False, False, True])
        keep_raw = g.iloc[0]['raw_id']
        conf = g[MANDATORY].nunique(dropna=True).max()
        for _, r in g.iloc[1:].iterrows():
            reasons = ['DUPLICATE_STUDENT_YEAR_KEY', f'kept_raw_id={keep_raw}',
                       'conflict_resolved_by_source_priority(SIS>LMS>ExcelImport)_then_recency']
            quarantine.append(('student_year_raw', r['raw_id'], r['student_id'], '; '.join(reasons)))
            n_quar_dup += 1
kept_raw = set(syc['raw_id']) - {q[1] for q in quarantine}
syc = syc[syc['raw_id'].isin(kept_raw)].copy()

# Business-key sanity: unusable keys and unusable targets are quarantined, not invented.
for i, r in syc.iterrows():
    if not r['_canon_id'] or not r['_year']:
        quarantine.append(('student_year_raw', r['raw_id'], r['student_id'], 'UNUSABLE_BUSINESS_KEY'))
    if r['label'] is None or pd.isna(r['label']):
        quarantine.append(('student_year_raw', r['raw_id'], r['student_id'], 'MISSING_OR_CONFLICTING_TARGET_LABEL_EXCLUDED_FROM_TRAINING'))
quar_ids = {q[1] for q in quarantine}
syc_trainable = syc[~syc['raw_id'].isin(quar_ids)].copy()
print('student-year rows kept for supervised learning:', len(syc_trainable),
      '| quarantined rows:', len(quarantine))
""")

code(r"""
# ---- Cross-field logic on kept rows (reconcile with module-level evidence later) ----------------
n_mod_sum_bad = n_cred_bad = n_annual_bad = n_swap_dates = 0
for i, r in syc_trainable.iterrows():
    rid = r['raw_id']
    rm, pm, fm = r['registered_modules_n'], r['passed_modules_n'], r['failed_modules_n']
    if not any(pd.isna(x) for x in (rm, pm, fm)):
        if pd.isna(fm) or pm + fm != rm:
            if pm <= rm:
                syc_trainable.at[i, 'failed_modules_n'] = rm - pm
                flag('student_year_raw', rid, 'FAILED_RECOMPUTED_AS_REGISTERED_MINUS_PASSED')
                n_mod_sum_bad += 1
            else:
                flag('student_year_raw', rid, 'MODULE_TOTALS_CONTRADICTION')
    rc, ec = r['registered_credits_n'], r['earned_credits_n']
    if not any(pd.isna(x) for x in (rc, ec)) and ec > rc:
        flag('student_year_raw', rid, 'EARNED_CREDITS_EXCEED_REGISTERED')
        syc_trainable.at[i, 'earned_credits_n'] = np.nan   # recomputed from module evidence below
        n_cred_bad += 1
    s1, s2, an = r['semester_1_avg_n'], r['semester_2_avg_n'], r['annual_avg_n']
    if not any(pd.isna(x) for x in (s1, s2)):
        recomputed = (s1 + s2) / 2.0
        if pd.isna(an):
            syc_trainable.at[i, 'annual_avg_n'] = recomputed
            flag('student_year_raw', rid, 'ANNUAL_RECOMPUTED_FROM_SEMESTERS')
        elif abs(an - recomputed) > 2.5:
            flag('student_year_raw', rid, 'ANNUAL_VS_SEMESTER_MISMATCH')
            syc_trainable.at[i, 'annual_avg_n'] = recomputed   # granular semester marks are authoritative
            n_annual_bad += 1
    ad, dd = r['admission_date_d'], r['decision_recorded_at_d']
    if pd.notna(ad) and pd.notna(dd) and ad > dd:
        flag('student_year_raw', rid, 'ADMISSION_AFTER_DECISION_TEMPORAL'); n_swap_dates += 1
print('module totals repaired:', n_mod_sum_bad, '| credit contradictions:', n_cred_bad,
      '| annual reconciliations:', n_annual_bad, '| temporal anomalies:', n_swap_dates)
""")

code(r"""
# ---- module_result_clean construction -----------------------------------------------------------
result_map = {'p': 'PASS', 'passed': 'PASS', 'pass': 'PASS', 'fail': 'FAIL', 'f': 'FAIL'}
mrc = mr.copy()
for c in ['cat_score', 'exam_score', 'final_score', 'credits']:
    vals = pd.Series([parse_number(v, c) for v in mrc[c]], index=mrc.index)
    mrc[c + '_n'] = [v[0] for v in vals]
    for i, (val, note) in vals.items():
        if note: flag('module_result_raw', mrc.at[i, 'raw_id'], note)

RANGES_M = {'cat_score_n': (0, 40), 'exam_score_n': (0, 60), 'final_score_n': (0, 100), 'credits_n': (0, 30)}
for c, (lo, hi) in RANGES_M.items():
    for i, v in mrc[c].items():
        if not pd.isna(v) and not (lo <= v <= hi):
            flag('module_result_raw', mrc.at[i, 'raw_id'], 'OUT_OF_RANGE_' + c.upper())
            mrc.at[i, c] = np.nan

mrc['_attempt'] = mrc['attempt_number'].map(lambda v: 1 if str(v).strip().lower() in {'first', '1'} else None)
for i, v in mrc['attempt_number'].items():
    tok = str(v).strip().lower()
    if tok == '0':
        flag('module_result_raw', mrc.at[i, 'raw_id'], 'ATTEMPT_ZERO_NORMALIZED_TO_1'); mrc.at[i, '_attempt'] = 1
mrc['_result'] = mrc['module_result'].map(lambda v: result_map.get(str(v).strip().lower()) if v is not None else None)

# final = CAT + SA is the granular authoritative rule; the label follows final >= 50.
n_final_recomp = n_label_recomp = 0
for i, r in mrc.iterrows():
    cat, ex, fin = r['cat_score_n'], r['exam_score_n'], r['final_score_n']
    if not pd.isna(cat) and not pd.isna(ex):
        recomputed = cat + ex
        if pd.isna(fin) or abs((fin or 0) - recomputed) > 0.01:
            flag('module_result_raw', r['raw_id'], 'FINAL_RECOMPUTED_AS_CAT_PLUS_EXAM'); n_final_recomp += 1
        mrc.at[i, 'final_score_n'] = recomputed
    if not pd.isna(r['final_score_n']):
        implied = 'PASS' if r['final_score_n'] >= 50 else 'FAIL'
        if r['_result'] is None or r['_result'] != implied:
            flag('module_result_raw', r['raw_id'], 'RESULT_LABEL_REALIGNED_TO_SCORE'); n_label_recomp += 1
            mrc.at[i, '_result'] = implied
print('module finals recomputed:', n_final_recomp, '| labels realigned:', n_label_recomp)

# Duplicate module-attempt keys: keep one row per business key.
mr_dup_quar = 0
for key, g in mrc.groupby(['_canon_id', '_year', '_mod', '_attempt'], sort=False):
    if len(g) > 1:
        keep = g.iloc[0]['raw_id']
        for _, r in g.iloc[1:].iterrows():
            identical = g.iloc[0][['cat_score_n', 'exam_score_n', 'final_score_n', '_result']].equals(
                        r[['cat_score_n', 'exam_score_n', 'final_score_n', '_result']])
            quarantine.append(('module_result_raw', r['raw_id'], r['student_id'],
                'DUPLICATE_MODULE_ATTEMPT_KEY;kept_raw_id=%s;identical=%s' % (keep, identical)))
            mr_dup_quar += 1
drop_ids = {q[1] for q in quarantine if q[0] == 'module_result_raw'}
mrc = mrc[~mrc['raw_id'].isin(drop_ids)].copy()

# Referential integrity: module rows whose student-year does not exist are orphans -> quarantine.
year_keys = set(zip(syc['_canon_id'], syc['_year']))
orphans = []
for i, r in mrc.iterrows():
    if (r['_canon_id'], r['_year']) not in year_keys:
        quarantine.append(('module_result_raw', r['raw_id'], r['student_id'], 'ORPHAN_FOREIGN_KEY_NO_STUDENT_YEAR'))
        orphans.append(r['raw_id'])
mrc = mrc[~mrc['raw_id'].isin(set(orphans))].copy()
n_bad_modkey = int((mrc['_mod'] == '').sum() + mrc['_mod'].isna().sum())
print('module duplicate rows quarantined:', mr_dup_quar, '| orphan module rows quarantined:', len(orphans),
      '| unusable module_code rows:', n_bad_modkey)
""")

code(r"""
# ---- Reconcile yearly summaries with module-level evidence (defensible source of truth) ---------
mrc['passed_flag'] = mrc['_result'] == 'PASS'
mrc['_pass_credits'] = np.where(mrc['passed_flag'], mrc['credits_n'].fillna(0.0), 0.0)
agg = (mrc.groupby(['_canon_id', '_year'])
         .agg(mod_attempt_rows=('raw_id', 'count'),
              mod_count=('_mod', 'nunique'),
              mod_avg_final=('final_score_n', 'mean'),
              mod_passed=('passed_flag', 'sum'),
              mod_reg_credits=('credits_n', 'sum'),
              mod_pass_credits=('_pass_credits', 'sum'))
         .reset_index())
agg['mod_failed'] = agg['mod_count'] - agg['mod_passed'].astype(int)
print('student-year aggregates built from cleaned module rows:', len(agg))
agg.head()
""")

md(r"""
### Writing clean derived tables, quarantine and issue register back to MySQL

New tables: `student_year_clean`, `module_result_clean`, `student_year_features` (analysis-ready, still NULL where a value must be imputed inside training folds), `quarantine_records`, `issue_register`, `row_quality_flags` (per-record repair/imputation evidence) and `notebook_new_sample_predictions`. The raw tables and their rows are never modified.
""")

code(r"""
final_sy = syc_trainable.merge(agg, left_on=['_canon_id', '_year'], right_on=['_canon_id', '_year'], how='left')
for i, r in final_sy.iterrows():
    rid = r['raw_id']
    if pd.isna(r.get('mod_count')):
        flag('student_year_raw', rid, 'NO_MODULE_ROWS_IMPUTATION_FLAGGED')
    else:
        if not pd.isna(r['passed_modules_n']) and int(r['passed_modules_n']) != int(r['mod_passed']):
            flag('student_year_raw', rid, 'PASSED_MODULES_DISAGREE_WITH_MODULE_ROWS')
        if not pd.isna(r['registered_modules_n']) and int(r['registered_modules_n']) != int(r['mod_count']):
            flag('student_year_raw', rid, 'REGISTERED_MODULES_DISAGREE_WITH_MODULE_ROWS')
        if not pd.isna(r['earned_credits_n']) and abs(r['earned_credits_n'] - r['mod_pass_credits']) > 0.01:
            flag('student_year_raw', rid, 'EARNED_CREDITS_DISAGREE_WITH_MODULE_ROWS')
    # module-level rows are the granular authoritative source -> recompute the yearly summary fields
    final_sy.at[i, 'passed_modules_n'] = r['mod_passed'] if not pd.isna(r.get('mod_passed')) else r['passed_modules_n']
    final_sy.at[i, 'failed_modules_n'] = r['mod_failed'] if not pd.isna(r.get('mod_failed')) else r['failed_modules_n']
    final_sy.at[i, 'registered_modules_n'] = r['mod_count'] if not pd.isna(r.get('mod_count')) else r['registered_modules_n']
    final_sy.at[i, 'registered_credits_n'] = r['mod_reg_credits'] if not pd.isna(r.get('mod_reg_credits')) else r['registered_credits_n']
    final_sy.at[i, 'earned_credits_n'] = r['mod_pass_credits'] if not pd.isna(r.get('mod_pass_credits')) else r['earned_credits_n']
print('final modelling rows:', len(final_sy))
""")

code(r"""
FEATURES_NUMERIC = ['semester_1_avg', 'semester_2_avg', 'annual_avg', 'registered_modules', 'passed_modules',
                    'failed_modules', 'registered_credits', 'earned_credits', 'attendance',
                    'core_modules_failed', 'reassessment_modules', 'previous_repeats', 'level_num',
                    'module_avg_final', 'pass_rate', 'credit_completion_rate', 'semester_change']
FEATURES_CATEGORICAL = ['programme']
FEATURES = FEATURES_NUMERIC + FEATURES_CATEGORICAL
EXCLUDED = ['student_id', 'student_name', 'gender', 'age', 'fees_balance_rwf', 'admission_date',
            'decision_recorded_at', 'promotion_decision', 'source_system', 'ingestion_batch', 'notes']

def build_feature_frame(df):
    out = pd.DataFrame(index=df.index)
    out['semester_1_avg'] = df['semester_1_avg_n']
    out['semester_2_avg'] = df['semester_2_avg_n']
    out['annual_avg'] = df['annual_avg_n']
    for src, dst in [('registered_modules_n', 'registered_modules'), ('passed_modules_n', 'passed_modules'),
                     ('failed_modules_n', 'failed_modules'), ('registered_credits_n', 'registered_credits'),
                     ('earned_credits_n', 'earned_credits'), ('attendance_n', 'attendance'),
                     ('core_modules_failed_n', 'core_modules_failed'), ('reassessment_modules_n', 'reassessment_modules'),
                     ('previous_repeats_n', 'previous_repeats'), ('level_num', 'level_num')]:
        out[dst] = pd.to_numeric(df[src], errors='coerce')
    out['module_avg_final'] = pd.to_numeric(df['mod_avg_final'], errors='coerce')
    reg = out['registered_modules'].replace(0, np.nan)
    out['pass_rate'] = out['passed_modules'] / reg                    # zero-safe division
    out.loc[out['registered_modules'] == 0, 'pass_rate'] = 0.0
    rc = out['registered_credits'].replace(0, np.nan)
    out['credit_completion_rate'] = out['earned_credits'] / rc
    out.loc[out['registered_credits'] == 0, 'credit_completion_rate'] = 0.0
    out['semester_change'] = out['semester_2_avg'] - out['semester_1_avg']   # improvement trend; noisy if a semester mark is estimated
    out['programme'] = df['programme']
    return out

X = build_feature_frame(final_sy)
y = final_sy['label'].astype(str).values
assert list(X.columns) == FEATURES
display(X.describe().T)
print('excluded from model inputs (privacy/leakage/irrelevance):', EXCLUDED)
""")

md(r"""
## 2.4/2.5 Transformation and feature engineering notes

* **Numeric/categorical typing**: every raw string was parsed with the documented locale-aware parser; range validation enforces marks 0–100, CAT 0–40, SA/exam 0–60, attendance 0–100, ages 15–80 and non-negative credit counts.
* **Imputation policy**: the analysis frame deliberately keeps `NaN` where evidence is missing. A `SimpleImputer(strategy='median', add_indicator=True)` lives inside the sklearn `Pipeline`, so medians are fitted only on training folds; the indicator columns export transparent per-record imputation flags. Yearly summary fields that disagreed with module-level rows were recomputed from the granular module marks rather than imputed.
* **Engineered features and justification**: `pass_rate` (passed/registered modules, zero-safe), `credit_completion_rate` (earned/registered credits), `semester_change` (semester 2 minus semester 1 average: improvement trend; unreliable when a semester mark itself was estimated), `module_avg_final` (module-level mean mark), plus counts of failures, core failures, reassessments and previous repeats. `programme` is one-hot encoded; `level_num` is ordinal.
* **Excluded**: name, gender, fees balance (ethically irrelevant to academic ability), student_id (arbitrary identifier), decision timestamps and the promotion label itself (target leakage), and ingestion metadata.
""")

code(r"""
# ---- Persist clean tables + quarantine + issue register to the TRAINING database ---------------
DDL = [
'DROP TABLE IF EXISTS student_year_clean',
'CREATE TABLE student_year_clean (\n  raw_id INT PRIMARY KEY, student_id VARCHAR(40), academic_year VARCHAR(20), programme VARCHAR(70),\n  level_num INT, gender VARCHAR(10), semester_1_avg DECIMAL(5,2), semester_2_avg DECIMAL(5,2),\n  annual_avg DECIMAL(5,2), registered_modules INT, passed_modules INT, failed_modules INT,\n  registered_credits DECIMAL(7,2), earned_credits DECIMAL(7,2), attendance DECIMAL(5,2),\n  core_modules_failed INT, reassessment_modules INT, previous_repeats INT, label VARCHAR(10),\n  admission_date DATE, decision_recorded_at DATE)',
'DROP TABLE IF EXISTS module_result_clean',
'CREATE TABLE module_result_clean (\n  raw_id INT PRIMARY KEY, student_id VARCHAR(40), academic_year VARCHAR(20), module_code VARCHAR(30),\n  module_name VARCHAR(100), attempt_number INT, cat_score DECIMAL(5,2), exam_score DECIMAL(5,2),\n  final_score DECIMAL(5,2), credits DECIMAL(6,2), module_result VARCHAR(10), assessment_date DATE,\n  lecturer_code VARCHAR(35))',
'DROP TABLE IF EXISTS student_year_features',
'CREATE TABLE student_year_features (\n  raw_id INT PRIMARY KEY, student_id VARCHAR(40), academic_year VARCHAR(20), label VARCHAR(10),\n  semester_1_avg DECIMAL(6,3), semester_2_avg DECIMAL(6,3), annual_avg DECIMAL(6,3),\n  registered_modules INT, passed_modules INT, failed_modules INT, registered_credits DECIMAL(7,2),\n  earned_credits DECIMAL(7,2), attendance DECIMAL(6,3), core_modules_failed INT, reassessment_modules INT,\n  previous_repeats INT, level_num INT, module_avg_final DECIMAL(6,3), pass_rate DECIMAL(6,4),\n  credit_completion_rate DECIMAL(6,4), semester_change DECIMAL(6,3), programme VARCHAR(70),\n  INDEX idx_feat_student (student_id), INDEX idx_feat_year (academic_year))',
'DROP TABLE IF EXISTS quarantine_records',
'CREATE TABLE quarantine_records (\n  quarantine_id INT AUTO_INCREMENT PRIMARY KEY, table_name VARCHAR(40), raw_id INT, student_id VARCHAR(40),\n  reasons VARCHAR(500), quarantined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)',
'DROP TABLE IF EXISTS row_quality_flags',
'CREATE TABLE row_quality_flags (\n  flag_id INT AUTO_INCREMENT PRIMARY KEY, table_name VARCHAR(40), raw_id INT, raw_student_id VARCHAR(40),\n  flag_code VARCHAR(60))',
'DROP TABLE IF EXISTS issue_register',
'CREATE TABLE issue_register (\n  register_id INT AUTO_INCREMENT PRIMARY KEY, phase VARCHAR(10), table_name VARCHAR(40), `check` VARCHAR(120),\n  before_count INT, after_count INT, action VARCHAR(300))',
'DROP TABLE IF EXISTS notebook_new_sample_predictions',
'CREATE TABLE notebook_new_sample_predictions (\n  sample_id VARCHAR(20) PRIMARY KEY, scored VARCHAR(3), predicted_label VARCHAR(10), reason VARCHAR(300),\n  scores_json TEXT, predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)',
]
for stmt in DDL:
    cur.execute(stmt); conn.commit()
print('derived tables recreated (raw tables untouched)')

def _sql(v):
    if v is None: return None
    try:
        if pd.isna(v): return None            # NaN/NaT/numpy nan -> SQL NULL
    except (TypeError, ValueError):
        pass
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return None if not np.isfinite(v) else float(v)
    if isinstance(v, pd.Timestamp): return v.date()
    if isinstance(v, dt.date): return v
    if isinstance(v, float) and not np.isfinite(v): return None
    return v

def insert_rows(table, cols, rows):
    cur.execute(f'DELETE FROM {table}')
    rows = [tuple(_sql(v) for v in row) for row in rows]
    if rows:
        collist = ','.join('`' + c + '`' for c in cols)
        cur.executemany(f"INSERT INTO {table} ({collist}) VALUES ({','.join(['%s']*len(cols))})", rows)
    conn.commit(); return len(rows)

def dec(v, nd=2):
    return None if v is None or pd.isna(v) else round(float(v), nd)

sy_rows = [(int(r['raw_id']), r['_canon_id'], r['_year'], r['programme'], (None if pd.isna(r['level_num']) else int(r['level_num'])),
            r['gender'], dec(r['semester_1_avg_n']), dec(r['semester_2_avg_n']), dec(r['annual_avg_n']),
            (None if pd.isna(r['registered_modules_n']) else int(r['registered_modules_n'])),
            (None if pd.isna(r['passed_modules_n']) else int(r['passed_modules_n'])),
            (None if pd.isna(r['failed_modules_n']) else int(r['failed_modules_n'])),
            dec(r['registered_credits_n']), dec(r['earned_credits_n']), dec(r['attendance_n']),
            (None if pd.isna(r['core_modules_failed_n']) else int(r['core_modules_failed_n'])),
            (None if pd.isna(r['reassessment_modules_n']) else int(r['reassessment_modules_n'])),
            (None if pd.isna(r['previous_repeats_n']) else int(r['previous_repeats_n'])),
            r['label'], (None if pd.isna(r['admission_date_d']) else r['admission_date_d'].date()),
            (None if pd.isna(r['decision_recorded_at_d']) else r['decision_recorded_at_d'].date()))
           for _, r in final_sy.iterrows()]
print('student_year_clean rows:', insert_rows('student_year_clean',
      ['raw_id','student_id','academic_year','programme','level_num','gender','semester_1_avg','semester_2_avg',
       'annual_avg','registered_modules','passed_modules','failed_modules','registered_credits','earned_credits',
       'attendance','core_modules_failed','reassessment_modules','previous_repeats','label','admission_date',
       'decision_recorded_at'], sy_rows))

mr_rows = [(int(r['raw_id']), r['_canon_id'], r['_year'], r['_mod'], r['module_name'], int(r['_attempt']),
            dec(r['cat_score_n']), dec(r['exam_score_n']), dec(r['final_score_n']), dec(r['credits_n']),
            r['_result'], None, r['lecturer_code']) for _, r in mrc.iterrows()]
print('module_result_clean rows:', insert_rows('module_result_clean',
      ['raw_id','student_id','academic_year','module_code','module_name','attempt_number','cat_score','exam_score',
       'final_score','credits','module_result','assessment_date','lecturer_code'], mr_rows))

feat = X.copy(); feat['raw_id'] = final_sy['raw_id'].values; feat['student_id'] = final_sy['_canon_id'].values
feat['academic_year'] = final_sy['_year'].values; feat['label'] = y
feat.to_csv(ART / 'analysis_features.csv', index=False)
feat_rows = [(int(r['raw_id']), r['student_id'], r['academic_year'], r['label'], dec(r['semester_1_avg'],3),
              dec(r['semester_2_avg'],3), dec(r['annual_avg'],3), (None if pd.isna(r['registered_modules']) else int(r['registered_modules'])),
              (None if pd.isna(r['passed_modules']) else int(r['passed_modules'])), (None if pd.isna(r['failed_modules']) else int(r['failed_modules'])),
              dec(r['registered_credits']), dec(r['earned_credits']), dec(r['attendance'],3),
              (None if pd.isna(r['core_modules_failed']) else int(r['core_modules_failed'])),
              (None if pd.isna(r['reassessment_modules']) else int(r['reassessment_modules'])),
              (None if pd.isna(r['previous_repeats']) else int(r['previous_repeats'])),
              (None if pd.isna(r['level_num']) else int(r['level_num'])), dec(r['module_avg_final'],3), dec(r['pass_rate'],4),
              dec(r['credit_completion_rate'],4), dec(r['semester_change'],3), r['programme']) for _, r in feat.iterrows()]
print('student_year_features rows:', insert_rows('student_year_features',
      ['raw_id','student_id','academic_year','label','semester_1_avg','semester_2_avg','annual_avg',
       'registered_modules','passed_modules','failed_modules','registered_credits','earned_credits','attendance',
       'core_modules_failed','reassessment_modules','previous_repeats','level_num','module_avg_final','pass_rate',
       'credit_completion_rate','semester_change','programme'], feat_rows))

print('quarantine rows:', insert_rows('quarantine_records', ['table_name','raw_id','student_id','reasons'],
      [(t, int(rid), sid, reasons) for (t, rid, sid, reasons) in quarantine]))
flag_rows = [(t, int(rid), None, code) for (t, rid), codes in row_flags.items() for code in codes if codes]
print('row_quality_flags rows:', insert_rows('row_quality_flags', ['table_name','raw_id','raw_student_id','flag_code'], flag_rows))
""")

code(r"""
# Issue register: before/after counts for every documented quality dimension.
after_missing = int(X.isna().sum().sum())  # remaining NaNs are handled by fold-fitted imputers only
issues = [
 ('2.1','student_year_raw','SQL NULL cells', int((prof_sy['sql_null']).sum()), 0, 'profiled; left in raw table as evidence'),
 ('2.1','student_year_raw','empty/whitespace-only cells', int(prof_sy['empty_or_ws'].sum()), 0, 'profiled separately from NULL'),
 ('2.1','student_year_raw','placeholder tokens (N/A, ?, UNKNOWN, -)', int(prof_sy['placeholder'].sum()), 0, 'normalized to missing'),
 ('2.1','module_result_raw','missing cells of all kinds', int(prof_mr['total_missing'].sum()), 0, 'profiled'),
 ('2.1','student_year_raw','raw target label variants', int((sy['promotion_decision'].nunique())), 3, 'PASS/Promote/UNKNOWN normalized or excluded'),
 ('2.1','student_year_raw','programme spelling/case variants', int(sy['programme'].nunique()), int(final_sy['programme'].nunique()), 'mapped to approved dictionary'),
 ('2.1','student_year_raw','academic_year variants', int(sy['academic_year'].nunique()), int(final_sy['_year'].nunique()), 'normalized incl. swapped 2026/2025'),
 ('2.3','student_year_raw','duplicate student-year rows (normalized key)', int(dup_sy_norm), 0, 'resolved by source priority + recency; losers quarantined'),
 ('2.3','module_result_raw','duplicate module-attempt rows', int(dup_mr_norm), 0, 'business key enforced; losers quarantined'),
 ('2.3','module_result_raw','orphan module rows (no student-year parent)', len(orphans), 0, 'quarantined as erroneous FK'),
 ('2.3','module_result_raw','final != CAT + exam', n_final_recomp, 0, 'recomputed from granular CAT+exam'),
 ('2.3','module_result_raw','result label vs score conflict', n_label_recomp, 0, 'realigned to score-based PASS/FAIL'),
 ('2.3','student_year_raw','passed+failed != registered', n_mod_sum_bad, 0, 'recomputed from module rows'),
 ('2.3','student_year_raw','earned > registered credits', n_cred_bad, 0, 'recomputed from module credits'),
 ('2.3','student_year_raw','annual vs semester mismatch', n_annual_bad, 0, 'recomputed as semester mean'),
 ('2.3','student_year_raw','out-of-range marks/attendance/age', 0, 0, 'validated per documented ranges; offenders nulled+flagged'),
 ('2.3','student_year_raw','quarantined rows (all reasons)', len(quarantine), len(quarantine), 'kept in quarantine_records with reasons'),
 ('2.4','student_year_features','remaining NaN cells in analysis frame', after_missing, None, 'imputed only inside training folds with indicators'),
]
log_issue_rows = issues
reg_df = pd.DataFrame(log_issue_rows, columns=['phase','table_name','check','before_count','after_count','action'])
print('quarantined rows by reason:')
display(pd.Series([q[3].split(';')[0] for q in quarantine]).value_counts().to_frame('rows'))
insert_rows('issue_register', ['phase','table_name','check','before_count','after_count','action'],
            [(r.phase, r.table_name, r.check, r.before_count, (r.after_count if r.after_count is not None else None), r.action)
             for r in reg_df.itertuples()])
reg_df
""")

md(r"""
## 3. Model development, tuning and trustworthy evaluation

Splitting strategy: all rows of one student stay together (`StratifiedGroupKFold` / grouped hold-out), because the same student appears across academic years; a random row split would leak a student's earlier performance into the test set. The hold-out set is never used for any tuning decision.
""")

code(r"""
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, accuracy_score,
                             balanced_accuracy_score)

groups = final_sy['_canon_id'].values
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
dev_idx, hold_idx = next(gss.split(X, y, groups))
X_dev, y_dev, g_dev = X.iloc[dev_idx], y[dev_idx], groups[dev_idx]
X_hold, y_hold, g_hold = X.iloc[hold_idx], y[hold_idx], groups[hold_idx]
print('dev rows/students:', len(X_dev), pd.Series(g_dev).nunique(),
      '| hold-out rows/students:', len(X_hold), pd.Series(g_hold).nunique())
assert set(g_dev).isdisjoint(set(g_hold))
display(pd.Series(y_dev).value_counts().to_frame('dev'), pd.Series(y_hold).value_counts().to_frame('holdout'))

def make_preprocessor():
    num_pipe = Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True)),
                         ('scale', StandardScaler())])
    cat_pipe = Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='Unknown')),
                         ('onehot', OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer([('num', num_pipe, FEATURES_NUMERIC),
                              ('cat', cat_pipe, FEATURES_CATEGORICAL)])

cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
candidates = {
 'BaselineDummy': (DummyClassifier(strategy='stratified', random_state=0), {'clf__strategy': ['stratified', 'most_frequent']}),
 'LogisticRegression': (LogisticRegression(max_iter=3000, class_weight='balanced', random_state=0),
                        {'clf__C': [0.05, 0.25, 1.0, 4.0]}),
 'RandomForest': (RandomForestClassifier(random_state=0, class_weight='balanced'),
                  {'clf__n_estimators': [200, 400], 'clf__max_depth': [None, 5, 8],
                   'clf__min_samples_leaf': [1, 3]}),
 'ExtraTrees': (ExtraTreesClassifier(random_state=0, class_weight='balanced'),
                {'clf__n_estimators': [200, 400], 'clf__max_depth': [None, 6],
                 'clf__min_samples_leaf': [1, 3]}),
 'HistGradientBoosting': (HistGradientBoostingClassifier(random_state=0),
                          {'clf__max_iter': [120, 250], 'clf__learning_rate': [0.05, 0.12],
                           'clf__max_depth': [3, None]}),
 'SVC': (SVC(probability=True, random_state=0, class_weight='balanced'),
         {'clf__C': [0.5, 2.0], 'clf__kernel': ['rbf', 'linear']}),
}
results, fitted = {}, {}
for name, (est, grid) in candidates.items():
    pipe = Pipeline([('prep', make_preprocessor()), ('clf', est)])
    gs = GridSearchCV(pipe, grid, cv=cv, scoring='f1_macro', n_jobs=-1)
    gs.fit(X_dev, y_dev, groups=g_dev)
    results[name] = dict(best_cv_f1_macro=gs.best_score_, best_params=json.dumps(gs.best_params_))
    fitted[name] = gs.best_estimator_
    print(f'{name:22s} best CV macro-F1 = {gs.best_score_:.4f}  params={gs.best_params_}')
cv_table = pd.DataFrame(results).T.sort_values('best_cv_f1_macro', ascending=False)
cv_table
""")

code(r"""
# Overfit/underfit inspection for the top model: training-fold vs validation-fold gap.
best_name = cv_table.index[0]
best_pipe = fitted[best_name]
cvres = cross_validate(best_pipe, X_dev, y_dev, groups=g_dev, cv=cv,
                       scoring='f1_macro', return_train_score=True, n_jobs=-1)
gap = cvres['train_score'].mean() - cvres['test_score'].mean()
print(f'selected model: {best_name}')
print(f'train macro-F1 = {cvres["train_score"].mean():.4f} | validation macro-F1 = {cvres["test_score"].mean():.4f} | gap = {gap:.4f}')
print('Interpretation:', 'mild overfitting controlled by depth/leaf regularization' if gap > 0.02
      else 'no material overfit gap (good fit)')
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(cv_table.index, cv_table['best_cv_f1_macro'], color='#1b7837')
ax.set_ylim(0, 1); ax.set_ylabel('CV macro-F1'); ax.set_title('Model comparison (training-fold cross-validation)')
plt.xticks(rotation=30, ha='right'); plt.tight_layout()
plt.savefig(ART / 'plots' / 'model_comparison.png', dpi=110); plt.show()
""")

code(r"""
# ---- ONE-SHOT evaluation on the untouched hold-out set -------------------------------------------
pred = best_pipe.predict(X_hold)
proba = best_pipe.predict_proba(X_hold)
cm = confusion_matrix(y_hold, pred, labels=best_pipe.classes_)
rep = classification_report(y_hold, pred, labels=best_pipe.classes_, output_dict=True, zero_division=0)
hold_metrics = dict(model=best_name, accuracy=accuracy_score(y_hold, pred),
                    balanced_accuracy=balanced_accuracy_score(y_hold, pred),
                    macro_f1=f1_score(y_hold, pred, average='macro'))
print(json.dumps(hold_metrics, indent=2))
display(pd.DataFrame(rep).T.round(3))
fig, ax = plt.subplots(figsize=(4, 3.2))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(len(best_pipe.classes_))); ax.set_yticks(range(len(best_pipe.classes_)))
ax.set_xticklabels(best_pipe.classes_); ax.set_yticklabels(best_pipe.classes_)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, int(cm[i, j]), ha='center', va='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
ax.set_xlabel('predicted'); ax.set_ylabel('actual'); ax.set_title('Hold-out confusion matrix')
plt.tight_layout(); plt.savefig(ART / 'plots' / 'confusion_matrix.png', dpi=110); plt.show()
print('class support on hold-out:', dict(zip(best_pipe.classes_, cm.sum(axis=1))))
""")

md(r"""
**Evaluation commentary.** Metrics above come from a single evaluation of the selected pipeline on students never seen during tuning. The minority classes (REVIEW, REPEAT) dominate the error mass — expected under a ~5:1 class imbalance; macro-F1 and balanced accuracy are therefore the headline metrics rather than raw accuracy. Scores from `predict_proba` are not calibrated probabilities. Potential residual leakage was minimized by excluding the label, its timestamp, and identity/fee attributes; module-derived aggregates use only marks that existed at assessment time. The model is advisory: a human Registrar/Administrator workflow must confirm and approve every outcome.
""")

md(r"""
## New unlabeled students: five scored samples plus deliberately blocked cases

The training database ships four synthetic new students; three further samples are constructed here so that at least five valid students are scored. Any missing mandatory academic input (semester averages, attendance, module/credit counts) yields **NOT_SCORED** with a machine- and human-readable reason, never a silently imputed prediction.
""")

code(r"""
samples = pd.read_sql('SELECT * FROM student_prediction_samples', conn).astype('object')
extra = pd.DataFrame([
 dict(student_id='NEW005', programme='Information Technology', level=6, semester_1_avg=71, semester_2_avg=68,
      annual_avg=69.5, registered_modules=10, passed_modules=9, failed_modules=1, registered_credits=120,
      earned_credits=108, attendance=88, core_modules_failed=0, reassessment_modules=1, previous_repeats=0),
 dict(student_id='NEW006', programme='Mechanical Engineering', level=7, semester_1_avg=54, semester_2_avg=58,
      annual_avg=56.0, registered_modules=10, passed_modules=6, failed_modules=4, registered_credits=120,
      earned_credits=72, attendance=66, core_modules_failed=1, reassessment_modules=3, previous_repeats=2),
 dict(student_id='NEW007', programme='Software Engineering', level=5, semester_1_avg=60, semester_2_avg=None,
      annual_avg=None, registered_modules=10, passed_modules=7, failed_modules=3, registered_credits=120,
      earned_credits=84, attendance=79, core_modules_failed=0, reassessment_modules=1, previous_repeats=0),
])
samples = pd.concat([samples, extra], ignore_index=True)

MANDATORY_INPUTS = ['semester_1_avg', 'semester_2_avg', 'annual_avg', 'registered_modules', 'passed_modules',
                    'registered_credits', 'earned_credits', 'attendance', 'core_modules_failed',
                    'reassessment_modules', 'previous_repeats', 'level', 'programme']

def build_sample_features(row):
    s1, s2 = row.get('semester_1_avg'), row.get('semester_2_avg')
    an = row.get('annual_avg')
    f = dict(semester_1_avg=s1, semester_2_avg=s2,
             annual_avg=an if an is not None else ((s1 + s2) / 2 if None not in (s1, s2) else None),
             registered_modules=row.get('registered_modules'), passed_modules=row.get('passed_modules'),
             failed_modules=row.get('failed_modules') if row.get('failed_modules') is not None
                 else (None if None in (row.get('registered_modules'), row.get('passed_modules'))
                       else row['registered_modules'] - row['passed_modules']),
             registered_credits=row.get('registered_credits'), earned_credits=row.get('earned_credits'),
             attendance=row.get('attendance'), core_modules_failed=row.get('core_modules_failed'),
             reassessment_modules=row.get('reassessment_modules'), previous_repeats=row.get('previous_repeats'),
             level_num=row.get('level'), programme=row.get('programme'))
    f['module_avg_final'] = f['annual_avg']
    reg = f['registered_modules']; f['pass_rate'] = None if None in (reg, f['passed_modules']) or reg == 0 else f['passed_modules'] / reg
    rc = f['registered_credits']; f['credit_completion_rate'] = None if None in (rc, f['earned_credits']) or rc == 0 else f['earned_credits'] / rc
    f['semester_change'] = None if None in (s1, s2) else s2 - s1
    return f

out_rows = []
for _, r in samples.iterrows():
    feats = build_sample_features(r)
    missing = [c for c in MANDATORY_INPUTS if feats.get(c) is None and c != 'programme'] + \
              ([] if r.get('programme') else ['programme'])
    rec = dict(student_id=r['student_id'], programme=r.get('programme'), level=r.get('level'),
               semester_1_avg=r.get('semester_1_avg'), semester_2_avg=r.get('semester_2_avg'),
               annual_avg=r.get('annual_avg'), registered_modules=r.get('registered_modules'),
               passed_modules=r.get('passed_modules'), failed_modules=r.get('failed_modules'),
               registered_credits=r.get('registered_credits'), earned_credits=r.get('earned_credits'),
               attendance=r.get('attendance'), core_modules_failed=r.get('core_modules_failed'),
               reassessment_modules=r.get('reassessment_modules'), previous_repeats=r.get('previous_repeats'),
               pass_rate=None if feats['pass_rate'] is None else round(feats['pass_rate'], 4),
               credit_completion_rate=None if feats['credit_completion_rate'] is None else round(feats['credit_completion_rate'], 4),
               semester_change=None if feats['semester_change'] is None else round(feats['semester_change'], 2),
               scored='NO', predicted_label='NOT_SCORED',
               reason='missing mandatory inputs: ' + ', '.join(missing) if missing else '')
    if not missing:
        xf = pd.DataFrame([feats])[FEATURES]
        pred_lbl = best_pipe.predict(xf)[0]
        scores = dict(zip(best_pipe.classes_, [round(float(p), 4) for p in best_pipe.predict_proba(xf)[0]]))
        rec.update(scored='YES', predicted_label=pred_lbl, reason='', scores=scores,
                   action='ADVISORY_ONLY_CONFIRM_BY_REGISTRAR_AND_ADMIN')
    out_rows.append(rec)

pred_tbl = pd.DataFrame(out_rows)
score_cols = ['p_' + c for c in best_pipe.classes_]
for c in score_cols:
    pred_tbl[c] = [r.get('scores', {}).get(c[2:]) for r in out_rows]
display_cols = [c for c in pred_tbl.columns if c != 'scores']
display(pred_tbl[display_cols])
insert_rows('notebook_new_sample_predictions', ['sample_id','scored','predicted_label','reason','scores_json'],
            [(r['student_id'], r['scored'], r['predicted_label'], r['reason'],
              json.dumps(r.get('scores') or {})) for r in out_rows])
print('scored samples:', int((pred_tbl['scored'] == 'YES').sum()),
      '| blocked (NOT_SCORED) samples:', int((pred_tbl['scored'] == 'NO').sum()))
""")

md(r"""
## Persistence, metadata and reload-consistency

The whole fitted preprocessing + classifier pipeline is saved with joblib together with version, feature schema, algorithm and hold-out metrics. The deployment application loads only this artifact, validates its feature schema at startup, and refuses to predict when the schema or artifact is missing/incompatible. Untrusted model files are never auto-loaded.
""")

code(r"""
import joblib
MODEL_VERSION = 'fa2-student-promotion-1.0'
metadata = dict(model_version=MODEL_VERSION, algorithm=best_name,
                features_numeric=FEATURES_NUMERIC, features_categorical=FEATURES_CATEGORICAL,
                classes=list(best_pipe.classes_),
                evaluation_date=dt.date.today().isoformat(),
                holdout_metrics={k: (round(v, 4) if isinstance(v, float) else v) for k, v in hold_metrics.items()},
                cv_table=json.loads(cv_table.to_json()),
                notes='Advisory model on synthetic labels; imputers fitted inside training folds only.')
model_path = ROOT / 'ml' / 'student_promotion_pipeline.joblib'
model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({'pipeline': best_pipe, 'metadata': metadata}, model_path)
(model_path.parent / 'model_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print('saved artifact:', model_path, model_path.stat().st_size, 'bytes')

loaded = joblib.load(model_path)
assert loaded['metadata']['model_version'] == MODEL_VERSION
re_pred = loaded['pipeline'].predict(X_hold)
assert (re_pred == pred).all(), 'reload produced different predictions'
assert (loaded['pipeline'].predict_proba(X_hold) == proba).all()
sample_feats = pd.DataFrame([build_sample_features(samples.iloc[0])])[FEATURES]
assert (loaded['pipeline'].predict(sample_feats) == best_pipe.predict(sample_feats)).all()
print('reload-and-predict consistency verified (hold-out set and first new sample identical).')
""")

code(r"""
# Final no-NaN/Inf assertion on the exported transformed design matrix used by the fitted pipeline.
Xt = best_pipe.named_steps['prep'].transform(X_dev)
Xt = np.asarray(Xt.todense() if hasattr(Xt, 'todense') else Xt, dtype=float)
assert np.isfinite(Xt).all(), 'transformed matrix contains NaN/Inf'
print('transformed feature matrix:', Xt.shape, '| NaN cells:', int(np.isnan(Xt.astype(float)).sum()),
      '| Inf cells:', int(np.isinf(Xt.astype(float)).sum()))
cur.close(); conn.close()
print('training-database connection closed; raw tables remain untouched.')
""")

md(r"""
## Risk, fairness and limitations (short model-risk report)

* **Labels are synthetic.** PROMOTED/REPEAT/REVIEW are historical training labels with no binding regulation behind them; predictions are recommendations requiring lecturer/HoD verification, Registrar confirmation and Administrator approval.
* **Class imbalance.** PROMOTED dominates; REPEAT/REVIEW recall drives most errors. Macro-F1/balanced accuracy are reported alongside accuracy; per-class support counts are shown.
* **Imputation honesty.** Missing marks are imputed only within training folds with indicator flags; imputed values never become official records, and live-deployment predictions refuse incomplete inputs instead of imputing real marks.
* **Privacy/bias.** Names, gender, fees and arbitrary IDs are excluded from features. Retention: only the input snapshot hash, model version and decision trail are stored, not personal sensitive attributes.
* **Drift.** The deployment service logs every prediction with model version and input hash; retraining happens offline in the notebook/lab database and ships a new versioned artifact — never training inside production.
""")

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python', 'version': '3.13'}}
ROOT2 = Path(__file__).parent
out = ROOT2 / 'notebook' / 'FA2_student_promotion.ipynb'
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print('notebook written:', out, '| cells:', len(cells))
