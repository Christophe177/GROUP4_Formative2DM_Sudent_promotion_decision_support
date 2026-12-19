"""Reset transient workflow state in the deployment database (seeded core data is kept).

Run before repeating the end-to-end demonstration:
    py scripts\\reset_demo_state.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import db

STEPS = [
    'DELETE FROM reviews',
    'DELETE FROM result_history',
    'DELETE FROM predictions',
    'DELETE FROM results',
    'DELETE FROM audit_logs',
    """DELETE FROM enrollments WHERE module_id IN (SELECT id FROM modules WHERE code='ITAI605')""",
    """DELETE FROM modules WHERE code='ITAI605'""",
    "DELETE FROM enrollments WHERE module_id IN (SELECT id FROM modules WHERE is_compulsory=0)",
]
for sql in STEPS:
    db.execute(sql)
print('transient prediction/mark/audit state reset; seeded users, students, modules and enrollments kept')
