"""Idempotent seed of the DEPLOYMENT database with synthetic demo accounts and records.

Run after sql/deployment_schema.sql:   py scripts\\seed_deployment.py
Passwords are hashed with werkzeug (never stored in plain text or committed).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from werkzeug.security import generate_password_hash
import db

USERS = [
    ('admin', 'Admin@12345', 'System Administrator', 'ADMIN'),
    ('registrar', 'Registrar@12345', 'Academic Registrar', 'REGISTRAR'),
    ('hod', 'Hod@123456', 'Head of Department (ICT)', 'HOD'),
    ('lec1', 'Lecturer@1234', 'Lecturer One (ICT)', 'LECTURER'),
    ('lec2', 'Lecturer@1234', 'Lecturer Two (ICT)', 'LECTURER'),
    ('stu1', 'Stu@12345', 'Jean Bosco (STU001)', 'STUDENT'),
    ('stu2', 'Stu@12345', 'Aline Uwase (STU002)', 'STUDENT'),
    ('stu3', 'Stu@12345', 'Eric Mugisha (STU003)', 'STUDENT'),
    ('stu4', 'Stu@12345', 'Diane Ingabire (STU004)', 'STUDENT'),
    ('stu5', 'Stu@12345', 'Patrick Nkusi (STU005)', 'STUDENT'),
]

STUDENTS = [
    # code, name, s1, s2, attendance, repeats, login
    ('STU001', 'Jean Bosco', 74, 79, 91, 0, 'stu1'),
    ('STU002', 'Aline Uwase', 48, 55, 70, 1, 'stu2'),
    ('STU003', 'Eric Mugisha', 66, 61, 84, 0, 'stu3'),
    ('STU004', 'Diane Ingabire', None, None, None, 0, 'stu4'),   # blocked prediction demo (missing summary)
    ('STU005', 'Patrick Nkusi', 58, 63, 77, 1, 'stu5'),
]

MODULES = [
    # code, title, credits, programme, level, year, lecturer_username, compulsory
    ('ITDB601', 'Databases', 12, 'Information Technology', 6, '2025/2026', 'lec1', 1),
    ('ITWD602', 'Web Development', 12, 'Information Technology', 6, '2025/2026', 'lec1', 1),
    ('ITNM603', 'Networks & Microservices', 12, 'Information Technology', 6, '2025/2026', 'lec2', 1),
    ('ITUX604', 'UX Elective', 10, 'Information Technology', 6, '2025/2026', 'lec2', 0),
]

ENROLLMENTS = {
    'STU001': ['ITDB601', 'ITWD602', 'ITNM603'],
    'STU002': ['ITDB601', 'ITWD602', 'ITNM603'],
    'STU003': ['ITDB601', 'ITWD602'],                 # partial curriculum -> prediction must be blocked
    'STU004': ['ITDB601', 'ITWD602', 'ITNM603'],
    'STU005': ['ITDB601', 'ITWD602', 'ITNM603'],
}


def uid(username):
    return db.query('SELECT id FROM users WHERE username=%s', (username,))[0]['id']


def main():
    for username, pw, full, role in USERS:
        if not db.query('SELECT id FROM users WHERE username=%s', (username,)):
            db.execute('INSERT INTO users (username, password_hash, full_name, role) VALUES (%s,%s,%s,%s)',
                       (username, generate_password_hash(pw), full, role))
    if not db.query('SELECT id FROM departments WHERE name=%s', ('ICT',)):
        db.execute('INSERT INTO departments (name, hod_user_id) VALUES (%s,%s)', ('ICT', uid('hod')))
    dept = db.query('SELECT id FROM departments WHERE name=%s', ('ICT',))[0]['id']

    for code, title, credits, prog, level, year, lect, comp in MODULES:
        if not db.query('SELECT id FROM modules WHERE code=%s', (code,)):
            db.execute("""INSERT INTO modules (code, title, credits, level, programme, academic_year,
                          department_id, lecturer_user_id, is_compulsory, created_by)
                          VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                       (code, title, credits, level, prog, year, dept, uid(lect), comp, uid('hod')))
    modids = {r['code']: r['id'] for r in db.query('SELECT id, code FROM modules')}

    for code, name, s1, s2, att, reps, login in STUDENTS:
        if not db.query('SELECT id FROM students WHERE student_code=%s', (code,)):
            db.execute("""INSERT INTO students (student_code, full_name, programme, level, academic_year,
                          semester_1_avg, semester_2_avg, attendance, previous_repeats, user_id, created_by)
                          VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                       (code, name, 'Information Technology', 6, '2025/2026', s1, s2, att, reps, uid(login), uid('registrar')))
    stdids = {r['student_code']: r['id'] for r in db.query('SELECT id, student_code FROM students')}

    for scode, mods in ENROLLMENTS.items():
        for mcode in mods:
            if not db.query('SELECT id FROM enrollments WHERE student_id=%s AND module_id=%s',
                           (stdids[scode], modids[mcode])):
                db.execute('INSERT INTO enrollments (student_id, module_id) VALUES (%s,%s)',
                           (stdids[scode], modids[mcode]))
    print('Seed complete. Users:', len(USERS), '| modules:', len(MODULES),
          '| students:', len(STUDENTS), '| enrollments:', sum(len(v) for v in ENROLLMENTS.values()))
    print('Demo logins: admin/Admin@12345, registrar/Registrar@12345, hod/Hod@123456, '
          'lec1/Lecturer@1234, stu1/Stu@12345 (same password pattern for stu2..stu5, lec2).')


if __name__ == '__main__':
    main()
