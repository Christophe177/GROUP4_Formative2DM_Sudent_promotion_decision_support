"""End-to-end acceptance smoke test for the five-role platform.

Prerequisites: training notebook executed (model artifact exists), deployment schema
imported and seeded, Flask app running (default http://127.0.0.1:5001).

Run: py tests\\smoke_test.py
Exit code 0 means every assertion passed.
"""
import re
import sys
import requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import db

BASE = 'http://127.0.0.1:5001'
FAILURES = []


def check(name, cond, detail=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  [{detail}]' if detail and not cond else ''))
    if not cond:
        FAILURES.append(name)


def login(sess, user, pw):
    r = sess.post(f'{BASE}/login', data={'username': user, 'password': pw})
    return r


def csrf(sess, url):
    html = sess.get(url).text
    m = re.search(r'name="csrf" value="([0-9a-f]+)"', html)
    return m.group(1) if m else ''


def ids():
    st = {r['student_code']: r['id'] for r in db.query('SELECT id, student_code FROM students')}
    md = {r['code']: r['id'] for r in db.query('SELECT id, code FROM modules')}
    return st, md


def main():
    # --- negative authorization first ---------------------------------------------------
    anon = requests.Session()
    check('anonymous /admin redirects to login',
          anon.get(f'{BASE}/admin', allow_redirects=False).status_code in (301, 302))
    stu = requests.Session(); login(stu, 'stu1', 'Stu@12345')
    check('student blocked from /admin (403)', stu.get(f'{BASE}/admin').status_code == 403)
    check('student blocked from /registrar (403)', stu.get(f'{BASE}/registrar').status_code == 403)
    st, md = ids()
    tok = csrf(stu, f'{BASE}/student')
    r = stu.post(f'{BASE}/student/register/{md["ITUX604"]}', data={'csrf': tok})
    check('eligible elective module registration accepted', 'Module registration recorded' in r.text)
    r = stu.post(f'{BASE}/student/register/{md["ITUX604"]}', data={'csrf': tok})
    check('duplicate registration rejected', 'already registered' in r.text)
    # cleanup: the elective is real but carries no marks; remove it so the curriculum check stays meaningful
    db.execute('DELETE FROM enrollments WHERE student_id=%s AND module_id=%s', (st['STU001'], md['ITUX604']))
    r = stu.post(f'{BASE}/lecturer/module/{md["ITDB601"]}/save', data={'csrf': tok})
    check('student blocked from lecturer mark entry (403)', r.status_code == 403)

    lec = requests.Session(); login(lec, 'lec1', 'Lecturer@1234')
    lec2 = requests.Session(); login(lec2, 'lec2', 'Lecturer@1234')

    def owner_sess(code):
        row = db.query("""SELECT u.username FROM modules m JOIN users u ON u.id=m.lecturer_user_id
                          WHERE m.code=%s""", (code,))[0]
        return lec if row['username'] == 'lec1' else lec2
    tok_lec = csrf(lec, f'{BASE}/lecturer')
    r = lec.post(f'{BASE}/hod/modules/create', data={'csrf': tok_lec, 'code': 'HACK1', 'title': 'x',
                                                      'credits': 12, 'level': 6, 'programme': 'Information Technology',
                                                      'academic_year': '2025/2026', 'lecturer_user_id': 1})
    check('lecturer module-creation endpoint rejected (403)', r.status_code == 403)

    # --- student privacy BEFORE any publication -----------------------------------------
    r = stu.get(f'{BASE}/student')
    check('student sees holding message before approval', 'visible only after' in r.text)

    # --- HoD creates a module (role isolation positive) ----------------------------------
    hod = requests.Session(); login(hod, 'hod', 'Hod@123456')
    tok_hod = csrf(hod, f'{BASE}/hod')
    r = hod.post(f'{BASE}/hod/modules/create', data={'csrf': tok_hod, 'code': 'ITAI605', 'title': 'AI Fundamentals',
                                                     'credits': 12, 'level': 6,
                                                     'programme': 'Information Technology',
                                                     'academic_year': '2025/2026',
                                                     'lecturer_user_id': db.query(
                                                         "SELECT id FROM users WHERE username='lec1'")[0]['id'],
                                                     'is_compulsory': ''})
    check('HoD creates module and assigns lecturer', 'Module created' in r.text)

    # --- Lecturer mark entry with validity checks ----------------------------------------
    def save_marks(sess, token, mid, enr_map, values):
        data = {'csrf': token}
        for enr_id, (cat, sa) in zip(enr_map, values):
            data[f'cat_{enr_id}'] = cat
            data[f'sa_{enr_id}'] = sa
        return sess.post(f'{BASE}/lecturer/module/{mid}/save', data=data)

    enr = {r['student_code']: r['enrollment_id'] for r in db.query(
        """SELECT s.student_code, e.id AS enrollment_id FROM enrollments e JOIN students s ON s.id=e.student_id
           JOIN modules m ON m.id=e.module_id WHERE m.code='ITDB601'""")}
    order = ['STU001', 'STU002', 'STU003', 'STU004', 'STU005']
    tok_lec = csrf(lec, f'{BASE}/lecturer/module/{md["ITDB601"]}')
    r = save_marks(lec, tok_lec, md['ITDB601'], [enr[s] for s in order],
                   [('55', '50')] * len(order))
    check('invalid CAT (>40) rejected with message', 'CAT mark must be within 0-40' in r.text)

    good = {'STU001': ('30', '52'), 'STU002': ('18', '31'), 'STU003': ('27', '45'),
            'STU004': ('24', '38'), 'STU005': ('21', '44')}
    r = save_marks(lec, tok_lec, md['ITDB601'], [enr[s] for s in order],
                   [good[s] for s in order])
    check('valid draft marks saved', 'Draft marks saved' in r.text)
    for code in ('ITWD602', 'ITNM603'):
        sess = owner_sess(code)
        enr2 = {r2['student_code']: r2['enrollment_id'] for r2 in db.query(
            """SELECT s.student_code, e.id AS enrollment_id FROM enrollments e JOIN students s ON s.id=e.student_id
               JOIN modules m ON m.id=e.module_id WHERE m.code=%s""", (code,))}
        order2 = [s for s in order if s in enr2]
        tok2 = csrf(sess, f'{BASE}/lecturer/module/{md[code]}')
        save_marks(sess, tok2, md[code], [enr2[s] for s in order2],
                   [good[s] for s in order2])

    r = lec.post(f'{BASE}/lecturer/module/{md["ITDB601"]}/submit', data={'csrf': tok_lec})
    check('marks submitted to HoD', 'submitted to the HoD' in r.text)
    r = save_marks(lec, tok_lec, md['ITDB601'], [enr[s] for s in order],
                   [('10', '10')] * len(order))
    check('submitted marks read-only', 'read-only' in r.text)
    rows = db.query("SELECT status FROM results r JOIN enrollments e ON e.id=r.enrollment_id WHERE e.module_id=%s",
                    (md['ITDB601'],))
    check('no mark was silently changed after submission', all(x['status'] in ('SUBMITTED',) for x in rows))

    # --- Registrar prediction blocked before forwarding ----------------------------------
    reg = requests.Session(); login(reg, 'registrar', 'Registrar@12345')
    tok_reg = csrf(reg, f'{BASE}/registrar')
    r = reg.post(f'{BASE}/registrar/predict', data={'csrf': tok_reg, 'student_id': st['STU001']})
    check('prediction blocked while marks are only SUBMITTED', 'not complete/verified/forwarded' in r.text)

    # --- HoD forwarding rules -------------------------------------------------------------
    r = hod.post(f'{BASE}/hod/forward/{md["ITWD602"]}', data={'csrf': tok_hod})
    check('HoD forwarding blocked while DRAFT marks exist', 'DRAFT/RETURNED marks exist' in r.text)

    for code in ('ITWD602', 'ITNM603'):
        sess = owner_sess(code)
        sess.post(f'{BASE}/lecturer/module/{md[code]}/submit',
                  data={'csrf': csrf(sess, f'{BASE}/lecturer/module/{md[code]}')})
    for code in ('ITDB601', 'ITWD602', 'ITNM603'):
        hod.post(f'{BASE}/hod/forward/{md[code]}', data={'csrf': tok_hod})
    fw = db.query("SELECT COUNT(*) c FROM results r JOIN enrollments e ON e.id=r.enrollment_id "
                  "JOIN modules m ON m.id=e.module_id WHERE m.code IN ('ITDB601','ITWD602','ITNM603') "
                  "AND r.status='FORWARDED'")
    check('all three modules forwarded', fw[0]['c'] >= 12, f"forwarded={fw[0]['c']}")

    adm = requests.Session(); login(adm, 'admin', 'Admin@12345')
    r = adm.get(f'{BASE}/admin/forwarded')
    check('Admin/Registrar forwarded-marks screen shows CAT/SA/final',
          'ITDB601' in r.text and '82' in r.text and 'Forwarded at' in r.text)

    # --- blocked predictions: incomplete curriculum and missing summary --------------------
    r = reg.post(f'{BASE}/registrar/predict', data={'csrf': tok_reg, 'student_id': st['STU003']})
    check('STU003 blocked: compulsory module not registered', 'compulsory modules' in r.text)
    r = reg.post(f'{BASE}/registrar/predict', data={'csrf': tok_reg, 'student_id': st['STU004']})
    check('STU004 blocked: missing semester summary values', 'missing validated semester' in r.text)

    # --- successful prediction and governance chain ---------------------------------------
    r = reg.post(f'{BASE}/registrar/predict', data={'csrf': tok_reg, 'student_id': st['STU001']})
    check('STU001 prediction created', 'prediction stored' in r.text)
    pid1 = db.query("SELECT id FROM predictions WHERE student_id=%s ORDER BY id DESC LIMIT 1", (st['STU001'],))[0]['id']

    tok_adm = csrf(adm, f'{BASE}/admin')
    r = adm.post(f'{BASE}/admin/approve/{pid1}', data={'csrf': tok_adm, 'decision_note': 'premature'})
    check('Admin approval rejected before Registrar confirmation', 'Registrar confirmation must exist' in r.text)

    tok_reg = csrf(reg, f'{BASE}/registrar')
    r = reg.post(f'{BASE}/registrar/confirm/{pid1}', data={'csrf': tok_reg, 'confirm_note': 'marks verified against records'})
    check('Registrar confirms prediction', 'confirmed' in r.text)

    tok_adm = csrf(adm, f'{BASE}/admin')
    r = adm.post(f'{BASE}/admin/approve/{pid1}', data={'csrf': tok_adm})
    check('Admin approval requires justification note', 'justification note is mandatory' in r.text)
    r = adm.post(f'{BASE}/admin/approve/{pid1}', data={'csrf': tok_adm,
                 'decision_note': 'All compulsory modules passed with annual average above threshold (synthetic regulation demo).'})
    check('Admin approves and publishes', 'published' in r.text)

    r = stu.get(f'{BASE}/student')
    check('student now sees published status', 'Published promotion status' in r.text)

    # --- batch prediction with per-student success/failure --------------------------------
    tok_reg = csrf(reg, f'{BASE}/registrar')
    r = reg.post(f'{BASE}/registrar/predict/batch', data=[('csrf', tok_reg), ('student_ids', str(st['STU001'])),
                                                           ('student_ids', str(st['STU005']))])
    check('batch prediction reports mixed outcomes', 'Batch finished' in r.text)

    # --- staleness: marks change invalidates pending prediction ----------------------------
    pid5 = db.query("SELECT id FROM predictions WHERE student_id=%s AND status IN ('PREDICTED','CONFIRMED') "
                    "ORDER BY id DESC LIMIT 1", (st['STU005'],))
    check('STU005 has a pending prediction', bool(pid5))
    if pid5:
        tok_hod = csrf(hod, f'{BASE}/hod')
        hod.post(f'{BASE}/hod/return/{md["ITNM603"]}', data={'csrf': tok_hod, 'reason': 'SA mark transcription error'})
        row = db.query('SELECT stale, status FROM predictions WHERE id=%s', (pid5[0]['id'],))[0]
        check('mark return marked prediction STALE', row['stale'] == 1 and row['status'] == 'STALE')
        tok_reg = csrf(reg, f'{BASE}/registrar')
        r = reg.post(f'{BASE}/registrar/confirm/{pid5[0]["id"]}', data={'csrf': tok_reg, 'confirm_note': 'x'})
        check('Registrar cannot confirm a stale prediction', 'stale' in r.text)
        # lecturer corrects, resubmits, HoD re-forwards, fresh prediction works
        enr3 = db.query("""SELECT s.student_code, e.id AS enrollment_id FROM enrollments e
                           JOIN students s ON s.id=e.student_id JOIN modules m ON m.id=e.module_id
                           WHERE m.code='ITNM603'""")
        tok_lec = csrf(lec2, f'{BASE}/lecturer/module/{md["ITNM603"]}')
        data = {'csrf': tok_lec}
        for q in enr3:
            data[f'cat_{q["enrollment_id"]}'] = good[q['student_code']][0]
            data[f'sa_{q["enrollment_id"]}'] = good[q['student_code']][1]
        r = lec2.post(f'{BASE}/lecturer/module/{md["ITNM603"]}/save', data=data)
        check('lecturer can correct returned marks', 'Draft marks saved' in r.text)
        lec2.post(f'{BASE}/lecturer/module/{md["ITNM603"]}/submit', data={'csrf': tok_lec})
        hod.post(f'{BASE}/hod/forward/{md["ITNM603"]}', data={'csrf': tok_hod})
        tok_reg = csrf(reg, f'{BASE}/registrar')
        r = reg.post(f'{BASE}/registrar/predict', data={'csrf': tok_reg, 'student_id': st['STU005']})
        check('fresh prediction succeeds after correction/forward', 'prediction stored' in r.text)

    logs = db.query('SELECT COUNT(*) c FROM audit_logs')
    check('audit trail populated', logs[0]['c'] > 10, f"entries={logs[0]['c']}")
    reviews = db.query('SELECT COUNT(*) c FROM reviews')
    check('review trail populated', reviews[0]['c'] >= 3)

    print('\nRESULT:', 'ALL CHECKS PASSED' if not FAILURES else f'{len(FAILURES)} FAILED: {FAILURES}')
    sys.exit(0 if not FAILURES else 1)


if __name__ == '__main__':
    main()
