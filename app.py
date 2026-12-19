"""FA2 five-role student-promotion decision-support platform (Flask).

Workflow enforced server-side:
Lecturer DRAFT -> SUBMITTED -> HoD FORWARDED (or RETURNED) -> Registrar/Admin run the ML model ->
Registrar CONFIRM -> Administrator APPROVE/PUBLISH -> Student sees published outcome.
Every transition is audited; predictions are advisory only.
"""
import json
import functools
import datetime as dt
from pathlib import Path

from flask import (Flask, render_template, request, redirect, url_for, session, flash, abort)
from werkzeug.security import generate_password_hash, check_password_hash

import db
from model_service import get_model, MissingInputError, ModelArtifactError

app = Flask(__name__)
app.config['SECRET_KEY'] = _env = __import__('os').getenv('FLASK_SECRET', 'dev-insecure-secret')

ROOT = Path(__file__).parent
ROLE_HOME = {'ADMIN': 'admin_home', 'REGISTRAR': 'registrar_home', 'HOD': 'hod_home',
             'LECTURER': 'lecturer_home', 'STUDENT': 'student_home'}


# --------------------------------------------------------------------------- auth/RBAC/CSRF
def login_required(view):
    @functools.wraps(view)
    def wrapped(*a, **kw):
        if not session.get('user_id'):
            return redirect(url_for('login'))
        return view(*a, **kw)
    return wrapped


def role_required(*roles):
    def deco(view):
        @functools.wraps(view)
        @login_required
        def wrapped(*a, **kw):
            if session.get('role') not in roles:
                abort(403)
            return view(*a, **kw)
        return wrapped
    return deco


@app.before_request
def csrf_protect():
    if request.method == 'POST' and request.endpoint != 'login':
        token = session.get('csrf')
        if not token or token != request.form.get('csrf'):
            abort(400, 'CSRF token missing or invalid')


def csrf_token():
    if 'csrf' not in session:
        import secrets
        session['csrf'] = secrets.token_hex(16)
    return session['csrf']


app.jinja_env.globals['csrf_token'] = csrf_token


def current_user(conn=None):
    return db.query('SELECT id, username, full_name, role FROM users WHERE id=%s AND is_active=1',
                    (session['user_id'],), conn=conn)


def audit(action, entity=None, entity_id=None, details=None, conn=None):
    db.execute('INSERT INTO audit_logs (user_id, action, entity, entity_id, details) VALUES (%s,%s,%s,%s,%s)',
               (session.get('user_id'), action, entity, str(entity_id) if entity_id is not None else None,
                details), conn=conn)


def invalidate_predictions(student_id, conn=None):
    """Marks unapproved/unpublished predictions STALE for this student (marks changed)."""
    db.execute("""UPDATE predictions SET stale=1, status='STALE'
                  WHERE student_id=%s AND status IN ('PREDICTED','CONFIRMED')""", (student_id,), conn=conn)


# --------------------------------------------------------------------------- shared queries
def my_department_id():
    rows = db.query('SELECT id FROM departments WHERE hod_user_id=%s', (session['user_id'],))
    return rows[0]['id'] if rows else None


def student_row(student_id):
    rows = db.query('SELECT * FROM students WHERE id=%s', (student_id,))
    return rows[0] if rows else None


def marks_for_student(student_id):
    return db.query("""SELECT m.code, m.title, m.credits, m.is_compulsory, r.cat_score, r.sa_score,
                              r.final_score, r.status, u.full_name AS lecturer
                       FROM enrollments e
                       JOIN modules m ON m.id = e.module_id
                       LEFT JOIN results r ON r.enrollment_id = e.id
                       LEFT JOIN users u ON u.id = m.lecturer_user_id
                       WHERE e.student_id = %s ORDER BY m.code""", (student_id,))


def eligibility_report(student_id):
    """Server-side prediction eligibility: complete curriculum, forwarded marks, summary present."""
    st = student_row(student_id)
    if not st:
        return None, ['student record not found']
    reasons = []
    for col, label in [('semester_1_avg', 'semester 1 average'), ('semester_2_avg', 'semester 2 average'),
                       ('attendance', 'attendance')]:
        if st.get(col) is None:
            reasons.append(f'missing validated {label}: Registrar/Administrator must correct the source record')
    curriculum = db.query("""SELECT m.id, m.code, m.credits, m.level, m.programme, m.academic_year, m.is_compulsory
                            FROM modules m WHERE m.programme=%s AND m.level=%s AND m.academic_year=%s""",
                          (st['programme'], st['level'], st['academic_year']))
    compulsory = [m for m in curriculum if m['is_compulsory']]
    enrolled = {r['module_id'] for r in db.query('SELECT module_id FROM enrollments WHERE student_id=%s', (student_id,))}
    missing_compulsory = [m['code'] for m in compulsory if m['id'] not in enrolled]
    if missing_compulsory:
        reasons.append('student is not registered for all compulsory modules: ' + ', '.join(missing_compulsory))
    rows = db.query("""SELECT e.module_id, r.status, r.cat_score, r.sa_score, m.code, m.credits, m.is_compulsory
                       FROM enrollments e
                       JOIN modules m ON m.id = e.module_id
                       LEFT JOIN results r ON r.enrollment_id = e.id
                       WHERE e.student_id=%s""", (student_id,))
    incomplete = []
    for r in rows:
        if r['status'] != 'FORWARDED':
            incomplete.append(f"{r['code']} (status={r['status'] or 'NO_RESULT'})")
        elif r['cat_score'] is None or r['sa_score'] is None:
            incomplete.append(r['code'] + ' (missing CAT/SA marks)')
    if incomplete:
        reasons.append('results not complete/verified/forwarded for: ' + ', '.join(incomplete))
    return st, reasons


def build_features(st, student_id):
    """Build the exact notebook feature contract from verified deployment data. Never imputes."""
    rows = db.query("""SELECT m.credits, m.is_compulsory, r.final_score, r.status
                       FROM enrollments e JOIN modules m ON m.id=e.module_id
                       JOIN results r ON r.enrollment_id=e.id
                       WHERE e.student_id=%s AND r.status='FORWARDED'""", (student_id,))
    reg = len(rows)
    passed = [r for r in rows if (r['final_score'] or 0) >= 50]
    failed_n = reg - len(passed)
    reg_credits = sum(r['credits'] for r in rows)
    earn_credits = sum(r['credits'] for r in passed)
    core_failed = sum(1 for r in rows if r['is_compulsory'] and (r['final_score'] or 0) < 50)
    s1 = float(st['semester_1_avg']) if st.get('semester_1_avg') is not None else None
    s2 = float(st['semester_2_avg']) if st.get('semester_2_avg') is not None else None
    annual = (s1 + s2) / 2 if None not in (s1, s2) else None
    avg_final = sum(float(r['final_score']) for r in rows) / reg if reg else None
    return {
        'semester_1_avg': s1, 'semester_2_avg': s2, 'annual_avg': annual,
        'registered_modules': reg, 'passed_modules': len(passed), 'failed_modules': failed_n,
        'registered_credits': reg_credits, 'earned_credits': earn_credits,
        'attendance': float(st['attendance']) if st.get('attendance') is not None else None,
        'core_modules_failed': core_failed, 'reassessment_modules': 0,
        'previous_repeats': st['previous_repeats'], 'level_num': st['level'],
        'module_avg_final': avg_final,
        'pass_rate': (len(passed) / reg) if reg else None,
        'credit_completion_rate': (earn_credits / reg_credits) if reg_credits else None,
        'semester_change': (s2 - s1) if None not in (s1, s2) else None,
        'programme': st['programme'],
    }


def run_prediction(student_id):
    """Shared Registrar/Administrator prediction action. Returns (ok, message, prediction_id)."""
    st, reasons = eligibility_report(student_id)
    if st is None:
        return False, reasons[0], None
    if reasons:
        return False, 'prediction blocked: ' + '; '.join(reasons), None
    features = build_features(st, student_id)
    try:
        model = get_model()
        label, scores, ihash = model.predict(features)
    except MissingInputError as e:
        return False, str(e), None
    except ModelArtifactError as e:
        return False, f'model unavailable: {e}', None
    pid = db.execute(
        """INSERT INTO predictions (student_id, input_snapshot, input_hash, model_version,
           predicted_label, scores_json, status, created_by)
           VALUES (%s,%s,%s,%s,%s,%s,'PREDICTED',%s)""",
        (student_id, json.dumps(features, default=str), ihash, model.version, label,
         json.dumps(scores), session['user_id']))
    audit('PREDICTION_CREATED', 'prediction', pid,
          f'student={student_row(student_id)["student_code"]} label={label} model={model.version}')
    return True, f'prediction stored: {label} (scores {scores}); advisory only, requires Registrar confirmation', pid


def students_for_picker():
    return db.query('SELECT id, student_code, full_name, programme, level, academic_year FROM students ORDER BY student_code')


# --------------------------------------------------------------------------- auth routes
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        rows = db.query('SELECT id, password_hash, role, full_name, is_active FROM users WHERE username=%s',
                        (request.form['username'].strip(),))
        if rows and rows[0]['is_active'] and check_password_hash(rows[0]['password_hash'], request.form['password']):
            session.clear()
            session['user_id'] = rows[0]['id']
            session['role'] = rows[0]['role']
            session['full_name'] = rows[0]['full_name']
            audit('LOGIN')
            return redirect(url_for(ROLE_HOME[rows[0]['role']]))
        flash('Invalid username or password.', 'error')
    return render_template('login.html')


@app.route('/logout', methods=['POST'])
def logout():
    audit('LOGOUT')
    session.clear()
    return redirect(url_for('login'))


@app.route('/')
def index():
    if session.get('user_id'):
        return redirect(url_for(ROLE_HOME[session['role']]))
    return redirect(url_for('login'))


@app.errorhandler(403)
def forbidden(_):
    return render_template('error.html', code=403,
                            message='You are not authorized to perform this action with your role.'), 403


@app.errorhandler(400)
def bad_request(e):
    return render_template('error.html', code=400, message=str(e)), 400


# --------------------------------------------------------------------------- ADMIN
@app.route('/admin')
@role_required('ADMIN')
def admin_home():
    users = db.query('SELECT id, username, full_name, role, is_active FROM users ORDER BY role, username')
    students = students_for_picker()
    departments = db.query("""
        SELECT d.id, d.name, d.hod_user_id, u.full_name AS hod_name
        FROM departments d LEFT JOIN users u ON u.id = d.hod_user_id
        ORDER BY d.name""")
    preds = db.query("""SELECT p.id, s.student_code, s.full_name, p.predicted_label, p.status, p.stale,
                               p.model_version, p.created_at, p.decision_note
                        FROM predictions p JOIN students s ON s.id=p.student_id
                        ORDER BY p.id DESC LIMIT 50""")
    logs = db.query("""SELECT a.action, a.entity, a.entity_id, a.details, a.created_at, u.username
                       FROM audit_logs a LEFT JOIN users u ON u.id=a.user_id ORDER BY a.id DESC LIMIT 60""")
    hods = db.query("SELECT id, full_name FROM users WHERE role='HOD' AND is_active=1 ORDER BY full_name")
    return render_template('admin_home.html', users=users, students=students,
                           departments=departments, hods=hods, preds=preds, logs=logs)


@app.route('/admin/departments/create', methods=['POST'])
@role_required('ADMIN')
def admin_create_department():
    name = request.form.get('dept_name', '').strip()
    if not name:
        flash('Department name is required.', 'error')
        return redirect(url_for('admin_home'))
    if db.query('SELECT id FROM departments WHERE name=%s', (name,)):
        flash(f'Department "{name}" already exists.', 'error')
        return redirect(url_for('admin_home'))
    db.execute('INSERT INTO departments (name) VALUES (%s)', (name,))
    audit('DEPARTMENT_CREATED', 'department', name)
    flash(f'Department "{name}" created.', 'success')
    return redirect(url_for('admin_home'))


@app.route('/admin/departments/assign', methods=['POST'])
@role_required('ADMIN')
def admin_assign_hod():
    dept_id = int(request.form['dept_id'])
    hod_id = request.form.get('hod_id') or None
    if hod_id:
        hod = db.query("SELECT id, role FROM users WHERE id=%s AND role='HOD' AND is_active=1", (int(hod_id),))
        if not hod:
            flash('Selected user is not an active HOD.', 'error')
            return redirect(url_for('admin_home'))
    db.execute('UPDATE departments SET hod_user_id=%s WHERE id=%s',
               (int(hod_id) if hod_id else None, dept_id))
    audit('HOD_ASSIGNED', 'department', dept_id, f'hod_user_id={hod_id}')
    flash('Department HoD assignment updated.', 'success')
    return redirect(url_for('admin_home'))


@app.route('/admin/users/create', methods=['POST'])
@role_required('ADMIN')
def admin_create_user():
    pw = request.form['password']
    if len(pw) < 8:
        flash('Password must be at least 8 characters.', 'error')
        return redirect(url_for('admin_home'))
    uid = db.execute('INSERT INTO users (username, password_hash, full_name, role) VALUES (%s,%s,%s,%s)',
               (request.form['username'].strip(), generate_password_hash(pw),
                request.form['full_name'], request.form['role']))
    # If role is HOD and a department is selected, assign them
    dept_id = request.form.get('department_id')
    if request.form['role'] == 'HOD' and dept_id:
        db.execute('UPDATE departments SET hod_user_id=%s WHERE id=%s', (uid, int(dept_id)))
        audit('USER_CREATED', 'user', request.form['username'],
              f"role={request.form['role']} dept_id={dept_id}")
    else:
        audit('USER_CREATED', 'user', request.form['username'], f"role={request.form['role']}")
    flash(f"User '{request.form['username']}' created successfully.", 'success')
    return redirect(url_for('admin_home'))


@app.route('/admin/users/<int:uid>/toggle', methods=['POST'])
@role_required('ADMIN')
def admin_toggle_user(uid):
    db.execute('UPDATE users SET is_active = 1 - is_active WHERE id=%s', (uid,))
    audit('USER_TOGGLED', 'user', uid)
    flash('User activation state updated.', 'success')
    return redirect(url_for('admin_home'))


@app.route('/admin/forwarded')
@role_required('ADMIN', 'REGISTRAR')
def forwarded_marks():
    rows = db.query("""SELECT s.student_code, s.full_name, m.code AS module_code, m.title, r.cat_score,
                              r.sa_score, r.final_score, r.forwarded_at, u.full_name AS lecturer
                       FROM results r
                       JOIN enrollments e ON e.id = r.enrollment_id
                       JOIN students s ON s.id = e.student_id
                       JOIN modules m ON m.id = e.module_id
                       LEFT JOIN users u ON u.id = r.entered_by
                       WHERE r.status='FORWARDED' ORDER BY s.student_code, m.code""")
    return render_template('forwarded.html', rows=rows)


@app.route('/admin/predict', methods=['POST'])
@role_required('ADMIN', 'REGISTRAR')
def admin_predict():
    ok, msg, _pid = run_prediction(int(request.form['student_id']))
    flash(msg, 'success' if ok else 'error')
    return redirect(url_for('admin_home' if session['role'] == 'ADMIN' else 'registrar_home'))


@app.route('/admin/predict/batch', methods=['POST'])
@role_required('ADMIN', 'REGISTRAR')
def admin_predict_batch():
    ids = [int(x) for x in request.form.getlist('student_ids')]
    done = blocked = 0
    for sid in ids:
        ok, _msg, _p = run_prediction(sid)
        done, blocked = done + (1 if ok else 0), blocked + (0 if ok else 1)
    flash(f'Batch finished: {done} scored, {blocked} blocked (see reasons in audit log).', 'info')
    return redirect(url_for('admin_home' if session['role'] == 'ADMIN' else 'registrar_home'))


@app.route('/admin/approve/<int:pid>', methods=['POST'])
@role_required('ADMIN')
def admin_approve(pid):
    rows = db.query('SELECT status, stale, student_id FROM predictions WHERE id=%s', (pid,))
    if not rows:
        flash('Prediction not found.', 'error')
    elif rows[0]['status'] != 'CONFIRMED':
        flash('Approval rejected: Registrar confirmation must exist before Administrator approval.', 'error')
    elif rows[0]['stale']:
        flash('Approval rejected: underlying marks changed; rerun the prediction and re-confirm.', 'error')
    else:
        note = request.form.get('decision_note', '').strip()
        if not note:
            flash('A regulation/decision justification note is mandatory.', 'error')
            return redirect(url_for('admin_home'))
        db.execute("""UPDATE predictions SET status='PUBLISHED', approved_by=%s, approved_at=%s,
                      decision_note=%s WHERE id=%s""",
                   (session['user_id'], dt.datetime.now(), note, pid))
        db.execute("INSERT INTO reviews (prediction_id, reviewer_user_id, action, note) VALUES (%s,%s,'APPROVE',%s)",
                   (pid, session['user_id'], note))
        db.execute("INSERT INTO reviews (prediction_id, reviewer_user_id, action, note) VALUES (%s,%s,'PUBLISH',%s)",
                   (pid, session['user_id'], 'marks and promotion status published to student'))
        audit('PREDICTION_APPROVED_PUBLISHED', 'prediction', pid, f'student_id={rows[0]["student_id"]} note={note}')
        flash('Decision approved and published to the student portal.', 'success')
    return redirect(url_for('admin_home'))


@app.route('/admin/return/<int:pid>', methods=['POST'])
@role_required('ADMIN')
def admin_return_prediction(pid):
    reason = request.form.get('reason', '').strip()
    if reason:
        db.execute("UPDATE predictions SET status='RETURNED' WHERE id=%s", (pid,))
        db.execute("INSERT INTO reviews (prediction_id, reviewer_user_id, action, note) VALUES (%s,%s,'RETURN_PREDICTION',%s)",
                   (pid, session['user_id'], reason))
        audit('PREDICTION_RETURNED', 'prediction', pid, reason)
        flash('Prediction returned with reason.', 'success')
    else:
        flash('Return reason is mandatory.', 'error')
    return redirect(url_for('admin_home'))


# --------------------------------------------------------------------------- REGISTRAR
@app.route('/registrar')
@role_required('REGISTRAR')
def registrar_home():
    students = students_for_picker()
    preds = db.query("""SELECT p.id, s.student_code, s.full_name, p.predicted_label, p.status, p.stale,
                               p.created_at, p.confirm_note
                        FROM predictions p JOIN students s ON s.id=p.student_id ORDER BY p.id DESC LIMIT 50""")
    return render_template('registrar_home.html', students=students, preds=preds)


@app.route('/registrar/students/create', methods=['POST'])
@role_required('REGISTRAR')
def registrar_create_student():
    code = request.form['student_code'].strip().upper()
    existing = db.query('SELECT id FROM students WHERE student_code=%s', (code,))
    if existing:
        flash('Student code already exists.', 'error')
        return redirect(url_for('registrar_home'))
    s1 = request.form.get('semester_1_avg') or None
    s2 = request.form.get('semester_2_avg') or None
    att = request.form.get('attendance') or None
    for name, v in (('semester 1 average', s1), ('semester 2 average', s2), ('attendance', att)):
        if v is not None and not (0 <= float(v) <= 100):
            flash(f'Invalid {name}: must be between 0 and 100.', 'error')
            return redirect(url_for('registrar_home'))
    db.execute("""INSERT INTO students (student_code, full_name, programme, level, academic_year,
                  semester_1_avg, semester_2_avg, attendance, previous_repeats, created_by)
                  VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
               (code, request.form['full_name'], request.form['programme'], int(request.form['level']),
                request.form['academic_year'], s1, s2, att, int(request.form.get('previous_repeats') or 0),
                session['user_id']))
    audit('STUDENT_CREATED', 'student', code, f"programme={request.form['programme']} level={request.form['level']}")
    flash('Student record created (semester summary validated).', 'success')
    return redirect(url_for('registrar_home'))


@app.route('/registrar/summary', methods=['POST'])
@role_required('REGISTRAR')
def registrar_update_summary():
    sid = int(request.form['student_id'])
    for col in ('semester_1_avg', 'semester_2_avg', 'attendance'):
        v = request.form.get(col) or None
        db.execute(f'UPDATE students SET {col}=%s WHERE id=%s', (v, sid))
    invalidate_predictions(sid)
    audit('SUMMARY_UPDATED', 'student', sid, 'semester summary maintained; pending predictions invalidated')
    flash('Validated semester summary updated.', 'success')
    return redirect(url_for('registrar_home'))


@app.route('/registrar/predict', methods=['POST'])
@role_required('REGISTRAR')
def registrar_predict():
    ok, msg, _pid = run_prediction(int(request.form['student_id']))
    flash(msg, 'success' if ok else 'error')
    return redirect(url_for('registrar_home'))


@app.route('/registrar/predict/batch', methods=['POST'])
@role_required('REGISTRAR')
def registrar_predict_batch():
    return admin_predict_batch()


@app.route('/registrar/confirm/<int:pid>', methods=['POST'])
@role_required('REGISTRAR')
def registrar_confirm(pid):
    rows = db.query('SELECT status, stale FROM predictions WHERE id=%s', (pid,))
    if not rows:
        flash('Prediction not found.', 'error')
    elif rows[0]['stale']:
        flash('Confirmation rejected: prediction is stale after mark changes; rerun it.', 'error')
    elif rows[0]['status'] != 'PREDICTED':
        flash('Only an unconfirmed PREDICTED row can be confirmed.', 'error')
    else:
        note = request.form.get('confirm_note', '').strip() or 'verified against official records'
        db.execute("""UPDATE predictions SET status='CONFIRMED', confirmed_by=%s, confirmed_at=%s, confirm_note=%s
                      WHERE id=%s""", (session['user_id'], dt.datetime.now(), note, pid))
        db.execute("INSERT INTO reviews (prediction_id, reviewer_user_id, action, note) VALUES (%s,%s,'CONFIRM',%s)",
                   (pid, session['user_id'], note))
        audit('PREDICTION_CONFIRMED', 'prediction', pid, note)
        flash('Prediction confirmed; Administrator may now approve and publish.', 'success')
    return redirect(url_for('registrar_home'))


@app.route('/registrar/return/<int:pid>', methods=['POST'])
@role_required('REGISTRAR')
def registrar_return(pid):
    reason = request.form.get('reason', '').strip()
    if reason:
        db.execute("UPDATE predictions SET status='RETURNED' WHERE id=%s", (pid,))
        db.execute("INSERT INTO reviews (prediction_id, reviewer_user_id, action, note) VALUES (%s,%s,'RETURN_PREDICTION',%s)",
                   (pid, session['user_id'], reason))
        audit('PREDICTION_RETURNED_BY_REGISTRAR', 'prediction', pid, reason)
        flash('Prediction returned with reason.', 'success')
    else:
        flash('Return reason is mandatory.', 'error')
    return redirect(url_for('registrar_home'))


# --------------------------------------------------------------------------- LECTURER
@app.route('/lecturer')
@role_required('LECTURER')
def lecturer_home():
    modules = db.query("""SELECT m.id, m.code, m.title, m.credits, m.level, m.programme, m.academic_year,
                                 (SELECT COUNT(*) FROM enrollments e WHERE e.module_id=m.id) AS enrolled,
                                 (SELECT COUNT(*) FROM results r JOIN enrollments e ON e.id=r.enrollment_id
                                  WHERE e.module_id=m.id AND r.status='SUBMITTED') AS submitted_rows
                          FROM modules m WHERE m.lecturer_user_id=%s ORDER BY m.code""", (session['user_id'],))
    returns_ = db.query("""SELECT m.code, r.returned_reason, r.updated_at
                           FROM results r JOIN enrollments e ON e.id=r.enrollment_id
                           JOIN modules m ON m.id=e.module_id
                           WHERE m.lecturer_user_id=%s AND r.status='RETURNED' ORDER BY r.updated_at DESC""",
                        (session['user_id'],))
    return render_template('lecturer_home.html', modules=modules, returns_=returns_)


@app.route('/lecturer/module/<int:mid>')
@role_required('LECTURER')
def lecturer_module(mid):
    rows = db.query("""SELECT m.id AS module_id, m.code, m.title, m.lecturer_user_id, s.id AS student_id,
                              s.student_code, s.full_name, e.id AS enrollment_id,
                              r.cat_score, r.sa_score, r.final_score, r.status
                       FROM modules m
                       JOIN enrollments e ON e.module_id = m.id
                       JOIN students s ON s.id = e.student_id
                       LEFT JOIN results r ON r.enrollment_id = e.id
                       WHERE m.id=%s ORDER BY s.student_code""", (mid,))
    if not rows or rows[0]['lecturer_user_id'] != session['user_id']:
        abort(403)   # module ownership verified in backend
    locked = bool(rows) and all(r['status'] in ('SUBMITTED', 'FORWARDED') for r in rows if r['status'])
    return render_template('lecturer_module.html', rows=rows, module=rows[0], locked=locked or
                           any(r['status'] == 'SUBMITTED' for r in rows))


@app.route('/lecturer/module/<int:mid>/save', methods=['POST'])
@role_required('LECTURER')
def lecturer_save_marks(mid):
    mod = db.query('SELECT id, lecturer_user_id FROM modules WHERE id=%s', (mid,))
    if not mod or mod[0]['lecturer_user_id'] != session['user_id']:
        abort(403)
    conn = db.get_conn()
    try:
        for key, val in request.form.items():
            if not key.startswith('cat_'):
                continue
            enr_id = int(key[4:])
            enr = db.query("""SELECT e.id, e.student_id, r.id AS rid, r.cat_score AS old_cat, r.sa_score AS old_sa,
                                     r.status
                              FROM enrollments e LEFT JOIN results r ON r.enrollment_id=e.id
                              WHERE e.id=%s AND e.module_id=%s""", (enr_id, mid), conn=conn)
            if not enr:
                abort(403)   # student must be registered in this module
            enr = enr[0]
            if enr['status'] in ('SUBMITTED', 'FORWARDED'):
                flash('Marks already submitted are read-only until the HoD returns them.', 'error')
                continue
            try:
                cat = float(val); sa = float(request.form.get(f'sa_{enr_id}'))
            except (TypeError, ValueError):
                flash('CAT and SA marks must be numeric.', 'error')
                continue
            if not (0 <= cat <= 40):
                flash(f'CAT mark must be within 0-40 (rejected value {cat}).', 'error')
                continue
            if not (0 <= sa <= 60):
                flash(f'Summative assessment mark must be within 0-60 (rejected value {sa}).', 'error')
                continue
            if enr['rid']:
                db.execute("""UPDATE results SET cat_score=%s, sa_score=%s, status='DRAFT', entered_by=%s
                              WHERE id=%s""", (cat, sa, session['user_id'], enr['rid']), conn=conn)
                db.execute("""INSERT INTO result_history (result_id, action, old_cat, new_cat, old_sa, new_sa, changed_by)
                              VALUES (%s,'EDIT',%s,%s,%s,%s,%s)""",
                            (enr['rid'], enr['old_cat'], cat, enr['old_sa'], sa, session['user_id']), conn=conn)
            else:
                rid = db.execute("""INSERT INTO results (enrollment_id, cat_score, sa_score, status, entered_by)
                                    VALUES (%s,%s,%s,'DRAFT',%s)""", (enr_id, cat, sa, session['user_id']), conn=conn)
                db.execute("""INSERT INTO result_history (result_id, action, old_cat, new_cat, old_sa, new_sa, changed_by)
                              VALUES (%s,'CREATE',NULL,%s,NULL,%s,%s)""", (rid, cat, sa, session['user_id']), conn=conn)
            invalidate_predictions(enr['student_id'], conn=conn)
            audit('MARKS_SAVED_DRAFT', 'result', enr_id, f'cat={cat} sa={sa}', conn=conn)
        conn.commit()
        flash('Draft marks saved with validity checks (final = CAT + SA is computed by the database).', 'success')
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return redirect(url_for('lecturer_module', mid=mid))


@app.route('/lecturer/module/<int:mid>/submit', methods=['POST'])
@role_required('LECTURER')
def lecturer_submit(mid):
    mod = db.query('SELECT id, lecturer_user_id, code FROM modules WHERE id=%s', (mid,))
    if not mod or mod[0]['lecturer_user_id'] != session['user_id']:
        abort(403)
    conn = db.get_conn()
    try:
        drafts = db.query("""SELECT r.id, e.student_id FROM results r JOIN enrollments e ON e.id=r.enrollment_id
                             WHERE e.module_id=%s AND r.status IN ('DRAFT','RETURNED')""", (mid,), conn=conn)
        enrolled = db.query('SELECT id FROM enrollments WHERE module_id=%s', (mid,), conn=conn)
        if not drafts:
            flash('Nothing to submit: no draft/returned marks for this module.', 'error')
        elif len(drafts) != len(enrolled):
            flash('Submission blocked: marks must be entered for every registered student first.', 'error')
        else:
            for r in drafts:
                db.execute("""UPDATE results SET status='SUBMITTED', submitted_at=%s, returned_reason=NULL WHERE id=%s""",
                           (dt.datetime.now(), r['id']), conn=conn)
                db.execute("""INSERT INTO result_history (result_id, action, changed_by) VALUES (%s,'SUBMIT',%s)""",
                           (r['id'], session['user_id']), conn=conn)
                invalidate_predictions(r['student_id'], conn=conn)
            audit('MARKS_SUBMITTED', 'module', mid, f'code={mod[0]["code"]}', conn=conn)
            flash('Marks submitted to the HoD; they are read-only until returned.', 'success')
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return redirect(url_for('lecturer_module', mid=mid))


# --------------------------------------------------------------------------- HOD
@app.route('/hod')
@role_required('HOD')
def hod_home():
    dept = my_department_id()
    modules = db.query("""SELECT m.id, m.code, m.title, m.credits, m.is_compulsory, u.full_name AS lecturer,
                                 (SELECT COUNT(*) FROM results r JOIN enrollments e ON e.id=r.enrollment_id
                                  WHERE e.module_id=m.id AND r.status='SUBMITTED') AS submitted_rows
                          FROM modules m LEFT JOIN users u ON u.id=m.lecturer_user_id
                          WHERE m.department_id=%s ORDER BY m.code""", (dept,))
    lects = db.query("SELECT id, full_name FROM users WHERE role='LECTURER' AND is_active=1")
    submitted = db.query("""SELECT m.code, s.student_code, s.full_name, r.cat_score, r.sa_score, r.final_score,
                                   r.status, r.submitted_at
                            FROM results r
                            JOIN enrollments e ON e.id=r.enrollment_id
                            JOIN modules m ON m.id=e.module_id
                            JOIN students s ON s.id=e.student_id
                            WHERE m.department_id=%s AND r.status IN ('SUBMITTED','RETURNED')
                            ORDER BY m.code, s.student_code""", (dept,))
    return render_template('hod_home.html', modules=modules, lects=lects, submitted=submitted)


@app.route('/hod/modules/create', methods=['POST'])
@role_required('HOD')
def hod_create_module():
    dept = my_department_id()
    lect = db.query("SELECT id FROM users WHERE id=%s AND role='LECTURER'", (int(request.form['lecturer_user_id']),))
    if not lect:
        flash('Assigned lecturer must be an active LECTURER account.', 'error')
        return redirect(url_for('hod_home'))
    code = request.form['code'].strip().upper()
    if db.query('SELECT id FROM modules WHERE code=%s', (code,)):
        flash('Module code already exists.', 'error')
        return redirect(url_for('hod_home'))
    db.execute("""INSERT INTO modules (code, title, credits, level, programme, academic_year,
                  department_id, lecturer_user_id, is_compulsory, created_by)
                  VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
               (code, request.form['title'], int(request.form['credits']), int(request.form['level']),
                request.form['programme'], request.form['academic_year'], dept, lect[0]['id'],
                1 if request.form.get('is_compulsory') == 'on' else 0, session['user_id']))
    audit('MODULE_CREATED', 'module', code, f"HoD assigned lecturer {lect[0]['id']}")
    flash('Module created and lecturer assigned.', 'success')
    return redirect(url_for('hod_home'))


@app.route('/hod/forward/<int:mid>', methods=['POST'])
@role_required('HOD')
def hod_forward(mid):
    mod = db.query("""SELECT id, department_id, code FROM modules WHERE id=%s""", (mid,))
    dept = my_department_id()
    if not mod or mod[0]['department_id'] != dept:
        flash('HoD cannot forward marks outside their department.', 'error')
        return redirect(url_for('hod_home'))
    rows = db.query("""SELECT r.id, r.status, e.student_id FROM results r JOIN enrollments e ON e.id=r.enrollment_id
                       WHERE e.module_id=%s""", (mid,))
    drafts = [r for r in rows if r['status'] != 'SUBMITTED']
    if not rows:
        flash('Nothing to forward: no results entered for this module.', 'error')
    elif drafts:
        flash('Forwarding blocked: DRAFT/RETURNED marks exist; the lecturer must submit them first.', 'error')
    else:
        conn = db.get_conn()
        try:
            for r in rows:
                db.execute("""UPDATE results SET status='FORWARDED', forwarded_by=%s, forwarded_at=%s WHERE id=%s""",
                           (session['user_id'], dt.datetime.now(), r['id']), conn=conn)
                db.execute("""INSERT INTO result_history (result_id, action, changed_by)
                              VALUES (%s,'FORWARDED',%s)""", (r['id'], session['user_id']), conn=conn)
            audit('MARKS_FORWARDED', 'module', mid, f"forwarded to Registrar and Administrator; code={mod[0]['code']}", conn=conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        flash('Verified marks forwarded to Registrar and Administrator.', 'success')
    return redirect(url_for('hod_home'))


@app.route('/hod/return/<int:mid>', methods=['POST'])
@role_required('HOD')
def hod_return(mid):
    reason = request.form.get('reason', '').strip()
    mod = db.query('SELECT id, department_id, code FROM modules WHERE id=%s', (mid,))
    if not reason:
        flash('A correction reason is mandatory when returning marks.', 'error')
    elif not mod or mod[0]['department_id'] != my_department_id():
        flash('HoD cannot return marks outside their department.', 'error')
    else:
        conn = db.get_conn()
        try:
            rows = db.query("""SELECT r.id, e.student_id FROM results r JOIN enrollments e ON e.id=r.enrollment_id
                               WHERE e.module_id=%s AND r.status IN ('SUBMITTED','FORWARDED')""", (mid,), conn=conn)
            for r in rows:
                db.execute("""UPDATE results SET status='RETURNED', returned_reason=%s WHERE id=%s""",
                           (reason, r['id']), conn=conn)
                db.execute("""INSERT INTO result_history (result_id, action, changed_by) VALUES (%s,'RETURNED',%s)""",
                           (r['id'], session['user_id']), conn=conn)
                invalidate_predictions(r['student_id'], conn=conn)
            audit('MARKS_RETURNED', 'module', mid, f'reason={reason}', conn=conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        flash('Marks returned to the lecturer with reason; lecturer may correct them.', 'success')
    return redirect(url_for('hod_home'))


# --------------------------------------------------------------------------- STUDENT
@app.route('/student')
@role_required('STUDENT')
def student_home():
    me = db.query('SELECT id FROM students WHERE user_id=%s', (session['user_id'],))
    if not me:
        return render_template('student_home.html', published=None, marks=[], registrations=[])
    sid = me[0]['id']
    published = db.query("""SELECT predicted_label, decision_note, approved_at FROM predictions
                            WHERE student_id=%s AND status='PUBLISHED' ORDER BY approved_at DESC LIMIT 1""", (sid,))
    marks = marks_for_student(sid) if published else []
    regs = db.query("""SELECT m.code, m.title, m.credits, m.is_compulsory, m.level, m.programme, m.academic_year
                       FROM enrollments e JOIN modules m ON m.id=e.module_id WHERE e.student_id=%s""", (sid,))
    eligible = db.query("""SELECT m.id, m.code, m.title, m.credits, m.level, m.programme, m.academic_year
                           FROM modules m
                           WHERE m.programme=(SELECT programme FROM students WHERE id=%s)
                             AND m.level=(SELECT level FROM students WHERE id=%s)
                             AND m.academic_year=(SELECT academic_year FROM students WHERE id=%s)
                             AND m.id NOT IN (SELECT module_id FROM enrollments WHERE student_id=%s)""", (sid, sid, sid, sid))
    return render_template('student_home.html', published=published[0] if published else None,
                           marks=marks, registrations=regs, eligible=eligible)


@app.route('/student/register/<int:mid>', methods=['POST'])
@role_required('STUDENT')
def student_register(mid):
    me = db.query('SELECT * FROM students WHERE user_id=%s', (session['user_id'],))
    if not me:
        abort(403)
    st = me[0]
    m = db.query('SELECT * FROM modules WHERE id=%s', (mid,))
    if not m:
        flash('Module not found.', 'error')
    elif m[0]['programme'] != st['programme'] or int(m[0]['level']) != int(st['level']) or m[0]['academic_year'] != st['academic_year']:
        flash('Registration rejected: module is not eligible for your programme, level and academic year.', 'error')
    elif db.query('SELECT id FROM enrollments WHERE student_id=%s AND module_id=%s', (st['id'], mid)):
        flash('You are already registered for this module.', 'error')
    else:
        db.execute('INSERT INTO enrollments (student_id, module_id) VALUES (%s,%s)', (st['id'], mid))
        invalidate_predictions(st['id'])
        audit('MODULE_REGISTERED', 'module', mid, f'student={st["student_code"]}')
        flash('Module registration recorded.', 'success')
    return redirect(url_for('student_home'))


if __name__ == '__main__':
    get_model().load()          # fail fast when the artifact/schema is wrong
    app.run(debug=True, port=5001)
