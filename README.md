# FA2 — Student Automatic Promotion: ML & Deployment

Two-database architecture on MySQL/MariaDB (localhost):

| Training database | Deployment database |
|---|---|
| `student_promotion_lo2_lab` (supplied, untouched raw tables) | `student_promotion_deployment` (operational schema) |
| raw tables + derived clean/quarantine/issue tables | users, departments, students, modules, enrollments, results, result_history, predictions, reviews, audit_logs |
| read by the notebook for ML experiments | read/write by the Flask application |

The ML model is **advisory**: lecturer/HoD verify marks, the Registrar confirms predictions, and the
Administrator approves and publishes outcomes. Nothing is auto-promoted.

## Repository layout
```
student_promotion_fa2/
  notebook/FA2_student_promotion.ipynb   executed end-to-end LO2 pipeline (schema validation -> profiling ->
                                        cleaning/quarantine -> transformation -> feature engineering ->
                                        4+ tuned models -> one-shot hold-out evaluation -> new-sample
                                        predictions -> joblib persistence + reload check)
  build_notebook.py                     regenerates the notebook deterministically
  ml/                                   student_promotion_pipeline.joblib + model_metadata.json
  artifacts/                            analysis_features.csv + plots/*.png
  sql/deployment_schema.sql              deployment schema (non-destructive)
  scripts/seed_deployment.py            idempotent seed with hashed demo passwords
  app.py, db.py, model_service.py       Flask five-role platform + model governance
  templates/, static/                   role dashboards, forms, styling
  tests/smoke_test.py                   end-to-end acceptance + negative-authorization checks
  docs/ERD.md                           deployment entity-relationship diagram (mermaid)
  .env.example                          connection template (.env is git-ignored; never commit real secrets)
```

## Setup (Windows, XAMPP MySQL/MariaDB running)

1. `py -m pip install -r requirements.txt`
2. Import the supplied training dataset once (notebook drops/recreates only its own derived tables):
   `C:\xampp\mysql\bin\mysql.exe -u root < ..\student_promotion_LO2_mysql_localhost.sql`
3. Copy `.env.example` to `.env` and fill DB credentials (`DB_USER=root`, empty password works on default XAMPP).
4. Create the deployment schema: `C:\xampp\mysql\bin\mysql.exe -u root < sql\deployment_schema.sql`
5. Seed it: `py scripts\seed_deployment.py`
6. Execute the notebook in VS Code (Jupyter extension, Python kernel) or regenerate with
   `py build_notebook.py` then execute — this writes `ml/student_promotion_pipeline.joblib`.
6. Run the platform: `py app.py` (serves http://127.0.0.1:5001; it validates the model artifact at startup).
7. Optional between demos: `py scripts\reset_demo_state.py` clears predictions/marks/audit state without touching seeded records.
8. Verify everything: `py tests\smoke_test.py` — exercises the whole role workflow and the blocked paths.

## Demo accounts (synthetic data only)
| Role | Login | Password |
|---|---|---|
| Administrator | admin | Admin@12345 |
| Registrar | registrar | Registrar@12345 |
| Head of Department | hod | Hod@123456 |
| Lecturer | lec1 / lec2 | Lecturer@1234 |
| Students | stu1 … stu5 | Stu@12345 |

## Demonstration sequence (matches the brief)
1. HoD creates a module and assigns a lecturer (lecturer module-creation is rejected with 403).
2. Students register eligible modules; duplicate/ineligible registrations are rejected.
3. Lecturer enters CAT (0-40) / SA (0-60) with server-side validation, saves DRAFT, submits; submitted marks are read-only until returned.
4. HoD verifies departmental submissions and forwards to Registrar AND Administrator (DRAFT forwarding blocked, cross-department forwarding blocked).
5. Registrar/Administrator run single or batch predictions only for complete, forwarded records; incomplete curriculum or missing semester summaries produce blocking errors — no silent imputation of official marks.
6. Registrar confirms (recorded with identity and timestamp); Administrator approves with a mandatory regulation note and publishes.
7. Students see marks and published status only after publication; before that only a holding message.
8. Any mark change marks pending predictions STALE and forces rerun/re-review.

## Model governance
- Artifact: single joblib bundle (fitted sklearn Pipeline + metadata: version, feature schema, algorithm, evaluation date, hold-out metrics).
- Startup validation refuses to serve when the artifact is missing or its feature schema mismatches the deployment feature contract.
- Every prediction stores its input snapshot, SHA-256 input hash, model version, scores, reviewer identities and publication status.
- Retraining happens offline in the training database/notebook; production never trains.
