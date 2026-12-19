# Deployment database ERD — `student_promotion_deployment`

```mermaid
erDiagram
  users ||--o| departments : "hod_user_id (HoD owns dept)"
  users ||--o{ students : "user_id (student login)"
  users ||--o{ modules : "lecturer_user_id (assigned lecturer)"
  users ||--o{ results : "entered_by"
  users ||--o{ predictions : "created_by / confirmed_by / approved_by"
  users ||--o{ reviews : "reviewer_user_id"
  users ||--o{ audit_logs : "user_id"
  users ||--o{ result_history : "changed_by"
  departments ||--o{ modules : "department_id"
  students ||--o{ enrollments : "student_id"
  modules ||--o{ enrollments : "module_id"
  enrollments ||--o| results : "enrollment_id (unique: one result row per student-module)"
  results ||--o{ result_history : "result_id"
  students ||--o{ predictions : "student_id"
  predictions ||--o{ reviews : "prediction_id"

  users {
    int id PK
    varchar username UK
    varchar password_hash
    enum role "ADMIN|REGISTRAR|HOD|LECTURER|STUDENT"
    tinyint is_active
  }
  students {
    int id PK
    varchar student_code UK
    decimal semester_1_avg "0-100, may be NULL until Registrar validates"
    decimal semester_2_avg
    decimal attendance
    int previous_repeats
    int level
    varchar programme
    varchar academic_year
  }
  modules {
    int id PK
    varchar code UK
    varchar programme
    int level
    varchar academic_year
    int credits "CHECK credits > 0"
    int department_id FK
    int lecturer_user_id FK
    tinyint is_compulsory
  }
  enrollments {
    int id PK
    int student_id FK
    int module_id FK
  }
  results {
    int id PK
    int enrollment_id FK_UK
    decimal cat_score "CHECK 0-40"
    decimal sa_score "CHECK 0-60"
    decimal final_score "GENERATED = cat_score + sa_score"
    enum status "DRAFT|SUBMITTED|FORWARDED|RETURNED"
  }
  predictions {
    int id PK
    int student_id FK
    text input_snapshot
    char input_hash
    varchar model_version
    varchar predicted_label
    text scores_json
    enum status "PREDICTED|CONFIRMED|RETURNED|APPROVED|PUBLISHED|STALE"
    tinyint stale
  }
```

Key constraints implemented in SQL and re-validated in the backend:
- `enrollments` unique `(student_id, module_id)` — one registration per student-module pair.
- `results.enrollment_id` unique — exactly one result row per registration.
- CAT in [0,40], SA in [0,60], credits > 0, marks levels in [1,8], semester averages/attendance in [0,100].
- `final_score` is a stored generated column (`cat_score + sa_score`), so stored finals can never disagree with their parts.
- Roster membership and assigned-lecturer ownership are re-checked in Flask routes, not only in HTML.
