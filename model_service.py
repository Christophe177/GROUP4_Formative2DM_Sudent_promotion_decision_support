"""Model governance: validated load of the notebook-exported joblib pipeline.

Rules enforced here:
- The artifact must exist and be trusted (path comes from .env, never user input).
- The stored feature schema is validated at startup; any mismatch aborts boot.
- Live predictions never impute missing official marks: an incomplete feature
  vector raises MissingInputError and the route returns a meaningful message.
"""
import os
import json
import joblib
import hashlib
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / '.env')

FEATURES_NUMERIC = ['semester_1_avg', 'semester_2_avg', 'annual_avg', 'registered_modules', 'passed_modules',
                    'failed_modules', 'registered_credits', 'earned_credits', 'attendance',
                    'core_modules_failed', 'reassessment_modules', 'previous_repeats', 'level_num',
                    'module_avg_final', 'pass_rate', 'credit_completion_rate', 'semester_change']
FEATURES_CATEGORICAL = ['programme']


class ModelArtifactError(RuntimeError):
    pass


class MissingInputError(ValueError):
    pass


class PromotionModel:
    def __init__(self):
        self.path = Path(os.getenv('MODEL_PATH', str(ROOT / 'ml' / 'student_promotion_pipeline.joblib')))
        if not self.path.is_absolute():
            self.path = (ROOT / self.path).resolve()
        self.bundle = None
        self.pipeline = None
        self.metadata = None

    def load(self):
        if not self.path.exists():
            raise ModelArtifactError(f'model artifact missing at {self.path}; run the notebook exporter first')
        bundle = joblib.load(self.path)           # trusted, locally produced artifact only
        if not isinstance(bundle, dict) or 'pipeline' not in bundle or 'metadata' not in bundle:
            raise ModelArtifactError('model artifact has an unexpected structure')
        meta = bundle['metadata']
        if meta.get('features_numeric') != FEATURES_NUMERIC or meta.get('features_categorical') != FEATURES_CATEGORICAL:
            raise ModelArtifactError('model feature schema does not match the deployment feature contract')
        self.bundle = bundle
        self.pipeline = bundle['pipeline']
        self.metadata = meta
        return self

    @property
    def version(self):
        return self.metadata['model_version']

    @staticmethod
    def snapshot_hash(feature_dict):
        payload = json.dumps(feature_dict, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def predict(self, feature_dict):
        """feature_dict: all FEATURES_NUMERIC/CATEGORICAL keys. Refuses missing values."""
        missing = [k for k in FEATURES_NUMERIC if feature_dict.get(k) is None]
        missing += [k for k in FEATURES_CATEGORICAL if not feature_dict.get(k)]
        if missing:
            raise MissingInputError('cannot score: missing mandatory academic inputs: ' + ', '.join(missing))
        import pandas as pd
        frame = pd.DataFrame([{k: feature_dict.get(k) for k in FEATURES_NUMERIC + FEATURES_CATEGORICAL}])
        proba = self.pipeline.predict_proba(frame)[0]
        scores = {c: round(float(p), 4) for c, p in zip(self.pipeline.classes_, proba)}
        label = self.pipeline.predict(frame)[0]
        return label, scores, self.snapshot_hash(feature_dict)


MODEL = PromotionModel()


def get_model():
    if MODEL.pipeline is None:
        MODEL.load()
    return MODEL
