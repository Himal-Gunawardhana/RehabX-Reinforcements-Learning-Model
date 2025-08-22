from __future__ import annotations

import json
import hashlib
import os
import random
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

import gymnasium as gym
import numpy as np
from pydantic import BaseModel, Field
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

# -----------------------
# Logging
# -----------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RehabXRLLocal")

# -----------------------
# Constants
# -----------------------
EXERCISES = ["ELBOW_FLEX_EXT", "WRIST_SUP_PRO", "FINGER_GRIP", "COMBO_LIGHT"]
INTENSITY = ["LOW", "MED", "HIGH"]
DUR_BINS = [10, 15, 20, 25, 30]
REST_BINS = [2, 5, 8, 10]

PRESSURE_MAP = {"LOW": 65, "MED": 75, "HIGH": 90}  # mmHg (pneumatic cuff/exo)
CADENCE_RPM = {
    "ELBOW_FLEX_EXT": 4,   # reps/min (low cadence for elbow)
    "WRIST_SUP_PRO": 6,
    "FINGER_GRIP": 10,
    "COMBO_LIGHT": 5
}
REPS_MIN_MAX = (8, 60)
RNG = np.random.default_rng(42)

EXERCISE_COMPLEXITY = {
    "FINGER_GRIP": 0.8,
    "WRIST_SUP_PRO": 1.0,
    "ELBOW_FLEX_EXT": 1.2,
    "COMBO_LIGHT": 1.5
}

# Local model/DB paths
MODELS_DIR = Path("models/adaptive")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = Path(os.environ.get("REHAB_LOCAL_DB", DATA_DIR / "rehab_local.db"))

# -----------------------
# Data models
# -----------------------
class PatientProfile(BaseModel):
    patient_id: str
    age: int = Field(ge=10, le=100)
    max_elbow_deg: float = Field(ge=0, le=180)
    fatigue_score: float = Field(ge=0, le=10)
    stroke_since: date
    rehab_since: date
    ability_pinky: float = Field(ge=0, le=1)
    ability_ring: float = Field(ge=0, le=1)
    ability_middle: float = Field(ge=0, le=1)
    ability_index: float = Field(ge=0, le=1)
    ability_thumb: float = Field(ge=0, le=1)
    ability_wrist: float = Field(ge=0, le=1)

    @property
    def days_since_stroke(self) -> int:
        return max(0, (date.today() - self.stroke_since).days)

    @property
    def days_since_rehab(self) -> int:
        return max(0, (date.today() - self.rehab_since).days)

    @property
    def recovery_stage(self) -> str:
        d = self.days_since_stroke
        if d < 30:
            return "acute"
        elif d < 180:
            return "subacute"
        return "chronic"

    @property
    def finger_avg(self) -> float:
        return float(np.mean([
            self.ability_pinky, self.ability_ring, self.ability_middle,
            self.ability_index, self.ability_thumb
        ]))

@dataclass
class ResponseParams:
    elbow_gain: float = 1.2
    finger_gain: float = 0.8
    wrist_gain: float = 0.7
    fatigue_gain: float = 0.6
    fatigue_recovery: float = 0.7
    learning_rate: float = 0.1

# -----------------------
# Single-table local DB
# -----------------------
class LocalLearningDB:
    """
    Single SQLite table: rehab_events
      id TEXT PRIMARY KEY
      patient_id TEXT
      kind TEXT CHECK(kind IN ('prediction','outcome'))
      prediction_id TEXT  -- for outcomes, references a prediction
      timestamp TEXT
      data TEXT  -- JSON string for the payload
    """
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self._init_db()
        logger.info(f"Using local SQLite DB at: {self.db_path}")

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS rehab_events (
                id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('prediction','outcome')),
                prediction_id TEXT,
                timestamp TEXT NOT NULL,
                data TEXT NOT NULL
            )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_patient_kind_time ON rehab_events(patient_id, kind, timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_prediction_id ON rehab_events(prediction_id)")
            conn.commit()

    # ---- predictions
    def save_prediction(self, patient_id: str, payload: Dict) -> str:
        prediction_id = hashlib.md5(
            f"{patient_id}{datetime.now().isoformat()}".encode()
        ).hexdigest()
        payload = dict(payload)  # copy
        payload["prediction_id"] = prediction_id
        ts = datetime.now().isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO rehab_events(id, patient_id, kind, prediction_id, timestamp, data) VALUES(?,?,?,?,?,?)",
                (prediction_id, patient_id, "prediction", prediction_id, ts, json.dumps(payload, default=str)),
            )
            conn.commit()
        return prediction_id

    def get_patient_history(self, patient_id: str, limit: int = 50) -> List[Dict]:
        with self._connect() as conn:
            cur = conn.execute("""
              SELECT data FROM rehab_events
              WHERE patient_id=? AND kind='prediction'
              ORDER BY timestamp DESC
              LIMIT ?
            """, (patient_id, limit))
            rows = cur.fetchall()
        return [json.loads(r[0]) for r in rows]

    # ---- outcomes
    def save_outcome(self, patient_id: str, prediction_id: str, actual_outcomes: Dict) -> str:
        eid = uuid.uuid4().hex
        ts = datetime.now().isoformat()
        payload = {
            "prediction_id": prediction_id,
            "patient_id": patient_id,
            "actual_outcomes": actual_outcomes
        }
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO rehab_events(id, patient_id, kind, prediction_id, timestamp, data) VALUES(?,?,?,?,?,?)",
                (eid, patient_id, "outcome", prediction_id, ts, json.dumps(payload, default=str)),
            )
            conn.commit()
        return eid

    def get_patient_outcomes(self, patient_id: str, limit: int = 50) -> List[Dict]:
        with self._connect() as conn:
            cur = conn.execute("""
              SELECT data FROM rehab_events
              WHERE patient_id=? AND kind='outcome'
              ORDER BY timestamp DESC
              LIMIT ?
            """, (patient_id, limit))
            rows = cur.fetchall()
        return [json.loads(r[0]) for r in rows]

    def find_patient_by_prediction(self, prediction_id: str) -> Optional[str]:
        with self._connect() as conn:
            cur = conn.execute("""
              SELECT patient_id FROM rehab_events
              WHERE prediction_id=? AND kind='prediction'
              LIMIT 1
            """, (prediction_id,))
            row = cur.fetchone()
        return row[0] if row else None

    # ---- learning data
    def get_learning_data(self, patient_id: str) -> Dict:
        predictions = self.get_patient_history(patient_id, limit=100)
        outcomes = self.get_patient_outcomes(patient_id, limit=100)
        outcome_map = {o.get("prediction_id"): o for o in outcomes}

        learning = {
            "total_predictions": len(predictions),
            "total_outcomes": len(outcomes),
            "accuracy_scores": [],
            "improvement_trends": {"elbow": [], "finger": [], "wrist": [], "fatigue": []},
            "exercise_effectiveness": {}  # (optional future use)
        }

        def accuracy(predicted: Dict, actual: Dict) -> float:
            total_err, count = 0.0, 0
            for k, pv in predicted.items():
                if k in actual:
                    av = actual[k]
                    err = abs(pv - av) / abs(av) if av != 0 else abs(pv)
                    total_err += err
                    count += 1
            return max(0.0, 1.0 - (total_err / max(1, count)))

        for pred in predictions[-20:]:
            pid = pred.get("prediction_id")
            if pid in outcome_map:
                outcome = outcome_map[pid]
                predicted = pred.get("predicted_outcomes", {})
                actual = outcome.get("actual_outcomes", {})
                learning["accuracy_scores"].append(accuracy(predicted, actual))
                for metric in ["elbow", "finger", "wrist", "fatigue"]:
                    key = f"{metric}_improvement" if metric != "fatigue" else "fatigue_change"
                    if key in actual:
                        learning["improvement_trends"][metric].append(actual[key])
        return learning

# -----------------------
# Adaptive response model
# -----------------------
@dataclass
class ResponseParams:
    elbow_gain: float = 1.2
    finger_gain: float = 0.8
    wrist_gain: float = 0.7
    fatigue_gain: float = 0.6
    fatigue_recovery: float = 0.7
    learning_rate: float = 0.1

class AdaptiveResponseModel:
    def __init__(self, db: LocalLearningDB, params: ResponseParams = ResponseParams()):
        self.db = db
        self.base_params = params
        self.patient_params: Dict[str, ResponseParams] = {}

    def get_patient_params(self, patient_id: str) -> ResponseParams:
        if patient_id not in self.patient_params:
            self.patient_params[patient_id] = self._adapt(self.db.get_learning_data(patient_id))
        return self.patient_params[patient_id]

    def _adapt(self, learning: Dict) -> ResponseParams:
        p = ResponseParams(**self.base_params.__dict__)

        # More aggressive learning rate adjustment based on accuracy
        if learning["accuracy_scores"]:
            avg_accuracy = float(np.mean(learning["accuracy_scores"]))
            if avg_accuracy < 0.5:
                p.learning_rate *= 2.0  # Learn faster when very inaccurate
            elif avg_accuracy < 0.7:
                p.learning_rate *= 1.5  # Moderate adjustment
            else:
                p.learning_rate *= 0.95  # Fine-tune when accurate

        # Adjust gains based on recent performance
        recent_scores = learning["accuracy_scores"][-10:] if learning["accuracy_scores"] else []
        if recent_scores and np.mean(recent_scores) > 0.8:
            # If recent predictions are very accurate, be more confident
            p.elbow_gain *= 1.05
            p.finger_gain *= 1.05
            p.wrist_gain *= 1.05

        return p

    def step(self, patient_id: str, state: dict, action: dict) -> Tuple[dict, dict]:
        params = self.get_patient_params(patient_id)
        learning = self.db.get_learning_data(patient_id)
        exer, inten, dur = action["exercise"], action["intensity"], action["duration_min"]
        inten_scale = dict(LOW=0.7, MED=1.0, HIGH=1.4)[inten]
        dur_scale = float(np.clip(dur / 20.0, 0.5, 1.5))
        fatigue = state["fatigue"]
        stage_mult = {"acute": 0.8, "subacute": 1.0, "chronic": 1.2}[state.get("recovery_stage", "chronic")]

        elbow_cap = (180 - state["elbow_deg"]) / 180.0
        finger_cap = (1 - state["finger_avg"])
        wrist_cap  = (1 - state["wrist_ability"])
        fatigue_mult = float(np.exp(-fatigue / 5.0))
        variety_bonus = 1.0 + 0.1 * state.get("exercise_variety", 0.0)

        elbow_impr = wrist_impr = finger_impr = 0.0
        if exer in ("ELBOW_FLEX_EXT", "COMBO_LIGHT"):
            elbow_impr = params.elbow_gain * elbow_cap * inten_scale * dur_scale * fatigue_mult * stage_mult * variety_bonus
        if exer in ("WRIST_SUP_PRO", "COMBO_LIGHT"):
            wrist_impr = params.wrist_gain * wrist_cap * inten_scale * dur_scale * fatigue_mult * stage_mult * variety_bonus * 0.01
        if exer in ("FINGER_GRIP", "COMBO_LIGHT"):
            finger_impr = params.finger_gain * finger_cap * inten_scale * dur_scale * fatigue_mult * stage_mult * variety_bonus * 0.01

        complexity = EXERCISE_COMPLEXITY[exer]
        fatigue_increase = params.fatigue_gain * inten_scale * dur_scale * complexity
        fatigue_next = float(np.clip(fatigue + fatigue_increase - params.fatigue_recovery, 0, 10))

        # Calibrate based on historical accuracy
        calibration_factor = 1.0
        if learning["accuracy_scores"]:
            avg_accuracy = np.mean(learning["accuracy_scores"])
            # If we're consistently over/under-predicting, adjust
            if avg_accuracy < 0.6:
                calibration_factor = 0.8  # Be more conservative
            elif avg_accuracy > 0.9:
                calibration_factor = 1.1  # Can be more aggressive

        # Apply calibration to improvements
        elbow_impr *= calibration_factor
        finger_impr *= calibration_factor
        wrist_impr *= calibration_factor

        # noise
        elbow_impr += RNG.normal(0, 0.15)
        finger_impr += RNG.normal(0, 0.008)
        wrist_impr  += RNG.normal(0, 0.008)

        elbow_next = float(np.clip(state["elbow_deg"] + elbow_impr, 0, 180))
        finger_next = float(np.clip(state["finger_avg"] + finger_impr, 0, 1))
        wrist_next  = float(np.clip(state["wrist_ability"] + wrist_impr, 0, 1))

        next_state = dict(state)
        next_state.update(
            elbow_deg=elbow_next,
            finger_avg=finger_next,
            wrist_ability=wrist_next,
            fatigue=fatigue_next,
            weekly_minutes=state.get("weekly_minutes", 0.0) + dur,
        )

        outcomes = dict(
            delta_elbow=elbow_next - state["elbow_deg"],
            delta_finger=finger_next - state["finger_avg"],
            delta_wrist=wrist_next - state["wrist_ability"],
            fatigue_after=fatigue_next,
            effectiveness=elbow_impr + finger_impr + wrist_impr,
        )
        return next_state, outcomes

# -----------------------
# RL Environment
# -----------------------
class AdaptiveRehabEnv(gym.Env):
    metadata = {"render.modes": []}

    def __init__(self, profile: PatientProfile, db: LocalLearningDB, response: AdaptiveResponseModel):
        super().__init__()
        self.profile = profile
        self.db = db
        self.response = response
        self.session_step = 0
        self.max_session_steps = 6

        self.action_space = gym.spaces.MultiDiscrete(
            [len(EXERCISES), len(INTENSITY), len(DUR_BINS), len(REST_BINS)]
        )

        self.prev_action = (0, 0, 0, 0)
        self.state = self._init_state()
        self.initial_state = dict(self.state)

        sample_obs = self._vectorize()
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(int(sample_obs.shape[0]),), dtype=np.float32
        )

    def _init_state(self) -> dict:
        p = self.profile
        learning = self.db.get_learning_data(p.patient_id)
        trends = self._trends(learning)
        return dict(
            age=p.age,
            elbow_deg=p.max_elbow_deg,
            fatigue=p.fatigue_score,
            days_since_stroke=p.days_since_stroke,
            days_since_rehab=p.days_since_rehab,
            wrist_ability=p.ability_wrist,
            pinky=p.ability_pinky, ring=p.ability_ring, middle=p.ability_middle,
            index=p.ability_index, thumb=p.ability_thumb,
            finger_avg=p.finger_avg,
            weekly_minutes=trends["weekly_minutes"],
            avg_delta_elbow=trends["avg_delta_elbow"],
            avg_delta_finger=trends["avg_delta_finger"],
            avg_fatigue=trends["avg_fatigue"],
            adherence_rate=trends["adherence_rate"],
            exercise_variety=trends["exercise_variety"],
            recovery_stage=p.recovery_stage,
            session_progress=0.0,
            prediction_accuracy=trends["prediction_accuracy"],
        )

    def _trends(self, learning: Dict) -> Dict:
        if not learning["improvement_trends"]["elbow"]:
            return {
                "weekly_minutes": 0.0,
                "avg_delta_elbow": 0.0,
                "avg_delta_finger": 0.0,
                "avg_fatigue": 5.0,
                "adherence_rate": 0.8,
                "exercise_variety": 0.0,
                "prediction_accuracy": 0.5,
            }
        tr = learning["improvement_trends"]
        return {
            "weekly_minutes": len(tr["elbow"]) * 30.0,
            "avg_delta_elbow": float(np.mean(tr["elbow"])) if tr["elbow"] else 0.0,
            "avg_delta_finger": float(np.mean(tr["finger"])) if tr["finger"] else 0.0,
            "avg_fatigue": float(np.mean(tr["fatigue"])) if tr["fatigue"] else 5.0,
            "adherence_rate": 0.9,
            "exercise_variety": len(learning["exercise_effectiveness"]) / len(EXERCISES) if EXERCISES else 0.0,
            "prediction_accuracy": float(np.mean(learning["accuracy_scores"])) if learning["accuracy_scores"] else 0.5,
        }

    def _vectorize(self) -> np.ndarray:
        s = self.state
        base = np.array([
            s["age"] / 100.0,
            s["elbow_deg"] / 180.0,
            s["fatigue"] / 10.0,
            min(s["days_since_stroke"], 365) / 365.0,
            min(s["days_since_rehab"], 365) / 365.0,
            s["wrist_ability"],
            s["pinky"], s["ring"], s["middle"], s["index"], s["thumb"],
            s["finger_avg"],
            min(s["weekly_minutes"], 200) / 200.0,
            np.tanh(s["avg_delta_elbow"] / 10.0),
            np.tanh(s["avg_delta_finger"] * 5.0),
            s["avg_fatigue"] / 10.0,
            s["adherence_rate"],
            s.get("exercise_variety", 0.0),
            s.get("prediction_accuracy", 0.5),
            self.session_step / self.max_session_steps,
        ], dtype=np.float32)  # 20

        stage_encoding = np.zeros(3, dtype=np.float32)
        stage_map = {"acute": 0, "subacute": 1, "chronic": 2}
        stage_encoding[stage_map[s.get("recovery_stage", "chronic")]] = 1.0  # +3 = 23

        # previous (exercise, intensity) one-hots
        prev_ex = self._one_hot(self.prev_action[0], len(EXERCISES))   # +4 = 27
        prev_in = self._one_hot(self.prev_action[1], len(INTENSITY))   # +3 = 30

        return np.concatenate([base, stage_encoding, prev_ex, prev_in]).astype(np.float32)

    def _one_hot(self, idx: int, n: int) -> np.ndarray:
        v = np.zeros(n, dtype=np.float32)
        v[idx] = 1.0
        return v

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.prev_action = (0, 0, 0, 0)
        self.session_step = 0
        self.state = self._init_state()
        self.initial_state = dict(self.state)
        obs = self._vectorize()
        return obs, {}

    def step(self, action: np.ndarray):
        ex_i, in_i, du_i, re_i = map(int, action)
        exercise = EXERCISES[ex_i]
        intensity = INTENSITY[in_i]
        duration = DUR_BINS[du_i]
        rest = REST_BINS[re_i]

        # safety penalties
        safety_penalty = 0.0
        if intensity == "HIGH" and self.state["fatigue"] >= 7.0:
            safety_penalty -= 5.0
        if intensity == "HIGH" and self.state.get("recovery_stage") == "acute":
            safety_penalty -= 3.0
        if self.session_step > 0 and ex_i == self.prev_action[0]:
            safety_penalty -= 0.5

        next_state, outcomes = self.response.step(self.profile.patient_id, self.state, {
            "exercise": exercise, "intensity": intensity,
            "duration_min": duration, "rest_min": rest
        })

        # reward
        r = 0.0
        pred_acc = self.state.get("prediction_accuracy", 0.5)
        conf_mult = 0.5 + pred_acc

        r += 2.0 * np.tanh(outcomes["delta_elbow"] / 3.0) * conf_mult
        r += 1.5 * np.tanh(outcomes["delta_finger"] * 15.0) * conf_mult
        r += 1.0 * np.tanh(outcomes["delta_wrist"] * 15.0) * conf_mult

        fatigue_penalty = max(0.0, (outcomes["fatigue_after"] - 6.0) / 4.0)
        r -= 2.0 * fatigue_penalty
        r += 0.5 * np.tanh(outcomes.get("effectiveness", 0.0) / 2.0)

        if pred_acc < 0.7 and ex_i != self.prev_action[0]:
            r += 0.3

        r += safety_penalty

        self.state = next_state
        self.state["session_progress"] = self.session_step / self.max_session_steps
        self.prev_action = (ex_i, in_i, du_i, re_i)
        self.session_step += 1

        done = (self.session_step >= self.max_session_steps or outcomes["fatigue_after"] >= 9.0)
        obs = self._vectorize()

        info = {
            "outcomes": outcomes,
            "action": (exercise, intensity, duration, rest),
            "session_step": self.session_step
        }
        return obs, float(r), done, False, info

# -----------------------
# Continuous learning system (local)
# -----------------------
class ContinuousLearningSystem:
    def __init__(self):
        self.db = LocalLearningDB(DB_PATH)
        self.response_model = AdaptiveResponseModel(self.db)
        self.models: Dict[str, PPO] = {}
        self.retrain_threshold = 5  # Retrain more frequently
        self.last_retrain_count = {}

    def _make_env(self, profile: PatientProfile) -> gym.Env:
        return AdaptiveRehabEnv(profile, self.db, self.response_model)

    def _train_new_model(self, profile: PatientProfile) -> PPO:
        env = DummyVecEnv([lambda: self._make_env(profile)])
        learning = self.db.get_learning_data(profile.patient_id)
        learning_rate = 1e-4 if learning["total_predictions"] > 20 else 2e-4
        timesteps = 30000 if learning["total_predictions"] > 20 else 50000

        model = PPO(
            "MlpPolicy", env, verbose=0,
            n_steps=512, batch_size=128,
            learning_rate=learning_rate,
            gamma=0.99, gae_lambda=0.95, seed=42, ent_coef=0.01,
        )
        model.learn(total_timesteps=timesteps)
        path = MODELS_DIR / f"{profile.patient_id}_adaptive_model.zip"
        model.save(path)
        logger.info(f"Saved model to {path}")
        return model

    def get_or_create_model(self, profile: PatientProfile) -> PPO:
        pid = profile.patient_id
        path = MODELS_DIR / f"{pid}_adaptive_model.zip"

        # Check if we need to retrain based on new data
        current_data_count = len(self.db.get_patient_outcomes(pid))
        last_count = self.last_retrain_count.get(pid, 0)

        should_retrain = (current_data_count - last_count) >= self.retrain_threshold

        if pid not in self.models or should_retrain:
            if path.exists() and not should_retrain:
                self.models[pid] = PPO.load(path)
                logger.info(f"Loaded model for {pid}")
            else:
                logger.info(f"Training/Retraining model for {pid}")
                self.models[pid] = self._train_new_model(profile)
                self.last_retrain_count[pid] = current_data_count

        return self.models[pid]

    def _block_from_action(self, action_tuple) -> dict:
        ex_i, in_i, du_i, re_i = map(int, action_tuple)
        exercise = EXERCISES[ex_i]
        intensity = INTENSITY[in_i]
        duration = DUR_BINS[du_i]
        rest = REST_BINS[re_i]
        return {
            "exercise": exercise,
            "intensity": intensity,
            "duration_min": duration,
            "rest_min": rest,
            "pressure_mmhg": PRESSURE_MAP[intensity],
            "cadence_rpm": CADENCE_RPM[exercise],
            "repetitions": random.randint(*REPS_MIN_MAX)
        }

    def _confidence(self, patient_id: str) -> float:
        learning = self.db.get_learning_data(patient_id)

        if not learning["accuracy_scores"]:
            return 0.3  # Lower initial confidence

        scores = learning["accuracy_scores"]

        # Weight recent scores more heavily
        if len(scores) >= 5:
            recent_weight = 0.7
            overall_weight = 0.3
            recent_scores = scores[-5:]
            older_scores = scores[:-5] if len(scores) > 5 else []

            recent_conf = np.mean(recent_scores) if recent_scores else 0.5
            overall_conf = np.mean(older_scores) if older_scores else 0.5

            confidence = recent_conf * recent_weight + overall_conf * overall_weight
        else:
            confidence = np.mean(scores)

        # Boost confidence based on data volume
        data_boost = min(0.1, len(scores) * 0.01)
        confidence += data_boost

        # Penalize high variance (inconsistent predictions)
        if len(scores) > 3:
            variance_penalty = np.std(scores) * 0.2
            confidence -= variance_penalty

        return float(np.clip(confidence, 0.0, 1.0))

    def predict_exercise_plan(self, profile: PatientProfile, blocks: int = 5) -> Dict:
        model = self.get_or_create_model(profile)
        env = self._make_env(profile)
        obs, _ = env.reset()

        plan_blocks = []
        predicted_outcomes = {
            "elbow_improvement": 0.0,
            "finger_improvement": 0.0,
            "wrist_improvement": 0.0,
            "fatigue_change": 0.0
        }

        for i in range(blocks):
            deterministic = i > blocks // 2
            action, _ = model.predict(obs, deterministic=deterministic)
            block = self._block_from_action(action)
            obs, reward, done, _, info = env.step(action)
            plan_blocks.append(block)

            oc = info.get("outcomes", {})
            predicted_outcomes["elbow_improvement"] += oc.get("delta_elbow", 0.0)
            predicted_outcomes["finger_improvement"] += oc.get("delta_finger", 0.0)
            predicted_outcomes["wrist_improvement"] += oc.get("delta_wrist", 0.0)
            predicted_outcomes["fatigue_change"] += oc.get("fatigue_after", 0.0) - env.initial_state.get("fatigue", 0.0)

            if done:
                obs, _ = env.reset()

        payload = {
            "patient_id": profile.patient_id,
            "plan_blocks": plan_blocks,
            "predicted_outcomes": predicted_outcomes,
            "model_version": f"adaptive_local_v{len(self.db.get_patient_history(profile.patient_id)) + 1}",
            "profile_snapshot": profile.dict(),
        }
        prediction_id = self.db.save_prediction(profile.patient_id, payload)

        plan_json = self._format_plan(profile, plan_blocks, prediction_id, predicted_outcomes)
        return {
            "prediction_id": prediction_id,
            "plan": plan_json,
            "predicted_outcomes": predicted_outcomes,
            "confidence_score": self._confidence(profile.patient_id),
            "storage_type": "sqlite"
        }

    def _format_plan(self, profile: PatientProfile, blocks: List[Dict], prediction_id: str, outcomes: Dict) -> Dict:
        total_duration = sum(b["duration_min"] for b in blocks)
        return {
            "patient_id": profile.patient_id,
            "prediction_id": prediction_id,
            "generated_at": datetime.now().isoformat(),
            "predicted_outcomes": outcomes,
            "summary": {
                "total_blocks": len(blocks),
                "total_duration_min": total_duration,
                "exercises_used": list(sorted(set(b["exercise"] for b in blocks))),
                "intensity_distribution": {
                    i: sum(1 for b in blocks if b["intensity"] == i) for i in INTENSITY
                }
            },
            "blocks": [
                {
                    "block_number": i + 1,
                    **b,
                    "estimated_calories": b["duration_min"] * 3.5,
                    "difficulty_score": EXERCISE_COMPLEXITY[b["exercise"]] *
                                        {"LOW": 0.7, "MED": 1.0, "HIGH": 1.3}[b["intensity"]]
                }
                for i, b in enumerate(blocks)
            ],
            "adaptive_notes": {
                "based_on_history": len(self.db.get_patient_history(profile.patient_id)) > 0,
                "confidence_level": self._confidence(profile.patient_id),
                "next_review_recommended": "after_completion"
            }
        }

    def submit_actual_outcomes(self, prediction_id: str, actual_outcomes: Dict,
                               session_quality: float = None,
                               patient_feedback: str = None) -> bool:
        patient_id = self.db.find_patient_by_prediction(prediction_id)
        if not patient_id:
            logger.warning(f"Prediction not found: {prediction_id}")
            return False

        # Enhance outcomes with additional context
        enhanced_outcomes = dict(actual_outcomes)
        if session_quality is not None:
            enhanced_outcomes["session_quality"] = session_quality
        if patient_feedback:
            enhanced_outcomes["patient_feedback"] = patient_feedback

        self.db.save_outcome(patient_id, prediction_id, enhanced_outcomes)

        # Trigger retraining if confidence is low
        if self._confidence(patient_id) < 0.5:
            logger.info(f"Low confidence for {patient_id}, considering retraining")
            # Force model refresh on next prediction
            if patient_id in self.models:
                del self.models[patient_id]

        return True

# -----------------------
# __main__: quick local run
# -----------------------
if __name__ == "__main__":
    # Example profile
    profile = PatientProfile(
        patient_id="P001",
        age=62,
        max_elbow_deg=45,
        fatigue_score=1,
        stroke_since=date(2024, 5, 1),
        rehab_since=date(2024, 8, 1),
        ability_pinky=0.9,
        ability_ring=0.9,
        ability_middle=0.8,
        ability_index=0.65,
        ability_thumb=0.7,
        ability_wrist=0.8,
    )

    system = ContinuousLearningSystem()
    print(">> Generating local plan (SQLite, single table)…")
    result = system.predict_exercise_plan(profile, blocks=5)

    print(f"Prediction ID: {result['prediction_id']}")
    print(f"Confidence Score: {result['confidence_score']:.2f}")
    print(f"Storage: {result['storage_type']}")
    print("\nPlan JSON:")
    print(json.dumps(result["plan"], indent=2))

    # Simulate outcomes and write them back
    print("\n>> Writing outcomes for learning…")
    ok = system.submit_actual_outcomes(result["prediction_id"], {
        "elbow_improvement": 2.1,
        "finger_improvement": 0.05,
        "wrist_improvement": 0.03,
        "fatigue_change": 1.2
    })
    print("Outcome stored:", ok)

    # Second prediction to show it still runs and can adapt later
    #print("\n>> Second plan after logging outcomes…")
    #result2 = system.predict_exercise_plan(profile, blocks=5)
    #print(f"New Confidence: {result2['confidence_score']:.2f}")