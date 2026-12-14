# GraspLab — COMP0213 Robotic Grasping Studio

Model-View-Controller (MVC) PyQt6 application integrating a 7-DoF **KUKA iiwa** arm with two interchangeable end-effectors (**PR2 Gripper** and **16-DoF LEAP Hand**), dual persistence (**local SQLite + Supabase Auth/Postgres**), administrator audit tooling, and an integrated **scikit-learn Machine Learning training & independent simulation testing** pipeline (`ml_api.py` / `ml_training.py`).

## Architecture & Directory Layout

```text
Project/
├── src/
│   ├── main.py                  # Entry point (--GUI, --recovery, --replay-id)
│   ├── model/
│   │   ├── entities.py          # UserProfile, AuthSession, SimulationRun, GraspRecord, MLModelRecord
│   │   ├── objects.py           # Abstract BaseObject -> CubeObject, CylinderObject
│   │   ├── grippers.py          # Abstract BaseGripper -> PR2Gripper, LeapHandGripper
│   │   ├── kuka_arm.py          # KukaArmRig: flush flange mounting + 4-base IK reachability
│   │   ├── simulator.py         # GraspSimulator: headless collector (>3s hold), live preview & 3D replay
│   │   ├── database.py          # Local SQLite database (data/grasplab.db)
│   │   ├── supabase_client.py   # Supabase Auth + PostgREST client
│   │   ├── auth_service.py      # Email/password registration, login, offline cache, recovery
│   │   ├── sync_repository.py   # Bidirectional SQLite <-> Supabase sync & RBAC queries
│   │   ├── ml_interface.py      # BaseGraspClassifier & MLTrainingResult contract
│   │   └── ml_service.py        # Integrated ML classifier service (SQLite + ml_api/ml_training)
│   ├── view/
│   │   ├── login_view.py        # Login, registration, and About/FAQ dialog
│   │   └── main_window.py       # Dashboard, Simulation+Plot, Dataset+Replay, ML Tabs, Reports, Admin
│   ├── controller/
│   │   └── app_controller.py    # MVC controller coordinating views and model services
│   └── utils/
│       ├── config.py            # .env loader and URDF path resolution
│       ├── exceptions.py        # Domain exception hierarchy
│       ├── plotting.py          # 3D Gripper Direction Visualization (quiver) plotter
│       └── transforms.py        # 3D rigid transform and quaternion utilities
├── ml_api.py / ml_training.py   # Teammate ML benchmarking, pose-group CV, & independent test pipeline
├── prepare_dataset.py           # Balanced cohort prep & pose-group deduplication
├── run_independent_test.py      # Pre-closure prediction + physical lift test verification
├── docs/                        # ML API documentation and experiment reports
├── output/integration_v1/       # Verified benchmark cohorts & baseline comparison data
├── urdf/                        # KUKA/LEAP/object URDFs and meshes
├── supabase/migrations/         # PostgreSQL schema and Row Level Security policies
├── tests/                       # Automated unit and integration tests
├── requirements.txt
└── .env.example
```

## Setup

1. Activate the project Conda environment and install dependencies:

   ```powershell
   conda activate oop
   pip install -r requirements.txt
   ```

2. Optional cloud override:
   No `.env` file is required to run or register accounts — GraspLab defaults to the team's shared Supabase endpoint and client Publishable Key (protected server-side by Row Level Security and JWT authentication). You may optionally copy `.env.example` to `.env` to override credentials or set `SUPABASE_URL=` / `SUPABASE_KEY=` empty for offline-only SQLite mode. Never commit `.env`.

## Running the Application

* **Standard GUI mode** (Sign In / Register / Simulation / Dataset / ML Training & Testing / Admin Console):

  ```powershell
  python -m src.main --GUI
  ```

* **Administrator Recovery mode** (CLI login directly into the Admin Console):

  ```powershell
  python -m src.main --recovery jason0925pig@gmail.com <your_password>
  ```

* **3D Replay of a specific saved grasp record**:

  ```powershell
  python -m src.main --replay-id <record_uuid>
  ```

## Machine Learning Docs & Reference Experiments

* [ML API Guide](docs/ML_API.md) — dataset preparation, model training (`Logistic Regression`, `Decision Tree`, `Random Forest`), and independent PyBullet trials.
* [ML Experiment Report](docs/ML_EXPERIMENT_REPORT.md) — six-model benchmark and pose-group cross-validation metrics (`output/integration_v1/comparison.csv`).

## Running Automated Tests

```powershell
python -m unittest discover -s tests -v
```
