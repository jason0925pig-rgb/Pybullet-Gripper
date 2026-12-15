# GraspLab - COMP0213 Robotic Grasping Studio

Model-View-Controller (MVC) PyQt6 application integrating a 7-DoF **KUKA iiwa** arm with two interchangeable end-effectors (**PR2 Gripper** and **16-DoF LEAP Hand**), dual persistence (**local SQLite + Supabase Auth/Postgres**), administrator audit tooling, and an integrated **scikit-learn Machine Learning training & unseen simulation testing** pipeline.

## Architecture & Directory Layout

```text
Project/
├── src/
│   ├── main.py                  # Entry point (--GUI, --recovery, --replay-id, workers)
│   ├── controller/
│   │   └── app_controller.py    # MVC controller coordinating views and model services
│   ├── model/
│   │   ├── entities.py          # UserProfile, AuthSession, SimulationRun, GraspRecord, MLModelRecord
│   │   ├── objects.py           # Abstract BaseObject -> CubeObject, CylinderObject
│   │   ├── grippers.py          # Abstract BaseGripper -> PR2Gripper, LeapHandGripper
│   │   ├── kuka_arm.py          # KukaArmRig: flush flange mounting + 4-base IK reachability
│   │   ├── simulator.py         # GraspSimulator: headless collector (>3s hold), live preview & replay
│   │   ├── database.py          # Local SQLite persistence & offline credential cache (data/grasplab.db)
│   │   ├── supabase_client.py   # Supabase Auth (GoTrue) + PostgREST client
│   │   ├── auth_service.py      # Email/password registration, login, offline fallback, admin recovery
│   │   ├── sync_repository.py   # Bidirectional SQLite <-> Supabase sync & RBAC scoping
│   │   ├── ml_interface.py      # BaseGraspClassifier & MLTrainingResult abstract contract
│   │   └── ml_service.py        # Pose-group deduplicated CV training & unseen PyBullet testing
│   ├── view/
│   │   ├── login_view.py        # Login, registration, and About/FAQ dialog
│   │   └── main_window.py       # Dashboard, Simulation+3D Plot, Dataset+Replay, ML Tabs, Reports, Admin, Q&A
│   └── utils/
│       ├── config.py            # Public Supabase client defaults, .env overrides, URDF asset resolution
│       ├── exceptions.py        # Domain exception hierarchy
│       ├── plotting.py          # Matplotlib 3D barbed-arrow grasp direction visualization (Line3DCollection)
│       └── transforms.py        # 3D rigid transform and quaternion utilities
├── urdf/
│   ├── grippers/leap_hand/      # LEAP Hand URDF and STL meshes
│   └── objects/                 # grasp_cylinder.urdf
├── supabase/migrations/         # PostgreSQL schema and Row Level Security policies
├── tests/                       # Automated unit and integration tests
├── requirements.txt
└── .env.example
```

## Setup

1. Activate the project Conda/virtual environment and install dependencies:

   ```powershell
   conda activate oop
   pip install -r requirements.txt
   ```

2. Optional cloud override:
   No `.env` file is required out of the box: GraspLab defaults to the project's shared Supabase endpoint and client Publishable Key (protected server-side by Row Level Security and JWT authentication). You may optionally copy `.env.example` to `.env` to override credentials or set `SUPABASE_URL=` / `SUPABASE_KEY=` empty for offline-only SQLite mode. Never commit `.env`.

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

## Running Automated Tests

```powershell
python -m unittest discover -s tests -v
```

## Team Workload Summary (COMP0213 Group 10)

* OOP Robot Arm & Gripper Integration (`kuka_arm`, `grippers`, `objects`, `simulator`), PyQt6 MVC Views, SQLite + Supabase Auth/RLS Sync, & Integration: Implemented in `src/` and `supabase/`.
* Grasp Classification Pipeline (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, and `SVC` (`RBF SVM`) with pose-group deduplicated 5-fold CV, >= 120 samples/class balance threshold, selectable simulation runs, optional custom model naming, and unseen PyBullet evaluation): Implemented in `src/model/ml_service.py` and `src/view/main_window.py`.
