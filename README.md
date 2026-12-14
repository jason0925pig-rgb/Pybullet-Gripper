# GraspLab — COMP0213 Robotic Grasping Studio

Model-View-Controller (MVC) PyQt6 application integrating a 7-DoF **KUKA iiwa** arm with two interchangeable end-effectors (**PR2 Gripper** and **16-DoF LEAP Hand**), dual persistence (**local SQLite + Supabase Auth/Postgres**), and administrator audit tooling.

## Architecture & Directory Layout

```text
Project/
├── src/
│   ├── main.py                  # Entry point (--GUI, --recovery, --replay-id)
│   ├── model/
│   │   ├── entities.py          # UserProfile, AuthSession, SimulationRun, GraspRecord, ActivityLog
│   │   ├── objects.py           # Abstract BaseObject -> CubeObject, CylinderObject
│   │   ├── grippers.py          # Abstract BaseGripper -> PR2Gripper, LeapHandGripper
│   │   ├── kuka_arm.py          # KukaArmRig: flush flange mounting + 4-base IK reachability
│   │   ├── simulator.py         # GraspSimulator: headless worker (>3s hold), live preview & 3D replay
│   │   ├── database.py          # Local SQLite database (data/grasplab.db)
│   │   ├── supabase_client.py   # Supabase Auth + PostgREST client
│   │   ├── auth_service.py      # Email/password registration, login, offline cache, recovery
│   │   ├── sync_repository.py   # Bidirectional SQLite <-> Supabase sync & RBAC queries
│   │   └── ml_interface.py      # BaseGraspClassifier interface reserved for ML pipeline merge
│   ├── view/
│   │   ├── login_view.py        # Login, registration, and About/FAQ dialog
│   │   └── main_window.py       # Dashboard, Simulation + 3D plot, Dataset + Replay, Reports, Admin
│   ├── controller/
│   │   └── app_controller.py    # MVC controller coordinating views and model services
│   └── utils/
│       ├── config.py            # .env loader and URDF path resolution
│       ├── exceptions.py        # Domain exception hierarchy
│       ├── plotting.py          # 3D Gripper Direction Visualization (quiver) plotter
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

1. Activate the project Conda environment and install dependencies:

   ```powershell
   conda activate oop
   pip install -r requirements.txt
   ```

2. Configure Supabase credentials (optional if running offline SQLite only):
   Copy `.env.example` to `.env` and fill in your `SUPABASE_URL` and publishable/anon `SUPABASE_KEY`. Never commit `.env`.

## Running the Application

* **Standard GUI mode** (Sign In / Register / Simulation / Dataset / Replay / Admin Console):

  ```powershell
  python src/main.py --GUI
  ```

* **Administrator Recovery mode** (CLI login directly into the Admin Console):

  ```powershell
  python src/main.py --recovery jason0925pig@gmail.com <your_password>
  ```

* **3D Replay of a specific saved grasp record**:

  ```powershell
  python src/main.py --replay-id <record_uuid>
  ```

## Running Automated Tests

```powershell
python -m unittest discover -s tests -v
```

## Team Workload Summary (Update Before Final Submission)

* Arm integration, MVC architecture, PyQt6 views, SQLite + Supabase Auth/RLS sync: Implemented on `feat/mvc-integration`
* ML classifier training & validation pipeline: Scheduled for teammate merge via `BaseGraspClassifier` and `AppController.get_ml_training_dataframe()`
