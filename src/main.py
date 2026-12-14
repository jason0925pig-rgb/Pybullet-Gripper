"""Application entry point for GraspLab (GUI, recovery, worker, and 3D replay)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

# Ensure running `python src/main.py` works regardless of working directory
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.controller.app_controller import AppController
from src.model.simulator import GraspSimulator
from src.utils.config import load_config
from src.utils.exceptions import GraspLabError


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser supporting GUI, recovery, worker, and 3D replay modes."""
    parser = argparse.ArgumentParser(description="GraspLab — COMP0213 MVC Application")
    parser.add_argument("--GUI", action="store_true", help="Launch PyQt6 GUI (default mode).")
    parser.add_argument(
        "--recovery",
        nargs=2,
        metavar=("ADMIN_EMAIL", "PASSWORD"),
        help="Launch directly into Administrator Recovery Console.",
    )
    parser.add_argument(
        "--replay-id",
        metavar="RECORD_UUID",
        help="Replay a saved grasp record in a PyBullet 3D GUI window.",
    )
    parser.add_argument(
        "--worker-collect",
        action="store_true",
        help="Internal headless collection subprocess used by the GUI.",
    )
    parser.add_argument(
        "--live-preview",
        action="store_true",
        help="Internal live 3D preview subprocess paired with --worker-collect.",
    )
    parser.add_argument(
        "--worker-ml-test",
        action="store_true",
        help="Internal headless ML unseen PyBullet test subprocess used by the GUI.",
    )
    parser.add_argument("--user-id", default="local-user")
    parser.add_argument("--gripper", default="kuka_pr2")
    parser.add_argument("--object", default="cube_small")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-id", default="")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--db-path", default="")
    parser.add_argument("--result-out", default="")
    parser.add_argument("--preview-feed", default="")
    return parser


def _run_worker_collect(args: argparse.Namespace) -> int:
    sim = GraspSimulator()
    feed_path = Path(args.preview_feed) if args.preview_feed else None

    def on_progress(collected: int, total: int, successes: int, rejected: int, message: str) -> None:
        print(
            json.dumps(
                {
                    "event": "progress",
                    "collected": collected,
                    "total": total,
                    "successes": successes,
                    "rejected": rejected,
                    "message": message,
                }
            ),
            flush=True,
        )

    def on_trial(base_idx: int, app_pos, grasp_pos, quat, success: int) -> None:
        if feed_path is None:
            return
        with feed_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "arm_base_index": int(base_idx),
                        "approach_pos": [float(v) for v in app_pos],
                        "grasp_pos": [float(v) for v in grasp_pos],
                        "quat": [float(v) for v in quat],
                        "success": int(success),
                    }
                )
                + "\n"
            )

    try:
        run, records = sim.collect_dataset(
            user_id=args.user_id,
            gripper_type=args.gripper,
            object_type=args.object,
            n_samples=args.samples,
            seed=args.seed,
            headless=True,
            progress_callback=on_progress,
            trial_callback=on_trial,
        )
        if args.result_out:
            Path(args.result_out).write_text(
                json.dumps(
                    {
                        "run": asdict(run),
                        "records": [asdict(r) for r in records],
                    }
                ),
                encoding="utf-8",
            )
        print(json.dumps({"event": "done"}), flush=True)
        return 0
    finally:
        if feed_path is not None:
            try:
                with feed_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"done": True}) + "\n")
            except OSError:
                pass


def _run_worker_ml_test(args: argparse.Namespace) -> int:
    cfg = load_config(db_path_override=Path(args.db_path) if args.db_path else None)
    controller = AppController(config=cfg)
    model = controller.local_db.get_ml_model_by_id(args.model_id)
    if model is None:
        print(json.dumps({"error": f"ML model '{args.model_id}' not found."}), flush=True)
        return 1
    try:
        updated_model, result = controller.ml_service.test_model_record(model, n_trials=int(args.trials))
        if args.result_out:
            Path(args.result_out).write_text(
                json.dumps(
                    {
                        "metrics_json": updated_model.metrics_json,
                        "result": result,
                    }
                ),
                encoding="utf-8",
            )
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.worker_collect:
        return _run_worker_collect(args)

    if args.worker_ml_test:
        return _run_worker_ml_test(args)

    if args.live_preview:
        if not args.preview_feed:
            print("Error: --preview-feed is required with --live-preview.", file=sys.stderr)
            return 1
        GraspSimulator().run_live_preview_loop(args.gripper, args.object, Path(args.preview_feed))
        return 0

    controller = AppController()

    if args.replay_id:
        record = controller.local_db.get_grasp_record_by_id(args.replay_id)
        if record is None:
            print(f"Error: grasp record '{args.replay_id}' not found in SQLite.", file=sys.stderr)
            return 1
        success, reason = GraspSimulator().replay_record(record)
        print(f"Replay finished: success={success} reason={reason or 'stable_hold'}")
        return 0

    from PyQt6.QtWidgets import QApplication, QMessageBox
    from src.view.login_view import LoginWindow
    from src.view.main_window import MainWindow

    app = QApplication(sys.argv)

    if args.recovery:
        admin_ident, password = args.recovery
        try:
            _, note = controller.login_recovery(admin_ident, password)
        except GraspLabError as exc:
            QMessageBox.critical(None, "Admin Recovery Failed", str(exc))
            return 1
        window = MainWindow(controller, login_window=None, initial_note=f"RECOVERY MODE: {note}")
        window.show()
        return app.exec()

    login_win = LoginWindow(controller)
    login_win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
