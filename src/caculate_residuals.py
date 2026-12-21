#!/usr/bin/env python3
"""Report CV, CA, CATR, or CTRV residual statistics for a TUM trajectory file."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np

from dataset import (
    RESIDUAL_MODELS,
    robot_residual_label,
    should_keep_residual_sample,
    should_keep_robot_cv_residual,
)
from utils import ConstantVelocityEKF


DEFAULT_FILTER_ANGLES = (0.0, 30.0, 45.0, 60.0, 90.0)


def load_tum_trajectory(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load timestamp and planar x, y coordinates from TUM rows: t x y z qx qy qz qw."""
    timestamps = []
    positions = []
    with path.open("r", encoding="utf-8") as trajectory_file:
        for line_number, line in enumerate(trajectory_file, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split()
            if len(fields) < 3:
                raise ValueError(f"{path}:{line_number}: expected at least timestamp, x, and y.")
            try:
                timestamps.append(float(fields[0]))
                positions.append((float(fields[1]), float(fields[2])))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: contains a non-numeric TUM value.") from exc

    if len(timestamps) < 3:
        raise ValueError("At least three valid TUM trajectory frames are required.")

    timestamp_array = np.asarray(timestamps, dtype=np.float64)
    position_array = np.asarray(positions, dtype=np.float64)
    if np.any(np.diff(timestamp_array) <= 0.0):
        raise ValueError("TUM timestamps must be strictly increasing.")
    return timestamp_array, position_array


def format_stats(name: str, residuals: np.ndarray) -> Iterable[str]:
    """Return scalar residual-magnitude statistics for a residual subset."""
    yield f"[{name}]"
    yield f"residual_frames: {len(residuals)}"
    if len(residuals) == 0:
        yield "residual_value: min=n/a, max=n/a, mean=n/a, std=n/a, p90=n/a, p95=n/a, p99=n/a"
        return

    norms = np.linalg.norm(residuals, axis=1)
    yield (
        f"residual_value: min={np.min(norms):.6f}, max={np.max(norms):.6f}, "
        f"mean={np.mean(norms):.6f}, std={np.std(norms):.6f}, "
        f"p90={np.percentile(norms, 90):.6f}, p95={np.percentile(norms, 95):.6f}, "
        f"p99={np.percentile(norms, 99):.6f}"
    )


def local_residual_to_global(residual: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Undo dataset.py's prediction-start velocity-frame residual transform."""
    speed = float(np.linalg.norm(velocity))
    if speed <= 1e-6:
        return residual
    heading = float(np.arctan2(velocity[1], velocity[0]))
    rotation = np.array(
        [[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]],
        dtype=np.float64,
    )
    return rotation @ residual


def visualize_residuals(
    positions: np.ndarray,
    current_indices: np.ndarray,
    predicted_positions: np.ndarray,
    residual_values: np.ndarray,
    excluded_waypoints: np.ndarray,
    waypoint_radius: float,
    start_frame: int,
    end_frame: int,
    residual_model: str,
    angle_show: Optional[float],
) -> None:
    """Plot kept predictions and color residual arrows by their magnitude."""
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerPatch
    from matplotlib.patches import Circle, FancyArrowPatch

    selected = (current_indices >= start_frame - 1) & (current_indices <= end_frame - 1)
    selected_indices = current_indices[selected]
    selected_predictions = predicted_positions[selected]
    selected_residuals = residual_values[selected]
    actual_positions = positions[selected_indices]
    if angle_show is not None:
        angle_selected = np.asarray(
            [should_keep_robot_cv_residual(residual, angle_show) for residual in selected_residuals],
            dtype=bool,
        )
        selected_indices = selected_indices[angle_selected]
        selected_predictions = selected_predictions[angle_selected]
        selected_residuals = selected_residuals[angle_selected]
        actual_positions = actual_positions[angle_selected]

    figure, axis = plt.subplots(figsize=(11, 8))
    trajectory_slice = positions[start_frame - 1 : end_frame]
    axis.plot(
        trajectory_slice[:, 0],
        trajectory_slice[:, 1],
        color="black",
        linewidth=1.8,
        label="Original path",
    )

    for waypoint_index, waypoint in enumerate(excluded_waypoints):
        axis.add_patch(
            Circle(
                waypoint,
                waypoint_radius,
                fill=False,
                color="tab:red",
                linestyle="--",
                linewidth=1.5,
                alpha=0.8,
            )
        )
        axis.scatter(
            waypoint[0],
            waypoint[1],
            color="tab:red",
            marker="x",
            s=70,
            label="Excluded waypoint" if waypoint_index == 0 else None,
            zorder=4,
        )

    if len(selected_indices) > 0:
        magnitudes = np.linalg.norm(selected_residuals, axis=1)
        axis.scatter(
            selected_predictions[:, 0],
            selected_predictions[:, 1],
            s=12,
            color="tab:grey",
            alpha=0.7,
            label=f"{residual_model.upper()} prediction",
            zorder=3,
        )
        arrows = axis.quiver(
            selected_predictions[:, 0],
            selected_predictions[:, 1],
            actual_positions[:, 0] - selected_predictions[:, 0],
            actual_positions[:, 1] - selected_predictions[:, 1],
            magnitudes,
            cmap="turbo",
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.0025,
            alpha=0.9,
            zorder=2,
        )
        colorbar = figure.colorbar(arrows, ax=axis, pad=0.02)
        colorbar.set_label("Residual magnitude (m)", fontsize=18)
    else:
        print("No kept residuals fall within the selected frame range.")

    angle_suffix = "" if angle_show is None else f", angle filter {angle_show:g}-{180.0 - angle_show:g} deg"
    #axis.set_title(f"{residual_model.upper()} residuals, frames {start_frame}-{end_frame}{angle_suffix}")
    axis.set_xlabel("x (m)", fontsize=18)
    axis.set_ylabel("y (m)", fontsize=18)
    axis.axis("equal")
    axis.grid(True, linestyle="--", alpha=0.35)
    handles, labels = axis.get_legend_handles_labels()
    handles.append(
        FancyArrowPatch(
            (0.0, 0.5),
            (1.0, 0.5),
            arrowstyle="->",
            color="tab:grey",
            linewidth=1.5,
            mutation_scale=14,
        )
    )
    labels.append(f"{residual_model.upper()} residual")

    def legend_arrow(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
        return FancyArrowPatch(
            (xdescent, ydescent + height / 2.0),
            (xdescent + width, ydescent + height / 2.0),
            arrowstyle="->",
            color="tab:grey",
            linewidth=1.5,
            mutation_scale=fontsize,
        )

    axis.legend(
        handles,
        labels,
        loc="best",
        fontsize=18,
        handler_map={FancyArrowPatch: HandlerPatch(patch_func=legend_arrow)},
    )
    figure.tight_layout()
    plt.show()


def interpolate_prediction_state(
    timestamps: np.ndarray,
    positions: np.ndarray,
    velocities: np.ndarray,
    target_time: float,
    use_filtered_velocity: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[float]]]:
    """Return position and velocity at target_time, interpolating a TUM segment if needed."""
    right_index = int(np.searchsorted(timestamps, target_time, side="left"))
    if right_index >= len(timestamps):
        return None

    if np.isclose(timestamps[right_index], target_time, rtol=0.0, atol=1e-8):
        previous_velocity = velocities[right_index - 1] if right_index > 0 else None
        acceleration_dt = timestamps[right_index] - timestamps[right_index - 1] if right_index > 0 else None
        return positions[right_index], velocities[right_index], previous_velocity, acceleration_dt

    if right_index == 0:
        return None

    left_index = right_index - 1
    segment_dt = timestamps[right_index] - timestamps[left_index]
    fraction = (target_time - timestamps[left_index]) / segment_dt
    position = positions[left_index] + fraction * (positions[right_index] - positions[left_index])
    if use_filtered_velocity:
        velocity = velocities[left_index]
        previous_velocity = velocities[left_index - 1] if left_index > 0 else None
    else:
        velocity = (positions[right_index] - positions[left_index]) / segment_dt
        previous_velocity = velocities[left_index] if left_index > 0 else None
    acceleration_dt = timestamps[left_index] - timestamps[left_index - 1] if left_index > 0 else None
    return position, velocity, previous_velocity, acceleration_dt


def estimate_ekf_velocities(timestamps: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Estimate velocity from TUM positions with the shared constant-velocity EKF."""
    ekf = ConstantVelocityEKF()
    velocities = np.empty_like(positions)
    ekf.initialize(float(positions[0, 0]), float(positions[0, 1]))
    first_state = ekf.update(positions[0])
    velocities[0] = first_state[2:4]

    for index in range(1, len(positions)):
        ekf.predict(float(timestamps[index] - timestamps[index - 1]))
        state = ekf.update(positions[index])
        velocities[index] = state[2:4]
    return velocities


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate dataset-compatible residual statistics from a TUM trajectory."
    )
    parser.add_argument("trajectory", type=Path, help="Input TUM trajectory file.")
    parser.add_argument(
        "--residual-model",
        choices=RESIDUAL_MODELS,
        default="cv",
        help="Motion model used by dataset.py to generate the residual.",
    )
    parser.add_argument(
        "--k_horizon_frames",
        "--k-horizon-frames",
        type=int,
        default=60,
        dest="k_horizon_frames",
        help="Prediction horizon in frames; matches dataset.py (default: 15).",
    )
    parser.add_argument(
        "--frame_rate",
        "--frame-rate",
        type=float,
        default=60,
        dest="frame_rate",
        help="Nominal dataset frame rate in Hz. With this option, the horizon is k_horizon_frames / frame_rate seconds.",
    )
    parser.add_argument(
        "--min-prediction-speed",
        type=float,
        default=0.5,
        help="Exclude residuals whose prediction-start speed is below this value in m/s.",
    )
    parser.add_argument(
        "--ekf",
        action="store_true",
        help="Use ConstantVelocityEKF velocity estimates instead of finite differences of TUM positions.",
    )
    parser.add_argument(
        "--excluded-waypoint",
        action="append",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="Optional planar waypoint to exclude. May be supplied more than once.",
    )
    parser.add_argument(
        "--waypoint-exclusion-radius",
        type=float,
        default=0.5,
        help="Exclude residual windows whose start or current position is within this radius of a waypoint in meters.",
    )
    parser.add_argument(
        "--max-acceleration",
        type=float,
        default=5.0,
        help="Dataset-compatible maximum acceleration for CA/CATR/CTRV samples in m/s^2.",
    )
    parser.add_argument(
        "--filter_angles",
        "--filter-angles",
        type=float,
        nargs="+",
        default=DEFAULT_FILTER_ANGLES,
        dest="filter_angles",
        help="Residual-angle filters to report, in degrees (default: 0 30 45 60 90).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("caculate_residuals.txt"),
        help="Output report path (default: caculate_residuals.txt).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Show a trajectory plot with residual arrows colored by magnitude.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=1,
        help="First 1-based TUM frame to show with --visualize (default: 1).",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Last 1-based TUM frame to show with --visualize (default: final frame).",
    )
    parser.add_argument(
        "--angle-show",
        type=float,
        default=None,
        help="Only show residual arrows whose local angle is within the dataset filter range [angle-show, 180-angle-show] degrees.",
    )
    args = parser.parse_args()

    if args.k_horizon_frames <= 0:
        parser.error("--k_horizon_frames must be positive.")
    if args.min_prediction_speed < 0.0:
        parser.error("--min-prediction-speed must be non-negative.")
    if args.max_acceleration < 0.0:
        parser.error("--max-acceleration must be non-negative.")
    if args.waypoint_exclusion_radius < 0.0:
        parser.error("--waypoint-exclusion-radius must be non-negative.")
    if any(angle < 0.0 or angle > 90.0 for angle in args.filter_angles):
        parser.error("--filter_angles values must be between 0 and 90 degrees.")
    if args.angle_show is not None and not 0.0 <= args.angle_show <= 90.0:
        parser.error("--angle-show must be between 0 and 90 degrees.")

    timestamps, positions = load_tum_trajectory(args.trajectory)
    timestamp_steps = np.diff(timestamps)
    nominal_dt = 1.0 / args.frame_rate if args.frame_rate is not None else float(np.median(timestamp_steps))
    use_elapsed_horizon = args.frame_rate is not None
    if nominal_dt <= 0.0:
        parser.error("--frame_rate must be positive.")

    # TUM timestamps may contain dropped frames, so finite-difference velocities
    # always use their true elapsed intervals instead of the nominal dataset rate.
    velocity_steps = timestamp_steps
    if args.ekf:
        velocities = estimate_ekf_velocities(timestamps, positions)
    else:
        velocities = np.empty_like(positions)
        velocities[0] = (positions[1] - positions[0]) / velocity_steps[0]
        velocities[1:] = (positions[1:] - positions[:-1]) / velocity_steps[:, None]
    excluded_waypoints = np.asarray(args.excluded_waypoint or (), dtype=np.float64).reshape(-1, 2)
    end_frame = len(positions) if args.end_frame is None else args.end_frame
    if args.start_frame < 1 or end_frame < args.start_frame or end_frame > len(positions):
        parser.error(f"Visualization frame range must be within 1 and {len(positions)}.")

    residuals = []
    kept_current_indices = []
    kept_predicted_positions = []
    candidate_count = 0
    skipped_low_speed = 0
    skipped_waypoint = 0
    skipped_acceleration = 0
    skipped_missing_history = 0
    first_current_index = 0 if use_elapsed_horizon else args.k_horizon_frames
    for current_index in range(first_current_index, len(positions)):
        if use_elapsed_horizon:
            horizon_duration = args.k_horizon_frames * nominal_dt
            prediction_state = interpolate_prediction_state(
                timestamps,
                positions,
                velocities,
                timestamps[current_index] - horizon_duration,
                use_filtered_velocity=args.ekf,
            )
            if prediction_state is None:
                continue
            prediction_position, velocity, previous_velocity, acceleration_dt = prediction_state
            horizon_dt = nominal_dt
        else:
            prediction_index = current_index - args.k_horizon_frames
            prediction_position = positions[prediction_index]
            velocity = velocities[prediction_index]
            previous_velocity = velocities[prediction_index - 1] if prediction_index > 0 else None
            horizon_dt = (timestamps[current_index] - timestamps[prediction_index]) / args.k_horizon_frames
            acceleration_dt = timestamp_steps[prediction_index - 1] if prediction_index > 0 else None
        candidate_count += 1

        if float(np.linalg.norm(velocity)) < args.min_prediction_speed:
            skipped_low_speed += 1
            continue
        is_near_waypoint = len(excluded_waypoints) > 0 and (
            np.any(np.linalg.norm(excluded_waypoints - prediction_position, axis=1) <= args.waypoint_exclusion_radius)
            or np.any(np.linalg.norm(excluded_waypoints - positions[current_index], axis=1) <= args.waypoint_exclusion_radius)
        )
        if is_near_waypoint:
            skipped_waypoint += 1
            continue
        if args.residual_model != "cv" and previous_velocity is None:
            skipped_missing_history += 1
            continue
        if not should_keep_residual_sample(
            args.residual_model,
            velocity,
            previous_velocity,
            horizon_dt,
            args.max_acceleration,
            acceleration_dt=acceleration_dt,
        ):
            skipped_acceleration += 1
            continue

        residual = robot_residual_label(
            p_curr_global=positions[current_index],
            p_prev_global=prediction_position,
            v_prev_global=velocity,
            v_before_prev_global=previous_velocity,
            dt=horizon_dt,
            k=args.k_horizon_frames,
            residual_model=args.residual_model,
            acceleration_dt=acceleration_dt,
        )
        residuals.append(residual)
        kept_current_indices.append(current_index)
        kept_predicted_positions.append(positions[current_index] - local_residual_to_global(residual, velocity))

    residual_array = np.asarray(residuals, dtype=np.float64).reshape(-1, 2)
    frame_rate = 1.0 / nominal_dt
    timestamp_jitter = float(np.max(np.abs(timestamp_steps - np.median(timestamp_steps))))
    lines = [
        f"trajectory: {args.trajectory}",
        f"residual_model: {args.residual_model}",
        f"total_frames: {len(positions)}",
        f"k_horizon_frames: {args.k_horizon_frames}",
        f"timing_source: {'timestamp_horizon_from_frame_rate' if use_elapsed_horizon else 'raw_frame_horizon'}",
        f"frame_rate_hz: {frame_rate:.6f}",
        f"frame_period_s: {nominal_dt:.9f}",
        f"prediction_horizon_s: {args.k_horizon_frames * nominal_dt:.9f}",
        f"velocity_source: {'constant_velocity_ekf' if args.ekf else 'position_finite_difference'}",
        f"max_timestamp_step_deviation_s: {timestamp_jitter:.9f}",
        f"min_prediction_speed_mps: {args.min_prediction_speed:.6f}",
        f"excluded_waypoints: {excluded_waypoints.tolist()}",
        f"waypoint_exclusion_radius_m: {args.waypoint_exclusion_radius:.6f}",
        f"max_acceleration_mps2: {args.max_acceleration:.6f}",
        f"candidate_frames_after_horizon: {candidate_count}",
        f"excluded_low_prediction_speed: {skipped_low_speed}",
        f"excluded_waypoint_radius: {skipped_waypoint}",
        f"excluded_acceleration: {skipped_acceleration}",
        f"excluded_missing_velocity_history: {skipped_missing_history}",
        "",
    ]
    lines.extend(format_stats("all_kept_residuals", residual_array))
    for filter_angle in args.filter_angles:
        filtered = np.asarray(
            [residual for residual in residual_array if should_keep_robot_cv_residual(residual, filter_angle)],
            dtype=np.float64,
        ).reshape(-1, 2)
        lines.append("")
        lines.extend(format_stats(f"filter_angle={filter_angle:g}_degrees", filtered))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote residual statistics to {args.output}")
    if args.visualize:
        visualize_residuals(
            positions=positions,
            current_indices=np.asarray(kept_current_indices, dtype=np.int32),
            predicted_positions=np.asarray(kept_predicted_positions, dtype=np.float64).reshape(-1, 2),
            residual_values=residual_array,
            excluded_waypoints=excluded_waypoints,
            waypoint_radius=args.waypoint_exclusion_radius,
            start_frame=args.start_frame,
            end_frame=end_frame,
            residual_model=args.residual_model,
            angle_show=args.angle_show,
        )


if __name__ == "__main__":
    main()
