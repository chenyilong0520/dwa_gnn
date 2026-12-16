#!/usr/bin/env python3
"""
Visualize raw Unity trajectory data from a single XML file.

This script plots:
  - robot global trajectory
  - pedestrian global trajectories
  - CV-, CA-, or CATR-based predicted robot positions for kept frames
  - residual arrows from each prediction to the actual robot position

The plot uses global coordinates directly and does not transform into robot frame.
"""

from __future__ import annotations

import argparse
import os
import xml.etree.ElementTree as ET
from typing import List, Optional

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


RESIDUAL_MODELS = ("cv", "ca", "catr")


def should_keep_prediction(
    residual_model: str,
    velocity: np.ndarray,
    previous_velocity: Optional[np.ndarray],
    dt: float,
    max_acceleration: float,
) -> bool:
    if max_acceleration < 0.0:
        raise ValueError("max_acceleration must be non-negative")
    if residual_model == "cv":
        return True
    if previous_velocity is None:
        return False

    acceleration = (velocity - previous_velocity) / dt
    return float(np.linalg.norm(acceleration)) <= max_acceleration


def predict_robot_position(
    position: np.ndarray,
    velocity: np.ndarray,
    previous_velocity: Optional[np.ndarray],
    dt: float,
    k: int,
    residual_model: str,
) -> np.ndarray:
    if residual_model not in RESIDUAL_MODELS:
        raise ValueError(f"Unsupported residual model: {residual_model}")

    horizon = k * dt
    if residual_model == "cv":
        return position + velocity * horizon
    if previous_velocity is None:
        raise ValueError(f"{residual_model} prediction requires a prior velocity sample.")

    acceleration = (velocity - previous_velocity) / dt
    if residual_model == "ca":
        return position + velocity * horizon + 0.5 * acceleration * horizon**2

    speed = float(np.linalg.norm(velocity))
    previous_speed = float(np.linalg.norm(previous_velocity))
    if speed <= 1e-6:
        heading = float(np.arctan2(previous_velocity[1], previous_velocity[0]))
        turn_rate = 0.0
    else:
        heading = float(np.arctan2(velocity[1], velocity[0]))
        if previous_speed <= 1e-6:
            turn_rate = 0.0
        else:
            previous_heading = float(np.arctan2(previous_velocity[1], previous_velocity[0]))
            turn_rate = float(
                np.arctan2(
                    np.sin(heading - previous_heading),
                    np.cos(heading - previous_heading),
                )
                / dt
            )

    longitudinal_acceleration = (speed - previous_speed) / dt
    if abs(turn_rate) <= 1e-6:
        distance = speed * horizon + 0.5 * longitudinal_acceleration * horizon**2
        return position + distance * np.array([np.cos(heading), np.sin(heading)])

    final_heading = heading + turn_rate * horizon
    dx = (speed / turn_rate) * (np.sin(final_heading) - np.sin(heading))
    dx += longitudinal_acceleration * (
        horizon * np.sin(final_heading) / turn_rate
        + (np.cos(final_heading) - np.cos(heading)) / turn_rate**2
    )
    dy = (speed / turn_rate) * (np.cos(heading) - np.cos(final_heading))
    dy += longitudinal_acceleration * (
        -horizon * np.cos(final_heading) / turn_rate
        + (np.sin(final_heading) - np.sin(heading)) / turn_rate**2
    )
    return position + np.array([dx, dy])


def should_visualize_residual(
    residual: np.ndarray,
    velocity: np.ndarray,
    offset_angle_deg: float,
) -> bool:
    residual_norm = float(np.linalg.norm(residual))
    velocity_norm = float(np.linalg.norm(velocity))
    if residual_norm == 0.0 or velocity_norm == 0.0:
        return True

    cos_theta = float(np.dot(residual, velocity) / (residual_norm * velocity_norm))
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cos_theta)))

    return offset_angle_deg <= angle_deg <= (180.0 - offset_angle_deg)


def infer_num_nodes(attrib: dict) -> int:
    max_i = -1
    for k in attrib.keys():
        if k.startswith("x_"):
            try:
                idx = int(k.split("_", 1)[1])
            except ValueError:
                continue
            max_i = max(max_i, idx)
    if max_i < 0:
        raise ValueError("No node position keys found in XML frame.")
    return max_i + 1


def parse_global_frame(frame: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    attrib = frame.attrib
    V = infer_num_nodes(attrib)

    positions = np.zeros((V, 2), dtype=np.float32)
    velocities = np.zeros((V, 2), dtype=np.float32)

    for i in range(V):
        positions[i, 0] = float(attrib.get(f"x_{i}", 0.0))
        positions[i, 1] = float(attrib.get(f"y_{i}", 0.0))
        velocities[i, 0] = float(attrib.get(f"vx_{i}", 0.0))
        velocities[i, 1] = float(attrib.get(f"vy_{i}", 0.0))

    return positions, velocities


def load_global_sequence(
    xml_path: str,
    frame_rate: float = 60.0,
    k_horizon_frames: int = 15,
    d_thresh: float = 2.0,
    strict_less: bool = True,
    residual_model: str = "cv",
    max_acceleration: float = 5.0,
):
    if residual_model not in RESIDUAL_MODELS:
        raise ValueError(f"Unsupported residual model: {residual_model}")

    dt = 1.0 / float(frame_rate)
    k = int(k_horizon_frames)
    if k < 1:
        raise ValueError("k_horizon_frames must be >= 1")

    tree = ET.parse(xml_path)
    root = tree.getroot()
    if root.tag != "outputInfo":
        raise ValueError(f"Expected root tag 'outputInfo', got '{root.tag}'")

    frames = list(root)
    if len(frames) <= k:
        raise ValueError(f"Need at least {k+1} frames, found {len(frames)}")

    node_counts = [infer_num_nodes(fr.attrib) for fr in frames]
    if len(set(node_counts)) != 1:
        raise ValueError("Variable node count across frames is not supported.")
    V = node_counts[0]

    positions: List[np.ndarray] = []
    velocities: List[np.ndarray] = []
    frame_names: List[str] = []

    for fr in frames:
        pos, vel = parse_global_frame(fr)
        positions.append(pos)
        velocities.append(vel)
        frame_names.append(fr.tag)

    robot_positions = np.stack([pos[0] for pos in positions], axis=0)
    robot_velocities = np.stack([vel[0] for vel in velocities], axis=0)
    pedestrian_positions = np.stack([pos[1:] for pos in positions], axis=0) if V > 1 else np.zeros((len(frames), 0, 2), dtype=np.float32)

    kept_indices: List[int] = []
    predicted_positions: List[np.ndarray] = []
    residuals: List[np.ndarray] = []
    reference_velocities: List[np.ndarray] = []
    dmins: List[float] = []

    for t in range(k, len(frames)):
        robot_pos = robot_positions[t]
        if V > 1:
            ped_pos = pedestrian_positions[t]
            dmin = float(np.min(np.linalg.norm(ped_pos - robot_pos[None, :], axis=1)))
        else:
            dmin = float("inf")

        dmins.append(dmin)
        keep = (dmin < d_thresh) if strict_less else (dmin <= d_thresh)
        if not keep:
            continue

        prev_pos = robot_positions[t - k]
        prev_vel = robot_velocities[t - k]
        velocity_before_prev = robot_velocities[t - k - 1] if t > k else None
        if not should_keep_prediction(
            residual_model,
            prev_vel,
            velocity_before_prev,
            dt,
            max_acceleration,
        ):
            continue

        predicted = predict_robot_position(
            prev_pos,
            prev_vel,
            velocity_before_prev,
            dt,
            k,
            residual_model,
        )
        residual = robot_pos - predicted

        kept_indices.append(t)
        predicted_positions.append(predicted)
        residuals.append(residual)
        reference_velocities.append(prev_vel)

    if len(kept_indices) == 0:
        raise ValueError(
            f"No frames kept after applying d_thresh={d_thresh} with strict_less={strict_less}."
        )

    return {
        "robot_positions": robot_positions,
        "robot_velocities": robot_velocities,
        "pedestrian_positions": pedestrian_positions,
        "predicted_positions": np.stack(predicted_positions, axis=0),
        "residuals": np.stack(residuals, axis=0),
        "reference_velocities": np.stack(reference_velocities, axis=0),
        "kept_indices": np.asarray(kept_indices, dtype=np.int32),
        "dmins": np.asarray(dmins, dtype=np.float32),
        "frame_names": frame_names,
        "dt": dt,
        "k": k,
    }


def plot_global_trajectory(
    robot_positions: np.ndarray,
    robot_velocities: np.ndarray,
    pedestrian_positions: np.ndarray,
    predicted_positions: np.ndarray,
    residuals: np.ndarray,
    reference_velocities: np.ndarray,
    kept_indices: np.ndarray,
    xml_path: str,
    residual_model: str = "cv",
    save_path: str = "visualize_data.png",
    offset_angle: float = 45.0,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.plot(
        robot_positions[:, 0],
        robot_positions[:, 1],
        marker=".",
        linewidth = 0.1,
        linestyle="-",
        color="black",
        label="robot origin",
    )

    #print(pedestrian_positions.shape)
    #print(kept_indices)
    if pedestrian_positions.shape[1] > 0:
        for pid in range(pedestrian_positions.shape[1]):
            ped = pedestrian_positions[:, pid, :]
            ax.plot(
                ped[:, 0],
                ped[:, 1],
                linestyle="--",
                marker=".",
                linewidth=1.0,
                alpha=0.7,
                label=f"pedestrian {pid + 1}",
            )
        #if pedestrian_positions.shape[1] > 1:
        #    ax.plot([], [], linestyle="--", color="black", alpha=0.7, label="other pedestrians")

    model_name = residual_model.upper()
    ax.scatter(
        predicted_positions[:, 0],
        predicted_positions[:, 1],
        marker=".",
        linestyle="--",
        color="tab:grey",
        label=f"{model_name} prediction",
    )
    residual_legend = Line2D(
        [0],
        [0],
        color="tab:grey",
        alpha=0.7,
        linewidth=1.2,
        label=f"{model_name} residual",
    )

    for pred, residual, velocity, t in zip(
        predicted_positions, residuals, reference_velocities, kept_indices
    ):
        actual = robot_positions[t]
        if not should_visualize_residual(residual, velocity, offset_angle):
            continue
        ax.annotate(
            "",
            xy=actual,
            xytext=pred,
            arrowprops=dict(arrowstyle="->", color="tab:grey", alpha=0.7, linewidth=1.2),
        )

    # ax.scatter(
    #     robot_positions[kept_indices, 0],
    #     robot_positions[kept_indices, 1],
    #     marker="o",
    #     color="tab:red",
    #     linewidth = 0.1,
    #     label="kept robot frames",
    # )

    #ax.set_title(f"Trajectory visualization for {os.path.basename(xml_path)}")
    ax.set_title(f"Origin path, {model_name} prediction, and residuals")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.axis("equal")
    ax.grid(True, linestyle="--", alpha=0.4)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles + [residual_legend],
        labels + [f"{model_name} residual"],
        loc="best",
        fontsize=14,
    )
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved trajectory visualization to {save_path}")
    plt.show()


def resolve_xml_path(input_path: str, xml_name: str) -> str:
    if os.path.isdir(input_path):
        candidate = os.path.join(input_path, xml_name)
        if os.path.exists(candidate):
            return candidate
        raise FileNotFoundError(
            f"Directory provided but {xml_name} was not found in {input_path}."
        )
    if os.path.isfile(input_path):
        return input_path
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize raw XML trajectory data.")
    parser.add_argument("--input",type=str,default="data/data_raw/1",help="Path to a raw XML file or to a data_raw sequence directory.",)
    parser.add_argument("--xml-name",type=str,default="output4.xml",help="XML filename to use when input is a directory.",)
    parser.add_argument("--frame-rate", type=float, default=60.0, help="Frame rate used for motion prediction.")
    parser.add_argument("--k_horizon_frames", type=int, default=60, help="Prediction horizon in frames.")#60
    parser.add_argument("--residual-model", choices=RESIDUAL_MODELS, default="cv", help="Motion model used for residual visualization.")
    parser.add_argument("--max-acceleration", type=float, default=5.0, help="Maximum CA/CATR acceleration (m/s^2) to visualize.")
    parser.add_argument("--d_thresh", type=float, default=2.5, help="Distance threshold to keep a frame.")
    parser.add_argument("--strict-less",action="store_true",default=True,help="Keep only frames with d_min < d_thresh.",)
    parser.add_argument("--non-strict-less",dest="strict_less",action="store_false",help="Keep frames with d_min <= d_thresh.",)
    parser.add_argument("--offset_angle",type=float,default=45.0,help="Hide residual arrows whose angle to the prediction-start velocity is within this many degrees of 0 or 180.",)
    parser.add_argument("--save-path",type=str,default="visualize_data.png",help="Output plot file path.",)
    args = parser.parse_args()

    xml_path = resolve_xml_path(args.input, args.xml_name)

    sequence = load_global_sequence(
        xml_path=xml_path,
        frame_rate=args.frame_rate,
        k_horizon_frames=args.k_horizon_frames,
        d_thresh=args.d_thresh,
        strict_less=args.strict_less,
        residual_model=args.residual_model,
        max_acceleration=args.max_acceleration,
    )

    plot_global_trajectory(
        robot_positions=sequence["robot_positions"],
        robot_velocities=sequence["robot_velocities"],
        pedestrian_positions=sequence["pedestrian_positions"],
        predicted_positions=sequence["predicted_positions"],
        residuals=sequence["residuals"],
        reference_velocities=sequence["reference_velocities"],
        kept_indices=sequence["kept_indices"],
        xml_path=xml_path,
        residual_model=args.residual_model,
        save_path=args.save_path,
        offset_angle=args.offset_angle,
    )

# a standalone script that visualizes raw Unity trajectory data from a single XML file, plotting the robot's global trajectory, pedestrian trajectories, CV-based predicted robot positions, and residual arrows from CV prediction to actual robot position, while allowing filtering based on nearest pedestrian distance.
if __name__ == "__main__":
    main()
