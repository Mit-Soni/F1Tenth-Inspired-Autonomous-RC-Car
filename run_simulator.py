from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys
from datetime import datetime, timezone

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon, Circle
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from racing_sim.track import Track
from racing_sim.simulator import RacingSimulation, SimulationConfig, VehicleParameters
from racing_sim.failure_logging import append_magnetic_failure_log
from racing_sim.campaign import (
    append_jsonl,
    build_magnetic_diagnostic_plan,
    load_previous_solo_results,
    physics_steps_per_frame,
    CampaignStore,
)
from racing_sim.controllers import CONTROLLERS

DEFAULT_ALGORITHMS = ["pure_pursuit", "stanley", "mpc_lite", "magnetic_assist"]


def load_vehicle(path: Path) -> VehicleParameters:
    if not path.exists():
        return VehicleParameters()
    values = json.loads(path.read_text(encoding="utf-8"))
    allowed = set(VehicleParameters.__dataclass_fields__)
    clean = {k: v for k, v in values.items() if k in allowed}
    return VehicleParameters(**clean)


def car_corners(x, y, yaw, length, width):
    pts = np.array([[ length/2,  width/2], [ length/2, -width/2],
                    [-length/2, -width/2], [-length/2,  width/2]])
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return pts @ rot.T + np.array([x, y])



def local_rect_corners(x, y, yaw, cx, cy, length, width, local_angle=0.0):
    pts = np.array([[cx - length/2, cy - width/2], [cx + length/2, cy - width/2],
                    [cx + length/2, cy + width/2], [cx - length/2, cy + width/2]])
    ca, sa = np.cos(local_angle), np.sin(local_angle)
    local_rot = np.array([[ca, -sa], [sa, ca]])
    cb, sb = np.cos(yaw), np.sin(yaw)
    world_rot = np.array([[cb, -sb], [sb, cb]])
    return pts @ local_rot.T @ world_rot.T + np.array([x, y])


def print_results(results):
    print("\nRACE RESULTS")
    print("-" * 92)
    print(f"{'Rank':<5}{'Algorithm':<22}{'Status':<12}{'Laps':>7}{'Finish / progress':>20}{'Max speed':>13}")
    print("-" * 92)
    for rank, r in enumerate(results, 1):
        status = "FINISHED" if r["finished"] else ("CRASHED" if r["crashed"] else "TIME LIMIT")
        metric = f"{r['finish_time_s']:.2f} s" if r["finished"] else f"{r['progress_m']:.1f} m"
        print(f"{rank:<5}{r['algorithm']:<22}{status:<12}{r['laps']:>7}{metric:>20}{r['max_speed_m_s']:>10.2f} m/s")
        if r["reason"]:
            print(f"     Note: {r['reason']}")
    print("-" * 92)


def save_results(path: Path, results, sim: RacingSimulation):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        fields = list(results[0].keys()) + ["track", "target_laps", "simulated_time_s"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({**row, "track": sim.track.name,
                             "target_laps": sim.config.target_laps,
                             "simulated_time_s": round(sim.time, 3)})


def _save_crash_screenshot(fig, sim: RacingSimulation, event: dict,
                           image_dir: Path, crash_log_path: Path,
                           race_tag: str) -> Path:
    """Save the live GUI frame with a readable crash-condition annotation."""
    image_dir.mkdir(parents=True, exist_ok=True)
    details = event.get("details", {})
    car = details.get("car", {})
    track = details.get("track_conditions", {})
    surroundings = details.get("surroundings", {})
    lidar = surroundings.get("lidar", {})
    nearby = surroundings.get("nearby_racers", [])
    nearest = lidar.get("nearest_returns", [])[:3]
    nearest_text = ", ".join(
        f"{item.get('angle_deg', '?')}°/{item.get('distance_m', '?')}m"
        for item in nearest
    ) or "not available"
    nearby_text = ", ".join(
        f"{item.get('racer', '?')} {item.get('distance_m', '?')}m"
        for item in nearby[:3]
    ) or "none within 5m"
    debug = details.get("magnetic_controller_debug", {}) or {}
    if debug.get("controller") == "magnetic":
        magnetic_text = (
            f"Magnetic force={debug.get('magnetic_force_xy')}  "
            f"Wall={debug.get('wall_repulsion_xy')}  "
            f"Opponent={debug.get('opponent_repulsion_xy')}  "
            f"Forward={debug.get('forward_field_xy')}"
        )
    elif debug.get("controller") == "magnetic_assist":
        component = debug.get("magnetic_component", {}) or {}
        magnetic_text = (
            f"Magnetic assist force={component.get('magnetic_force_xy')}  "
            f"Wall={component.get('wall_repulsion_xy')}  "
            f"Opponent={component.get('opponent_repulsion_xy')}  "
            f"Forward={component.get('forward_field_xy')}"
        )
    else:
        magnetic_text = "Magnetic field diagnostics: not applicable to this controller"

    extra = details.get("additional_details", {}) or {}
    stall_text = ""
    if event.get("failure_type") == "post_field_clear_stall":
        other_summary = ", ".join(
            f"{item.get('racer', '?')}={item.get('status', '?')}@{item.get('distance_m', '?')}m"
            for item in extra.get("other_racers", [])
        ) or "no other racers"
        stall_text = (
            f"Stall rule: {extra.get('stall_duration_s', '?')} / "
            f"{extra.get('stall_timeout_s', '?')}s  "
            f"Speed: {extra.get('stationary_speed_m_s', '?')} m/s "
            f"(limit {extra.get('stationary_speed_threshold_m_s', '?')} m/s)\n"
            f"All other racers done: {extra.get('all_other_racers_terminal', '?')}  "
            f"Traffic clear: {extra.get('traffic_clear', '?')}  "
            f"Clearance: {extra.get('traffic_clearance_threshold_m', '?')}m  "
            f"Nearest car: {extra.get('nearest_other_racer_distance_m', 'none')}m\n"
            f"Other racers: {other_summary}  "
            f"Blocking: {', '.join(extra.get('blocking_racers', [])) or 'none'}"
        )

    annotation = (
        f"CRASH CAPTURE  |  {event.get('racer', 'unknown')}  |  "
        f"{event.get('failure_type', 'failure')}\n"
        f"Reason: {details.get('reason', 'not recorded')}   "
        f"Sim time: {event.get('sim_time_s', sim.time):.2f}s   "
        f"Track: {sim.track.name}   Mode: {sim.config.race_mode}\n"
        f"Pose: ({car.get('x_m', '?')}, {car.get('y_m', '?')})m  "
        f"Heading: {car.get('yaw_deg', '?')}°  Speed: {car.get('speed_m_s', '?')}m/s  "
        f"Steering: {car.get('steering_deg', '?')}°\n"
        f"Track offset: {track.get('centreline_lateral_offset_m', '?')}m  "
        f"Edge clearance L/R: {track.get('distance_to_left_edge_car_body_m', '?')} / "
        f"{track.get('distance_to_right_edge_car_body_m', '?')}m  "
        f"Curvature: {track.get('local_track_curvature_per_m', '?')}  "
        f"LiDAR nearest angle/range: {nearest_text}  Nearby racers: {nearby_text}\n"
        f"{magnetic_text}"
        + (f"\n{stall_text}" if stall_text else "")
    )
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", str(event.get("racer", "racer"))).strip("_")
    stamp = f"{float(event.get('sim_time_s', sim.time)):08.2f}".replace(".", "p")
    image_path = image_dir / f"{race_tag}_{int(event.get('event_id', 0)):02d}_{slug}_{stamp}s.png"
    overlay = fig.text(
        0.012, 0.012, annotation, ha="left", va="bottom", fontsize=7.5,
        family="monospace", wrap=True,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "white",
                "edgecolor": "#b3261e", "alpha": 0.94},
        zorder=100,
    )
    try:
        fig.canvas.draw()
        fig.savefig(image_path, dpi=160, facecolor="white")
    finally:
        overlay.remove()

    logged_event = dict(event)
    logged_event["screenshot_path"] = str(image_path)
    logged_event["campaign_race_id"] = race_tag
    append_jsonl(crash_log_path, logged_event)
    return image_path


def animate_simulation(sim: RacingSimulation, save_slam_dir: Path | None = None,
                       campaign_info: dict | None = None,
                       crash_image_dir: Path | None = None,
                       crash_log_path: Path | None = None,
                       campaign_speed_multiplier: float = 1.0):
    plt.rcParams["figure.figsize"] = (13, 8)
    if campaign_info:
        race_tag = campaign_info["race_id"]
    else:
        race_tag = datetime.now(timezone.utc).strftime("manual_%Y%m%dT%H%M%S_%f")
    if crash_image_dir is None:
        crash_image_dir = ROOT / "results" / "crash_screenshots"
    crash_image_dir = Path(crash_image_dir)
    if crash_log_path is None:
        crash_log_path = crash_image_dir / "crash_events.jsonl"
    else:
        crash_log_path = Path(crash_log_path)
    captured_crash_events = 0
    close_timer = None
    # Campaign mode batches fixed physics steps between GUI redraws. This
    # accelerates simulated time without changing dt, control cadence, vehicle
    # dynamics, or simulated LiDAR update timing.
    campaign_render_interval_ms = 40
    steps_this_frame = (
        physics_steps_per_frame(sim.config.dt, campaign_speed_multiplier,
                                campaign_render_interval_ms)
        if campaign_info else 1
    )
    fig = plt.figure(constrained_layout=True)
    gs = fig.add_gridspec(1, 5)
    ax = fig.add_subplot(gs[0, :4])
    hud = fig.add_subplot(gs[0, 4])
    hud.axis("off")

    # Track surface and walls.
    left = sim.track.left_boundary
    right = sim.track.right_boundary
    ax.fill(np.r_[left[:, 0], right[::-1, 0]],
            np.r_[left[:, 1], right[::-1, 1]], color="#e8e8e8", zorder=0)
    ax.plot(left[:, 0], left[:, 1], color="#20252b", linewidth=2.6, zorder=2)
    ax.plot(right[:, 0], right[:, 1], color="#20252b", linewidth=2.6, zorder=2)
    ax.plot(sim.track.points[:, 0], sim.track.points[:, 1], "--",
            color="#9b9b9b", linewidth=0.8, zorder=1)
    x0, y0, yaw0, _ = sim.track.point_at(0.0)
    ax.plot([left[0, 0], right[0, 0]], [left[0, 1], right[0, 1]],
            color="#d62728", linewidth=3.2, zorder=4)
    ax.text(x0, y0, " START / FINISH", fontsize=8, weight="bold", color="#9b1c1c")

    cmap = plt.get_cmap("tab10")
    car_graphics, trail_lines, slam_lines, lidar_scatters, labels = [], [], [], [], []
    for agent in sim.agents:
        color = cmap(agent.color_index % 10)
        corners = car_corners(agent.state.x, agent.state.y, agent.state.yaw,
                              sim.vehicle.length_m, sim.vehicle.width_m)
        body = Polygon(corners, closed=True, facecolor="none", edgecolor=color,
                       linewidth=2.0, alpha=0.95, zorder=5)
        ax.add_patch(body)
        # Open-top chassis schematic: rear drive motor, front MG995 servo and
        # lifted pinion/rack line, plus the YDLIDAR puck. It is illustrative, not CAD.
        wheel_patches = []
        for front in (False, True):
            axle_x = (1 if front else -1) * sim.vehicle.wheelbase_m / 2.0
            for side in (-1, 1):
                wheel = Polygon(local_rect_corners(agent.state.x, agent.state.y, agent.state.yaw,
                                    axle_x, side * (sim.vehicle.width_m/2 + 0.025),
                                    0.105, 0.047, agent.state.steering if front else 0.0),
                                closed=True, facecolor="#20252b", edgecolor="black",
                                linewidth=0.5, zorder=7)
                ax.add_patch(wheel)
                wheel_patches.append(wheel)
        rack, = ax.plot([], [], color="#2457a6", linewidth=2.0, zorder=8)
        servo = Polygon(local_rect_corners(agent.state.x, agent.state.y, agent.state.yaw,
                            0.015, 0.0, 0.105, 0.065), closed=True,
                        facecolor="#4b80c8", edgecolor="#153a70", linewidth=0.6, zorder=8)
        motor = Polygon(local_rect_corners(agent.state.x, agent.state.y, agent.state.yaw,
                            -sim.vehicle.wheelbase_m/2 - 0.025, 0.0, 0.095, 0.070),
                        closed=True, facecolor="#777777", edgecolor="#333333", linewidth=0.5, zorder=8)
        ax.add_patch(servo); ax.add_patch(motor)
        lidar = Circle((agent.state.x, agent.state.y), radius=0.028,
                       facecolor="#3ca66b", edgecolor="#155a35", linewidth=0.7, zorder=9)
        pinion = Circle((agent.state.x, agent.state.y), radius=0.018,
                        facecolor="#d6a43c", edgecolor="#664b13", linewidth=0.6, zorder=9)
        ax.add_patch(lidar); ax.add_patch(pinion)
        car_graphics.append({"body": body, "wheels": wheel_patches, "rack": rack,
                             "servo": servo, "motor": motor, "lidar": lidar, "pinion": pinion})
        trail, = ax.plot([], [], color=color, linewidth=1.2, alpha=0.8, zorder=3)
        trail_lines.append(trail)
        slam_line, = ax.plot([], [], color=color, linestyle=":", linewidth=0.8,
                             alpha=0.55, zorder=2)
        slam_lines.append(slam_line)
        scan = ax.scatter([], [], s=3, color=color, alpha=0.20, zorder=1)
        lidar_scatters.append(scan)
        label = ax.text(agent.state.x, agent.state.y, agent.label,
                        fontsize=7, color=color, weight="bold", zorder=10)
        labels.append(label)

    xmin, xmax, ymin, ymax = sim.track.bounds
    pad = 1.0
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    if campaign_info:
        ax.set_title(
            f"CAMPAIGN {campaign_info['race_number']}/{campaign_info['race_total']}  |  "
            f"{campaign_info['combination']}"
        )
    else:
        ax.set_title(f"2D Top View — {sim.config.race_mode.title()} autonomous race")
    ax.grid(alpha=0.15)

    hud_text = hud.text(0.0, 1.0, "", va="top", ha="left", family="monospace", fontsize=9)
    hud.set_title("LIVE TELEMETRY", fontsize=11, weight="bold")

    animation = None

    def update(_frame):
        nonlocal captured_crash_events, close_timer
        if not sim.done:
            # Manual races advance one fixed physics step per GUI frame.
            # Campaign races batch more steps to run faster while remaining
            # visible. Every individual sim.step() still executes normally.
            for _ in range(steps_this_frame):
                if sim.done:
                    break
                sim.step()
        for i, agent in enumerate(sim.agents):
            corners = car_corners(agent.state.x, agent.state.y, agent.state.yaw,
                                  sim.vehicle.length_m, sim.vehicle.width_m)
            gfx = car_graphics[i]
            gfx["body"].set_xy(corners)
            axle_x_front = sim.vehicle.wheelbase_m / 2.0
            rack_shift = 0.035 * agent.state.steering / max(sim.vehicle.max_steer_rad, 1e-6)
            for wheel_index, wheel in enumerate(gfx["wheels"]):
                front = wheel_index >= 2
                side = -1 if wheel_index % 2 == 0 else 1
                axle_x = axle_x_front if front else -sim.vehicle.wheelbase_m / 2.0
                wheel.set_xy(local_rect_corners(agent.state.x, agent.state.y, agent.state.yaw,
                    axle_x, side * (sim.vehicle.width_m/2 + 0.025), 0.105, 0.047,
                    agent.state.steering if front else 0.0))
            rack_a = local_rect_corners(agent.state.x, agent.state.y, agent.state.yaw,
                                        axle_x_front - 0.045, rack_shift - 0.09, 0.01, 0.0)[0]
            rack_b = local_rect_corners(agent.state.x, agent.state.y, agent.state.yaw,
                                        axle_x_front - 0.045, rack_shift + 0.09, 0.01, 0.0)[2]
            gfx["rack"].set_data([rack_a[0], rack_b[0]], [rack_a[1], rack_b[1]])
            gfx["servo"].set_xy(local_rect_corners(agent.state.x, agent.state.y, agent.state.yaw,
                                                   0.015, 0.0, 0.105, 0.065))
            gfx["motor"].set_xy(local_rect_corners(agent.state.x, agent.state.y, agent.state.yaw,
                -sim.vehicle.wheelbase_m/2 - 0.025, 0.0, 0.095, 0.070))
            def local_point(cx, cy):
                c, ss = np.cos(agent.state.yaw), np.sin(agent.state.yaw)
                return (agent.state.x + c*cx - ss*cy, agent.state.y + ss*cx + c*cy)
            gfx["lidar"].center = local_point(-0.055, 0.055)
            gfx["pinion"].center = local_point(axle_x_front - 0.045, rack_shift)
            if agent.trajectory:
                tr = np.asarray(agent.trajectory)
                trail_lines[i].set_data(tr[:, 0], tr[:, 1])
            if agent.slam.history:
                sl = np.asarray(agent.slam.history)
                slam_lines[i].set_data(sl[:, 0], sl[:, 1])
            labels[i].set_position((agent.state.x + 0.15, agent.state.y + 0.15))
            # Sparse current scan returns make the LiDAR field visible without clutter.
            step = max(1, len(agent.latest_ranges) // 72)
            rr = agent.latest_ranges[::step]
            aa = agent.latest_angles[::step] + agent.state.yaw
            px = agent.state.x + rr * np.cos(aa)
            py = agent.state.y + rr * np.sin(aa)
            lidar_scatters[i].set_offsets(np.column_stack((px, py)))
            if agent.failure_logged:
                labels[i].set_text(agent.label + " [MAGNETIC FAIL]")
            elif agent.crashed:
                crash_tag = " [STALL CRASH]" if "stall" in agent.crash_reason.lower() else " [CRASH]"
                labels[i].set_text(agent.label + crash_tag)
            elif agent.finish_time is not None:
                labels[i].set_text(agent.label + " [DONE]")
            else:
                labels[i].set_text(agent.label)

        race_time = max(0.0, sim.time - sim.config.start_delay_s)
        lines = []
        if campaign_info:
            lines += [f"{campaign_info.get('hud_title', 'MAGNETIC 1v1 CAMPAIGN')} {campaign_info['race_number']}/{campaign_info['race_total']}",
                      f"Field: {campaign_info['participant_count']} car(s)",
                      f"Entry: {campaign_info['combination']}",
                      f"Simulation speed: {campaign_speed_multiplier:g}x target", ""]
        lines += [f"Mode: {sim.config.race_mode.upper()}",
                 f"Track: {sim.track.name}", f"Length: {sim.track.length:.1f} m",
                 f"Width: {sim.track.width:.2f} m", f"Race time: {race_time:6.1f} s",
                 f"Target: {sim.config.target_laps} laps", f"Pose: {sim.config.pose_source}",
                 f"Vehicle limit: {sim.vehicle.max_speed_m_s:.1f} m/s", "", "LIVE LEADERBOARD"]
        ranking = sim.leaderboard()
        for position, agent in enumerate(ranking, 1):
            if agent.finish_time is not None:
                status = f"FIN {agent.finish_time:5.1f}s"
            elif agent.crashed:
                status = "STALLED" if "stall" in agent.crash_reason.lower() else "CRASHED"
            else:
                status = f"{agent.laps}/{sim.config.target_laps}L {agent.state.speed:3.1f}m/s"
            marker = "<" if position == 1 and not sim.done else " "
            lines.append(f"{position:>2}. {marker}{agent.label[:16]:16} {status:>13}")
        if sim.time < sim.config.start_delay_s:
            lines += ["", f"STARTS IN {sim.config.start_delay_s - sim.time:0.1f} s"]
        elif ranking:
            leader = ranking[0]
            lines += ["", f"LEADER: {leader.label}"]
        magnetic_failures = len(sim.failure_events)
        lines += ["", f"Magnetic failures logged: {magnetic_failures}",
                  "Dashed path: SLAM pose", "Dots: simulated LiDAR returns",
                  "Grid: two-column staggered start", f"Stall rule: {sim.config.individual_stall_timeout_s:g} s still = crash", "Chassis: rear DC motor / front MG995 rack",
                  "Green: X4 Pro puck; gold: rack pinion", "", "Close window to stop"]
        hud_text.set_text("\n".join(lines))

        # Capture every crash once, for every controller. The image is the
        # actual race GUI at the first rendered frame after the crash, with
        # vehicle, track, LiDAR and opponent details printed on the image.
        while captured_crash_events < len(sim.crash_events):
            event = sim.crash_events[captured_crash_events]
            _save_crash_screenshot(fig, sim, event, crash_image_dir,
                                   crash_log_path, race_tag)
            captured_crash_events += 1

        if sim.done:
            if campaign_info:
                fig.suptitle(
                    f"Heat {campaign_info['race_number']}/{campaign_info['race_total']} complete — "
                    "next heat starts automatically",
                    fontsize=12,
                )
            else:
                fig.suptitle("Race ended — close window to see results", fontsize=12)
            if animation is not None:
                animation.event_source.stop()
            # Campaign windows auto-close after a short result display so the
            # next heat can open in the same GUI workflow without user input.
            if campaign_info and close_timer is None:
                close_timer = fig.canvas.new_timer(interval=700)
                close_timer.add_callback(lambda: plt.close(fig))
                close_timer.start()
        return [g["body"] for g in car_graphics] + [w for g in car_graphics for w in g["wheels"]] + [g["servo"] for g in car_graphics] + [g["motor"] for g in car_graphics] + [g["rack"] for g in car_graphics] + [g["lidar"] for g in car_graphics] + [g["pinion"] for g in car_graphics] + trail_lines + slam_lines + lidar_scatters + labels + [hud_text]

    animation_interval_ms = (campaign_render_interval_ms if campaign_info
                             else max(1, int(sim.config.dt * 1000)))
    animation = FuncAnimation(fig, update, interval=animation_interval_ms,
                              frames=int(sim.config.max_time_s / sim.config.dt) + 1,
                              repeat=False, blit=False, cache_frame_data=False)
    plt.show()

    if save_slam_dir:
        save_slam_dir.mkdir(parents=True, exist_ok=True)
        for agent in sim.agents:
            safe = agent.label.lower().replace(" ", "_").replace("+", "plus")
            agent.slam.save(str(save_slam_dir / f"{safe}_slam_map.npz"))
    return sim.results()



def run_magnetic_diagnostic_campaign(
    track_path: str | Path,
    laps: int,
    pose_source: str,
    max_time_s: float = 180.0,
    start_delay_s: float = 3.0,
    dt: float = 0.02,
    lidar_hz: float = 10.0,
    lidar_beams: int = 360,
    seed: int = 7,
    vehicle_config: str | Path | None = None,
    results_root: str | Path = "results/campaigns",
    speed_multiplier: float = 1.0,
    previous_results_root: str | Path | None = None,
):
    """Run one visible 1v1 heat against each eligible opponent; never schedule solo.

    Each heat has exactly one original ``magnetic`` car and one distinct
    non-magnetic, non-assist opponent. Previously saved solo rows are imported
    read-only and included in the summary.
    """
    all_algorithms = list(CONTROLLERS.keys())
    race_algorithms = [name for name in all_algorithms if name != "magnetic_assist"]
    plan = build_magnetic_diagnostic_plan(all_algorithms)
    now = datetime.now(timezone.utc)
    campaign_id = now.strftime("magnetic_diagnostic_%Y%m%dT%H%M%S_%fZ")
    results_root_path = Path(results_root)
    if not results_root_path.is_absolute():
        results_root_path = ROOT / results_root_path

    # Pull forward only the most recent saved solo row per algorithm. The
    # source campaign files remain untouched; no new solo race is run.
    history_root = Path(previous_results_root) if previous_results_root else results_root_path
    if not history_root.is_absolute():
        history_root = ROOT / history_root
    historical_solo_rows, historical_solo_sources = load_previous_solo_results(history_root)
    imported_algorithms = {row.get("algorithm") for row in historical_solo_rows}
    missing_solo = [name for name in all_algorithms if name not in imported_algorithms]

    campaign_dir = results_root_path / campaign_id
    metadata = {
        "campaign_type": "original_magnetic_one_vs_one_head_to_head",
        "track_file": str(Path(track_path).resolve()),
        "laps_per_race": int(laps),
        "pose_source": pose_source,
        "max_time_s": float(max_time_s),
        "start_delay_s": float(start_delay_s),
        "physics_dt_s": float(dt),
        "lidar_hz": float(lidar_hz),
        "lidar_beams": int(lidar_beams),
        "seed_policy": "same configured seed for every heat",
        "combination_policy": (
            "exactly one original magnetic racer versus exactly one eligible "
            "non-assist opponent per heat; 1v1 only, each opponent once"
        ),
        "field_sizes": [2],
        "race_algorithms": race_algorithms,
        "excluded_algorithms": ["magnetic_assist"],
        "new_solo_races": 0,
        "historical_solo_rows_imported": len(historical_solo_rows),
        "historical_solo_missing_algorithms": missing_solo,
        "historical_solo_source_folder": str(history_root.resolve()),
        "historical_solo_source_files": historical_solo_sources,
        "gui_policy": "each heat is visibly animated; completed heats auto-advance",
        "simulation_speed_multiplier_target": float(speed_multiplier),
        "campaign_render_interval_ms": 40,
        "physics_steps_per_gui_frame": physics_steps_per_frame(dt, speed_multiplier, 40),
        "speed_policy": (
            "batch fixed physics steps between GUI redraws; physics dt, controller "
            "period, vehicle dynamics and simulated sensor rates are unchanged"
        ),
        "post_field_clear_stall_rule": {
            "timeout_s": 4.0,
            "stationary_speed_threshold_m_s": 0.08,
            "traffic_clearance_m": 0.85,
            "requires_all_other_racers_finished_or_crashed": True,
            "requires_nearby_traffic_clear": True,
            "group_deadlock_fallback": (
                "crash every remaining active racer when all have been stationary "
                "continuously for the same timeout"
            ),
        },
    }
    store = CampaignStore(
        campaign_dir, campaign_id, all_algorithms, plan, metadata,
        historical_solo_rows=historical_solo_rows,
        historical_solo_sources=historical_solo_sources,
    )
    track = Track.from_file(track_path)
    vehicle_path = Path(vehicle_config) if vehicle_config else ROOT / "config" / "vehicle_params.json"
    vehicle = load_vehicle(vehicle_path)
    crash_dir = campaign_dir / "crash_screenshots"
    crash_log = campaign_dir / "crash_events.jsonl"
    slam_root = campaign_dir / "slam_maps"

    print(f"\nMAGNETIC 1v1 DIAGNOSTIC GUI CAMPAIGN: {len(plan)} races")
    print("Exactly one original Magnetic car versus one opponent per heat.")
    print("Magnetic Assist and all multi-car heats are excluded.")
    print(f"Imported previous solo results: {len(historical_solo_rows)} rows")
    if missing_solo:
        print("No previous solo result found for: " + ", ".join(missing_solo))
        print("To retain those solo benchmarks, keep the old results/campaigns folders in this project.")
    print(f"Target simulation speed: {speed_multiplier:g}x")
    print(f"Campaign output: {campaign_dir.resolve()}\n")

    for race in plan:
        print(f"Starting heat {race['race_number']}/{race['race_total']}: {race['combination']}")
        config = SimulationConfig(
            dt=dt, lidar_hz=lidar_hz, lidar_beams=lidar_beams,
            target_laps=max(1, int(laps)), max_time_s=max_time_s,
            seed=seed, pose_source=pose_source,
            start_delay_s=start_delay_s, race_mode="competition",
        )
        sim = RacingSimulation(track, race["algorithms"], vehicle, config)
        animate_simulation(
            sim,
            save_slam_dir=(slam_root / race["race_id"] if pose_source == "slam" else None),
            campaign_info=race,
            crash_image_dir=crash_dir,
            crash_log_path=crash_log,
            campaign_speed_multiplier=speed_multiplier,
        )
        was_interrupted = not sim.done
        results = sim.results()
        if sim.failure_events:
            append_magnetic_failure_log(campaign_dir / "magnetic_failure_log.jsonl", sim)
        store.record_race(race, sim, results, interrupted=was_interrupted)
        print_results(results)
        if was_interrupted:
            print("Campaign stopped because the race window was closed before this heat finished.")
            break

    output_dir = store.finish()
    print(f"\nCampaign saved to: {output_dir.resolve()}")
    print(f"Participant results: {store.participants_path.resolve()}")
    print(f"Combined solo + competition summary: {store.summary_path.resolve()}")
    print(f"Imported prior solo rows: {store.historical_solo_path.resolve()}")
    print(f"Crash screenshots: {crash_dir.resolve()}")
    print(f"Crash event details: {crash_log.resolve()}")
    print(f"Magnetic failure history: {(campaign_dir / 'magnetic_failure_log.jsonl').resolve()}")
    return output_dir


# Backward-compatible function name: the legacy campaign switch launches the
# focused Magnetic 1v1 diagnostic campaign rather than the former exhaustive plan.
def run_exhaustive_campaign(*args, **kwargs):
    return run_magnetic_diagnostic_campaign(*args, **kwargs)


def build_full_test_plan() -> list[dict]:
    """Six magnetic-vs-opponent 1v1 heats followed by one solo magnetic race."""
    plan = build_magnetic_diagnostic_plan(list(CONTROLLERS.keys()))
    total = len(plan) + 1
    for race in plan:
        race["race_total"] = total
        race["hud_title"] = "MAGNETIC FULL TEST"
    plan.append({
        "race_number": total, "race_total": total, "race_id": "S001",
        "algorithms": ["magnetic"], "participant_count": 1, "race_mode": "solo",
        "combination": "magnetic (solo)", "magnetic_racer": "magnetic", "opponents": [],
        "hud_title": "MAGNETIC FULL TEST",
    })
    return plan


def run_full_visual_test(
    track_path: str | Path | None = None,
    laps: int = 3,
    pose_source: str = "ground_truth",
    max_time_s: float = 180.0,
    seed: int = 7,
    speed_multiplier: float = 1.0,
    stall_limit_s: float = 10.0,
    results_root: str | Path = "results/campaigns",
):
    """Visible, unattended full test: 6 x (magnetic vs opponent) + 1 solo race.

    Every heat is animated (cars, LiDAR, telemetry) and auto-advances when it ends.
    Results are saved after every heat; crash screenshots and crash events are saved
    the moment a car crashes; a car that is stationary for ``stall_limit_s`` is a crash.
    """
    track_path = Path(track_path) if track_path else ROOT / "tracks" / "rounded_rect.json"
    plan = build_full_test_plan()
    all_algorithms = list(CONTROLLERS.keys())
    campaign_id = datetime.now(timezone.utc).strftime("magnetic_full_visual_%Y%m%dT%H%M%S_%fZ")
    root = Path(results_root)
    campaign_dir = (root if root.is_absolute() else ROOT / root) / campaign_id
    metadata = {
        "campaign_type": "magnetic_full_visual_6x1v1_plus_solo",
        "track_file": str(track_path.resolve()),
        "laps_per_race": int(laps), "pose_source": pose_source,
        "max_time_s": float(max_time_s), "seed": int(seed),
        "simulation_speed_multiplier_target": float(speed_multiplier),
        "individual_stall_rule": f"any car below 0.08 m/s for {stall_limit_s:g} s is a crash",
        "heats": [r["combination"] for r in plan],
        "excluded_algorithms": ["magnetic_assist"],
    }
    store = CampaignStore(campaign_dir, campaign_id, all_algorithms, plan, metadata)
    track = Track.from_file(track_path)
    vehicle = load_vehicle(ROOT / "config" / "vehicle_params.json")
    crash_dir = campaign_dir / "crash_screenshots"
    crash_log = campaign_dir / "crash_events.jsonl"
    slam_root = campaign_dir / "slam_maps"

    print(f"\nMAGNETIC FULL VISUAL TEST: {len(plan)} races ({len(plan) - 1} x 1v1 + 1 solo)")
    print(f"Track: {track.name}  laps: {laps}  speed target: {speed_multiplier:g}x  stall limit: {stall_limit_s:g} s")
    print(f"Saving to: {campaign_dir.resolve()}")
    print("Each heat opens a window and auto-advances. Close a window to stop the test.\n")

    try:
        for race in plan:
            print(f"Starting race {race['race_number']}/{race['race_total']}: {race['combination']}")
            config = SimulationConfig(
                target_laps=max(1, int(laps)), max_time_s=max_time_s, seed=seed,
                pose_source=pose_source, race_mode=race["race_mode"],
                individual_stall_timeout_s=stall_limit_s,
            )
            sim = RacingSimulation(track, race["algorithms"], vehicle, config)
            try:
                animate_simulation(
                    sim,
                    save_slam_dir=(slam_root / race["race_id"] if pose_source == "slam" else None),
                    campaign_info=race, crash_image_dir=crash_dir, crash_log_path=crash_log,
                    campaign_speed_multiplier=speed_multiplier,
                )
            except Exception as exc:  # keep whatever happened so far
                print(f"  !! display error: {type(exc).__name__}: {exc}")
            interrupted = not sim.done
            results = sim.results()
            if sim.failure_events:
                append_magnetic_failure_log(campaign_dir / "magnetic_failure_log.jsonl", sim)
            store.record_race(race, sim, results, interrupted=interrupted)
            print_results(results)
            if interrupted:
                print("Test stopped because the race window was closed; results so far were saved.")
                break
    finally:
        out = store.finish()
        print(f"\nAll results saved to: {Path(out).resolve()}")
        print(f"Crash screenshots: {crash_dir.resolve()}")
        print(f"Crash events: {crash_log.resolve()}")
    return campaign_dir


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        from racing_sim.menu import show_race_menu
        selection = show_race_menu(ROOT)
        if selection is None:
            return
        if selection.get("campaign"):
            run_magnetic_diagnostic_campaign(
                selection["track"], selection["laps"], selection["pose_source"],
                vehicle_config=ROOT / "config" / "vehicle_params.json",
                speed_multiplier=selection.get("campaign_speed_multiplier", 1.0),
                previous_results_root=selection.get("previous_campaigns_root"),
            )
            return
        raw_argv = ["--track", selection["track"],
                    "--laps", str(selection["laps"]),
                    "--algorithms", ",".join(selection["algorithms"]),
                    "--pose-source", selection["pose_source"],
                    "--mode", selection["mode"]]
    parser = argparse.ArgumentParser(description="Compare F1TENTH-style racing controllers on a 2D RC-car simulator.")
    parser.add_argument("--track", default=str(ROOT / "tracks" / "rounded_rect.json"),
                        help="Track JSON/CSV file. JSON supports name, width_m, centreline.")
    parser.add_argument("--laps", type=int, default=3, help="Laps required for each car (default: 3).")
    parser.add_argument("--algorithms", default=",".join(DEFAULT_ALGORITHMS),
                        help="Comma-separated names, or 'all'.")
    parser.add_argument("--max-time", type=float, default=180.0, help="Race time limit in simulated seconds.")
    parser.add_argument("--start-delay", type=float, default=3.0, help="Common standing-start countdown duration in seconds.")
    parser.add_argument("--dt", type=float, default=0.02, help="Physics time step in seconds.")
    parser.add_argument("--lidar-hz", type=float, default=10.0, help="Simulated LiDAR scan update rate (Hz).")
    parser.add_argument("--lidar-beams", type=int, default=360, help="Angular samples per simulated 360-degree scan.")
    parser.add_argument("--no-animation", action="store_true", help="Run headless and print race results.")
    parser.add_argument("--save-results", default="results/latest_race.csv", help="CSV result path; empty disables saving.")
    parser.add_argument("--save-slam", default="slam_output", help="Directory for each car's occupancy map; empty disables saving.")
    parser.add_argument("--vehicle-config", default=str(ROOT / "config" / "vehicle_params.json"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pose-source", choices=["ground_truth", "slam"], default="ground_truth",
                        help="Controller pose: ground_truth isolates controller performance; slam tests mapped localisation.")
    parser.add_argument("--mode", choices=["solo", "competition"], default=None,
                        help="Solo requires one racer; competition requires at least two. Inferred from racer count when omitted.")
    parser.add_argument("--campaign", choices=["magnetic-diagnostic", "exhaustive"], default=None,
                        help="Run the six-or-fewer Magnetic 1v1 head-to-head heats (legacy 'exhaustive' name is an alias).")
    parser.add_argument("--campaign-speed", type=float, choices=[1.0, 2.0, 5.0, 10.0, 20.0], default=1.0,
                        help="Target simulated-time acceleration for visible campaign mode (1x is real-time; default: 1x).")
    parser.add_argument("--previous-campaigns", default=None,
                        help="Folder containing old participant_results.csv files; used to import saved solo results.")
    parser.add_argument("--magnetic-failure-log", default="results/magnetic_failure_log.jsonl",
                        help="Append magnetic failure snapshots to this JSONL file; empty disables logging.")
    parser.add_argument("--list-algorithms", action="store_true")
    parser.add_argument("--full-test", action="store_true",
                        help="Visible 6 x 1v1 + solo magnetic test with auto-saving (default for main.py).")
    parser.add_argument("--stall-limit", type=float, default=10.0,
                        help="Seconds a car may stay stationary before it counts as crashed (full test).")
    args = parser.parse_args(raw_argv)

    if args.full_test:
        run_full_visual_test(args.track, args.laps, args.pose_source, max_time_s=args.max_time,
                             seed=args.seed, speed_multiplier=args.campaign_speed,
                             stall_limit_s=args.stall_limit)
        return

    if args.campaign in ("magnetic-diagnostic", "exhaustive"):
        if args.no_animation:
            parser.error("Magnetic diagnostic campaign requires the visible race interface; remove --no-animation.")
        run_magnetic_diagnostic_campaign(
            args.track, args.laps, args.pose_source,
            max_time_s=args.max_time, start_delay_s=args.start_delay, dt=args.dt,
            lidar_hz=args.lidar_hz, lidar_beams=args.lidar_beams,
            seed=args.seed, vehicle_config=args.vehicle_config,
            speed_multiplier=args.campaign_speed,
            previous_results_root=args.previous_campaigns,
        )
        return

    if args.list_algorithms:
        for name in CONTROLLERS:
            print(name)
        return
    algs = list(CONTROLLERS) if args.algorithms.strip().lower() == "all" else [x.strip() for x in args.algorithms.split(",") if x.strip()]
    race_mode = args.mode or ("solo" if len(algs) == 1 else "competition")
    if race_mode == "solo" and len(algs) != 1:
        parser.error("--mode solo requires exactly one --algorithms entry")
    if race_mode == "competition" and len(algs) < 2:
        parser.error("--mode competition requires at least two --algorithms entries")
    track = Track.from_file(args.track)
    vehicle = load_vehicle(Path(args.vehicle_config))
    sim_cfg = SimulationConfig(dt=args.dt, lidar_hz=args.lidar_hz,
                               lidar_beams=args.lidar_beams,
                               target_laps=max(1, args.laps), max_time_s=args.max_time,
                               seed=args.seed, pose_source=args.pose_source,
                               start_delay_s=args.start_delay, race_mode=race_mode)
    sim = RacingSimulation(track, algs, vehicle, sim_cfg)
    if args.no_animation:
        results = sim.run()
        if args.save_slam:
            out = Path(args.save_slam)
            out.mkdir(parents=True, exist_ok=True)
            for agent in sim.agents:
                safe = agent.label.lower().replace(" ", "_").replace("+", "plus")
                agent.slam.save(str(out / f"{safe}_slam_map.npz"))
    else:
        results = animate_simulation(sim, Path(args.save_slam) if args.save_slam else None)
    print_results(results)
    if args.save_results:
        save_results(Path(args.save_results), results, sim)
        print(f"\nSaved race results to: {Path(args.save_results).resolve()}")
    if args.magnetic_failure_log:
        logged = append_magnetic_failure_log(args.magnetic_failure_log, sim)
        if logged:
            print(f"Saved {logged} magnetic failure snapshot(s) to: {Path(args.magnetic_failure_log).resolve()}")
        else:
            print("\nNo magnetic-controller failures detected; failure log unchanged.")
    if sim.time >= sim.config.max_time_s and not all(r["finished"] or r["crashed"] for r in results):
        print("Race stopped at the configured time limit; unfinished cars are ranked by progress.")


if __name__ == "__main__":
    main()
