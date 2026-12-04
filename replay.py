"""Run the released Hiking ONNX policies in native MuJoCo, with a simulated depth camera."""

import argparse
import json
import math
import os
import re
import sys
import time
from collections import deque
from contextlib import ExitStack, contextmanager
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import onnxruntime as ort
import yaml

os.environ.setdefault("MUJOCO_GL", "glfw" if "--live" in sys.argv else "egl")
import mujoco
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
from g1 import joint_config as G1  # noqa: E402

DT = 0.02
N_STAIRS = 6
STAIR_START = 1.6
TREAD = 0.30
TOP_START = STAIR_START + (N_STAIRS - 1) * TREAD
PLATFORM_END = TOP_START + 8.0


def matching(value, name, default=None):
    if isinstance(value, dict):
        hits = [float(v) for pattern, v in value.items() if re.fullmatch(pattern, name)]
        if len(hits) == 1:
            return hits[0]
        if not hits and default is not None:
            return default
        raise ValueError(f"Ambiguous or missing joint configuration for {name}: {hits}")
    return float(value)


class Policy:
    def __init__(self, name):
        folder = ROOT / "data&model/checkpoints" / name
        # BaseLoader reads the release's Python-tagged sequences as plain data.
        cfg = yaml.load(
            (folder / "params/env.yaml").read_text(), Loader=yaml.BaseLoader
        )
        self.camera_cfg = cfg["scene"]["camera"]
        self.obs = cfg["observations"]["policy"]
        self.names = [
            k for k, v in self.obs.items() if isinstance(v, dict) and k != "depth_image"
        ]
        self.history = {
            n: deque(maxlen=int(self.obs[n]["history_length"])) for n in self.names
        }
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = 1
        self.options.inter_op_num_threads = 1

        def load(file):
            return ort.InferenceSession(
                str(folder / "exported" / file),
                self.options,
                providers=["CPUExecutionProvider"],
            )

        self.encoder, self.actor = load("0-depth_encoder.onnx"), load("actor.onnx")
        robot = cfg["scene"]["robot"]
        names = G1.sim_joint_names
        self.default = np.array(
            [matching(robot["init_state"]["joint_pos"], n, 0.0) for n in names]
        )
        self.scale = np.array(
            [matching(cfg["actions"]["joint_pos"]["scale"], n) for n in names]
        )
        motor = [
            next(
                v
                for v in robot["actuators"].values()
                if any(re.fullmatch(p, n) for p in v["joint_names_expr"])
            )
            for n in names
        ]

        def param(k):
            return np.array([matching(v[k], n) for v, n in zip(motor, names)])

        self.kp, self.kd, self.limit, self.armature = map(
            param, ["stiffness", "damping", "effort_limit_sim", "armature"]
        )

    def actor_input(self, observation, frames):
        terms = []
        for n, h in self.history.items():
            scale = self.obs[n]["scale"]
            value = observation[n] * (1.0 if scale == "null" else float(scale))
            if not h:
                h.extend([value] * h.maxlen)
            else:
                h.append(value)
            terms.append(np.asarray(h).reshape(-1))
        image = frames[None].astype(np.float32)
        embedding = self.encoder.run(None, {self.encoder.get_inputs()[0].name: image})[
            0
        ]
        x = np.concatenate([*terms, embedding[0]])[None].astype(np.float32)
        return x

    def action(self, observation, frames):
        x = self.actor_input(observation, frames)
        return self.actor.run(None, {self.actor.get_inputs()[0].name: x})[0][0]


def stair_blocks(course="up"):
    if course not in ("up", "up-down"):
        raise ValueError(f"Unknown course {course}")
    top_end = PLATFORM_END if course == "up" else TOP_START + 1.2
    blocks = []
    for level in range(1, N_STAIRS + 1):
        start = STAIR_START + (level - 1) * TREAD
        end = top_end if level == N_STAIRS else start + TREAD
        blocks.append((f"step_{level}", start, end, level))
    if course == "up-down":
        for i in range(N_STAIRS - 1):
            start = top_end + i * TREAD
            blocks.append((f"down_{i + 1}", start, start + TREAD, N_STAIRS - 1 - i))
    return blocks


def floor_height(x, y, rise, blocks):
    x, y = np.broadcast_arrays(x, y)
    level = np.zeros_like(x, dtype=float)
    for _, start, end, height in blocks:
        level = np.where((x >= start) & (x < end), height, level)
    return np.where(np.abs(y) < 1.8, level * rise, 0.0)


STRAIGHT_LOOKAHEAD = 1.5


def straight_yaw_rate(y, heading):
    error = math.atan2(-y, STRAIGHT_LOOKAHEAD) - heading
    return float(np.clip(2.0 * math.atan2(math.sin(error), math.cos(error)), -1.0, 1.0))


def scene(rise, course="up", obstacles=(), *, finish_x=None):
    tree = ET.parse(ROOT / "g1/g1.xml")
    root = tree.getroot()
    root.find("compiler").set("meshdir", str(ROOT / "g1/assets"))
    ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="800", offheight="480")
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "texture",
        name="checker",
        type="2d",
        builtin="checker",
        width="256",
        height="256",
        rgb1=".37 .41 .44",
        rgb2=".49 .54 .56",
    )
    ET.SubElement(
        asset,
        "material",
        name="floor_mat",
        texture="checker",
        texrepeat="1 1",
        texuniform="true",
    )
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="1 -2 5", dir="0.1 0.2 -1", directional="true")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="0 0 .05",
        material="floor_mat",
        friction="1 .005 .0001",
    )
    if finish_x is not None:
        ET.SubElement(
            world,
            "site",
            name="finish_line",
            type="box",
            pos=f"{finish_x} 0 .004",
            size=".035 1.2 .003",
            rgba=".45 .89 .61 1",
        )
    if rise:
        for i, (name, start, end, level) in enumerate(stair_blocks(course)):
            z = level * rise / 2
            color = ".47 .56 .61 1" if i % 2 else ".58 .64 .67 1"
            ET.SubElement(
                world,
                "geom",
                name=name,
                type="box",
                pos=f"{(start + end) / 2} 0 {z}",
                size=f"{(end - start) / 2} 1.8 {z}",
                rgba=color,
                friction="1 .005 .0001",
            )
    for box in obstacles:
        color = ".7 .38 .20 1"
        if box.name.startswith("bar_"):
            color = (
                ".16 .64 .61 1"
                if box.top < 0.10
                else ".95 .60 .20 1"
                if box.top < 0.20
                else ".78 .28 .36 1"
            )
        ET.SubElement(
            world,
            "geom",
            name=box.name,
            type="box",
            pos=f"{(box.start + box.end) / 2} 0 {(box.top + box.bottom) / 2}",
            size=f"{(box.end - box.start) / 2} {box.half_width} {(box.top - box.bottom) / 2}",
            rgba=color,
            friction="1 .005 .0001",
        )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class DepthCamera:
    """Pinhole rays in the torso-mounted camera's +X forward, +Y left, +Z up frame."""

    def __init__(self, cfg, obs_cfg, depth_transform=None):
        self.depth_transform = depth_transform
        pattern = cfg["pattern_cfg"]
        self.h, self.w = int(pattern["height"]), int(pattern["width"])
        f = float(pattern["focal_length"])
        dx, dy = (
            float(pattern["horizontal_aperture"]) / f,
            float(pattern["vertical_aperture"]) / f,
        )
        rows, cols = np.indices((self.h, self.w))
        rays = np.stack(
            [
                np.ones_like(cols),
                (0.5 - (cols + 0.5) / self.w) * dx,
                (0.5 - (rows + 0.5) / self.h) * dy,
            ],
            -1,
        ).reshape(-1, 3)
        self.norm = np.linalg.norm(rays, axis=1)
        opt = cfg["offset"]
        mount = Rotation.from_quat(np.array(opt["rot"], float), scalar_first=True)
        self.dirs = mount.apply(rays / self.norm[:, None])
        self.offset = np.array(opt["pos"], float)
        pipe = cfg["noise_pipeline"]
        self.crop = tuple(map(int, pipe["crop_and_resize"]["crop_region"]))
        self.max_depth = float(pipe["depth_normalization"]["depth_range"][1])
        self.sigma = float(pipe["gaussian_blur"]["sigma"])
        self.stride = int(obs_cfg["params"]["history_skip_frames"])
        self.count = int(obs_cfg["params"]["num_output_frames"])
        self.buffer = deque(maxlen=(self.count - 1) * self.stride + 1)
        self.dist = np.empty(len(rays))
        self.ids = np.empty(len(rays), np.int32)
        self.groups = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)

    def read(self, m, d, torso):
        rot = d.xmat[torso].reshape(3, 3)
        origin = d.xpos[torso] + rot @ self.offset
        vectors = np.ascontiguousarray(self.dirs @ rot.T).reshape(-1)
        mujoco.mj_multiRay(
            m,
            d,
            origin,
            vectors,
            self.groups,
            True,
            torso,
            self.ids,
            self.dist,
            None,
            len(self.dist),
            12.0,
        )
        full_depth = np.where(
            self.dist < 0, self.max_depth, self.dist / self.norm
        ).reshape(self.h, self.w)
        self.raw_depth = full_depth
        if self.depth_transform is not None:
            full_depth = self.depth_transform(full_depth, rot[2], self)
        a, b, c, e = self.crop
        depth = full_depth[a : self.h - b, c : self.w - e]
        depth = (
            np.clip(
                gaussian_filter(depth, self.sigma, radius=1, mode="mirror"),
                0,
                self.max_depth,
            )
            / self.max_depth
        )
        if not self.buffer:
            self.buffer.extend([depth] * self.buffer.maxlen)
        else:
            self.buffer.append(depth)
        return full_depth, np.asarray(self.buffer)[:: self.stride]


def course_overlay(controller):
    course = getattr(controller, "course", None)
    if course and course.name == "bars":
        return controller.draw_bars
    if course and course.name == "circuit":
        return controller.circuit.draw
    return None


@contextmanager
def live_window(model, sensor, controller=None):
    import glfw
    from PIL import Image, ImageDraw, ImageFont

    overlay = course_overlay(controller)
    title_font = ImageFont.load_default(size=21)
    label_font = ImageFont.load_default(size=16)

    def depth_panel(width, height, full_depth, policy_depth, standing, robot_x):
        panel = Image.new("RGB", (width, height), (24, 30, 36))
        draw = ImageDraw.Draw(panel)
        margin = 14
        draw.text((margin, 14), "Onboard depth camera", font=title_font, fill="white")
        draw.text(
            (margin, 43),
            f"Dark: near    Light: {sensor.max_depth:g} m+",
            font=label_font,
            fill="#c3d0d8",
        )
        # Fit both images without changing their field of view or aspect ratio.
        image_w = min(
            width - 2 * margin, int(max(2, height - 150) * sensor.w / (2 * sensor.h))
        )
        y = 82
        walk_label = "Policy input" if not standing else "Stand policy (zero input)"
        for label, frame in (
            ("Full view", full_depth / sensor.max_depth),
            (walk_label, policy_depth),
        ):
            h, w = frame.shape
            image_h = max(1, round(image_w * h / w))
            draw.text(
                (margin, y - 4), f"{label}   {w} x {h}", font=label_font, fill="white"
            )
            y += 23
            grey = Image.fromarray(np.rint(255 * np.clip(frame, 0, 1)).astype("uint8"))
            panel.paste(
                grey.resize((image_w, image_h), Image.Resampling.NEAREST), (margin, y)
            )
            if label == "Full view":
                top, bottom, left, right = sensor.crop
                draw.rectangle(
                    (
                        margin + left * image_w / w,
                        y + top * image_h / h,
                        margin + (w - right) * image_w / w - 1,
                        y + (h - bottom) * image_h / h - 1,
                    ),
                    outline="#00dcdd",
                    width=2,
                )
            y += image_h + 19
        if overlay:
            overlay(draw, margin, height - 60, width - 2 * margin, robot_x)
        return np.ascontiguousarray(np.asarray(panel)[::-1]).ravel()

    with ExitStack() as resources:
        if not glfw.init():
            raise RuntimeError("Cannot open the desktop display")
        resources.callback(glfw.terminate)
        window = glfw.create_window(
            1120, 620, "Hiking in the Wild | G1 | Depth camera", None, None
        )
        if not window:
            raise RuntimeError("Cannot create the MuJoCo viewer window")
        resources.callback(glfw.destroy_window, window)
        glfw.set_window_size_limits(window, 720, 420, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        resources.callback(context.free)
        resources.callback(glfw.make_context_current, window)
        scene_view = mujoco.MjvScene(model, maxgeom=2500)
        options = mujoco.MjvOption()
        torso_id = model.body("torso_link").id
        last_title_update = -1.0

        def draw(data, camera, full_depth, policy_depth, standing):
            nonlocal last_title_update
            if data.time - last_title_update >= 0.2:
                rotation = data.xmat[torso_id].reshape(3, 3)
                yaw = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
                name = (
                    controller.display_name
                    if controller and not standing
                    else "Hiking G1"
                )
                glfw.set_window_title(
                    window,
                    f"{name} | depth camera | y {data.qpos[1]:+.3f} m | yaw {yaw:+.1f} deg",
                )
                last_title_update = data.time
            glfw.poll_events()
            if glfw.window_should_close(window) or glfw.get_key(
                window, glfw.KEY_ESCAPE
            ):
                return False
            glfw.make_context_current(window)
            mujoco.mjv_updateScene(
                model,
                data,
                options,
                None,
                camera,
                mujoco.mjtCatBit.mjCAT_ALL,
                scene_view,
            )
            w, h = glfw.get_framebuffer_size(window)
            if w == 0 or h == 0:
                return True
            panel_w = max(1, w // 3)
            mujoco.mjr_render(mujoco.MjrRect(0, 0, w - panel_w, h), scene_view, context)
            pixels = depth_panel(
                panel_w, h, full_depth, policy_depth, standing, data.qpos[0]
            )
            mujoco.mjr_drawPixels(
                pixels, None, mujoco.MjrRect(w - panel_w, 0, panel_w, h), context
            )
            glfw.swap_buffers(window)
            return True

        yield draw


def run(args, *, obstacles=(), controller=None, depth_transform=None):
    stand = Policy("stand_onboard")
    walk = Policy("parkour_onboard_preview_stair")
    sensor = DepthCamera(walk.camera_cfg, walk.obs["depth_image"], depth_transform)
    course = getattr(args, "course", "up")
    blocks = stair_blocks(course)
    finish_x = getattr(args, "finish_x", None)
    finish_time = None
    if finish_x is not None:
        m = scene(args.rise, course, obstacles, finish_x=finish_x)
    else:
        m = (
            scene(args.rise, course, obstacles)
            if obstacles
            else scene(args.rise, course)
        )
    d = mujoco.MjData(m)
    joint = [m.joint(n).id for n in G1.sim_joint_names]
    qp, qv = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
    signs = G1.joint_signs  # Torso-root Isaac model uses reversed waist joints.
    m.dof_armature[qv] = walk.armature
    torso = m.body("torso_link").id
    d.qpos[qp] = stand.default * signs
    mujoco.mj_forward(m, d)
    feet = [m.site(f"{s}_foot").id for s in ("left", "right")]
    d.qpos[2] += 0.001 - min(d.site_xpos[f, 2] for f in feet)
    mujoco.mj_forward(m, d)
    z0 = d.qpos[2]
    if controller is not None:
        controller.start(m, d, walk)
    previous = np.zeros(len(joint))
    descent = {}
    down_contacts = set()
    path_y, path_yaw = [], []
    landed = None
    stairs = {}
    if args.rise:
        stairs = {m.geom(f"step_{n}").id: n for n in range(1, N_STAIRS + 1)}
    if course == "up-down" and args.rise:
        descent = {
            m.geom(name).id: (name, level)
            for name, _, _, level in blocks
            if name.startswith("down_")
        }
    foot_geoms = {
        m.geom_bodyid[i]: s
        for s in ("left", "right")
        for i in [m.geom(f"{s}_foot1_collision").id]
    }
    touched = {s: set() for s in foot_geoms.values()}
    top_time = None
    peak_tilt = 0.0
    fall = False
    args.output.mkdir(parents=True, exist_ok=True)
    show_overhead_depth = any(box.bottom > 0 for box in obstacles)
    overlay = course_overlay(controller) if args.video else None
    viewer = renderer = writer = None
    with ExitStack() as stack:
        if args.live:
            viewer = stack.enter_context(live_window(m, sensor, controller))
        if args.video:
            import imageio_ffmpeg
            from PIL import Image, ImageDraw

            renderer = stack.enter_context(mujoco.Renderer(m, height=448, width=736))
            writer = imageio_ffmpeg.write_frames(
                str(args.output / ("terrain.mp4" if controller else "stairs.mp4")),
                (736, 448),
                fps=25,
                codec="libx264",
                pix_fmt_out="yuv420p",
                output_params=["-movflags", "+faststart"],
            )
            writer.send(None)
            stack.callback(writer.close)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = 106.0, -10.0, 3.55
        rotvel = np.zeros(6)
        count = 0
        for k in range(round(args.seconds / DT)):
            start = time.monotonic()
            active = stand if k < 50 else walk
            vx = 0.0 if k < 50 else args.speed
            rot = d.xmat[torso].reshape(3, 3)
            # Gyroscope axes correspond to the torso body frame, not its inertia frame.
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, torso, rotvel, 0)
            heading = math.atan2(rot[1, 0], rot[0, 0])
            wz = (
                straight_yaw_rate(d.xpos[torso, 1], heading)
                if vx and getattr(args, "straight", False)
                else 0.0
            )
            obs = dict(
                base_ang_vel=rot.T @ rotvel[:3],
                projected_gravity=-rot[2],
                velocity_commands=np.array([vx, 0.0, wz]),
                joint_pos=d.qpos[qp] * signs - active.default,
                joint_vel=d.qvel[qv] * signs,
                actions=previous,
            )
            full_depth, frames = sensor.read(m, d, torso)
            policy_frames = np.zeros_like(frames) if active is stand else frames
            if controller is not None and active is walk:
                action = controller.action(m, d, walk, obs, frames, full_depth)
            else:
                action = active.action(obs, policy_frames)
            goal = (active.default + active.scale * action) * signs
            previous = action
            for _ in range(round(DT / m.opt.timestep)):
                tau = active.kp * (goal - d.qpos[qp]) - active.kd * d.qvel[qv]
                d.qfrc_applied[qv] = np.clip(tau, -active.limit, active.limit)
                mujoco.mj_step(m, d)
                if controller is not None and active is walk:
                    controller.substep(m, d)
            mujoco.mj_forward(m, d)
            if controller is not None and active is walk:
                controller.after(m, d)
            current_top = set()
            floor_feet = set()
            for ct in d.contact:
                for a, b in ((ct.geom1, ct.geom2), (ct.geom2, ct.geom1)):
                    foot = foot_geoms.get(m.geom_bodyid[a])
                    if foot and ct.efc_address >= 0 and abs(ct.frame[2]) > 0.75:
                        if (
                            b in descent
                            and abs(ct.pos[2] - descent[b][1] * args.rise) < 0.012
                        ):
                            down_contacts.add(descent[b][0])
                        if b == m.geom("floor").id and ct.pos[0] > blocks[-1][2]:
                            floor_feet.add(foot)
                    if not foot or b not in stairs or ct.efc_address < 0:
                        continue
                    if (
                        abs(ct.pos[2] - stairs[b] * args.rise) < 0.012
                        and abs(ct.frame[2]) > 0.75
                    ):
                        touched[foot].add(stairs[b])
                        if stairs[b] == N_STAIRS:
                            current_top.add(foot)
            x, y, z = d.qpos[:3]
            local_floor = float(floor_height(x, y, args.rise, blocks))
            path_y.append(float(y))
            current_rot = d.xmat[torso].reshape(3, 3)
            path_yaw.append(
                math.degrees(math.atan2(current_rot[1, 0], current_rot[0, 0]))
            )
            tilt = math.degrees(
                math.acos(np.clip(d.xmat[torso].reshape(3, 3)[2, 2], -1, 1))
            )
            peak_tilt = max(peak_tilt, tilt)
            fall = z - local_floor < 0.42 or tilt > 65.0
            if (
                top_time is None
                and x >= TOP_START
                and len(current_top) == 2
                and not fall
            ):
                top_time = round(d.time, 3)
            if (
                course == "up-down"
                and landed is None
                and top_time is not None
                and down_contacts
                and len(floor_feet) == 2
                and not fall
            ):
                landed = round(d.time, 3)
            if (
                finish_x is not None
                and not fall
                and all(
                    d.site_xpos[f, 0] >= finish_x and abs(d.site_xpos[f, 1]) < 1.2
                    for f in feet
                )
            ):
                finish_time = round(d.time, 3)
            if (
                obstacles
                and obstacles[0].name.startswith("bar_")
                and (d.time < 1.0 or getattr(args, "overview", False))
            ):
                span = obstacles[-1].end + 1.7
                cam.lookat[:] = [span / 2 - 0.5, 0, 0.35]
                cam.azimuth, cam.elevation, cam.distance = (
                    90.0,
                    -12.0,
                    max(3.55, span * 1.20),
                )
            else:
                cam.azimuth, cam.elevation, cam.distance = 106.0, -10.0, 3.55
                cam.lookat[:] = [x + 0.25, y, z - 0.09]
            count += 1
            if renderer and k % 2 == 0:
                renderer.update_scene(d, camera=cam)
                im = Image.fromarray(renderer.render())
                pix = np.asarray(np.clip(policy_frames[-1] * 255, 0, 255), np.uint8)
                panel = (
                    Image.fromarray(pix)
                    .resize((128, 72), Image.Resampling.NEAREST)
                    .convert("RGB")
                )
                im.paste(panel, (592, 28))
                draw = ImageDraw.Draw(im)
                draw.rectangle((0, 0, 735, 24), fill=(28, 36, 44))
                policy_name = controller.display_name if controller else "STAIR POLICY"
                draw.text(
                    (10, 5),
                    f"G1  |  {'STAND' if active is stand else policy_name}   {d.time:.2f} s    x {x:.2f} m    y {y:+.3f} m    yaw {path_yaw[-1]:+.1f} deg",
                    fill="white",
                )
                draw.text((593, 5), "Depth input", fill="white")
                if show_overhead_depth:
                    # The action encoder crops this frame. The route can use its full extent.
                    raw = np.uint8(
                        255 * np.clip(sensor.raw_depth / sensor.max_depth, 0, 1)
                    )
                    view = Image.fromarray(raw).resize(
                        (128, 72), Image.Resampling.NEAREST
                    )
                    im.paste(view.convert("RGB"), (592, 125))
                    draw.rectangle((592, 103, 719, 124), fill=(28, 36, 44))
                    draw.text((596, 107), "Full depth (router)", fill="white")
                    top, bottom, left, right = sensor.crop
                    draw.rectangle(
                        (
                            592 + 2 * left,
                            125 + 2 * top,
                            592 + 2 * (sensor.w - right) - 1,
                            125 + 2 * (sensor.h - bottom) - 1,
                        ),
                        outline="#00dcdd",
                    )
                if overlay:
                    draw.rectangle((0, 397, 735, 447), fill=(28, 36, 44))
                    overlay(draw, 18, 400, 695, x)
                writer.send(im.tobytes())
            if viewer:
                if not viewer(
                    d, cam, sensor.raw_depth, policy_frames[-1], active is stand
                ):
                    break
                time.sleep(max(0, DT - (time.monotonic() - start)))
            if fall or finish_time is not None:
                break
    summary = dict(
        straight_feedback=bool(getattr(args, "straight", False)),
        course=course,
        max_abs_y_m=float(np.max(np.abs(path_y))),
        rms_y_m=float(np.sqrt(np.mean(np.square(path_y)))),
        final_yaw_deg=path_yaw[-1],
        max_abs_yaw_deg=float(np.max(np.abs(path_yaw))),
        descending_treads_contacted=sorted(down_contacts),
        both_feet_landed_s=landed,
        simulated_seconds=round(d.time, 3),
        control_steps=count,
        forward_m=round(float(d.qpos[0]), 3),
        lateral_m=round(float(d.qpos[1]), 3),
        pelvis_rise_m=round(float(d.qpos[2] - z0), 3),
        max_torso_tilt_deg=round(peak_tilt, 2),
        fallen=bool(fall),
        both_feet_contacted_top_together=top_time is not None,
        first_two_foot_top_contact_s=top_time,
        steps_contacted={s: sorted(ns) for s, ns in touched.items()},
        riser_m=args.rise,
        tread_m=TREAD,
        steps=N_STAIRS if args.rise else 0,
        command_m_s=args.speed,
        control_hz=50,
        physics_hz=500,
    )
    if finish_x is not None:
        summary.update(finish_line_x_m=finish_x, finish_line_s=finish_time)
    print(json.dumps(summary, indent=2))
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--straight", action="store_true")
    p.add_argument("--course", choices=["up", "up-down"], default="up")
    p.add_argument("--live", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--seconds", type=float, default=14.0)
    p.add_argument(
        "--rise", type=float, default=0.15, help="riser height (m); 0 for flat ground"
    )
    p.add_argument("--speed", type=float, default=0.5, help="forward command (m/s)")
    p.add_argument("--output", type=Path, default=ROOT / "replays")
    args = p.parse_args()
    if not (args.seconds > 0 and 0 <= args.rise <= 0.30 and 0 <= args.speed <= 1.0):
        p.error("expected seconds > 0, rise in [0,.30] and speed in [0,1]")
    run(args)
