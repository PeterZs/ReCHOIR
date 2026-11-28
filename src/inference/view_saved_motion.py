"""Play exported PAME BVHs and ReCHOIR human-object motions in viser."""
import argparse
import time
from pathlib import Path

import numpy as np

from fairmotion.data import bvh
from fairmotion.ops import conversions


def find_export_root(path, *folders):
    for parent in path.parents:
        if parent.joinpath(*folders) in path.parents:
            return parent
    return None


def find_object_motion(bvh_path):
    export_root = find_export_root(bvh_path, "motion", "bvh")
    if export_root is None:
        return None
    rel_path = bvh_path.relative_to(export_root / "motion" / "bvh")
    path = export_root / "obj" / "motion" / "processed" / (str(rel_path) + ".npz")
    return path if path.is_file() else None


def load_object_motion(path, mesh_path, frame_count, fps):
    with np.load(path, allow_pickle=False) as data:
        if not {"gp", "gq"} <= set(data.files):
            raise ValueError(f"Object motion requires gp and gq: {path}")
        if data["gp"].shape != (frame_count, 3) or data["gq"].shape != (frame_count, 6):
            raise ValueError(f"Object motion does not match the BVH frame count: {path}")
        if "fps" in data and not np.isclose(float(data["fps"]), fps):
            raise ValueError(f"Object motion does not match the BVH frame rate: {path}")

        positions = data["gp"] * 0.01  # cm to m
        rotations = conversions.Rsix2R(data["gq"])
        # Fairmotion returns xyzw, while viser uses wxyz.
        quaternions = conversions.R2Q(rotations)[:, [3, 0, 1, 2]]

        if mesh_path is None and "mesh_path" in data:
            export_root = find_export_root(path, "obj", "motion", "processed")
            saved_path = (export_root or path.parent) / str(data["mesh_path"])
            if saved_path.is_file():
                mesh_path = saved_path
            else:
                print(f"Object mesh unavailable: {saved_path}. Showing its center.")
    return positions, quaternions, mesh_path


def add_object_geometry(scene, mesh_path):
    color = (235, 157, 78)
    if mesh_path is None:
        return scene.add_icosphere("/Object", radius=0.04, color=color)
    if mesh_path.suffix.lower() == ".npz":
        with np.load(mesh_path, allow_pickle=False) as mesh:
            points = (mesh["fps_points"] if "fps_points" in mesh else mesh["vertices"]) * 0.01
        return scene.add_point_cloud("/Object", points=points, colors=color, point_size=0.014)

    import trimesh

    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if mesh.is_empty:
        raise ValueError(f"Object mesh contains no geometry: {mesh_path}")
    return scene.add_mesh_simple("/Object", vertices=mesh.vertices, faces=mesh.faces, color=color)


def play_motion(server, motion, object_motion):
    positions = motion.positions(local=False)
    edges = [
        (motion.skel.get_index_joint(joint.parent_joint), i)
        for i, joint in enumerate(motion.skel.joints)
        if joint.parent_joint is not None
    ]
    bones = positions[:, np.asarray(edges, dtype=int).reshape(-1, 2)]
    frame_count = motion.num_frames()

    scene = server.scene
    scene.set_up_direction("+y")
    focus = (positions[0].max(axis=0) + positions[0].min(axis=0)) / 2
    server.initial_camera.look_at = focus
    server.initial_camera.position = focus + np.array([2.6, 1.5, 3.2])
    horizontal = positions[..., [0, 2]].reshape(-1, 2)
    low, high = horizontal.min(axis=0), horizontal.max(axis=0)
    center = (low + high) / 2
    grid_size = max(float((high - low).max()) + 2.0, 4.0)
    scene.add_grid("/Ground", plane="xz", width=grid_size, height=grid_size,
                   position=(center[0], 0.0, center[1]))
    skeleton = scene.add_line_segments(
        "/Skeleton", points=bones[0], colors=(75, 178, 232), thickness=0.018,
    )

    playing = server.gui.add_checkbox("Play", initial_value=False, disabled=frame_count == 1)
    slider = server.gui.add_slider(
        "Frame", min=0, max=max(frame_count - 1, 1), step=1, initial_value=0,
        disabled=frame_count == 1,
    )
    if object_motion is not None:
        obj_pos, obj_quat, mesh_path = object_motion
        obj_node = add_object_geometry(scene, mesh_path)

    def show_frame(frame):
        with server.atomic():
            skeleton.points = bones[frame]
            if object_motion is not None:
                obj_node.position = obj_pos[frame]
                obj_node.wxyz = obj_quat[frame]

    frame = 0
    show_frame(frame)
    frame_time = 1.0 / motion.fps
    next_frame_time = time.monotonic() + frame_time
    while True:
        now = time.monotonic()
        selected = int(slider.value)
        if playing.value:
            if now >= next_frame_time:
                elapsed_frames = int((now - next_frame_time) / frame_time) + 1
                selected = (selected + elapsed_frames) % frame_count
                next_frame_time += elapsed_frames * frame_time
                slider.value = selected
        else:
            next_frame_time = now + frame_time
        if selected != frame:
            frame = selected
            show_frame(frame)
        time.sleep(min(frame_time / 4, 0.01))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bvh", type=Path, help="Path to an exported human-motion BVH.")
    parser.add_argument("--object-motion", type=Path, help="Override the matching ReCHOIR motion NPZ.")
    parser.add_argument("--mesh", type=Path, help="Override the object mesh or sampled point NPZ.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    try:
        import viser
    except ModuleNotFoundError as exc:
        if exc.name == "viser":
            parser.exit(1, "Install viser with: python -m pip install 'viser>=1.1.1,<2'\n")
        raise

    motion = bvh.load(str(args.bvh), scale=0.01, ee_as_joint=True)
    if motion.num_frames() == 0:
        parser.error("The BVH has no frames.")
    object_path = args.object_motion or find_object_motion(args.bvh)
    if args.mesh is not None and object_path is None:
        parser.error("--mesh requires a ReCHOIR object motion NPZ.")
    object_motion = None
    if object_path is not None:
        object_motion = load_object_motion(object_path, args.mesh, motion.num_frames(), motion.fps)

    server = viser.ViserServer(host=args.host, port=args.port, label="Saved motion")
    try:
        play_motion(server, motion, object_motion)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
