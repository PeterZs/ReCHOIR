"""Browse final processed ReCHOIR and PAME datasets in viser."""
import argparse
import os
import time
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fairmotion.ops import conversions
from inference.view_saved_motion import add_object_geometry
from mypath import DATA_DIR


FPS = 30
NO_SELECTION = "(none)"


@dataclass
class DatasetIndex:
    root: Path
    clips: dict
    characters: dict


def index_dataset(root):
    motion_dir = root / "motion" / "processed"
    pair_file = motion_dir / "pair.txt"
    clips = {}
    paired = set()
    if pair_file.is_file():
        with pair_file.open() as pairs:
            for line_number, line in enumerate(pairs, start=1):
                if not line.strip():
                    continue
                paths = line.replace("\\", "/").split()
                if len(paths) != 2:
                    raise ValueError(f"{pair_file}:{line_number}: expected source and target paths")
                source, target = paths
                clips.setdefault(source, {})[target] = None
                paired.update(paths)
    for path in sorted(motion_dir.rglob("*.npz")):
        if any(part.startswith(".") for part in path.relative_to(motion_dir).parts):
            continue
        rel_path = path.relative_to(motion_dir).as_posix()
        if rel_path not in paired:
            clips[rel_path] = {}

    char_file = root / "motion" / "bvh" / "character.txt"
    ranges = []
    if char_file.is_file():
        with char_file.open() as entries:
            for line in entries:
                fields = line.strip().split(",")
                if len(fields) >= 2 and fields[0]:
                    ranges.append((int(fields[0]), Path(fields[1].strip()).stem))
    ranges.sort()
    starts = [start for start, _ in ranges]

    characters = {}
    for source, targets in clips.items():
        for filename in (source, *targets):
            path = Path(filename)
            name = path.parent.name or path.stem
            if name == "result":
                motion_id = path.name.split(".", 1)[0]
                index = bisect_right(starts, int(motion_id)) - 1 if motion_id.isdigit() else -1
                name = ranges[index][1] if index >= 0 else motion_id
            characters[filename] = name
    return DatasetIndex(root, clips, characters)


def load_datasets(root):
    datasets = {}
    for path, dirs, _ in os.walk(root):
        dataset_root = Path(path)
        if (dataset_root / "motion" / "processed").is_dir():
            dataset = index_dataset(dataset_root)
            if dataset.clips:
                name = dataset_root.relative_to(root).as_posix()
                datasets[root.name if name == "." else name] = dataset
            dirs.clear()
        else:
            dirs[:] = sorted(name for name in dirs if not name.startswith("."))
    if not datasets:
        raise ValueError(f"No processed human motion datasets found under {root}")
    return datasets


def load_skeleton(path):
    with np.load(path, allow_pickle=False) as data:
        positions = data["p"]
        root_motion = data["r"]
        edges = data["edges"]
    if positions.ndim != 3 or positions.shape[-1] != 3 or len(positions) == 0:
        raise ValueError(f"Invalid joint positions in {path}")
    if root_motion.shape != (len(positions), 4):
        raise ValueError(f"Invalid root motion in {path}")
    if not np.isfinite(positions).all() or not np.isfinite(root_motion).all():
        raise ValueError(f"Non-finite motion values in {path}")
    if edges.ndim != 2 or edges.shape[1] < 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError(f"Invalid skeleton edges in {path}")
    edges = edges[:, :2]
    if np.any((edges < 0) | (edges >= positions.shape[1])):
        raise ValueError(f"Invalid joint indices in {path}")
    edges = edges[edges[:, 0] != edges[:, 1]]
    if not len(edges):
        raise ValueError(f"No skeleton edges in {path}")

    # Integrate root yaw and planar displacement in the previous frame's basis.
    yaw = np.cumsum(root_motion[:, 0], dtype=np.float64)
    previous_R = conversions.Ay2R(np.r_[0.0, yaw[:-1]])
    delta = np.zeros((len(positions), 3))
    delta[:, [0, 2]] = root_motion[:, 1:3]
    translation = np.einsum("fij,fj->fi", previous_R, delta).cumsum(axis=0)
    # Positions already contain root height and are stored in centimeters.
    positions = (np.einsum("fij,fkj->fki", conversions.Ay2R(yaw), positions)
                 + translation[:, None]) * 0.01
    return positions, positions[:, edges].astype(np.float32)


def load_object(root, path):
    with np.load(path, allow_pickle=False) as data:
        positions = data["gp"] * 0.01
        rotations = data["gq"]
        if positions.ndim != 2 or positions.shape[1] != 3 or rotations.shape != (len(positions), 6):
            raise ValueError(f"Invalid object motion in {path}")
        if not len(positions) or not np.isfinite(positions).all() or not np.isfinite(rotations).all():
            raise ValueError(f"Empty or non-finite object motion in {path}")
        mesh_path = root / str(data["mesh_path"])
        rotations = conversions.Rsix2R(rotations)
        contacts = None
        if {"cp_lp", "cp_mask"} <= set(data.files):
            local_points = data["cp_lp"]
            mask = data["cp_mask"].astype(bool)
            if mask.ndim == 2 and mask.size and mask.shape[0] == len(positions) and local_points.shape == (*mask.shape, 3):
                # Contact positions are object-local centimeters.
                world_points = np.einsum("fij,fkj->fki", rotations, local_points * 0.01)
                world_points += positions[:, None]
                contacts = world_points, mask & np.isfinite(world_points).all(axis=-1)
    if not mesh_path.is_file():
        mesh_path = mesh_path.with_suffix(".npz")
    quaternions = conversions.R2Q(rotations)[:, [3, 0, 1, 2]]
    return positions, quaternions, mesh_path if mesh_path.is_file() else None, contacts


class DataViewer:
    def __init__(self, server, datasets):
        self.server = server
        self.scene = server.scene
        self.scene.set_up_direction("+y")
        self.scene.add_grid("/Ground", plane="xz", width=10.0, height=10.0)
        self.datasets = datasets
        self.dataset = server.gui.add_dropdown("Dataset", list(datasets))
        self.search = server.gui.add_text("Filter motions", "")
        self.motion = server.gui.add_dropdown("Motion", [NO_SELECTION])
        self.character = server.gui.add_dropdown("Character", [NO_SELECTION])
        self.play = server.gui.add_checkbox("Play", initial_value=False, disabled=True, order=5)
        self.show_object = server.gui.add_checkbox("Show object", initial_value=True, disabled=True, order=7)
        self.show_contacts = server.gui.add_checkbox("Show contacts", initial_value=True, visible=False, order=8)
        self.status = server.gui.add_text("Status", "", disabled=True, multiline=True, order=9)
        self.slider = None
        self.skeleton = None
        self.obj_node = None
        self.mesh_path = None
        self.bones = None
        self.object_motion = None
        self.contacts = None
        self.contact_nodes = []
        self.selection = None

    def update_selection(self):
        dataset_name = self.dataset.value
        dataset = self.datasets[dataset_name]
        search = self.search.value.strip().lower()
        previous_dataset, previous_search, previous_motion, previous_character = self.selection or (None,) * 4
        if (dataset_name, search) != (previous_dataset, previous_search):
            matches = [clip for clip in dataset.clips if search in clip.lower()]
            self.motion.options = matches or [NO_SELECTION]
            self.motion.disabled = not matches
        source = self.motion.value
        if (dataset_name, source) != (previous_dataset, previous_motion):
            if source == NO_SELECTION:
                self.variants = {}
            else:
                self.variants = {
                    f"{dataset.characters[path]} | {path}": path
                    for path in (source, *dataset.clips[source])
                }
            self.character.options = list(self.variants) or [NO_SELECTION]
            self.character.disabled = not self.variants
            self.character.value = self.character.options[0]
        selected = self.character.value
        selection = (dataset_name, search, source, selected)
        if self.selection != selection:
            self.selection = selection
            if (previous_dataset, previous_motion, previous_character) != (dataset_name, source, selected):
                self.load_clip(dataset.root, source, self.variants.get(selected))

    def load_clip(self, root, source, target):
        self.bones = None
        self.object_motion = None
        self.contacts = None
        self.show_contacts.visible = False
        for node in self.contact_nodes:
            node.remove()
        self.contact_nodes = []
        self.play.value = False
        self.play.disabled = True
        self.show_object.disabled = True
        if self.slider is not None:
            self.slider.remove()
            self.slider = None
        if self.skeleton is not None:
            self.skeleton.remove()
            self.skeleton = None
        if self.obj_node is not None:
            self.obj_node.visible = False
        if target is None:
            self.status.value = "No matching motion."
            return

        try:
            positions, self.bones = load_skeleton(root / "motion" / "processed" / target)
        except (OSError, KeyError, ValueError) as exc:
            self.status.value = f"Human motion: {exc}"
            return
        frame_count = len(self.bones)
        focus = (positions[0].max(axis=0) + positions[0].min(axis=0)) / 2
        camera_position = focus + np.array([2.6, 1.5, 3.2])
        self.server.initial_camera.position = camera_position
        self.server.initial_camera.look_at = focus
        for client in self.server.get_clients().values():
            client.camera.position = camera_position
            client.camera.look_at = focus
        self.skeleton = self.scene.add_line_segments(
            "/Skeleton", points=self.bones[0], colors=(75, 178, 232), thickness=0.018,
        )
        self.slider = self.server.gui.add_slider(
            "Frame", min=0, max=max(frame_count - 1, 1), step=1,
            initial_value=0, disabled=frame_count == 1, order=6,
        )
        self.play.disabled = frame_count == 1
        status = f"Human: {frame_count} frames · {FPS} FPS"

        object_dir = root / "obj" / "motion" / "processed"
        object_path = object_dir / target
        if not object_path.is_file():
            object_path = object_dir / source
        if object_path.is_file():
            try:
                obj_pos, obj_quat, mesh_path, self.contacts = load_object(root, object_path)
                if self.obj_node is None or self.mesh_path != mesh_path:
                    if self.obj_node is not None:
                        self.obj_node.remove()
                        self.obj_node = None
                    self.obj_node = add_object_geometry(self.scene, mesh_path)
                    self.mesh_path = mesh_path
                self.object_motion = obj_pos, obj_quat
                self.show_object.disabled = False
                if self.contacts is not None:
                    _, mask = self.contacts
                    self.contact_nodes = [
                        self.scene.add_icosphere(
                            f"/Contacts/{index}", radius=0.025, color=(248, 78, 126), visible=False,
                        )
                        for index in range(mask.shape[1])
                    ]
                    self.show_contacts.visible = True
                label = "source object" if object_path != object_dir / target else "object"
                status += f"\n{label.capitalize()}: {len(obj_pos)} frames · {object_path.name}"
                if self.contacts is None:
                    status += "\nContact data unavailable."
                if mesh_path is None:
                    status += "\nMesh unavailable. Showing the object center."
                if len(obj_pos) != frame_count:
                    status += "\nHuman and object frame counts differ."
            except (OSError, KeyError, ValueError) as exc:
                status += f"\nObject motion: {exc}"
        elif object_dir.is_dir():
            status += "\nObject motion unavailable for this clip."
        self.status.value = status
        self.show_frame(0)

    def show_frame(self, frame):
        with self.server.atomic():
            self.skeleton.points = self.bones[frame]
            if self.object_motion is not None:
                positions, quaternions = self.object_motion
                self.obj_node.visible = self.show_object.value and frame < len(positions)
                if self.obj_node.visible:
                    self.obj_node.position = positions[frame]
                    self.obj_node.wxyz = quaternions[frame]
            if self.contact_nodes:
                points, mask = self.contacts
                contacts_visible = self.show_contacts.value and frame < len(mask)
                for index, node in enumerate(self.contact_nodes):
                    node.visible = contacts_visible and bool(mask[frame, index])
                    if node.visible:
                        node.position = points[frame, index]

    def run(self):
        last_frame = None
        next_frame_time = time.monotonic()
        while True:
            self.update_selection()
            now = time.monotonic()
            if self.slider is not None:
                frame = min(int(self.slider.value), len(self.bones) - 1)
                if self.play.value and now >= next_frame_time:
                    steps = int((now - next_frame_time) * FPS) + 1
                    frame = (frame + steps) % len(self.bones)
                    self.slider.value = frame
                    next_frame_time += steps / FPS
                elif not self.play.value:
                    next_frame_time = now + 1 / FPS
                frame_state = (self.slider, frame, self.show_object.value, self.show_contacts.value)
                if frame_state != last_frame:
                    self.show_frame(frame)
                    last_frame = frame_state
            else:
                next_frame_time = now + 1 / FPS
                last_frame = None
            time.sleep(0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(DATA_DIR) / "ReCHOIR",
                        help="Dataset root or a single split containing motion/processed.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    try:
        import viser
    except ModuleNotFoundError as exc:
        if exc.name == "viser":
            parser.exit(1, "Install viser with: python -m pip install 'viser>=1.1.1,<2'\n")
        raise

    root = args.data if args.data.is_dir() else Path(DATA_DIR) / args.data
    try:
        datasets = load_datasets(root)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    server = viser.ViserServer(host=args.host, port=args.port, label="Processed data")
    try:
        DataViewer(server, datasets).run()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
