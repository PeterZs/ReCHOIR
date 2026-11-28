import os
from bisect import bisect_right

from mypath import DATA_DIR
from pame.dataset import PairedDataset
from rechoir.dataset_hoi import HOIDataset


def _load_character_ranges(char_txt):
    char_list = []
    with open(char_txt, "r") as f:
        for line in f:
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 2 or parts[0] == "":
                continue
            char_list.append([int(parts[0]), parts[1].split(".txt")[0]])

    if not char_list:
        raise ValueError(f"No character ranges found in {char_txt}")

    char_list.sort(key=lambda item: item[0])
    char_ids = [item[0] for item in char_list]
    char_names = [item[1] for item in char_list]
    return char_ids, char_names


def _character_name_from_motion_id(motion_id, char_ids, char_names):
    char_idx = bisect_right(char_ids, motion_id) - 1
    if char_idx < 0:
        raise ValueError(
            f"Motion id {motion_id} appears before first character id {char_ids[0]}"
        )
    return char_names[char_idx]


def load_dataset(dataset_dir, dataset_type, part_num=6):
    data_dir = os.path.join(DATA_DIR, dataset_dir)
    mo_data_dir = os.path.join(data_dir, "motion/processed")

    if dataset_type == "HOI":
        dataset = HOIDataset(train=False)
    elif dataset_type == "HM":
        dataset = PairedDataset()
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

    dataset.part_num = part_num
    dataset.load_data_dir_pairs(mo_data_dir)
    dataset_name = dataset_dir.split("/")[0]

    return dataset, dataset_name, data_dir


def load_ri_2_name(dataset, dataset_dir):
    """Return character names in the same order as dataset.filepaths."""
    data_dir = os.path.join(DATA_DIR, dataset_dir)
    char_txt = os.path.join(data_dir, "motion/bvh/character.txt")
    character_ranges = None
    character_names = []

    for filepath in dataset.filepaths:
        directory, filename = os.path.split(filepath)
        folder_name = os.path.basename(directory)
        if "result" in folder_name:
            motion_id = int(filename.split(".", 1)[0])
            if character_ranges is None:
                character_ranges = _load_character_ranges(char_txt)
            name = _character_name_from_motion_id(motion_id, *character_ranges)
        else:
            name = folder_name
        character_names.append(name)

    return character_names
