from pyfbsdk import *
import os


MIXAMO_EXPORT_JOINTS = [
    ("Hips",              ["Hips"],                              [0.0, 0.0, 0.0]),

    ("RightUpLeg",        ["RightUpLeg"],                        None),
    ("RightLeg",          ["RightLeg"],                          None),
    ("RightFoot",         ["RightFoot"],                         None),
    ("RightToeBase",      ["RightToeBase"],                      None),
    ("RightToeBase_End",  ["RightToe_End", "RightToeBase_End"], [0.0, 0.0, 7.5]),

    ("LeftUpLeg",         ["LeftUpLeg"],                         None),
    ("LeftLeg",           ["LeftLeg"],                           None),
    ("LeftFoot",          ["LeftFoot"],                          None),
    ("LeftToeBase",       ["LeftToeBase"],                       None),
    ("LeftToeBase_End",   ["LeftToe_End", "LeftToeBase_End"],   [0.0, 0.0, 7.5]),

    ("Spine",             ["Spine"],                             None),
    ("Spine1",            ["Spine1"],                            None),
    ("Spine2",            ["Spine2"],                            None),

    ("RightShoulder",     ["RightShoulder"],                     None),
    ("RightArm",          ["RightArm"],                          None),
    ("RightForeArm",      ["RightForeArm"],                      None),
    ("RightHand",         ["RightHand"],                         None),
    ("RightHand_End",     ["RightHand_End", "RightHandIndex1", "RightHandMiddle1"], [-9.0, 0.0, 0.0]),

    ("LeftShoulder",      ["LeftShoulder"],                      None),
    ("LeftArm",           ["LeftArm"],                           None),
    ("LeftForeArm",       ["LeftForeArm"],                       None),
    ("LeftHand",          ["LeftHand"],                          None),
    ("LeftHand_End",      ["LeftHand_End", "LeftHandIndex1", "LeftHandMiddle1"],    [9.0, 0.0, 0.0]),

    ("Neck",              ["Neck"],                              None),
    ("Head",              ["Head"],                              None),
    ("Head_End",          ["HeadTop_End", "Head_End"],           [0.0, 11.5, 0.0]),
]


def find_joint(joint_lookup, namespace, candidate_names):
    for cand in candidate_names:
        cand_lower = cand.lower()
        if cand_lower not in joint_lookup:
            continue

        models = joint_lookup[cand_lower]

        if namespace != "":
            for model in models:
                if ":" in model.LongName:
                    model_namespace = model.LongName.rsplit(":", 1)[0]
                    if model_namespace == namespace:
                        return model

        return models[0]

    return None


def get_local_offset(model):
    v = FBVector3d()
    model.GetVector(v, FBModelTransformationType.kModelTranslation, False)  # local translation
    return [float(v[0]), float(v[1]), float(v[2])]



""" ======================================================  MAIN  ======================================================  """
EXT_TYPE   = "fbx"
# EXT_TYPE   = "bvh"
DATA_NAME = "OMOMO"
DATA_PATH = f"C:/data/ReCHOIR/test/{DATA_NAME}/character/{EXT_TYPE}"
EXPORT_JOINTS = MIXAMO_EXPORT_JOINTS

SAVE_PATH = os.path.join(os.path.dirname(DATA_PATH), "joint_pos")
os.makedirs(SAVE_PATH, exist_ok=True)



# read files in folder
char_files = os.listdir(DATA_PATH)
char_files = [f for f in char_files if f.endswith(f".{EXT_TYPE}")]
char_files.sort()

app = FBApplication()
system = FBSystem()

for char_file in char_files:
    file_path = os.path.join(DATA_PATH, char_file)

    try:
        app.FileNew()

        ok = app.FileOpen(file_path)
        if not ok:
            print(f"[ERROR] FileOpen failed: {file_path}")
            continue

        scene = system.Scene

        if len(scene.ModelSkeletons) == 0:
            print(f"[WARNING] No skeleton found: {char_file}")
            continue

        # skeleton 이름 lookup 만들기
        joint_lookup = {}
        for joint in scene.ModelSkeletons:
            short_name = joint.LongName.split(":")[-1]
            short_name_lower = short_name.lower()

            if short_name_lower not in joint_lookup:
                joint_lookup[short_name_lower] = []
            joint_lookup[short_name_lower].append(joint)

        # hip 찾기
        hip = find_joint(joint_lookup, "", ["Hips"])
        if hip is None:
            hip = scene.ModelSkeletons[0]
            print(f"[WARNING] Hips not found exactly. Use first skeleton: {hip.LongName}")

        # namespace 추출
        if ":" in hip.LongName:
            namespace = hip.LongName.rsplit(":", 1)[0]
        else:
            namespace = ""

        export_rows = []
        for save_name, candidate_names, default_offset in EXPORT_JOINTS:
            if save_name == "Hips":
                export_rows.append([save_name, [0.0, 0.0, 0.0]])
                continue

            joint = find_joint(joint_lookup, namespace, candidate_names)

            if joint is not None:
                offset = get_local_offset(joint)
                export_rows.append([save_name, offset])

                used_name = joint.LongName.split(":")[-1]
                if used_name != candidate_names[0]:
                    print(f"[Fallback] {save_name} <- {used_name}")

            else:
                if default_offset is not None:
                    export_rows.append([save_name, default_offset])
                    print(f"[Default] {save_name} <- {default_offset}")
                else:
                    print(f"[Missing] {save_name}")

        # txt 저장
        save_file_name = os.path.splitext(char_file)[0] + ".txt"
        save_file_path = os.path.join(SAVE_PATH, save_file_name)

        with open(save_file_path, "w") as f:
            for joint_name, offset in export_rows:
                f.write(
                    joint_name + ", " +
                    ", ".join(f"{x:.4f}" for x in offset) +
                    "\n"
                )

        print(f"[DONE] Exported: {save_file_path}")

    except Exception as e:
        print(f"[ERROR] {char_file}: {e}")