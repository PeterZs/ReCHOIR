from pyfbsdk import *
import os


""" ======================================================  FUNCTIONS  ======================================================  """
fingers = ["Thumb", "Index", "Middle", "Ring", "Pinky", "Finger"]
def recursive_select(node, types=None, include_fingers=False):
    if (not types or isinstance(node, types)) and not node.Selected:
        node.Selected = True
    for child in node.Children:
        check_finger = False
        if not include_fingers:
            for f in fingers:
                if f.lower() in child.LongName.lower():
                    check_finger = True
        if not check_finger:
            recursive_select(child)

def convert(inputPath, outputPath):
    """
    currently, Motionbuilder scripting only supports exporting with rotation & translation for all joints
    while translation remains unchanged for joints except root.
    This function reads bvh, removes translation from joints except root, and re-save it to bvh.
    """
    outputFile = open(outputPath, "w")
    outputFile.write("HIERARCHY\n")

    indent = 0
    jointDOF = list()
    writeMode = 0  # 0: hierarchy, 1: metadata, 2: data
    prevJoint = ""
    offset = 0
    with open(inputPath, "r") as file:
        for line in file:
            # reading each word
            words = line.split()

            if writeMode == 0:
                if (words[0] == "JOINT") or (words[0] == "ROOT"):
                    prevJoint = words[1]
                    if prevJoint.endswith("_"):
                        prevJoint = prevJoint[:-1]
                    if prevJoint == "Hips" or prevJoint == "Hips_":
                        outputFile.write("  " * indent + "ROOT " + prevJoint + "\n")
                        jointDOF.append((prevJoint, 6))
                        if words[0] == "JOINT":
                            offset = 6
                    else:
                        outputFile.write("  " * indent + "JOINT " + prevJoint + "\n")
                        jointDOF.append((prevJoint, 3))
                elif words[0] == "End":
                    outputFile.write("  " * indent + "End Site\n")
                elif words[0] == "CHANNELS":
                    if prevJoint == "":
                        continue
                    if prevJoint == "Hips" or prevJoint == "Hips_":
                        outputFile.write(
                            "  " * indent
                            + "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
                        )
                    else:
                        outputFile.write(
                            "  " * indent + "CHANNELS 3 Zrotation Xrotation Yrotation\n"
                        )
                elif words[0] == "{":
                    if prevJoint == "":
                        continue
                    outputFile.write("  " * indent + "{" + "\n")
                    indent += 1
                elif words[0] == "OFFSET":
                    if prevJoint == "":
                        continue
                    outputFile.write(
                        "  " * indent
                        + "OFFSET "
                        + words[1]
                        + " "
                        + words[2]
                        + " "
                        + words[3]
                        + "\n"
                    )
                elif words[0] == "}":
                    indent -= 1
                    if indent >= 0:
                        outputFile.write("  " * indent + "}" + "\n")
                elif words[0] == "MOTION":
                    writeMode = 1
                    outputFile.write(line)

            elif writeMode == 1:
                outputFile.write(line)
                if line.startswith("Frame Time:"):
                    writeMode = 2

            elif writeMode == 2:
                words = line.split()
                offset_local = offset
                newLine = str()
                # print(len(words))
                for jointName, dof in jointDOF:
                    # print(jointName, dof, offset_local)
                    if dof == 3:
                        offset_local += 3
                    for i in range(dof):
                        newLine += words[offset_local + i] + " "
                    offset_local += dof
                newLine += "\n"
                outputFile.write(newLine)

    outputFile.close()



""" ======================================================  MAIN  ======================================================  """
DATA_NAME = "OMOMO"
DATA_DIR = f"C:/data/ReCHOIR/test/{DATA_NAME}/motion/fbx"

os.makedirs(DATA_DIR.replace("fbx", "bvh"), exist_ok=True)

# read files in folder
files = []
for dp, dn, filenames in os.walk(DATA_DIR):
    for f in filenames:
        if f.endswith(".fbx"):
            files.append([dp, f])
files.sort()

# get the first file
count = 0
for dp, file_name in files:
    app = FBApplication()
    app.FileNew()
    app.FileOpen(os.path.join(dp, file_name))

    scene = FBSystem().Scene
    FBPlayerControl().SetTransportFps(FBTimeMode.kFBTimeMode30Frames)

    # move all keyframes to +1 frame in current take
    for joint in scene.ModelSkeletons:
        anim_node = joint.AnimationNode
        for local_node in anim_node.Nodes:
            for node in local_node.Nodes:
                curve = node.FCurve
                key_count = len(curve.Keys)
                for i in range(key_count-1, -1, -1):
                    key = curve.Keys[i]
                    key.Time += FBTime(0, 0, 0, 1)

    end_frame = FBSystem().CurrentTake.LocalTimeSpan.GetStop().GetFrame()
    player = FBPlayerControl()
    player.LoopStop = FBTime(0, 0, 0, end_frame+1)
    player.Goto(FBTime(0, 0, 0, 0))

    # zero rotation and translation
    for skeleton in scene.ModelSkeletons:
        skeleton.Rotation = FBVector3d(0, 0, 0)
        if "Hip" in skeleton.Name:
            skeleton.Translation = FBVector3d(0, skeleton.Translation[1], 0)
            
    scene.Evaluate()
    
    # move Hips so that foot touches the ground
    hip = scene.ModelSkeletons[0]
    leftLeg = [joint for joint in hip.Children if "left" in joint.LongName.lower()][0]
    ee_height = 0
    while leftLeg != None:
        if "end" in leftLeg.LongName.lower():
            jVector = FBVector3d()
            leftLeg.GetVector(jVector, FBModelTransformationType.kModelTranslation, True)
            ee_height = -jVector[1]
            break
        else:
            leftLeg = leftLeg.Children[0]
    hip.Translation = FBVector3d(hip.Translation[0], hip.Translation[1] + ee_height, hip.Translation[2])

    # add current pose to the beginning of the take
    player.Key()
    for joint in scene.ModelSkeletons:
        anim_node = joint.AnimationNode
        for local_node in anim_node.Nodes:
            value = joint.PropertyList.Find(local_node.Name)
            for i in range(len(local_node.Nodes)):
                curve = local_node.Nodes[i].FCurve
                key = curve.KeyAdd(FBTime(0, 0, 0, 0), value[i])

    FBSystem().Scene.Evaluate()

    # select except for fingers    
    recursive_select(scene.ModelSkeletons[0], FBModelSkeleton, False)

    # save as bvh
    save_options = FBFbxOptions(False)
    save_options.SaveCharacter = True
    save_options.SaveSelectedModelsOnly = True
    save_options.SaveControlSet = False
    save_options.SaveCharacterExtension = False
    save_options.ShowFileDialog = False
    save_options.ShowOptionsDialog = False

    file_name = file_name.replace(" ", "")
    save_path = os.path.join(dp.replace("fbx", "bvh"), file_name.replace(".fbx", "_dummy.bvh"))
    os.makedirs(dp.replace("fbx", "bvh"), exist_ok=True)
    FBApplication().FileExport(save_path)
    
    convert(save_path, save_path.replace("_dummy.bvh", ".bvh"))
    os.remove(save_path)
    count = count + 1

print("Done - {} bvh files are saved".format(count))