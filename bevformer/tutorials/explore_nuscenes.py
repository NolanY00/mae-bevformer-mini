import argparse
from nuscenes.nuscenes import NuScenes

def explore(dataroot,version="v1.0-mini"):
    nusc = NuScenes(version=version, dataroot=dataroot, verbose=True)
    print("\n"+'='*60)
    print("Dataset preview")
    print("="*60)
    print(f"Number of Scenes:{len(nusc.scene)}")
    print(f"Number of Samples:{len(nusc.sample)}")
    print(f"N of Sample_data:{len(nusc.sample_data)}")
    print(f"N of Sample_annotation:{len(nusc.sample_annotation)}")
    print(f"N of Instance:{len(nusc.instance)}")

    #-------------one scene---------------------
    scene = nusc.scene[0]
    print("\n"+"-"*60)
    print("First Scene")
    print('-'*60)
    print(f"Name: {scene['name']}")
    print(f"Describe: {scene['description']}")
    print(f"No_Samples:{scene['nbr_samples']}")

    #--------------one sample------------
    sample = nusc.get("sample",scene["first_sample_token"]) #Take the first sample of this "scene"
    print("\n" + "="*60)
    print("The sensor of the 1st Sample")
    print("="*60)
    for sensor_name, sd_token in sample["data"].items(): #take the sample data of every sensor, key: sensor name, value: sample_data's token
        sd = nusc.get("sample_data", sd_token)
        print(f"{sensor_name:20} {sd['fileformat']:5} "
              f"{sd['width']}x{sd['height']}" if sd['width']
              else f"  {sensor_name:20} {sd['fileformat']}")

    #------------看一路相机的标定-----------------
    cam_token = sample["data"]["CAM_FRONT"]
    cam_data = nusc.get("sample_data",cam_token) #the metadata of this image
    calib = nusc.get("calibrated_sensor",cam_data["calibrated_sensor_token"])  # camera -> ego (extrinsic) + intrinsic K
    pose = nusc.get("ego_pose",cam_data["ego_pose_token"]) # ego -> global at capture time
 
    print("\n"+"="*60)
    print("CAM FRONT Calibrated Parameters")
    print('-'*60)
    print(f"image file: {cam_data['filename']}")
    print(f"Extrinstic Translation:{calib['translation']}")
    print(f"Extrinstic Rotation (Quaternion):{calib['rotation']}")
    print(f"Intrinsic Matrix K:")
    for row in calib["camera_intrinsic"]:
        print(f"[{row[0]:9.3f} {row[1]:9.3f}{row[2]:9.3f}]")
    print(f"\n Position of Global:{pose['translation']}")

    #-------look the annotation--------
    print("\n" + "="*60)
    print(f"This sample has {len(sample['anns'])} annotations, showing first 5")
    print("="*60)
    for ann_token in sample["anns"][:5]:
        ann = nusc.get("sample_annotation", ann_token)
        vis = nusc.get("visibility", ann["visibility_token"])  # token -> visibility level
        x, y, z = ann["translation"]                            # box center, global frame
        print(f"category:          {ann['category_name']}")
        print(f"position (global): [{x:.1f}, {y:.1f}, {z:.1f}]")
        print(f"size wlh:          {ann['size']}")
        print(f"visibility:        {vis['level']}")
        print()

    #-----------------classification------------------
    from collections import Counter
    cats = Counter(a["category_name"] for a in nusc.sample_annotation)
    print("\n"+"="*60)
    print("Classification ")
    print("="*60)
    for name, cnt in cats.most_common(10):
        print(f"{name:42}{cnt:6d}")
    print("\n: long-tail distribution - a few categories account for the vast majority of samples.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", default="~/data/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    args = ap.parse_args()

    import os
    explore(os.path.expanduser(args.dataroot), args.version)