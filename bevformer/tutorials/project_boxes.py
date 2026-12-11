import  argparse
import os
import numpy as np
import cv2
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion

#3D Box 的12条边， 8个点对应0,1,2,3点位于车前
BOX_EDGES = [
    (0,1),(1,2),(2,3),(3,0), # front face
    (4,5),(5,6),(6,7),(7,4),  # back face
    (0,4),(1,5),(2,6),(3,7),  # lengthwise edges
    ]

COLORS ={
    "vehicle": (80, 220, 120),
    "human": (255, 160, 100),
    "movable": (80, 200, 255),
    "default": (200, 200, 200),
}

def get_color(category):
    for key, c in COLORS.items():
        if category.startswith(key):
            return c
    return COLORS["default"]

def box_corners(center, size, rotation): #turns 3D box local to global
    w,l,h = size
    # x 沿车长方向, y 沿车宽, z 向上
    x_c = l/2 * np.array([1,1,1,1,-1,-1,-1,-1])
    y_c = w/2 * np.array([1,-1,-1,1,1,-1,-1,1])
    z_c = h/2 * np.array([1,1,-1,-1,1,1,-1,-1])
    corners = np.vstack((x_c,y_c,z_c)) #(3，8)

    q = Quaternion(rotation) #(3,3)
    corners = np.dot(q.rotation_matrix, corners) # (3,3)@(3,8) -> (3,8)
    corners = corners + np.array(center).reshape(3,1) 

    return corners

def global_to_camera(points, ego_pose, calib):
    
    #global -> ego  P_e = R_e ^T @ (P_g - t_e)
    points = points - np.array(ego_pose["translation"]).reshape(3,1) # P_g - t_e
    points = np.dot(
        Quaternion(ego_pose["rotation"]).rotation_matrix.T,  
        points) 
    #ego -> camera  P_c = R_c ^T @ (P_e - t_c)
    #calib is camera in pose ego
    points = points - np.array(calib["translation"]).reshape(3,1)
    points = np.dot(
        Quaternion(calib["rotation"]).rotation_matrix.T,
        points
    )

    return points

def camera_to_pixel(points, K):
    """
    Camera coordinates -> pixel coordinates (pinhole projection)

    points : (3, N), in the camera frame, z is the depth
    K      : (3, 3) camera intrinsic matrix
    returns: (2, N) pixel coordinates, (N,) depth
    """
    depths = points[2,:].copy() # all the z value

    projected = np.dot(np.array(K),points) #K@P  (3,N) Z*(u,v,1)
    safe_z = np.where(np.abs(projected[2,:])< 1e-6, 1e-6, projected[2,:]) #avoid divided-by-0
    projected = projected[:2,:]/safe_z #(2,N)

    return projected, depths

def render_sample(nusc,sample_token,cam_name,out_path,
                  min_depth = 1.0, max_depth = 60.0):
    sample = nusc.get("sample",sample_token)
    cam_token = sample["data"][cam_name]
    cam_data = nusc.get("sample_data",cam_token)

    img_path = os.path.join(nusc.dataroot, cam_data["filename"])
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read the image:{img_path}")

    calib = nusc.get("calibrated_sensor",cam_data["calibrated_sensor_token"])
    pose = nusc.get("ego_pose",cam_data["ego_pose_token"])
    K = calib["camera_intrinsic"]

    n_drawn = 0
    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation",ann_token)

        corners = box_corners(ann["translation"],ann["size"], ann["rotation"])

        corners_cam = global_to_camera(corners,pose,calib)

        if np.any(corners_cam[2,:] < min_depth) or np.min(corners_cam[2,:]) > max_depth:
            continue


        pts, depths = camera_to_pixel(corners_cam,K)

        h, w = img.shape[:2]
        if (np.all(pts[0,:]<0) or np.all(pts[0,:]>w) or
             np.all(pts[1,:]<0) or np.all(pts[1,:]>h)):
            continue

        color = get_color(ann["category_name"])
        for i,j in BOX_EDGES:
            p1 = (int(pts[0,i]),int(pts[1,i]))
            p2 = (int(pts[0,j]),int(pts[1,j]))

            cv2.line(img,p1,p2,color,2,cv2.LINE_AA)
            cv2.line(img, (int(pts[0,0]), int(pts[1,0])), (int(pts[0,2]), int(pts[1,2])), color, 1)
            cv2.line(img, (int(pts[0,1]), int(pts[1,1])), (int(pts[0,3]), int(pts[1,3])), color, 1)

        label = ann["category_name"].split(".")[-1]
        dist = np.mean(depths)
        text = f"{label} {dist:.0f}m"
        tx,ty = int(np.min(pts[0,:])), int(np.min(pts[1,:])) - 6
        if dist <30:
            cv2.putText(img,text,(tx,max(ty,14)),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,color,1,cv2.LINE_AA)
        n_drawn += 1

    cv2.rectangle(img,(0,0),(330,30),(0,0,0),-1)
    cv2.putText(img,f"{cam_name}| drawn {n_drawn} boxes",(8,20),
                cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1,cv2.LINE_AA)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok = True)
    cv2.imwrite(out_path, img)
    print(f"{cam_name} draws {n_drawn} boxes->{out_path}")
    return n_drawn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", default="~/data/nuscenes")
    ap.add_argument("--version",default="v1.0-mini")
    ap.add_argument("--out", default="./out_proj")
    args = ap.parse_args()

    nusc = NuScenes(version=args.version,
                    dataroot=os.path.expanduser(args.dataroot),
                    verbose=False)

    scene = nusc.scene[0]
    sample_token = scene["first_sample_token"]
    cams = ["CAM_FRONT","CAM_FRONT_LEFT","CAM_FRONT_RIGHT",
            "CAM_BACK","CAM_BACK_LEFT","CAM_BACK_RIGHT"]
    total = 0
    for cam in cams:
        out = os.path.join(args.out,f"{cam}.jpg")
        total += render_sample(nusc,sample_token,cam,out)

    print(f"\n Totally drawed {total} boxes")
    print(f"Please open {args.out}/ to check")
    print(" √ box means correct translation") 

if __name__ == "__main__":
    main()   