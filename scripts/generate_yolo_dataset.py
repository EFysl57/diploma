import asyncio
import math
import os
import random
import numpy as np
import omni.kit.app
import omni.replicator.core as rep
import omni.usd
from PIL import Image
from pxr import Gf, Sdf, Semantics, Usd, UsdGeom, UsdLux


DATASET_ROOT = r"D:\diploma\scripts\dataset_yolo"
NUM_FRAMES = 800         
CAPTURE_EVERY_N_TICKS = 4 


OVERHEAD_CLASSES = {
    "robotics_engineer": 0,
    "electrician": 1,
    "tech_staff": 2,
    "warehouse_worker": 3,
    "agv": 4,
    "cargo_box": 5,
}


SIDE_CLASSES = {
    "agv": 0,
    "agv_plate": 1,
}


def set_semantic_label(prim, label: str) -> None:
    if not prim or not prim.IsValid():
        return
    sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
    sem.CreateSemanticTypeAttr().Set("class")
    sem.CreateSemanticDataAttr().Set(label)


def tag_scene_semantics(stage) -> None:
   
    char_map = {
        "Person_RoboticsEngineer": "robotics_engineer",
        "Person_Electrician": "electrician",
        "Person_TechStaff": "tech_staff",
        "Person_WarehouseWorker": "warehouse_worker",
    }

    for prim in stage.Traverse():
        path_str = str(prim.GetPath())
        name = prim.GetName()

       
        for char_node, sem_class in char_map.items():
            if path_str.endswith(f"/{char_node}"):
                set_semantic_label(prim, sem_class)

      
        if name.startswith("iw_hub_"):
            set_semantic_label(prim, "agv")
            for plate_name in ("NumberPlate_Left", "NumberPlate_Right"):
                plate_prim = stage.GetPrimAtPath(f"{path_str}/{plate_name}")
                if plate_prim.IsValid():
                    set_semantic_label(plate_prim, "agv_plate")

   
        if name in ("DroppedCargo_KLT", "cargo_box", "DroppedCargo_Prop", "cargo_base", "cargo_top"):
            set_semantic_label(prim, "cargo_box")


def setup_domain_randomization(stage):
    
    dome = stage.GetPrimAtPath("/World/Lights/WarehouseDomeLight")
    sun = stage.GetPrimAtPath("/World/Lights/WarehouseSunLight")

   
    if dome.IsValid():
        dome_light = UsdLux.DomeLight(dome)
        dome_light.GetIntensityAttr().Set(random.uniform(350.0, 1800.0))

        tint = random.choice([
            Gf.Vec3f(0.88, 0.94, 1.00),  
            Gf.Vec3f(1.00, 0.98, 0.94), 
            Gf.Vec3f(1.00, 0.88, 0.74),  
        ])
        dome_light.GetColorAttr().Set(tint)

   
    if sun.IsValid():
        sun_light = UsdLux.DistantLight(sun)
        sun_light.GetIntensityAttr().Set(random.uniform(400.0, 3400.0))
        sun_light.GetAngleAttr().Set(random.uniform(0.5, 8.0))  

        xf = UsdGeom.Xformable(sun)
        xf.ClearXformOpOrder()
        pitch = random.uniform(18.0, 72.0)   
        yaw = random.uniform(0.0, 360.0)    
        xf.AddRotateXYZOp().Set(Gf.Vec3f(pitch, 0.0, yaw))


def save_yolo_sample(rgb_data, bbox_data, id_to_labels, class_map, out_dir, sample_idx):
    img_dir = os.path.join(out_dir, "images")
    lbl_dir = os.path.join(out_dir, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    h, w = rgb_data.shape[:2]
    img_path = os.path.join(img_dir, f"frame_{sample_idx:05d}.jpg")
    lbl_path = os.path.join(lbl_dir, f"frame_{sample_idx:05d}.txt")

    Image.fromarray(rgb_data[:, :, :3]).save(img_path, quality=92)

    lines = []
    if bbox_data is not None and len(bbox_data) > 0:
        for row in bbox_data:
            sem_id = str(row["semanticId"])
            raw_label = id_to_labels.get(sem_id, {})
            class_name = raw_label.get("class", "") if isinstance(raw_label, dict) else str(raw_label)
            if class_name not in class_map:
                continue

            x_min, y_min, x_max, y_max = float(row["x_min"]), float(row["y_min"]), float(row["x_max"]), float(row["y_max"])
            x_min = max(0.0, min(float(w), x_min))
            x_max = max(0.0, min(float(w), x_max))
            y_min = max(0.0, min(float(h), y_min))
            y_max = max(0.0, min(float(h), y_max))

            bw = (x_max - x_min) / w
            bh = (y_max - y_min) / h
            if bw < 0.008 or bh < 0.008:
                continue

            xc = ((x_min + x_max) * 0.5) / w
            yc = ((y_min + y_max) * 0.5) / h
            cls_id = class_map[class_name]
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_data_yaml(out_dir: str, class_map: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    names_sorted = [k for k, _ in sorted(class_map.items(), key=lambda x: x[1])]
    yaml_text = (
        f"path: {out_dir.replace(chr(92), '/')}\n"
        f"train: images\n"
        f"val: images\n"
        f"nc: {len(names_sorted)}\n"
        f"names: {names_sorted}\n"
    )
    with open(os.path.join(out_dir, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_text)


async def record_dual_camera_dataset():
    stage = omni.usd.get_context().get_stage()
    if not stage:
        print("[DATASET ERROR] No active USD stage.")
        return

    tag_scene_semantics(stage)

    overhead_dir = os.path.join(DATASET_ROOT, "overhead_yolo")
    side_dir = os.path.join(DATASET_ROOT, "side_plate_yolo")
    write_data_yaml(overhead_dir, OVERHEAD_CLASSES)
    write_data_yaml(side_dir, SIDE_CLASSES)

    rp_overhead = rep.create.render_product("/World/SafetyCamera_Overhead", (1280, 960))
    rp_side = rep.create.render_product("/World/SafetyCamera_Side", (1280, 720))

    rgb_ov = rep.AnnotatorRegistry.get_annotator("rgb")
    bbox_ov = rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight")
    rgb_ov.attach([rp_overhead])
    bbox_ov.attach([rp_overhead])

    rgb_sd = rep.AnnotatorRegistry.get_annotator("rgb")
    bbox_sd = rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight")
    rgb_sd.attach([rp_side])
    bbox_sd.attach([rp_side])

    print(f"[DATASET] Recording {NUM_FRAMES} synchronized pairs -> {DATASET_ROOT}")

    saved = 0
    tick = 0
    while saved < NUM_FRAMES:
        await omni.kit.app.get_app().next_update_async()
        tick += 1
        if tick % CAPTURE_EVERY_N_TICKS != 0:
            continue

        if saved % 25 == 0:
            setup_domain_randomization(stage)

        ov_img = rgb_ov.get_data()
        ov_box = bbox_ov.get_data()
        sd_img = rgb_sd.get_data()
        sd_box = bbox_sd.get_data()

        if ov_img is not None and ov_img.size > 0:
            save_yolo_sample(
                ov_img,
                ov_box.get("data"),
                ov_box.get("info", {}).get("idToLabels", {}),
                OVERHEAD_CLASSES,
                overhead_dir,
                saved,
            )

        if sd_img is not None and sd_img.size > 0:
            save_yolo_sample(
                sd_img,
                sd_box.get("data"),
                sd_box.get("info", {}).get("idToLabels", {}),
                SIDE_CLASSES,
                side_dir,
                saved,
            )

        saved += 1
        if saved % 100 == 0:
            print(f"[DATASET] Saved {saved}/{NUM_FRAMES} frames...")

    rgb_ov.detach([rp_overhead])
    bbox_ov.detach([rp_overhead])
    rgb_sd.detach([rp_side])
    bbox_sd.detach([rp_side])
    dome = stage.GetPrimAtPath("/World/Lights/WarehouseDomeLight")
    sun = stage.GetPrimAtPath("/World/Lights/WarehouseSunLight")
    if dome.IsValid():
        dome_light = UsdLux.DomeLight(dome)
        dome_light.GetIntensityAttr().Set(1000.0)
        dome_light.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    if sun.IsValid():
        sun_light = UsdLux.DistantLight(sun)
        sun_light.GetIntensityAttr().Set(2200.0)
        sun_light.GetAngleAttr().Set(0.53)
        xf = UsdGeom.Xformable(sun)
        xf.ClearXformOpOrder()
        xf.AddRotateXYZOp().Set(Gf.Vec3f(35.0, 25.0, 0.0))
    print(f"[DATASET] Done! Ready for YOLOv8 training at {DATASET_ROOT}")


asyncio.ensure_future(record_dual_camera_dataset())