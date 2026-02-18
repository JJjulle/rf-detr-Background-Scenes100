# train.py
from rfdetr import RFDETRBase, RFDETRMedium, RFDETRNano
import torch.multiprocessing as mp
import copy

# All 100 Scenes100 video IDs
# videos = ['001', '003', '005', '006', '007', '008', '009', '011', '012', '013',
#           '014', '015', '016', '017', '019', '020', '023', '025', '027', '034',
#           '036', '039', '040', '043', '044', '046', '048', '049', '050', '051',
#           '053', '054', '055', '056', '058', '059', '060', '066', '067', '068',
#           '069', '070', '071', '073', '074', '075', '076', '077', '080', '085',
#           '086', '087', '088', '090', '091', '092', '093', '094', '095', '098',
#           '099', '105', '108', '110', '112', '114', '115', '116', '117', '118',
#           '125', '127', '128', '129', '130', '131', '132', '135', '136', '141',
#           '146', '148', '149', '150', '152', '154', '156', '158', '159', '160',
#           '161', '164', '167', '169', '170', '171', '172', '175', '178', '179']
videos = ['001']

fusion_run = True
normal_run = False

train_config = {
    "batch_size":4,
    "epochs": 1,
    "resolution": 640,  
    "run_test": False,
    "device": "cuda",
    "grad_accum_steps": 3,
    "mini_epochs": 90,
    "tensorboard": True,
    "class_names": ['Person', 'Vehicle', 'None'],
    "num_classes": 3,
    "warmup_epochs": 0,
    "lr_drop": 100,
    "lr_scheduler": "constant",
    "lr": 0.0001,
    "freeze_backbone": True, 
    "box_loss_type": "siou"
}

# --- New parameters for your experiments ---
resolutions = [640]
freeze_options = [True]  # True = Freeze backbone, False = Don't freeze
# ---
nano_run = True
medium_run = False  


def main():
    for vid in videos:
        # --- Add new loops for resolution and freeze state ---
        for res in resolutions:
            for frz in freeze_options:
                current_config = copy.deepcopy(train_config)
                current_config["resolution"] = res
                current_config["freeze_backbone"] = frz

                run_suffix = f"_res{res}_frz{frz}"
                
                print(f"\n--- Starting Runs for Vid: {vid} [Res: {res}, Freeze: {frz}] ---")

                # 3. Use the current_config and run_suffix in your training calls
                for x in range(2):
                    # --- Path configuration ---
                    # Update these paths to match your local dataset layout.
                    # See README for how to obtain the Scenes100 data.
                    SCENES100_PATH = "/path/to/scenes100"           # root of scenes100 dataset
                    LABELS_PATH    = "/path/to/labels"               # folder with COCO-format annotation .json.gz files
                    OUTPUT_ROOT    = "/path/to/output"               # where training runs are written

                    if (x == 0 and fusion_run):
                        current_config['epochs'] = 2
                        if medium_run:
                            trainer = RFDETRMedium(fusion=True)
                            trainer.train(
                                dataset_file="scenes100",
                                scenes100_path=SCENES100_PATH,
                                video_id=vid,
                                fusion=True,
                                ann_file=LABELS_PATH + "/" + vid + "_detect_rf-detr-medium_normal_COCO.json.gz",
                                ann_file_valid=SCENES100_PATH + "/annotation/" + vid + "/annotations.json",
                                output_dir=OUTPUT_ROOT + "/" + vid + "/fusion" + run_suffix,
                                **current_config
                            )
                        if nano_run:
                            trainer = RFDETRNano(fusion=True)
                            current_config['epochs'] = 2
                            trainer.train(
                                dataset_file="scenes100",
                                video_id=vid,
                                fusion=True,
                                scenes100_path=SCENES100_PATH,
                                ann_file=LABELS_PATH + "/" + vid + "_detect_rf-detr-nano_normal_COCO.json.gz",
                                ann_file_valid=SCENES100_PATH + "/annotation/" + vid + "/annotations.json",
                                output_dir=OUTPUT_ROOT + "/" + vid + "/nano_fusion" + run_suffix,
                                **current_config
                            )

                    elif (x == 1 and normal_run):
                        current_config['epochs'] = 2
                        if medium_run:
                            trainer = RFDETRMedium()
                            trainer.train(
                                dataset_file="scenes100",
                                scenes100_path=SCENES100_PATH,
                                video_id=vid,
                                ann_file=LABELS_PATH + "/" + vid + "_detect_rf-detr-medium_normal_COCO.json.gz",
                                ann_file_valid=SCENES100_PATH + "/annotation/" + vid + "/annotations.json",
                                output_dir=OUTPUT_ROOT + "/" + vid + "/no_fusion" + run_suffix,
                                **current_config
                            )
                        if nano_run:
                            trainer = RFDETRNano()
                            current_config['epochs'] = 2
                            trainer.train(
                                dataset_file="scenes100",
                                scenes100_path=SCENES100_PATH,
                                video_id=vid,
                                ann_file=LABELS_PATH + "/" + vid + "_annotations.json",
                                ann_file_valid=SCENES100_PATH + "/annotation/" + vid + "/annotations.json",
                                output_dir=OUTPUT_ROOT + "/" + vid + "/nano_no_fusion" + run_suffix,
                                **current_config
                            )


if __name__ == "__main__":
    # make spawn explicit; safe to call on macOS
    mp.set_start_method("spawn", force=True)
    main()