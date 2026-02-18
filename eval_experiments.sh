#!/bin/bash

# --- Configuration ---

# Path to your Python evaluation script
PYTHON_SCRIPT="eval_100scenes_masked.py"

# Base path for the scenes100 dataset
SCENES100_PATH="/path/to/scenes100"

# Base path where checkpoints are stored
# This script assumes the following structure based on your example:
# /.../scenes100_${video_id}fullRun/${model_type}/checkpoint_best_total.pth
CHECKPOINT_BASE_DIR="/path/to/checkpoints"

# Base path for all evaluation outputs (your "nice out_putdirr")
# Results will be sorted into subfolders like: evaluation_results/fusion/nano/
OUTPUT_BASE_DIR="evaluation_NOFILTER_v3_new_ENSEMBLE_FINAL"



VIDEO_IDS=("001" "003"
"005" "006" "007" "008" "009" "011" "012" "013" "014" "015" 
  "016" "017" "019" "020" "023" "025" "027" "034" "036" "039" "040" "043" 
  "044" "046" "048" "049" "050" "051" "053" "054" "055" "056" "058" "059" 
  "060" "066" "067" "068" "069" "070" "071" "073" "074" "075" "076" "077" 
  "080" "085" "086" "087" "088" "090" "091" "092" "093" "094" "095" "098" 
  "099" "105" "108" "110" "112" "114" "115" "116" "117" "118" "125" "127" 

  "128" "129" "130" "131" "132" "135" "136" "141" "146" "148" "149" "150" 
  "152" "154" "156" "158" "159" "160" "161" "164" "167" "169" "170" "171" 
  "172" "175" "178" "179"
)

# --- Main Loop ---

echo "Starting evaluation run..."
echo "====================================================="

# Loop over model types: 'fusion' and 'no_fusion'
for model_type in "fusion" "no_fusion"; do

    # Loop over scales: 'nano' and 'medium'
    for scale in "nano" "medium"; do

        echo
        echo "Processing: Model = $model_type, Scale = $scale"
        echo "-----------------------------------------------------"

        # Set the --fusion and --include_background flags based on model_type
        # The Python script's help text implies --include_background is needed for fusion
        fusion_flag=""
        background_flag=""
        if [ "$model_type" == "fusion" ]; then
            fusion_flag="--fusion"
            background_flag="--include_background"
        fi

        

        # Define the output directory for this combination
        # The python script will create subdirs for each video_id inside this
        output_dir="${OUTPUT_BASE_DIR}/${model_type}/${scale}_0"
        
        # Create the base output directory
        mkdir -p "$output_dir"
        echo "Output directory: $output_dir"

        # Loop over all video IDs
        for video_id in "${VIDEO_IDS[@]}"; do
        
            echo "  --- Starting Video ID: $video_id ---"

            if [ "$scale" == "medium" ]; then
                checkpoint_path="${CHECKPOINT_BASE_DIR}/${video_id}fullRUN/${model_type}_res640_frzTrue/checkpoint.pth"
            else
                checkpoint_path="${CHECKPOINT_BASE_DIR}/${video_id}fullRUN/${scale}_${model_type}_res640_frzTrue/checkpoint.pth"
            fi
            # Check if the checkpoint file actually exists before running
            if [ ! -f "$checkpoint_path" ]; then
                echo "  WARNING: Checkpoint not found, skipping."
                echo "    Expected at: $checkpoint_path"
                continue # Skip to the next video_id
            fi

            # Run the Python script with all arguments
            python "$PYTHON_SCRIPT" \
                --scenes100_path "$SCENES100_PATH" \
                --video_id "$video_id" \
                --checkpoint "$checkpoint_path" \
                --scale "$scale" \
                --output_dir "$output_dir" \
                ${fusion_flag} \
                ${background_flag} \
                --conf_thres 0.0 \
                --batch_size 4 \
                --num_workers 0 \
                --device "cuda" \
                --save_viz --viz_dir "./ENSEMBLE_WINTER_NEW_test_viz"

            echo "  --- Finished Video ID: $video_id ---"
            
        done # end video_id loop

    done # end scale loop

done # end model_type loop

echo "====================================================="
echo "All evaluations complete."
echo "Results saved in: $OUTPUT_BASE_DIR"
echo "====================================================="