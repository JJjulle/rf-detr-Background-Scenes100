#!/bin/bash

# --- CONFIGURATION ---
# Set TARGET_DIR to the folder containing your per-video evaluation subdirectories.
# Example: TARGET_DIR="/path/to/evaluations/no_fusion/medium_0"
TARGET_DIR="/path/to/evaluations"
# ---------------------

# Your list of 100 Scene IDs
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

# Initialize counters
found_count=0
missing_count=0
missing_ids=()

echo "------------------------------------------------"
echo "Checking for evaluation folders in: $TARGET_DIR"
echo "------------------------------------------------"

# Loop through the IDs
for id in "${VIDEO_IDS[@]}"; do
  # Check if directory exists
  if [ -d "$TARGET_DIR/$id" ]; then
    ((found_count++))
  else
    ((missing_count++))
    missing_ids+=("$id")
  fi
done

# Output Results
if [ $missing_count -eq 0 ]; then
  echo "✅ SUCCESS: All 100 evaluations are present!"
else
  echo "⚠️  INCOMPLETE: Found $found_count/100."
  echo "❌ Missing $missing_count folders:"
  echo "------------------------------------------------"
  # Print missing IDs clearly
  for missing in "${missing_ids[@]}"; do
    echo " - $missing"
  done
  echo "------------------------------------------------"
fi