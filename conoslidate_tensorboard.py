import os
import glob
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tqdm import tqdm
from collections import defaultdict

# --- CONFIGURATION ---
# Update BASE_PATH to the root folder containing your training run subfolders.
BASE_PATH = "/path/to/runs"
OUTPUT_FILE = "rf_detr_consolidated_smart.csv"
MISSING_FILE = "rf_detr_missing_report.csv"
METRIC_FILTER = "Mid/EMA/AP50_90"

RF_FOLDERS = [
    os.path.join(BASE_PATH, "EmsembleV3_RF"),
    os.path.join(BASE_PATH, "BaselineV3_RF"),
    os.path.join(BASE_PATH, "SAHIV3RUNS"),
    os.path.join(BASE_PATH, "SAM3_FULLRUN")
]

def get_file_stats(file_path):
    """
    Returns (has_metric, max_step, event_accumulator)
    """
    try:
        ea = EventAccumulator(file_path, size_guidance={'scalars': 0})
        ea.Reload()
        tags = ea.Tags()['scalars']
        
        matches = [t for t in tags if METRIC_FILTER in t]
        
        if matches:
            events = ea.Scalars(matches[0])
            max_step = events[-1].step if events else 0
            return (True, max_step, ea)
        else:
            # Fallback for stats only
            max_step = 0
            for t in tags:
                evs = ea.Scalars(t)
                if evs:
                    max_step = max(max_step, evs[-1].step)
            return (False, max_step, ea)
    except Exception:
        return (False, 0, None)

def main():
    folder_map = defaultdict(list)
    all_records = []
    
    # Trackers for the report
    found_experiments = [] 
    successful_experiments = set()

    # 1. Group files
    print("🔍 Scanning folders...")
    for root_dir in RF_FOLDERS:
        files = glob.glob(os.path.join(root_dir, "**", "*tfevents*"), recursive=True)
        for f in files:
            parent = os.path.dirname(f)
            folder_map[parent].append(f)

    print(f"   Found {len(folder_map)} unique experiment folders.")
    print("   Processing...")

    # 2. Process each folder
    for folder, files in tqdm(folder_map.items()):
        
        # --- PATH PARSING ---
        path_parts = folder.split(os.sep)
        run_id_folder = path_parts[-1]
        scene         = path_parts[-2]
        data_source   = path_parts[-3]
        
        unique_key = f"{data_source}_{scene}_{run_id_folder}"
        
        # Add to "Found" list
        found_experiments.append({
            "Unique_Key": unique_key,
            "Data_Source": data_source,
            "Scene": scene,
            "Strategy": run_id_folder,
            "Folder_Path": folder
        })

        best_file = None
        best_stats = (-1, -1)
        best_ea = None
        
        # Find best file
        for f in files:
            has_metric, max_step, ea = get_file_stats(f)
            current_stats = (int(has_metric), max_step)
            
            if current_stats > best_stats:
                best_stats = current_stats
                best_file = f
                best_ea = ea

        # Extract data IF valid
        if best_ea:
            tags = best_ea.Tags()['scalars']
            relevant_tags = [t for t in tags if METRIC_FILTER in t]
            
            if relevant_tags:
                # MARK AS SUCCESSFUL
                successful_experiments.add(unique_key)
                
                for tag in relevant_tags:
                    events = best_ea.Scalars(tag)
                    for e in events:
                        all_records.append({
                            "Data_Source": data_source,
                            "Scene": scene,
                            "Strategy": run_id_folder,
                            "Tag": tag,
                            "Step": e.step,
                            "Value": e.value,
                            "Unique_Key": unique_key
                        })

    # 3. Save Data
    if all_records:
        print(f"💾 Saving {len(all_records)} rows to {OUTPUT_FILE}...")
        df = pd.DataFrame(all_records)
        df.to_csv(OUTPUT_FILE, index=False)
    
    # 4. GENERATE MISSING REPORT
    print("\n" + "="*40)
    print("📊 REPORT")
    
    df_found = pd.DataFrame(found_experiments)
    
    # Filter for keys that are NOT in the success set
    df_missing = df_found[~df_found['Unique_Key'].isin(successful_experiments)].copy()
    
    print(f"   Total Folders: {len(df_found)}")
    print(f"   Successful:    {len(successful_experiments)}")
    print(f"   MISSING:       {len(df_missing)}")
    
    if not df_missing.empty:
        print(f"\n⚠️  Saving list of {len(df_missing)} missing experiments to: {MISSING_FILE}")
        df_missing.to_csv(MISSING_FILE, index=False)
        
        print("\n🔍 PREVIEW OF MISSING EXPERIMENTS (First 10):")
        print(df_missing[['Data_Source', 'Scene', 'Strategy']].head(10).to_string(index=False))
        
        # Quick diagnostic: Are they all from one Data Source?
        print("\n🔍 Missing Breakdown by Data Source:")
        print(df_missing['Data_Source'].value_counts())
    else:
        print("\n✅ All experiments processed successfully!")
        
    print("="*40)

if __name__ == "__main__":
    main()