import os
import shutil
import sys



# --- End Configuration ---


def sample_frames():
    """
    Samples a specified number of frames systematically from a source
    folder and copies them to a destination folder.
    """
    print("Script started...")
    # Set these to your local paths.
    # SOURCE_FOLDER: path to the folder of frames for a given video, e.g. scenes100/images/003/jpegs
    # DEST_FOLDER:   path where sampled frames will be saved
    SOURCE_FOLDER = "/path/to/scenes100/images/003/jpegs"
    DEST_FOLDER   = "/path/to/output/sampled_frames_003"

    # This is 'X': the number of frames you want to sample
    NUM_FRAMES_TO_SAMPLE =1000

    # --- 2. VALIDATE PATHS ---
    if not os.path.isdir(SOURCE_FOLDER):
        print(f"Error: Source folder not found.")
        print(f"Please check this path: {SOURCE_FOLDER}")
        sys.exit(1)  # Exit the script

    # --- 3. CREATE DESTINATION FOLDER ---
    if not os.path.exists(DEST_FOLDER):
        try:
            os.makedirs(DEST_FOLDER)
            print(f"Created destination folder: {DEST_FOLDER}")
        except OSError as e:
            print(f"Error: Could not create destination folder. {e}")
            sys.exit(1)

    # --- 4. GET AND FILTER FRAME FILES ---
    print(f"Scanning source folder: {SOURCE_FOLDER}")
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
    
    all_files = []
    for f in os.listdir(SOURCE_FOLDER):
        # Check if it's a file and has a valid image extension
        if os.path.isfile(os.path.join(SOURCE_FOLDER, f)) and f.lower().endswith(valid_extensions):
            all_files.append(f)

    # --- 5. SORT FILES (CRITICAL) ---
    # This ensures "frame_10.png" comes after "frame_9.png"
    # It sorts alphabetically/numerically by name.
    all_files.sort()
    
    total_frames = len(all_files)
    
    if total_frames == 0:
        print(f"Error: No image files (png, jpg, etc.) found in {SOURCE_FOLDER}")
        sys.exit(1)
        
    print(f"Found {total_frames} total frames.")

    # --- 6. VALIDATE SAMPLE NUMBER ---
    if NUM_FRAMES_TO_SAMPLE <= 0:
        print(f"Error: Number of frames to sample must be greater than 0.")
        sys.exit(1)

    if NUM_FRAMES_TO_SAMPLE > total_frames:
        print(f"Warning: You want to sample {NUM_FRAMES_TO_SAMPLE} frames, but only {total_frames} are available.")
        print("Will copy all available frames instead.")
        NUM_FRAMES_TO_SAMPLE = total_frames

    # --- 7. CALCULATE SAMPLING STEP ---
    # This logic selects frames evenly.
    # We use max(1, ...) to avoid a 'step' of 0 if sampling all frames
    step = max(1, total_frames // NUM_FRAMES_TO_SAMPLE)
    
    print(f"Sampling {NUM_FRAMES_TO_SAMPLE} frames (approximately every {step}th frame).")

    # --- 8. PERFORM SAMPLING AND COPY ---
    copied_count = 0
    indices_to_copy = range(0, total_frames, step)

    for i in indices_to_copy:
        # Stop if we've already copied the number of frames requested
        # This handles cases where rounding might add one extra frame
        if copied_count >= NUM_FRAMES_TO_SAMPLE:
            break
            
        filename = all_files[i]
        
        source_path = os.path.join(SOURCE_FOLDER, filename)
        dest_path = os.path.join(DEST_FOLDER, filename)
        
        try:
            # shutil.copy2 preserves metadata like creation time
            shutil.copy2(source_path, dest_path)
            copied_count += 1
        except Exception as e:
            print(f"Warning: Could not copy {filename}. Error: {e}")

    print(f"\n--- Done ---")
    print(f"Successfully copied {copied_count} frames to:")
    print(f"{DEST_FOLDER}")

# This makes the script runnable
if __name__ == "__main__":
    sample_frames()
