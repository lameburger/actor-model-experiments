"""
Download approximately 1 hour of front-angle excavator videos and joystick data
from the FlywheelAI/excavator-dataset on Hugging Face.
"""

import os
from huggingface_hub import hf_hub_download, list_repo_files

DATASET_ID = "FlywheelAI/excavator-dataset"
OUTPUT_DIR = "excavator_data"
TARGET_DURATION_SECONDS = 3600  # 1 hour


def get_session_folders(files):
    """Extract unique session folder names from file list."""
    sessions = set()
    for f in files:
        parts = f.split("/")
        if len(parts) >= 2 and parts[0].isdigit():
            sessions.add(parts[0])
    return sorted(sessions)


def download_session(session_folder, output_dir):
    """Download front angle video (D01) and joystick data (D05) for a session."""
    session_output = os.path.join(output_dir, session_folder)
    os.makedirs(session_output, exist_ok=True)
    
    # Front angle video file pattern: D01_YYYYMMDDHHMMSS.mp4
    front_video = f"{session_folder}/D01_{session_folder}.mp4"
    # Joystick data file pattern: D05_YYYYMMDDHHMMSS.csv
    joystick_data = f"{session_folder}/D05_{session_folder}.csv"
    
    downloaded_files = []
    
    try:
        # Download front angle video
        print(f"  Downloading front video: D01_{session_folder}.mp4")
        video_path = hf_hub_download(
            repo_id=DATASET_ID,
            filename=front_video,
            repo_type="dataset",
            local_dir=output_dir,
        )
        downloaded_files.append(video_path)
        
        # Download joystick data
        print(f"  Downloading joystick data: D05_{session_folder}.csv")
        csv_path = hf_hub_download(
            repo_id=DATASET_ID,
            filename=joystick_data,
            repo_type="dataset",
            local_dir=output_dir,
        )
        downloaded_files.append(csv_path)
        
        return True, downloaded_files
        
    except Exception as e:
        print(f"  Error downloading session {session_folder}: {e}")
        return False, []


def get_video_duration_from_csv(csv_path):
    """Estimate video duration from joystick CSV timestamps."""
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        if 'timestamp' in df.columns:
            # Parse timestamps and get duration
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            duration = (df['timestamp'].max() - df['timestamp'].min()).total_seconds()
            return duration
    except Exception as e:
        print(f"  Could not parse duration from CSV: {e}")
    
    # Default estimate: ~3.5 minutes per session (based on dataset avg)
    return 210  


def main():
    print(f"FlywheelAI Excavator Dataset Downloader")
    print(f"Target: ~{TARGET_DURATION_SECONDS // 60} minutes of front-angle video + joystick data")
    print(f"Output directory: {OUTPUT_DIR}")
    print("-" * 50)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # List all files in the dataset
    print("Fetching file list from Hugging Face...")
    try:
        all_files = list_repo_files(DATASET_ID, repo_type="dataset")
    except Exception as e:
        print(f"Error fetching file list: {e}")
        print("\nMake sure you have huggingface_hub installed:")
        print("  pip install huggingface_hub pandas")
        return
    
    # Get session folders
    sessions = get_session_folders(all_files)
    print(f"Found {len(sessions)} sessions in dataset")
    print("-" * 50)
    
    # Download sessions until we reach target duration
    total_duration = 0
    sessions_downloaded = 0
    
    for session in sessions:
        if total_duration >= TARGET_DURATION_SECONDS:
            break
            
        print(f"\nSession {sessions_downloaded + 1}: {session}")
        success, files = download_session(session, OUTPUT_DIR)
        
        if success:
            sessions_downloaded += 1
            
            # Try to get actual duration from CSV
            csv_files = [f for f in files if f.endswith('.csv')]
            if csv_files:
                duration = get_video_duration_from_csv(csv_files[0])
            else:
                duration = 210  # Default ~3.5 min
                
            total_duration += duration
            print(f"  Duration: {duration:.1f}s | Total: {total_duration/60:.1f} min")
    
    print("\n" + "=" * 50)
    print(f"Download complete!")
    print(f"Sessions downloaded: {sessions_downloaded}")
    print(f"Total duration: {total_duration/60:.1f} minutes")
    print(f"Data saved to: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
