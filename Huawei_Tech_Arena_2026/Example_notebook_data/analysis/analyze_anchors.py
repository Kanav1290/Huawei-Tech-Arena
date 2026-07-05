import numpy as np
import sys
import os

# Add the root directory to the python path so it can find the 'src' folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.dataset import Dataset

# Global anchor indices as defined in the README
ANCHORS = {
    'outer_helix': [0, 6, 22, 24],
    'concha_outline': [25, 33, 42, 46, 50, 54],
    'inner_helix': [55, 64, 74],
    'superior_antihelix': [75, 84]
}

CONTOURS = {
    'outer_helix': (0, 25),
    'concha_outline': (25, 55),
    'inner_helix': (55, 75),
    'superior_antihelix': (75, 85)
}

def analyze_anchor_patterns(dataset_path):
    # Load dataset
    dataset = Dataset(mesh_dir=f"{dataset_path}/mesh", landmarks_dir=f"{dataset_path}/landmarks")
    print(f"Loaded {len(dataset)} subjects. Analyzing ALL subjects (this might take a few seconds)...\n")

    segment_stds = []
    anomalies_found = 0

    # Iterate over ALL subjects
    for i in range(len(dataset)):
        subject_id = dataset.get_identifier(i)
        _, left_landmarks, right_landmarks = dataset[i]
        
        for ear_name, landmarks in [("Left Ear", left_landmarks), ("Right Ear", right_landmarks)]:
            for contour_name, (start, end) in CONTOURS.items():
                
                # Convert global anchor indices to local indices for the current contour slice
                local_anchors = [idx - start for idx in ANCHORS[contour_name]]
                contour_points = landmarks[start:end]
                
                for j in range(len(local_anchors) - 1):
                    idx1, idx2 = local_anchors[j], local_anchors[j+1]
                    segment = contour_points[idx1:idx2+1]
                    
                    # Compute Euclidean distance between consecutive points in this segment
                    diffs = np.linalg.norm(segment[1:] - segment[:-1], axis=1)
                    std_dist = np.std(diffs) # Standard deviation of distances
                    
                    segment_stds.append(std_dist)
                    
                    # ONLY print if there's a significant variance to keep the output readable
                    if std_dist > 1e-4:
                        print(f"[Subject {subject_id} - {ear_name} - {contour_name}] "
                              f"Anchors {ANCHORS[contour_name][j]}->{ANCHORS[contour_name][j+1]}: "
                              f"STD: {std_dist:.6f} <-- Variance detected!")
                        anomalies_found += 1

    print(f"--- Analysis Complete ---")
    print(f"Checked {len(segment_stds)} total segments across {len(dataset)} subjects.")
    print(f"Global Max STD across all tested segments: {np.max(segment_stds):.6f}")
    print(f"Total anomalies (STD > 1e-4) found: {anomalies_found}\n")
    
    if np.max(segment_stds) < 1e-3:
        print("Conclusion: The points between anchors are almost perfectly equally distributed across the ENTIRE dataset. We can safely interpolate them!")
    else:
        print("Conclusion: There is significant variance. We need to be careful with strict mathematical interpolation.")

if __name__ == "__main__":
    # Determine the correct path to the data folder depending on where the script is run from
    current_dir = os.path.basename(os.getcwd())
    data_path = "../data" if current_dir == "analysis" else "data"
    
    analyze_anchor_patterns(data_path)