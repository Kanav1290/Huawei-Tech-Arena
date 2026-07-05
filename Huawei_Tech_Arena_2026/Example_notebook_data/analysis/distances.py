import numpy as np

def parse_coordinates(coord_str):
    """
    Parses the string '[-0.75018139 74.57184769 31.7642007 ]' 
    into a numpy array of floats.
    """
    # Remove the brackets
    clean_str = coord_str.replace('[', '').replace(']', '').strip()
    # Split by any amount of whitespace and convert to floats
    coords = [float(x) for x in clean_str.split()]
    return np.array(coords)

def analyze_landmarks(csv_filepath):
    # 1. Load the data
    points = {}
    with open(csv_filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            # Split into index and the coordinate string
            parts = line.split(',', 1)
            idx = int(parts[0])
            coords = parse_coordinates(parts[1])
            points[idx] = coords

    # 2. Define the contours and anchor points based on the README
    contours = {
        "Outer helix": [0, 6, 22, 24],
        "Concha outline": [25, 33, 42, 46, 50, 54],
        "Inner helix": [55, 64, 74],
        "Superior Antihelix": [75, 84]
    }

    # 3. Calculate and verify distances between anchor segments
    for contour_name, anchors in contours.items():
        print(f"\n{'='*40}")
        print(f"CONTOUR: {contour_name}")
        print(f"{'='*40}")
        
        for i in range(len(anchors) - 1):
            start_idx = anchors[i]
            end_idx = anchors[i+1]
            
            print(f"\n  Segment: Landmarks {start_idx} to {end_idx}")
            
            distances = []
            # Calculate distance between consecutive points in this segment
            for j in range(start_idx, end_idx):
                if j in points and (j+1) in points:
                    p1 = points[j]
                    p2 = points[j+1]
                    dist = np.linalg.norm(p2 - p1)
                    distances.append(dist)
                else:
                    print(f"    Warning: Missing data for point {j} or {j+1}")
            
            # Print the statistics for this segment
            if distances:
                mean_d = np.mean(distances)
                min_d = np.min(distances)
                max_d = np.max(distances)
                variance = max_d - min_d
                
                print(f"    -> Average distance: {mean_d:.6f}")
                print(f"    -> Min distance:     {min_d:.6f}")
                print(f"    -> Max distance:     {max_d:.6f}")
                print(f"    -> Max Variance:     {variance:.6f} (Difference between min and max)")
                
                # If variance is very small, they are evenly distributed
                if variance < 0.1:
                    print("    -> Conclusion:       Points are equally distributed.")
                else:
                    print("    -> Conclusion:       Noticeable variation in spacing.")

# --- How to run it ---
# Save this script as 'check_distances.py'
# Make sure your csv is named 'landmarks.csv' and is in the same folder
if __name__ == "__main__":
    csv_filename = "/home/guptaarnav_006/Huawei-Tech-Arena/Huawei_Tech_Arena_2026/Example_notebook_data/data/landmarks/P0001_left_ear_landmarks.csv" # Change this to your actual file name
    
    try:
        analyze_landmarks(csv_filename)
    except FileNotFoundError:
        print(f"Error: Could not find the file '{csv_filename}'. Please check the file path.")