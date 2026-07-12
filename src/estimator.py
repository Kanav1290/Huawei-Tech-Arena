import torch
import trimesh
import numpy as np
from model import PinnaLandmarkNet  # Import your brother's model
from preprocess import load_mesh, normalise, random_sample # Re-use his preprocessing

class LandmarkExtractor:
    def __init__(self, model_path="checkpoints/best_model.pt"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load the trained model
        ckpt = torch.load(model_path, map_location=self.device)
        self.model = PinnaLandmarkNet(n_sample=4096).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    def extract(self, mesh: trimesh.Trimesh) -> Tuple[np.ndarray, np.ndarray]:
        # 1. Preprocess: Match the brother's training input
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        # Assuming you store the curvature logic in preprocess.py
        from preprocess import compute_curvature
        curvatures = compute_curvature(verts)
        
        points_7 = np.concatenate([verts, normals, curvatures.reshape(-1, 1)], axis=1)
        
        # 2. Normalize and sample (4096 is the brother's n_sample)
        sampled = random_sample(points_7, 4096)
        sampled, _, centroid, scale = normalise(sampled, np.zeros((85, 3)))
        
        # 3. Predict
        with torch.no_grad():
            input_tensor = torch.tensor(sampled).unsqueeze(0).to(self.device)
            pred_dict, _ = self.model(input_tensor)
        
        # 4. Denormalize
        # Assuming pred_dict contains the left/right logic
        left_pred = pred_dict['left'].squeeze(0).cpu().numpy() * scale + centroid
        right_pred = pred_dict['right'].squeeze(0).cpu().numpy() * scale + centroid
        
        return left_pred, right_pred