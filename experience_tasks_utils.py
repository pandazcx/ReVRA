import os, json, h5py, numpy as np, torch, torch.nn.functional as F

class VLMExperienceDB:
    def __init__(self, db_dir="experience", target_m=512):
        self.db_dir = db_dir
        self.h5_path = os.path.join(db_dir, "embeddings.h5")
        self.json_path = os.path.join(db_dir, "metadata.json")
        self.target_m = target_m
        self.tasks = ["noise","motion_blur","compression_artifacts","low_resolution","no degradation"]
        self.vecs, self.meta = [], {task:0 for task in self.tasks}
        os.makedirs(db_dir, exist_ok=True)
        
        if os.path.exists(self.h5_path) and os.path.exists(self.json_path):
            print("Loading existing experience database...")
            with h5py.File(self.h5_path, 'r') as f: 
                self.vecs = f['vec'][:].tolist()
            with open(self.json_path, 'r', encoding='utf-8') as f: self.meta = json.load(f)
        else:
            self._save() 

    def _proc(self, t: torch.Tensor) -> np.ndarray:
        t = torch.mean(t, dim=0)
        t = F.interpolate(t.float().unsqueeze(0).unsqueeze(0), size=self.target_m, mode='linear', align_corners=False).squeeze(0).squeeze(0)
        return t.cpu().numpy()

    def _save(self):
        arr = np.array(self.vecs, dtype=np.float32) if self.vecs else np.empty((0, self.target_m), dtype=np.float32)
        with h5py.File(self.h5_path, 'w') as f: f.create_dataset('vec', data=arr, compression='gzip')
        with open(self.json_path, 'w', encoding='utf-8') as f: json.dump(self.meta, f)

    def add(self, tensor: torch.Tensor, task: str):
        index = self.tasks.index(task)
        cluster_embedding = np.array(self.vecs[index])
        add_embedding = self._proc(tensor)
        add_embedding = add_embedding / np.maximum(np.linalg.norm(add_embedding), 1e-8)
        cluster_embedding = (cluster_embedding * self.meta[task] + add_embedding) / (self.meta[task] + 1)
        self.meta[task] += 1
        self.vecs[index] = cluster_embedding.tolist()
        self._save()

    def query(self, tensor: torch.Tensor) -> list[dict]:
        if not self.vecs: return []
        q = self._proc(tensor)
        q = q / np.maximum(np.linalg.norm(q), 1e-8)
        norms = np.maximum(np.linalg.norm(np.array(self.vecs), axis=1, keepdims=True), 1e-8)
        V = np.array(self.vecs) / norms  # Shape: (4, D)
        similarities = np.dot(V, q)
        sorted_indices = np.argsort(similarities)[::-1]
        result = []
        for idx in sorted_indices:
            result.append(self.tasks[int(idx)])
        return result
