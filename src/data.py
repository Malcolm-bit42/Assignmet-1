import random
import numpy as np
import torch

def iter_documents(path, special_token, chunk_size=8 * 1024 * 1024):
   
    buffer = ""
    with open(path, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            buffer += chunk
            # split() keeps everything except the last piece as complete
            # documents; the last piece might be a document that continues
            # into the next chunk, so it stays in the buffer.
            parts = buffer.split(special_token)
            buffer = parts.pop()
            for doc in parts:
                if doc.strip():
                    yield doc

    if buffer.strip():
        yield buffer
 
 
def reservoir_sample(iterator, k, seed):

    rng = random.Random(seed)
    reservoir = []
    for i, item in enumerate(iterator):
        if i < k:
            reservoir.append(item)
        else:
            j = rng.randint(0, i)
            if j < k:
                reservoir[j] = item
    return reservoir
 
 

class MemmapDataset:
    """Wraps a flat uint16 token array on disk via np.memmap."""
    
    def __init__(self, path: str, context_length: int):
        self.path = path
        self.context_length = context_length
        data = np.memmap(path, dtype=np.uint16, mode="r")
        self._length = len(data) - self.context_length - 1
        del data
    
    def __len__(self):
        return self._length
    
    def sample_batch(self, batch_size: int, rng: np.random.Generator):
        data = np.memmap(self.path, dtype=np.uint16, mode="r")
        ix = rng.integers(0, len(self), size=batch_size)
        x = np.stack([data[i:i + self.context_length].astype(np.int64) for i in ix])
        y = np.stack([data[i + 1:i + 1 + self.context_length].astype(np.int64) for i in ix])
        return torch.from_numpy(x), torch.from_numpy(y)

class Prefetcher:
    """Loads the next batch on a background CUDA stream."""
    
    def __init__(self, dataset: MemmapDataset, batch_size: int, device: str, seed: int):
        self.dataset = dataset
        self.batch_size = batch_size
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.stream = torch.cuda.Stream() if device == "cuda" else None
        self._preload()
    
    def _preload(self):
        x, y = self.dataset.sample_batch(self.batch_size, self.rng)
        if self.device == "cuda":
            x = x.pin_memory()
            y = y.pin_memory()
            with torch.cuda.stream(self.stream):
                self.next_x = x.to(self.device, non_blocking=True)
                self.next_y = y.to(self.device, non_blocking=True)
        else:
            self.next_x = x.to(self.device)
            self.next_y = y.to(self.device)
    
    def next(self):
        if self.device == "cuda":
            torch.cuda.current_stream().wait_stream(self.stream) # type: ignore
        x, y = self.next_x, self.next_y
        self._preload()
        return x, y
    
    def state_dict(self):
        return {
            "rng_state": self.rng.bit_generator.state,
            "next_x": self.next_x.cpu(),
            "next_y": self.next_y.cpu()
        }
    
    def load_state_dict(self, state):
        self.rng.bit_generator.state = state["rng_state"]
        self.next_x = state["next_x"].to(self.device)
        self.next_y = state["next_y"].to(self.device)