# Phase 2: GNN Flaw Detector & Label Mapping

## Context

You are an expert AI Researcher and PyTorch ML Engineer. We have extracted Code Property Graphs (CPGs) from Python repositories and saved them as PyTorch Geometric `Data` objects (`.pt` files) in `data/processed/`.
We also have CSV files in `data/labels/` from the PySmell dataset indicating which lines of code contain architectural code smells (like Long Method or God Class). Your task is to map these labels to our graph nodes, embed the node text, and train a Graph Neural Network (GNN) strictly within an 8GB VRAM limit.

## Tasks to Implement (All files go in `src/gnn/`)

1. **Dataset Label Mapper (`label_mapper.py`)**
* Read the PySmell CSV files from `data/labels/`.
* Load the PyG `.pt` files from `data/processed/`.
* Map the line numbers from the CSV to the `LINE_NUMBER` attribute of the PyG nodes.
* Create a binary mask tensor `y` (1 for smelly node, 0 for clean) and attach a `train_mask` and `val_mask` to the PyG `Data` object. Save the updated objects.


2. **Feature Embedding Layer (`embedder.py`)**
* The nodes currently have raw text features in the `CODE` attribute.
* Write an embedding function using a lightweight `scikit-learn` TF-IDF vectorizer (or a very small pre-trained sentence transformer if VRAM allows) to convert the `CODE` strings into fixed-size float tensors (e.g., 128 dimensions). Apply this to all nodes in the PyG dataset.


3. **GNN Model Definition (`gnn_model.py`)**
* Build a Graph Neural Network using PyTorch Geometric.
* Implement a Graph Isomorphism Network (GIN) or a Graph Attention Network (GATv2) architecture with 2 to 3 layers.
* The final layer should output a node-level binary classification (Smell vs. No Smell).


4. **VRAM-Optimized Training Loop (`train.py`)**
* Write the PyTorch training loop using Binary Cross Entropy (`BCEWithLogitsLoss`) and the Adam optimizer.
* **CRITICAL HARDWARE CONSTRAINT:** The deployment machine has an RTX 5060 with exactly **8GB VRAM**.
* You MUST implement gradient accumulation, use small batch sizes via PyG's `DataLoader`, and ensure `torch.cuda.empty_cache()` is called frequently to prevent OOM (Out of Memory) crashes.
* Save the best model weights to `src/gnn/weights/best_model.pth`.



## Output Requirements

Provide the complete Python code for the 4 scripts above. Ensure the math for the sparse adjacency matrix batching and the loss functions are flawless and highly optimized for low VRAM.

---