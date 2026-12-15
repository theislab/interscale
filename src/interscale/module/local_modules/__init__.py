from .GAT import GAT
from .GCN import GCN
from .GIN import GIN
from .GraphSAGE import GraphSAGE
from .Precomputed import PrecomputedEmbeddingModule
from .SCVI import SCVILocalModule

__all__ = ["GCN", "GIN", "GAT", "GraphSAGE", "SCVILocalModule", "PrecomputedEmbeddingModule"]
