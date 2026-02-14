"""
Helpers for distributed training.
"""

import io
import os
import socket

import blobfile as bf
try:
    from mpi4py import MPI
except ImportError:
    class MockMPI:
        class MockComm:
            def __init__(self):
                self.rank = 0
                self.size = 1
            def bcast(self, obj, root=0):
                return obj
            def Get_rank(self):
                return 0
        COMM_WORLD = MockComm()
    MPI = MockMPI()
except RuntimeError: # Handle "cannot load MPI library"
    class MockMPI:
        class MockComm:
            def __init__(self):
                self.rank = 0
                self.size = 1
            def bcast(self, obj, root=0):
                return obj
            def Get_rank(self):
                return 0
        COMM_WORLD = MockComm()
    MPI = MockMPI()

import torch as th
import torch.distributed as dist

# Change this to reflect your cluster layout.
# The GPU for a given rank is (rank % GPUS_PER_NODE).
GPUS_PER_NODE = 10 #8

SETUP_RETRY_COUNT = 3


def setup_dist():
    """
    Setup a distributed process group.
    """
    if dist.is_initialized():
        return

    comm = MPI.COMM_WORLD
    if os.name == "nt":
        backend = "gloo"
    else:
        backend = "gloo" if not th.cuda.is_available() else "nccl"

    if backend == "gloo":
        hostname = "localhost"
    else:
        hostname = socket.gethostbyname(socket.getfqdn())
    os.environ["MASTER_ADDR"] = comm.bcast(hostname, root=0)
    os.environ["RANK"] = str(comm.rank)
    os.environ["WORLD_SIZE"] = str(comm.size)


    port = comm.bcast(_find_free_port(), root=0)
    os.environ["MASTER_PORT"] = str(port)
    
    if os.name == "nt":
        # Use a file-based init method on Windows to avoid libuv issues with TCPStore
        temp_dir = os.environ.get('TEMP', 'C:\\Temp')
        init_file = os.path.join(temp_dir, 'torch_dist_init').replace('\\', '/')
        init_method = f"file:///{init_file}"
        if os.path.exists(init_file):
            os.remove(init_file)
        dist.init_process_group(backend=backend, init_method=init_method, rank=int(os.environ["RANK"]), world_size=int(os.environ["WORLD_SIZE"]))
    else:
        dist.init_process_group(backend=backend, init_method="env://")


def dev():
    """
    Get the device to use for torch.distributed.
    """
    if th.cuda.is_available():
        return th.device(f"cuda:{MPI.COMM_WORLD.Get_rank() % GPUS_PER_NODE}")
    return th.device("cpu")


def load_state_dict(path, **kwargs):
    """
    Load a PyTorch file without redundant fetches across MPI ranks.
    """
    if MPI.COMM_WORLD.Get_rank() == 0:
        with bf.BlobFile(path, "rb") as f:
            data = f.read()
    else:
        data = None
    data = MPI.COMM_WORLD.bcast(data)
    return th.load(io.BytesIO(data), **kwargs)


def sync_params(params):
    """
    Synchronize a sequence of Tensors across ranks from rank 0.
    """
    for p in params:
        with th.no_grad():
            dist.broadcast(p, 0)


def _find_free_port():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]
    finally:
        s.close()
