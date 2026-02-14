class MockComm:
    def __init__(self):
        self.rank = 0
        self.size = 1
    def bcast(self, obj, root=0):
        return obj
    def Get_rank(self):
        return 0
    def Get_size(self):
        return 1
    def Barrier(self):
        pass

class MockMPI:
    COMM_WORLD = MockComm()

MPI = MockMPI()