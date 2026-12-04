import sys
import math
import random
from numba import cuda
import numpy as np

SIZE = 32
PINNED = False

@cuda.jit
def Kernel00(N, A, B, C):
    row, col = cuda.grid(2)
    tmp = 0.0
    for k in range(N):
        tmp += A[row*N+k] * B[k*N+col]
    C[row*N+col] = tmp

def InitM(N, M, Mat):
    for i in range(N*M):
        Mat[i] = random.random()

def error(a, b):
    tmp = abs(a-b) // abs(min(a,b))
    if math.isnan(tmp) or tmp > 0.0001:
        return True
    else:
        return False

def TestMM(N, M, P, A, B, C):
    for i in range(N):
        for j in range(M):
            tmp = 0.0
            for k in range(P):
                tmp += A[i*P+k] * B[k*M+j]
            if error(tmp, C[i*M+j]):
                print(i, ":", j, ":", tmp, "-", C[i*M+j], "=", abs(tmp-C[i*M+j]))
                return False
    return True


def main():

    if len(sys.argv) == 1:
        test = 'N'
        N = 1024

    elif len(sys.argv) == 2:
        test = 'N'
        N = int(sys.argv[1])

    elif len(sys.argv) == 3:
        test = sys.argv[2][0]
        N = int(sys.argv[1])

    else:
        print("Usage: python exe.py TAM test")
        return



    # numero de Threads en cada dimension 
    nThreads = SIZE

    # numero de Blocks en cada dimension
    nBlocks = (N + nThreads - 1) // nThreads
    #nBlocks = N // nThreads

    numBytes = N * N * np.dtype(np.float32).itemsize
    #numBytes = N * N * sizeof(float);

    dimGrid = (nBlocks, nBlocks)
    dimBlock = (nThreads, nThreads)

    E0 = cuda.event()
    E1 = cuda.event()
    E2 = cuda.event()
    E3 = cuda.event()

    # Memoria pinned
    if PINNED:  
        h_A = cuda.pinned_array(N*N, dtype=np.float32)
        h_B = cuda.pinned_array(N*N, dtype=np.float32)
        h_C = cuda.pinned_array(N*N, dtype=np.float32)
    else:

        h_A = np.empty(N*N, dtype=np.float32)
        h_B = np.empty(N*N, dtype=np.float32)
        h_C = np.empty(N*N, dtype=np.float32)
        
    

    # Inicializa las matrices
    InitM(N, N, h_A)
    InitM(N, N, h_B)




    # Inicio del tiempo global
    E0.record()
    cuda.synchronize()

    # Reserva memoria en GPU
    d_A = cuda.device_array(N*N, dtype=np.float32)
    d_B = cuda.device_array(N*N, dtype=np.float32)
    d_C = cuda.device_array(N*N, dtype=np.float32)

    # Copia Host -> Device
    d_A.copy_to_device(h_A)
    d_B.copy_to_device(h_B)

    E1.record()
    cuda.synchronize()

    # Ejecutar kernel
    Kernel00[dimGrid, dimBlock](N, d_A, d_B, d_C)

    E2.record()
    cuda.synchronize()

    # Copia Device -> Host
    d_C.copy_to_host(h_C)

    # Liberar Memoria del device
    del d_A
    del d_B
    del d_C

    E3.record()
    cuda.synchronize()

    # Tiempos en milisegundos
    TiempoTotal = cuda.event_elapsed_time(E0, E3)
    TiempoKernel = cuda.event_elapsed_time(E1, E2)

    print("\nKERNEL 00")
    print("Dimensiones: %dx%d" % (N, N))
    print("nThreads: %dx%d (%d)" % (nThreads, nThreads, nThreads*nThreads))
    print("nBlocks: %dx%d (%d)" % (nBlocks, nBlocks, nBlocks*nBlocks))

    if PINNED:
        print("Usando Pinned Memory")
    else:
        print("NO usa Pinned Memory")

    print("Tiempo Global: %4.6f milseg" % TiempoTotal)
    print("Tiempo Kernel: %4.6f milseg" % TiempoKernel)

    print("Rendimiento Global: %4.2f GFLOPS" %
        ((2.0*N*N*N) / (1000000.0*TiempoTotal)))
    print("Rendimiento Kernel: %4.2f GFLOPS" %
        ((2.0*N*N*N) / (1000000.0*TiempoKernel)))

    # Destruir eventos
    del E0, E1, E2, E3

    if test == 'N':
        print("NO TEST")

    elif TestMM(N, N, N, h_A, h_B, h_C):
        print("TEST PASS")

    else:
        print("TEST FAIL")


if __name__ == "__main__":
    main()