import sys
import math
import random
from numba import cuda
import numpy as np

SIZE = 32
PINNED = True

# Matriz por Matriz
# C(NxM) <- A(NxP) * B (PxM)

@cuda.jit
def Kernel11(N, M, P, A, B, C):
    sA = cuda.shared.array((SIZE, SIZE), dtype=np.float32)
    sB = cuda.shared.array((SIZE, SIZE), dtype=np.float32)

    bx = cuda.blockIdx.x
    by = cuda.blockIdx.y
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y

    row = by * SIZE + ty
    col = bx * SIZE + tx

    tmp = 0.0
    for m in range(0, P-SIZE, SIZE):
        if row < N and m + tx < P:
            sA[ty, tx] = A[row*P + m + tx]
        else:
            sA[ty, tx] = 0.0

        if col < M and m + ty < P:
            sB[ty, tx] = B[col + (m + ty)*M]
        else:
            sB[ty, tx] = 0.0

        cuda.syncthreads()

        for k in range(SIZE):
            tmp += sA[ty, k] * sB[k, tx]

        cuda.syncthreads()

    if row < N:
        sA[ty, tx] = A[row*P + m + tx]


    if col < M:
        sB[ty, tx] = B[col + (m + ty)*M]


    cuda.syncthreads()

    k = 0
    while m < P and k < SIZE:
        tmp += sA[ty, k] * sB[k, tx]
        k += 1
        m += 1

    if row < N and col < M:
        C[row*M+col] = tmp

def InitM(N, M, Mat):
    for i in range(N*M):
        Mat[i] = random.random()

def error(a, b):
    if min(abs(a), abs(b)) == 0:
        return abs(a-b) > 0.0001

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

    if len(sys.argv) == 5:
        test = sys.argv[4][0]
        P = int(sys.argv[3])
        M = int(sys.argv[2])
        N = int(sys.argv[1])

    else:
        print("Usage: python exe.py N M P test")
        return

    # numero de Threads en cada dimension 
    nThreads = SIZE

    # numero de Blocks en cada dimension
    nBlocksN = (N + nThreads - 1) // nThreads
    nBlocksM = (M + nThreads - 1) // nThreads
    #nBlocks = N // nThreads

    numBytesC = N * M * np.dtype(np.float32).itemsize
    numBytesA = N * P * np.dtype(np.float32).itemsize
    numBytesB = P * M * np.dtype(np.float32).itemsize
    #numBytes = N * N * sizeof(float);

    dimGrid = (nBlocksM, nBlocksN)
    dimBlock = (nThreads, nThreads)

    E0 = cuda.event()
    E1 = cuda.event()
    E2 = cuda.event()
    E3 = cuda.event()

    # Memoria pinned
    if PINNED:  
        h_A = cuda.pinned_array(N*P, dtype=np.float32)
        h_B = cuda.pinned_array(P*M, dtype=np.float32)
        h_C = cuda.pinned_array(N*M, dtype=np.float32)
    else:

        h_A = np.empty(N*P, dtype=np.float32)
        h_B = np.empty(P*M, dtype=np.float32)
        h_C = np.empty(N*M, dtype=np.float32)
        
    

    # Inicializa las matrices
    InitM(N, P, h_A)
    InitM(P, M, h_B)




    # Inicio del tiempo global
    E0.record()
    cuda.synchronize()

    # Reserva memoria en GPU
    d_A = cuda.device_array(N*P, dtype=np.float32)
    d_B = cuda.device_array(P*M, dtype=np.float32)
    d_C = cuda.device_array(N*M, dtype=np.float32)

    # Copia Host -> Device
    d_A.copy_to_device(h_A)
    d_B.copy_to_device(h_B)

    E1.record()
    cuda.synchronize()

    # Ejecutar kernel
    Kernel11[dimGrid, dimBlock](N, M, P, d_A, d_B, d_C)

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

    print("\nKERNEL 11")
    print("Dimensiones: %dx%d <- %dx%d * %dx%d" % (N, M, N, P, P, M))
    print("nThreads: %dx%d (%d)" % (nThreads, nThreads, nThreads*nThreads))
    print("nBlocks: %dx%d (%d)" % (nBlocksM, nBlocksN, nBlocksN*nBlocksM))

    if PINNED:
        print("Usando Pinned Memory")
    else:
        print("NO usa Pinned Memory")

    print("Tiempo Global: %4.6f milseg" % TiempoTotal)
    print("Tiempo Kernel: %4.6f milseg" % TiempoKernel)

    print("Rendimiento Global: %4.2f GFLOPS" %
        ((2.0*N*M*P) / (1000000.0*TiempoTotal)))
    print("Rendimiento Kernel: %4.2f GFLOPS" %
        ((2.0*N*M*P) / (1000000.0*TiempoKernel)))

    # Destruir eventos
    del E0, E1, E2, E3

    if test == 'N':
        print("NO TEST")

    elif TestMM(N, M, P, h_A, h_B, h_C):
        print("TEST PASS")

    else:
        print("TEST FAIL")


if __name__ == "__main__":
    main()
