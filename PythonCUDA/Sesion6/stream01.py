import sys
import math
import random
from numba import cuda
import numpy as np

PINNED = False
DUMMY = 30

# Suma de Vectores ponderados
# C(N) <- a*A(N) + b*B(N)

@cuda.jit
def Kernel11(N, a, b, A, B, C):
    i = cuda.grid(1)
    if i<N:
        C[i] = a*A[i] + b*B[i]
        for j in range(DUMMY):
            C[i] += a*A[i] + b*B[i]

def InitV(N, V):
    for i in range(N):
        V[i] = random.random()

def error(a, b):
    if min(abs(a), abs(b)) == 0:
        return abs(a-b) > 0.0001

    tmp = abs(a-b) // abs(min(a,b))
    if math.isnan(tmp) or tmp > 0.0001:
        return True
    else:
        return False

def TestsumV(N, a, b, A, B, C):
    for i in range(N):
        tmp = a*A[i] + b*B[i]
        for j in range(DUMMY):
            tmp += a*A[i] + b*B[i]
            if error(tmp, C[i]):
                 print(i, ":", tmp, "-", C[i], "=", abs(tmp-C[i]))
                 return False
    return True

def main():
    if len(sys.argv) == 1:
        test = 'N'
        N = 1024 * 2048

    elif len(sys.argv) == 2:
        test = 'N'
        N = 1024*int(sys.argv[1])

    elif len(sys.argv) == 3:
        test = sys.argv[2][0]
        N = 1024*int(sys.argv[1])

    else:
        print("Usage: python exe.py TAM test")
        return

    nThreads = 1024
    N4 = N/4
    nBlocks = (N4+nThreads-1)//nThreads
    E0 = cuda.event()
    E3 = cuda.event()

     # Memoria pinned
    h_A = cuda.pinned_array(N, dtype=np.float32)
    h_B = cuda.pinned_array(N, dtype=np.float32)
    h_C = cuda.pinned_array(N, dtype=np.float32)

    # streams
    stream1 = cuda.stream()
    stream2 = cuda.stream()
    stream3 = cuda.stream()
    stream4 = cuda.stream()

    # Inicializa las matrices
    InitV(N, h_A)
    InitV(N, h_B)


    E0.record

    #CODE

    E3.record()
    cuda.synchronize()

    # Liberar Memoria del device
    del d_A
    del d_B
    del d_C

    # Tiempos en milisegundos
    TiempoTotal = cuda.event_elapsed_time(E0, E3)

    print("\nKERNEL 01: 4 Streams")
    print("Dimension Problema: %d" % N)
    print("Invocacion Kernel <<<nBlocks, nKernels>>> (N): <<<%d, %d>>> (%d)" %(nBlocks, nThreads, N4));
    print("nKernels: %d" % (4));

    if PINNED:
        print("Usando Pinned Memory")
    else:
        print("NO usa Pinned Memory")

    print("Tiempo Global (01): %4.6f milseg" % TiempoTotal)
    print("Rendimiento Global (01): %4.2f GFLOPS" % ((3.0 + 4.0*DUMMY) * N) / (1000000.0 * TiempoTotal))

    # Destruir eventos
    del E0, E3

    if test == 'N':
        print("NO TEST")

    elif TestV(N, a, b, h_A, h_B, h_C):
        print("TEST PASS")

    else:
        print("TEST FAIL")


if __name__ == "__main__":
    main()