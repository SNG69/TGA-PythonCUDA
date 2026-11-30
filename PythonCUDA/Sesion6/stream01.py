import sys
import math
import random
from numba import cuda
import numpy as np

PINNED = True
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

    tmp = abs(a-b) / abs(min(a,b))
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

    a = 0.3
    b = 0.7
    nThreads = 1024
    N4 = N//4
    nBlocks = (N4+nThreads-1)//nThreads

     # Memoria pinned
    h_A = cuda.pinned_array(N, dtype=np.float32)
    h_B = cuda.pinned_array(N, dtype=np.float32)
    h_C = cuda.pinned_array(N, dtype=np.float32)

    # Obtener Memoria en el device
    d_A = cuda.device_array(N, dtype=np.float32)
    d_B = cuda.device_array(N, dtype=np.float32)
    d_C = cuda.device_array(N, dtype=np.float32)

    # streams
    stream1 = cuda.stream()
    stream2 = cuda.stream()
    stream3 = cuda.stream()
    stream4 = cuda.stream()

    # Inicializa las matrices
    InitV(N, h_A)
    InitV(N, h_B)

    E0 = cuda.event()
    E3 = cuda.event()

    E0.record()
    cuda.synchronize()

    # Stream 1
    d_A[0:N4].copy_to_device(h_A[0:N4], stream=stream1)
    d_B[0:N4].copy_to_device(h_B[0:N4], stream=stream1)

    d_A[N4:2*N4].copy_to_device(h_A[N4:2*N4], stream=stream2)
    d_B[N4:2*N4].copy_to_device(h_B[N4:2*N4], stream=stream2)

    d_A[2*N4:3*N4].copy_to_device(h_A[2*N4:3*N4], stream=stream3)
    d_B[2*N4:3*N4].copy_to_device(h_B[2*N4:3*N4], stream=stream3)

    d_A[3*N4:4*N4].copy_to_device(h_A[3*N4:4*N4], stream=stream4)
    d_B[3*N4:4*N4].copy_to_device(h_B[3*N4:4*N4], stream=stream4)

    Kernel11[nBlocks, nThreads, stream1](
        N4, a, b, d_A[0:N4], d_B[0:N4], d_C[0:N4])

    Kernel11[nBlocks, nThreads, stream2](
        N4, a, b, d_A[N4:2*N4], d_B[N4:2*N4], d_C[N4:2*N4])

    Kernel11[nBlocks, nThreads, stream3](
        N4, a, b, d_A[2*N4:3*N4], d_B[2*N4:3*N4], d_C[2*N4:3*N4])

    Kernel11[nBlocks, nThreads, stream4](
        N4, a, b, d_A[3*N4:4*N4], d_B[3*N4:4*N4], d_C[3*N4:4*N4])

    d_C[0:N4].copy_to_host(h_C[0:N4], stream=stream1)
    d_C[N4:2*N4].copy_to_host(h_C[N4:2*N4], stream=stream2)
    d_C[2*N4:3*N4].copy_to_host(h_C[2*N4:3*N4], stream=stream3)
    d_C[3*N4:4*N4].copy_to_host(h_C[3*N4:4*N4], stream=stream4)

    # Sincronizar los streams
    stream1.synchronize()
    stream2.synchronize()
    stream3.synchronize()
    stream4.synchronize()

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
    print("Rendimiento Global (01): %4.2f GFLOPS" % (((3.0 + 4.0*DUMMY) * N) / (1000000.0 * TiempoTotal)))

    # Destruir eventos
    del E0, E3

    if test == 'N':
        print("NO TEST")

    elif TestsumV(N, a, b, h_A, h_B, h_C):
        print("TEST PASS")

    else:
        print("TEST FAIL")


if __name__ == "__main__":
    main()