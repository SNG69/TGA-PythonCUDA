import sys
import math
import random
from numba import cuda, njit, float32
import numpy as np

# Equivale a -DSIZE=32 del Makefile
SIZE = 32

# Kernel Matriz por Matriz
# C(NxM) <- A(NxP) * B (PxM)

@cuda.jit
def KernelMM(N, M, P, A, B, C):
#def KernelSxS(N, M, P, A, B, C):

    sA = cuda.shared.array((SIZE, SIZE), dtype=np.float32)
    sB = cuda.shared.array((SIZE, SIZE), dtype=np.float32)

    bx = cuda.blockIdx.x
    by = cuda.blockIdx.y
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    row = by * SIZE + ty
    col = bx * SIZE + tx

    # float32(0.0) y no 0.0: con 0.0 tmp seria float64 (double) y la
    # RTX 3080 es 64 veces mas lenta en doble precision
    tmp = float32(0.0)
    for m in range(0, P, SIZE):
        sA[ty, tx] = A[row*P + m + tx]
        sB[ty, tx] = B[col + (m + ty)*M]
        cuda.syncthreads()
        for k in range(SIZE):
            tmp += sA[ty, k] * sB[k, tx]
        cuda.syncthreads()
    C[row*M+col] = tmp


# Matriz por Matriz
# C(NxM) <- A(NxP) * B (PxM)
# Usaremos siempre N, M, P multiplos de SIZE

@cuda.jit
def Kernel1x1(N, M, P, A, B, C):
#def KernelMM(N, M, P, A, B, C):

    row = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    col = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    tmp = float32(0.0)
    for k in range(P):
        tmp += A[row*P+k] * B[k*M+col]

    #if row < N and col < M:
    C[row*M+col] = tmp


# InitM y TestMM se compilan con @njit (Numba para CPU): en Python puro,
# TestMM con N = 1024 tardaria muchos minutos (4 x 512 x 512 x 1024 iteraciones)

@njit(cache=True)
def InitM(N, M, Mat):
    for i in range(N*M):
        Mat[i] = random.random()

@njit(cache=True)
def error(a, b):
    if min(abs(a), abs(b)) == 0:
        return abs(a-b) > 0.0001

    tmp = abs(a-b) / abs(min(a,b))
    if math.isnan(tmp) or tmp > 0.0001:
        return True
    else:
        return False

# En C, nTest es una variable global que TestMM incrementa. Dentro de @njit
# no se puede modificar una global de Python, asi que se pasa como parametro.
@njit(cache=True)
def TestMM(N, M, P, A, B, C, nTest):
    print("Pass", nTest)
    for i in range(N):
        for j in range(M):
            tmp = 0.0
            for k in range(P):
                tmp = tmp + A[i*P+k] * B[k*M+j]
            if error(tmp, C[i*M+j]):
                print(i, ":", j, ":", tmp, "-", C[i*M+j], "=", abs(tmp-C[i*M+j]))
                return False
    return True


# Invocacion:
# python MM4GPUs.py TAM test
# TAM es el la dimension de las matrices
# test == 'Y', comprueba que el resultado sea correcto
# test == 'N', NO comprueba que el resultado (Util para tomar tiempos)
# Por defecto, N = 1024, test == 'N'

def main():

    # Dimension de las matrices NxN y comprobacion resultado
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
        print("Usage: python MM4GPUs.py TAM test")
        return

    # numero de Threads en cada dimension
    nThreads = SIZE

    # numero de Blocks en cada dimension
    nBlocks = (N//2)//nThreads

    numBytesC = N * N * np.dtype(np.float32).itemsize // 4
    numBytesA = N * N * np.dtype(np.float32).itemsize // 2
    numBytesB = N * N * np.dtype(np.float32).itemsize // 2

    dimGrid = (nBlocks, nBlocks)
    dimBlock = (nThreads, nThreads)


    count = len(cuda.gpus)

    if count < 4:
        print("No hay suficientes GPUs")
        return

    # Obtiene Memoria [pinned] en el host
    # Usamos pinned Memory porque todas las comunicaciones CPU<->GPU son asincronas
    hA0  = cuda.pinned_array(N*N//2, dtype=np.float32)
    hA1  = cuda.pinned_array(N*N//2, dtype=np.float32)
    hB0  = cuda.pinned_array(N*N//2, dtype=np.float32)
    hB1  = cuda.pinned_array(N*N//2, dtype=np.float32)
    hC00 = cuda.pinned_array(N*N//4, dtype=np.float32)
    hC01 = cuda.pinned_array(N*N//4, dtype=np.float32)
    hC10 = cuda.pinned_array(N*N//4, dtype=np.float32)
    hC11 = cuda.pinned_array(N*N//4, dtype=np.float32)

    # Inicializa las matrices
    InitM(N//2, N, hA0)
    InitM(N//2, N, hA1)
    InitM(N, N//2, hB0)
    InitM(N, N//2, hB1)


    # Obtener Memoria en cada device
    # 'with cuda.gpus[i]:' equivale a cudaSetDevice(i): lo que se crea o se
    # lanza dentro del bloque va a la GPU i.
    # En Numba, copy_to_device/copy_to_host solo son asincronas (como
    # cudaMemcpyAsync) si se les pasa un stream: creamos uno en cada GPU.
    with cuda.gpus[0]:
        dA0a = cuda.device_array(N*N//2, dtype=np.float32)
        dB0a = cuda.device_array(N*N//2, dtype=np.float32)
        dC00 = cuda.device_array(N*N//4, dtype=np.float32)
        stream0 = cuda.stream()

    with cuda.gpus[1]:
        dA0b = cuda.device_array(N*N//2, dtype=np.float32)
        dB1a = cuda.device_array(N*N//2, dtype=np.float32)
        dC01 = cuda.device_array(N*N//4, dtype=np.float32)
        stream1 = cuda.stream()
        X1 = cuda.event()

    with cuda.gpus[2]:
        dA1a = cuda.device_array(N*N//2, dtype=np.float32)
        dB0b = cuda.device_array(N*N//2, dtype=np.float32)
        dC10 = cuda.device_array(N*N//4, dtype=np.float32)
        stream2 = cuda.stream()
        X2 = cuda.event()

    with cuda.gpus[3]:
        dA1b = cuda.device_array(N*N//2, dtype=np.float32)
        dB1b = cuda.device_array(N*N//2, dtype=np.float32)
        dC11 = cuda.device_array(N*N//4, dtype=np.float32)
        stream3 = cuda.stream()
        X3 = cuda.event()

    # Calentamiento: la primera vez que se lanza un kernel en cada GPU, Numba
    # lo compila y lo carga en esa GPU. Lo hacemos antes de medir tiempos
    for dev, dA, dB, dC, s in ((0, dA0a, dB0a, dC00, stream0),
                               (1, dA0b, dB1a, dC01, stream1),
                               (2, dA1a, dB0b, dC10, stream2),
                               (3, dA1b, dB1b, dC11, stream3)):
        with cuda.gpus[dev]:
            KernelMM[dimGrid, dimBlock, s](N//2, N//2, N, dA, dB, dC)
            s.synchronize()

    with cuda.gpus[0]:
        E0 = cuda.event()
        E1 = cuda.event()
        E2 = cuda.event()
        E3 = cuda.event()

        E0.record()

        # Copiar datos desde el host en el device
        dA0a.copy_to_device(hA0, stream=stream0)
        dB0a.copy_to_device(hB0, stream=stream0)
        # Ejecutar el kernel
        KernelMM[dimGrid, dimBlock, stream0](N//2, N//2, N, dA0a, dB0a, dC00)

    with cuda.gpus[1]:
        # Copiar datos desde el host en el device
        dA0b.copy_to_device(hA0, stream=stream1)
        dB1a.copy_to_device(hB1, stream=stream1)
        # Ejecutar el kernel
        KernelMM[dimGrid, dimBlock, stream1](N//2, N//2, N, dA0b, dB1a, dC01)

    with cuda.gpus[2]:
        # Copiar datos desde el host en el device
        dA1a.copy_to_device(hA1, stream=stream2)
        dB0b.copy_to_device(hB0, stream=stream2)
        # Ejecutar el kernel
        KernelMM[dimGrid, dimBlock, stream2](N//2, N//2, N, dA1a, dB0b, dC10)

    with cuda.gpus[3]:
        # Copiar datos desde el host en el device
        dA1b.copy_to_device(hA1, stream=stream3)
        dB1b.copy_to_device(hB1, stream=stream3)
        # Ejecutar el kernel
        KernelMM[dimGrid, dimBlock, stream3](N//2, N//2, N, dA1b, dB1b, dC11)


    with cuda.gpus[0]:
        # Obtener el resultado desde el host
        dC00.copy_to_host(hC00, stream=stream0)

    with cuda.gpus[1]:
        # Obtener el resultado desde el host
        dC01.copy_to_host(hC01, stream=stream1)
        X1.record(stream=stream1)

    with cuda.gpus[2]:
        # Obtener el resultado desde el host
        dC10.copy_to_host(hC10, stream=stream2)
        X2.record(stream=stream2)

    with cuda.gpus[3]:
        # Obtener el resultado desde el host
        dC11.copy_to_host(hC11, stream=stream3)
        X3.record(stream=stream3)


    with cuda.gpus[0]:
        X1.synchronize()
        X2.synchronize()
        X3.synchronize()

        # E3 va en el stream por defecto de la GPU 0, que espera a que
        # termine todo lo encolado en stream0
        E3.record()
        E3.synchronize()

    # Liberar Memoria del device
    with cuda.gpus[0]:
        del dA0a, dB0a, dC00
    with cuda.gpus[1]:
        del dA0b, dB1a, dC01
    with cuda.gpus[2]:
        del dA1a, dB0b, dC10
    with cuda.gpus[3]:
        del dA1b, dB1b, dC11

    TiempoTotal = cuda.event_elapsed_time(E0, E3)
    print("\nKERNEL MultiGPU - Producto Matrices")
    print("Dimensiones: %dx%d" % (N, N))
    print("nThreads: %dx%d (%d)" % (nThreads, nThreads, nThreads * nThreads))
    print("nBlocks: %dx%d (%d)" % (nBlocks, nBlocks, nBlocks*nBlocks))
    print("Usando Pinned Memory.")
    print("Tiempo Global: %4.6f milseg" % TiempoTotal)
    print("Rendimiento Global: %4.2f GFLOPS" % ((2.0 * N * N * N) / (1000000.0 * TiempoTotal)))
    print("Para obtener el tiempo del kernel usad nvprof.")

    # Destruir eventos
    with cuda.gpus[0]:
        del E0, E1, E2, E3
    with cuda.gpus[1]:
        del X1
    with cuda.gpus[2]:
        del X2
    with cuda.gpus[3]:
        del X3

    if test == 'N':
        print("NO TEST")
    elif (TestMM(N//2, N//2, N, hA0, hB0, hC00, 0) and
          TestMM(N//2, N//2, N, hA0, hB1, hC01, 1) and
          TestMM(N//2, N//2, N, hA1, hB0, hC10, 2) and
          TestMM(N//2, N//2, N, hA1, hB1, hC11, 3)):
        print("TEST PASS")
    else:
        print("TEST FAIL")

    del hA0, hA1
    del hB0, hB1
    del hC00, hC01, hC10, hC11


if __name__ == "__main__":
    main()
