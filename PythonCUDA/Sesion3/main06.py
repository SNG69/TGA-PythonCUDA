import time
import random
from numba import cuda, njit
import numpy as np

# Equivale a -DNumElem=512 del Makefile
NumElem = 512

def GetTime():
    # Tiempo de CPU del proceso en milisegundos (como getrusage en C)
    return time.process_time() * 1000.0

@cuda.jit
def Kernel06(g_idata, g_odata):
    sdata = cuda.shared.array(NumElem, dtype=np.float64)

    # Cada thread carga 2 elementos desde la memoria global,
    # los suma y los deja en la memoria compartida
    tid = cuda.threadIdx.x
    i = cuda.blockIdx.x*(cuda.blockDim.x*2) + cuda.threadIdx.x
    sdata[tid] = g_idata[i] + g_idata[i+cuda.blockDim.x]
    cuda.syncthreads()

    # Hacemos la reduccion en la memoria compartida
    s = cuda.blockDim.x//2
    while s > 32:
        if tid < s:
            sdata[tid] += sdata[tid + s]
        cuda.syncthreads()
        s >>= 1

    # desenrrollamos el ultimo warp activo
    # En Numba no existe 'volatile' (y en las GPUs actuales los threads de un
    # warp no avanzan en lockstep), asi que usamos shuffles: cada thread lee
    # el registro de otro thread de su warp (Manual CUDA Python, apartado 12.5)
    if tid < 32:
        v = sdata[tid] + sdata[tid + 32]
        v += cuda.shfl_down_sync(0xffffffff, v, 16)
        v += cuda.shfl_down_sync(0xffffffff, v, 8)
        v += cuda.shfl_down_sync(0xffffffff, v, 4)
        v += cuda.shfl_down_sync(0xffffffff, v, 2)
        v += cuda.shfl_down_sync(0xffffffff, v, 1)
        if tid == 0:
            sdata[0] = v

    # El thread 0 escribe el resultado de este bloque en la memoria global
    if tid == 0:
        g_odata[cuda.blockIdx.x] = sdata[0]

# InitV, error y Test se ejecutan en la CPU (en C estan en vector.cu).
# Con N = 128M elementos, estos bucles en Python puro tardarian decenas de
# segundos y el "Speedup" no seria comparable con el de C. Por eso los
# compilamos con @njit (Numba para CPU): el bucle es el mismo que en C y va
# a la misma velocidad. Al darle la signatura, Numba los compila al cargar
# el programa, asi que la compilacion no cuenta en los tiempos medidos.

@njit("void(int64, float64[::1])", cache=True)
def InitV(N, v):
    #random.seed(17)
    for i in range(N):
        v[i] = random.random()
        #v[i] = 2.5

@njit("int64(float64, float64)", cache=True)
def error(a, b):
    tmp = abs(a-b) / abs(a)

    if tmp > 0.0001:
        return 1
    else:
        return 0

# En C, Test devuelve el resultado secuencial en *res.
# En Python lo devolvemos junto con el resultado del test: (test, res)
@njit("Tuple((int64, float64))(int64, float64[::1], float64)", cache=True)
def Test(N, v, sum):
    tmp = 0.0
    for i in range(N):
        tmp = tmp + v[i]
    res = tmp
    if error(tmp, sum):
        return 0, res
    return 1, res


def main():

    N = 1024 * 1024 * 128
    nThreads = NumElem  # Este valor ha de coincidir con el numero de elementos que trata el kernel

    nBlocks = N // nThreads  # Solo funciona bien si N multiplo de nThreads

    numBytesV = N * np.dtype(np.float64).itemsize
    numBytesW = nBlocks * np.dtype(np.float64).itemsize
    numBytesX = (nBlocks//nThreads) * np.dtype(np.float64).itemsize

    start = cuda.event()
    stop = cuda.event()

    # Obtener Memoria en el host
    h_v = np.empty(N, dtype=np.float64)
    h_x = np.empty(nBlocks//nThreads, dtype=np.float64)

    # Obtiene Memoria [pinned] en el host
    #h_v = cuda.pinned_array(N, dtype=np.float64)
    #h_x = cuda.pinned_array(nBlocks//nThreads, dtype=np.float64)

    # Inicializa los vectores
    InitV(N, h_v)


    # Obtener Memoria en el device
    d_v = cuda.device_array(N, dtype=np.float64)
    d_w = cuda.device_array(nBlocks, dtype=np.float64)
    d_x = cuda.device_array(nBlocks//nThreads, dtype=np.float64)

    # Calentamiento: la primera llamada a un kernel lo compila (JIT).
    # La hacemos aqui para que la compilacion no cuente en los tiempos
    Kernel06[nBlocks//2, nThreads](d_v, d_w)
    cuda.synchronize()

    # Copiar datos desde el host en el device
    d_v.copy_to_device(h_v)

    start.record()

    # Ejecutar el kernel
    nBlocks = nBlocks//2
    Kernel06[nBlocks, nThreads](d_v, d_w)
    Kernel06[nBlocks//(2*nThreads), nThreads](d_w, d_x)

    # Obtener el resultado parcial desde el host
    d_x.copy_to_host(h_x)


    SUM = 0.0
    for i in range(nBlocks//(2*nThreads)):
        SUM = SUM + h_x[i]


    stop.record()
    stop.synchronize()

    # Liberar Memoria del device
    del d_v
    del d_w

    elapsedTime = cuda.event_elapsed_time(start, stop)

    KK = "06"
    print("\nKERNEL %s" % KK)
    print("Vector Size: %d" % N)
    print("nThreads: %d" % nThreads)
    print("nBlocks: %d" % nBlocks)
    print("Tiempo Total (%s): %4.6f ms" % (KK, elapsedTime))
    print("Ancho de Banda (%s): %4.3f GB/s" % (KK, (N * np.dtype(np.float64).itemsize) / (1000000 * elapsedTime)))

    # Destruir eventos
    del start, stop

    t1 = GetTime()
    test, SumSeq = Test(N, h_v, SUM)
    t2 = GetTime()
    SeqTime = t2 - t1
    print("Speedup (%s): x%2.3f " % (KK, SeqTime/elapsedTime))

    if test:
        print("TEST PASS, Time seq: %f ms" % SeqTime)
    else:
        print("TEST FAIL")
    print("Values: %f(GPU) : %f(CPU) : %f(diff) : %f(error) " % (SumSeq, SUM, abs(SumSeq-SUM), abs(SumSeq - SUM)/SumSeq))


if __name__ == "__main__":
    main()
