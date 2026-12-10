import resource
from numba import cuda
import numpy as np
from vector import InitV, Test

NumElem = 512

def GetTime():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    tim = ru.ru_utime
    return tim*1000.0

@cuda.jit
def Kernel07(g_idata, g_odata, N):
    sdata = cuda.shared.array(NumElem, dtype=np.float64)

    # Cada thread realiza la suma parcial de los datos que le
    # corresponden y la deja en la memoria compartida
    tid = cuda.threadIdx.x
    i = cuda.blockIdx.x*(cuda.blockDim.x*2) + cuda.threadIdx.x
    gridSize = cuda.blockDim.x*2*cuda.gridDim.x
    sdata[tid] = 0
    while i < N:
        sdata[tid] += g_idata[i] + g_idata[i+cuda.blockDim.x]
        i += gridSize
    cuda.syncthreads()

    # Hacemos la reduccion en la memoria compartida
    s = cuda.blockDim.x//2
    while s > 32:
        if tid < s:
            sdata[tid] += sdata[tid + s]
        cuda.syncthreads()
        s >>= 1
    # desenrrollamos el ultimo warp activo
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


def main():

    N = 1024 * 1024 * 128
    nThreads = NumElem  # Este valor ha de coincidir con el numero de elementos que trata el kernel

    nBlocks = 2048

    numBytesV = N * np.dtype(np.float64).itemsize
    numBytesW = nBlocks * np.dtype(np.float64).itemsize


    start = cuda.event()
    stop = cuda.event()

    # Obtener Memoria en el host
    h_v = np.empty(N, dtype=np.float64)
    h_w = np.empty(nBlocks, dtype=np.float64)

    # Obtiene Memoria [pinned] en el host
    #h_v = cuda.pinned_array(N, dtype=np.float64)
    #h_w = cuda.pinned_array(nBlocks, dtype=np.float64)

    # Inicializa los vectores
    InitV(N, h_v)


    # Obtener Memoria en el device
    d_v = cuda.device_array(N, dtype=np.float64)
    d_w = cuda.device_array(nBlocks, dtype=np.float64)

    # Copiar datos desde el host en el device
    d_v.copy_to_device(h_v)

    start.record()

    # Ejecutar el kernel
    Kernel07[nBlocks, nThreads](d_v, d_w, N)

    # Obtener el resultado parcial desde el host
    d_w.copy_to_host(h_w)


    SUM = 0.0
    for i in range(nBlocks):
        SUM = SUM + h_w[i]


    stop.record()
    stop.synchronize()

    # Liberar Memoria del device
    del d_v
    del d_w

    elapsedTime = cuda.event_elapsed_time(start, stop)

    KK = "07"
    print("\nKERNEL %s" % KK)
    print("Vector Size: %d" % N)
    print("nThreads: %d" % nThreads)
    print("nBlocks: %d" % nBlocks)
    print("Tiempo Total (%s): %4.6f ms" % (KK, elapsedTime))
    print("Ancho de Banda (%s): %4.3f GB/s" % (KK, (N * np.dtype(np.float64).itemsize) / (1000000 * elapsedTime)))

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
