import time
import random
from numba import cuda, njit
import numpy as np

# Equivale a -DNumElem=512 del Makefile
NumElem = 512
# Numba exige que el tamano de un array compartido sea una constante global
# (no acepta NumElem//32 dentro del kernel)
NumElem32 = NumElem//32

def GetTime():
    # Tiempo de CPU del proceso en milisegundos (como getrusage en C)
    return time.process_time() * 1000.0

# En Numba no existen 'const' ni '__restrict': los parametros son arrays normales.
# Kernel09original y Kernel09 no se usan en main (igual que en el codigo C).
# Numba solo compila un kernel la primera vez que se lanza, asi que no cuestan nada.

@cuda.jit
def Kernel09original(g_idata, g_odata, N):

    idx = cuda.blockIdx.x*cuda.blockDim.x + cuda.threadIdx.x
    jmp = cuda.blockDim.x*cuda.gridDim.x

    acc = 0.0

    while idx + (jmp << 2) < N:

        acc += g_idata[idx]
        idx += jmp
        acc += g_idata[idx]
        idx += jmp
        acc += g_idata[idx]
        idx += jmp
        acc += g_idata[idx]
        idx += jmp

    while idx < N:

        acc += g_idata[idx]
        idx += jmp

    acc += cuda.shfl_down_sync(0x0000ffff, acc, 16)
    acc += cuda.shfl_down_sync(0x00ff0000, acc,  8)
    acc += cuda.shfl_down_sync(0x0f000000, acc,  4)
    acc += cuda.shfl_down_sync(0x30000000, acc,  2)
    acc += cuda.shfl_down_sync(0x40000000, acc,  1)
    if (cuda.threadIdx.x & 0x1f) == 0:
        cuda.atomic.add(g_odata, 0, acc)

@cuda.jit
def Kernel09work(g_idata, g_odata, N):
    sdata = cuda.shared.array(NumElem32, dtype=np.float64)

    idx = cuda.blockIdx.x*cuda.blockDim.x + cuda.threadIdx.x
    jmp = cuda.blockDim.x*cuda.gridDim.x

    acc = 0.0
    acc1 = 0.0
    acc2 = 0.0
    acc3 = 0.0

    while idx + (jmp << 2) < N:
        acc += g_idata[idx]
        acc1 += g_idata[idx+jmp]
        acc2 += g_idata[idx+jmp*2]
        acc3 += g_idata[idx+jmp*3]
        idx += jmp*4

    while idx < N:
        acc += g_idata[idx]
        idx += jmp
    acc = acc + acc1 + acc2 + acc3

    acc += cuda.shfl_down_sync(0xFFFFFFFF, acc, 16)
    acc += cuda.shfl_down_sync(0xFFFFFFFF, acc,  8)
    acc += cuda.shfl_down_sync(0xFFFFFFFF, acc,  4)
    acc += cuda.shfl_down_sync(0xFFFFFFFF, acc,  2)
    acc += cuda.shfl_down_sync(0xFFFFFFFF, acc,  1)
    if (cuda.threadIdx.x & 0x1f) == 0:
        sdata[cuda.threadIdx.x >> 5] = acc
    cuda.syncthreads()
    # En C se suman los 16 valores de sdata con un puntero 'volatile'.
    # En Numba no existe 'volatile': lo hacemos con shuffles entre los
    # 16 primeros threads del warp (mascara 0x0000ffff)
    if cuda.threadIdx.x < 16:
        v = sdata[cuda.threadIdx.x]
        v += cuda.shfl_down_sync(0x0000ffff, v, 8)
        v += cuda.shfl_down_sync(0x0000ffff, v, 4)
        v += cuda.shfl_down_sync(0x0000ffff, v, 2)
        v += cuda.shfl_down_sync(0x0000ffff, v, 1)
        if cuda.threadIdx.x == 0:
            sdata[0] = v
    if cuda.threadIdx.x == 0:
        cuda.atomic.add(g_odata, 0, sdata[0])


@cuda.jit
def Kernel09(g_idata, g_odata, N):

    idx = cuda.blockIdx.x*cuda.blockDim.x + cuda.threadIdx.x
    jmp = cuda.blockDim.x*cuda.gridDim.x
    s_odata = cuda.shared.array(128, dtype=np.float64)
    s_odata[0] = 0


    acc = 0.0
    acc0 = 0.0
    acc1 = 0.0
    acc2 = 0.0
    acc3 = 0.0
    jmp2 = jmp+jmp
    jmp3 = jmp+jmp+jmp
    jmp4 = jmp+jmp+jmp+jmp

    while (idx + jmp4) < N:
        acc0 += g_idata[idx]
        acc1 += g_idata[idx+jmp]
        acc2 += g_idata[idx+jmp2]
        acc3 += g_idata[idx+jmp3]
        idx += jmp4

    while idx < N:

        acc0 += g_idata[idx]
        idx += jmp

    acc = acc0 + acc1 + acc2 + acc3

    acc += cuda.shfl_down_sync(0xffffffff, acc, 16)
    acc += cuda.shfl_down_sync(0xffffffff, acc,  8)
    acc += cuda.shfl_down_sync(0xffffffff, acc,  4)
    acc += cuda.shfl_down_sync(0xffffffff, acc,  2)
    acc += cuda.shfl_down_sync(0xffffffff, acc,  1)

    if (cuda.threadIdx.x & 0x1f) == 0:
        s_odata[cuda.threadIdx.x] = acc
        #cuda.atomic.add(s_odata, 0, acc)

    cuda.syncthreads()

    if cuda.threadIdx.x == 0:
        acc = s_odata[0]+s_odata[32]+s_odata[64]+s_odata[96]

        cuda.atomic.add(g_odata, 0, acc)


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
    # desenrrollamos el ultimo warp activo (con shuffles, ver main06.py)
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

    # desenrrollamos el ultimo warp activo (con shuffles, ver main06.py)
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

    nBlocks = NumElem * 2

    numBytesV = N * np.dtype(np.float64).itemsize
    numBytesW = nBlocks * np.dtype(np.float64).itemsize

    start = cuda.event()
    stop = cuda.event()

    # Obtener Memoria en el host
    h_v = np.empty(N, dtype=np.float64)

    # Obtiene Memoria [pinned] en el host
    #h_v = cuda.pinned_array(N, dtype=np.float64)

    # Inicializa los vectores
    InitV(N, h_v)


    # Obtener Memoria en el device
    d_v = cuda.device_array(N, dtype=np.float64)
    d_w = cuda.device_array(nBlocks, dtype=np.float64)
    RES = cuda.device_array(1, dtype=np.float64)

    # Calentamiento: la primera llamada a un kernel lo compila (JIT).
    # La hacemos aqui para que la compilacion no cuente en los tiempos
    Kernel09work[nBlocks, nThreads](d_v, d_w, N)
    Kernel06[1, nThreads](d_w, RES)
    cuda.synchronize()

    # Kernel09work acumula con atomic.add en d_w[0] y Kernel06 suma d_w entero,
    # asi que d_w tiene que empezar a 0 (en C se confia en que cudaMalloc
    # devuelva memoria a 0, pero no esta garantizado)
    d_w.copy_to_device(np.zeros(nBlocks, dtype=np.float64))

    # Copiar datos desde el host en el device
    d_v.copy_to_device(h_v)

    start.record()

    # Ejecutar el kernel
    Kernel09work[nBlocks, nThreads](d_v, d_w, N)
    Kernel06[1, nThreads](d_w, RES)

    # Obtener el resultado parcial desde el host
    SUM = RES.copy_to_host()[0]


    stop.record()
    stop.synchronize()

    # Liberar Memoria del device
    del d_v
    del d_w


    elapsedTime = cuda.event_elapsed_time(start, stop)

    KK = "09"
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
