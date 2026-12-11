#!/bin/bash

### Directivas para el gestor de colas
#SBATCH --job-name=MultiGPU
#SBATCH -D .
#SBATCH --output=submit-MultiGPU.o%j
#SBATCH --error=submit-MultiGPU.e%j
#SBATCH -A cuda
#SBATCH -p cuda
## OPCION B: Usamos las 4 RTX 3080
#SBATCH --qos=cuda3080  
#SBATCH --gres=gpu:rtx3080:4


export PATH=/Soft/cuda/13.3/bin:$PATH

# Para comprobar que funciona no es necesario usar matrices muy grandes
# Con N = 1024 es suficiente

#./kernel4GPUs.exe 1024 Y
#./kernel4GPUs.exe 2048 N
#./kernel4GPUs.exe 4096 N
#./kernel4GPUs.exe 8192 N

#nsys profile --output=report-cuda --force-overwrite=true --trace=cuda --stats=true ./kernel4GPUs.exe 2048 N
#nsys stats --force-export=true --report cuda_gpu_trace report-cuda.nsys-rep

#nsys profile --output=report-cuda --force-overwrite=true --trace=cuda --stats=true ./kernel4GPUs.exe 1024 N
#nsys stats --force-export=true --report cuda_gpu_trace report-cuda.nsys-rep

#FOR PYTHON
export CUDA_HOME=/Soft/cuda/12.2.2
export PATH=/Soft/python_modules/bin:/Soft/cuda/12.2.2/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/Soft/cuda/12.2.2/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}

for ((N=1; N<=5; N=N+1))
do
python MM4GPUs.py 1024 Y
#python MM4GPUs.py 2048 N
#python MM4GPUs.py 4096 N
#python MM4GPUs.py 8192 N
done

#nsys profile --output=report-cuda --force-overwrite=true --trace=cuda --stats=true python MM4GPUs.py 2048 N
#nsys stats --force-export=true --report cuda_gpu_trace report-cuda.nsys-rep

#nsys profile --output=report-cuda --force-overwrite=true --trace=cuda --stats=true python MM4GPUs.py 1024 N
#nsys stats --force-export=true --report cuda_gpu_trace report-cuda.nsys-rep
