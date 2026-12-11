#!/bin/bash

### Directivas para el gestor de colas
#SBATCH --job-name=STREAMS
#SBATCH -D .
#SBATCH --output=submit-STREAMS.o%j
#SBATCH --error=submit-STREAMS.e%j
#SBATCH -A cuda
#SBATCH -p cuda

## SOLO 1 DE LAS TRES OPCIONES PUEDE ESTAR ACTIVA
## OPCION A: Usamos la RTX 4090
##SBATCH --qos=cuda4090  
##SBATCH --gres=gpu:rtx4090:1


## OPCION C: Usamos 1 RTX 3080
#SBATCH --qos=cuda3080  
#SBATCH --gres=gpu:rtx3080:1



export PATH=/Soft/cuda/13.3/bin:$PATH



#./kernel00.exe 10000 Y
#./kernel00.exe 300000 N

#./kernel01.exe 10000 Y
#./kernel01.exe 300000 N

#./kernel02.exe 10000 Y
#./kernel02.exe 300000 N


#nsys profile --output=report-cuda --force-overwrite=true --trace=cuda --stats=true ./kernel00.exe 300000 N
#nsys stats --force-export=true --report cuda_gpu_trace report-cuda.nsys-rep
#rm report-cuda*
#nsys profile --output=report-cuda --force-overwrite=true --trace=cuda --stats=true ./kernel01.exe 300000 N
#nsys stats --force-export=true --report cuda_gpu_trace report-cuda.nsys-rep
#rm report-cuda*
#nsys profile --output=report-cuda --force-overwrite=true --trace=cuda --stats=true ./kernel02.exe 300000 N
#nsys stats --force-export=true --report cuda_gpu_trace report-cuda.nsys-rep
#rm report-cuda*


#FOR PYTHON

export CUDA_HOME=/Soft/cuda/12.2.2
export PATH=/Soft/python_modules/bin:/Soft/cuda/12.2.2/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/Soft/cuda/12.2.2/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}

python stream01.py 10000 Y > Res010.txt
python stream01.py 300000 N > Res011.txt

#python stream02.py 10000 Y > Res020.txt
#python stream02.py 300000 N > Res021.txt