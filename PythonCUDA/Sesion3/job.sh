#!/bin/bash

### Directivas para el gestor de colas
#SBATCH --job-name=REDUCTOR
#SBATCH -D .
#SBATCH --output=submit-REDUCTOR.sh.o%j
#SBATCH --error=submit-REDUCTOR.sh.e%j
#SBATCH -A cuda
#SBATCH -p cuda

## SOLO 1 DE LAS TRES OPCIONES PUEDE ESTAR ACTIVA
## OPCION A: Usamos la RTX 4090
##SBATCH --qos=cuda4090  
##SBATCH --gres=gpu:rtx4090:1

## OPCION B: Usamos las 4 RTX 3080
##SBATCH --qos=cuda3080  
##SBATCH --gres=gpu:rtx3080:4

## OPCION C: Usamos 1 RTX 3080
#SBATCH --qos=cuda3080  
#SBATCH --gres=gpu:rtx3080:1

export PATH=/Soft/cuda/13.3/bin:$PATH


#for ((N=1; N<=5; N=N+1))
#do      
#./kernel01.exe
#done

#FOR PYTHON
export CUDA_HOME=/Soft/cuda/12.2.2
export PATH=/Soft/python_modules/bin:/Soft/cuda/12.2.2/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/Soft/cuda/12.2.2/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}

for ((N=1; N<=5; N=N+1))
do
python main01.py
#python main02.py
#python main03.py
#python main04.py
#python main05.py
#python main06.py
#python main07.py
#python main08.py
#python main09.py
done
