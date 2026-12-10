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


#for KK in 01 02 03 04 05 06 07
#for KK in 01
#do
#  echo "Running kernel${KK} //////////////////////////////////////////////////////////////////////////"
#  ./kernel${KK}.exe
#  echo "Running kernel${KK} \\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\"
#  ncu --set full --target-processes all ./kernel${KK}.exe
#  echo "=============================================================================================="
#done

#FOR PYTHON
#for KK in 01 02 03 04 05 06 07 08 09
for KK in 01
do
  echo "Running main${KK}.py //////////////////////////////////////////////////////////////////////////"
  python main${KK}.py
  echo "Running main${KK}.py \\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\"
  ncu --set full --target-processes all python main${KK}.py
  echo "=============================================================================================="
done
