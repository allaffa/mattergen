#!/bin/bash

module purge
if [[ -n "${NERSC_PRGENV_MODULE:-}" ]]; then
    module load "${NERSC_PRGENV_MODULE}"
fi
module load "${NERSC_PYTORCH_MODULE:-pytorch}"
module load "${NERSC_CUDATOOLKIT_MODULE:-cudatoolkit}"
if [[ -n "${NERSC_ADIOS2_MODULE:-}" ]]; then
    module load "${NERSC_ADIOS2_MODULE}"
fi
