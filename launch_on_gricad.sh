#!/bin/bash

#OAR -n StrokeUAInference
#OAR -l /nodes=1/gpu=1,walltime=02:00:00
#OAR --stdout StrokeUAInference.out
#OAR --stderr StrokeUAInference.err
#OAR --project pr-gin5_aini

source ../environments/ddpm_env_kraken/bin/activate

python3 /bettik/PROJECTS/pr-gin5_aini/fehrdelt/StrokeUAInference/strokeuainference.py -c config.json