#!/usr/bin/env bash
#
# PyTorch Bug Fix Shell
#   https://github.com/bearpaw/pytorch-pose/issues/33
#
set -e
# patch for BN for pytorch after v0.1.12

# for Python 3.6 (local)
# PYPATH=/usr/local/lib/python3.6/dist-packages
# for Python 3.6 (kqi)
PYPATH=/opt/conda/pkgs/pytorch-0.4.1-py36_cuda9.0.176_cudnn7.1.2_1/lib/python3.6/site-packages

PYTORCH_VERSION=`python -c "import torch as t; print(t.__version__)"`

if [ ! -e "${PYPATH}/torch/nn/functional.py.bak" ] && [ -e "${PYPATH}/torch/nn/functional.py" ]; then
    # backup
    cp ${PYPATH}/torch/nn/functional.py ${PYPATH}/torch/nn/functional.py.bak
    # patch pytorch
    if [ "${PYTORCH_VERSION}" == "0.4.0" ]; then
        # for pytorch v0.4.0
        echo "PyTorch ${PYTORCH_VERSION}"
        sed -i "1194s/torch\.backends\.cudnn\.enabled/False/g" ${PYPATH}/torch/nn/functional.py
        echo "patch successfully"
    elif [ "${PYTORCH_VERSION}" == "0.4.1" ]; then
        # for pytorch v0.4.1
        echo "PyTorch ${PYTORCH_VERSION}"
        sed -i "1254s/torch\.backends\.cudnn\.enabled/False/g" ${PYPATH}/torch/nn/functional.py
        echo "patch successfully"
    fi
else
    echo "You have patched the pytorch!"
fi
