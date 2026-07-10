#!/bin/bash
set -euo pipefail

# Local variables
PROJECT_NAME=spt
PYTHON=3.8
TORCH=2.2.0
CUDA=12.1
CUDA_PATCH=12.1.105
CUDA_SUPPORTED=(11.8 12.1)
INSTALL_ARG="${1:-}"

# Check if torchsparse should be installed
INSTALL_TORCHSPARSE=false
if [[ "${INSTALL_ARG}" == "with_torchsparse" ]]; then
    INSTALL_TORCHSPARSE=true
elif [[ -n "${INSTALL_ARG}" ]]; then
    echo "Unknown argument: ${INSTALL_ARG}"
    echo "Usage: ./install.sh [with_torchsparse]"
    echo "  with_torchsparse: Install TorchSparse (optional dependency)"
    exit 1
fi


# Recover the project's directory from the position of the install.sh
# script and move there. Not doing so would install some dependencies in
# the wrong place
HERE=`dirname $0`
HERE=`realpath $HERE`
cd $HERE


# Installation of Superpoint Transformer in a conda environment
echo "_____________________________________________"
echo
echo "         🧩 Superpoint Transformer 🤖        "
echo "                  Installer                  "
echo
echo "_____________________________________________"
echo
echo
echo "⭐ Checking requested CUDA version"
echo
# The installer uses the CUDA toolkit installed inside the conda
# environment, not the system-wide CUDA installation.
if [[ ! " ${CUDA_SUPPORTED[*]} " =~ " ${CUDA} " ]]
then
    echo "Requested CUDA ${CUDA} is not among the supported versions: "`echo ${CUDA_SUPPORTED[*]}`
    exit 1
fi

CUDA_MAJOR=`echo ${CUDA} | sed 's/\..*//'`
CUDA_MINOR=`echo ${CUDA} | sed 's/.*\.//'`

echo
echo
echo "⭐ Searching for installed conda"
echo
# Recover the path to conda on your machine
# First search the default '~/miniconda3' and '~/anaconda3' paths. If
# those do not exist, ask for user input
CONDA_DIR=`realpath ~/miniconda3`
if (test -z $CONDA_DIR) || [ ! -d $CONDA_DIR ]
then
  CONDA_DIR=`realpath ~/anaconda3`
fi

while (test -z $CONDA_DIR) || [ ! -d $CONDA_DIR ]
do
    echo "Could not find conda at: "$CONDA_DIR
    read -p "Please provide your conda install directory: " CONDA_DIR
    CONDA_DIR=`realpath $CONDA_DIR`
done

echo "Using conda conda found at: ${CONDA_DIR}/etc/profile.d/conda.sh"
source ${CONDA_DIR}/etc/profile.d/conda.sh

echo
echo
echo "⭐ Creating conda environment '${PROJECT_NAME}'"
echo
# Create deep_view_aggregation environment from yml
conda create --name ${PROJECT_NAME} python=${PYTHON} -y

# Activate the env
source ${CONDA_DIR}/etc/profile.d/conda.sh  
conda activate ${PROJECT_NAME}

echo
echo
echo "⭐ Installing conda and pip dependencies"
echo
conda install pip nb_conda_kernels -y
# Keep all CUDA components on the same 12.1 toolchain release.
# Mixing nvcc 12.1 with newer cudart/cccl headers breaks FRNN builds.
conda install -c nvidia \
    cuda-version=${CUDA} \
    cuda-cccl=${CUDA} \
    cuda-cudart=${CUDA_PATCH} \
    cuda-cudart-dev=${CUDA_PATCH} \
    cuda-nvcc=${CUDA_PATCH} -y
export CUDA_HOME=${CONDA_PREFIX}
export PATH=${CUDA_HOME}/bin:${PATH}

echo
echo
echo "⭐ Verifying CUDA from the conda environment"
echo
if [ ! -x "${CUDA_HOME}/bin/nvcc" ]
then
    echo "Could not find nvcc in the conda environment at ${CUDA_HOME}/bin/nvcc."
    exit 1
fi

CUDA_VERSION=`${CUDA_HOME}/bin/nvcc --version | grep release | sed 's/.* release //' | sed 's/, .*//'`
if [[ "${CUDA_VERSION}" != "${CUDA}" ]]
then
    echo "Found CUDA ${CUDA_VERSION} in the conda environment, expected ${CUDA}."
    exit 1
fi

pip install matplotlib
pip install plotly==5.9.0
pip install "jupyterlab>=3" "ipywidgets>=7.6" jupyter-dash
pip install "notebook>=5.3" "ipywidgets>=7.5"
pip install ipykernel
pip3 install torch==${TORCH} torchvision --index-url https://download.pytorch.org/whl/cu${CUDA_MAJOR}${CUDA_MINOR}
pip install torchmetrics==0.11.4
pip install pyg_lib torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-${TORCH}+cu${CUDA_MAJOR}${CUDA_MINOR}.html
pip install torch_geometric==2.3.0
pip install plyfile
pip install h5py
pip install colorhash
pip install seaborn
pip install numba
pip install pytorch-lightning
pip install pyrootutils
pip install hydra-core --upgrade
pip install hydra-colorlog
pip install hydra-submitit-launcher
pip install "rich<=14.0"
pip install torch_tb_profiler
pip install wandb
pip install open3d
pip install gdown
pip install ipyfilechooser
pip install torch-ransac3d
pip install pgeof
pip install pycut-pursuit
pip install pygrid-graph
pip install torch-graph-components

# PyTorch CUDA wheels place several CUDA development headers and libraries under
# site-packages/nvidia instead of ${CUDA_HOME}/include. Expose them before
# building FRNN and TorchSparse, whose setup.py files invoke PyTorch CUDAExtension.
PY_SITE=$(python - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)
CUDA_WHEEL_INCLUDES=(
    "${PY_SITE}/nvidia/cublas/include"
    "${PY_SITE}/nvidia/cusolver/include"
    "${PY_SITE}/nvidia/cusparse/include"
)
CUDA_WHEEL_LIBS=(
    "${PY_SITE}/nvidia/cublas/lib"
    "${PY_SITE}/nvidia/cusolver/lib"
    "${PY_SITE}/nvidia/cusparse/lib"
)
export CPATH="${CUDA_HOME}/include:$(IFS=:; echo "${CUDA_WHEEL_INCLUDES[*]}")${CPATH:+:${CPATH}}"
export LIBRARY_PATH="${CUDA_HOME}/lib:$(IFS=:; echo "${CUDA_WHEEL_LIBS[*]}")${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib:$(IFS=:; echo "${CUDA_WHEEL_LIBS[*]}")${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"

echo
echo
echo "⭐ Installing FRNN"
echo
git clone --recursive https://github.com/lxxue/FRNN.git src/dependencies/FRNN

# install a prefix_sum routine first
cd src/dependencies/FRNN/external/prefix_sum
pip install .

# install FRNN
cd ../../ # back to the {FRNN} directory
pip install .
cd ../../../

# install TorchSparse (optional)
if [[ "$INSTALL_TORCHSPARSE" == true ]]; then
    echo
    echo
    echo "⭐ Installing TorchSparse"
    echo
    git clone https://github.com/mit-han-lab/torchsparse.git src/dependencies/torchsparse
    pip install backports.cached-property
    pip install rootpath
    conda install -y google-sparsehash -c bioconda
    cd src/dependencies/torchsparse
    pip install .
    cd ../../../
fi

# let user know
echo
echo
echo "🚀 Successfully installed SPT"
