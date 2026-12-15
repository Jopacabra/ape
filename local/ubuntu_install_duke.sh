#!/bin/bash
# You should have already installed the prerequisites, e.g. with ubuntu_prereqs.sh
# You should have already made a conda environment called "ape" by default, e.g. by running
# the ubuntu_conda.sh script. Adjust VIRTUAL_ENV to your chosen name.

# Get directory of script
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

# Activate conda
export VIRTUAL_ENV='ape'
eval "$(conda shell.bash hook)"
conda activate $VIRTUAL_ENV

# Debug print of working directory
# Go to ape directory
cd $SCRIPT_DIR/..
pwd

echo $CONDA_PREFIX
###############
# Install hic #
###############
# required for soft particle v2 analysis
# subshell allows temporary environment modification
cd hic
(
  [[ $PY_FLAGS ]] && export CFLAGS=$PY_FLAGS CXXFLAGS=$PY_FLAGS
  exec pip install .  # exec python3 setup.py install
) || exit 1
cd $SCRIPT_DIR/..

######################
# Install freestream #
######################
# required before installing osu-hydro
# subshell allows temporary environment modification
cd freestream
echo "Generating pyproject.toml..."  # This file just tells pip to include Cython in its build environment.
cat << 'EOF' > pyproject.toml
[build-system]
requires = ["setuptools>=40.8.0", "wheel", "Cython"]
build-backend = "setuptools.build_meta"
EOF
(
  [[ $PY_FLAGS ]] && export CFLAGS=$PY_FLAGS CXXFLAGS=$PY_FLAGS
  exec pip install .  #exec python3 setup.py install
) || exit 1
cd $SCRIPT_DIR/..

# Install frzout - required before installing osu-hydro
cd frzout
(
  [[ $PY_FLAGS ]] && export CFLAGS=$PY_FLAGS CXXFLAGS=$PY_FLAGS
  exec python3 setup.py install
) || exit 1
cd $SCRIPT_DIR/..

##########################
# Build & Install trento #
##########################
cd trento
# Remove the build, if present
if [[ -d build ]]; then
      rm -rf build
fi
# Create and enter build directory
mkdir build && cd build
# Generate cmake business
# Note that we install as root but run in the read-only file system without root.
# We install into /usr so we can access the binaries
# We select to set native architecture optimization off.
# This causes problems with many osg job sites.
# We only call trento once, and it accounts for insignificant portion of compute time.
# Better to be safe than save a few seconds.
cmake -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=True ..
# Install the module
make install
# Leave
cd $SCRIPT_DIR/..

#############################
# Build & Install osu-hydro #
#############################
chmod +x "$SCRIPT_DIR/../osu-hydro/eos/eos.py"  # Makes sure the python eos.py file is executable
cd osu-hydro
# Remove the build, if present
if [[ -d build ]]; then
      rm -rf build
fi
# Create and enter build directory
mkdir build && cd build
# Generate cmake business
# Note that we install as root but run in the read-only file system without root.
# We install into /usr so we can access the binaries
# We select to set native architecture optimization off.
# This causes problems with many osg job sites.
cmake -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 ..
# Install the module
make install
# Leave
cd $SCRIPT_DIR/..

#########################
# Build & Install UrQMD #
#########################
cd urqmd-afterburner
# Remove the build, if present
if [[ -d build ]]; then
      rm -rf build
fi
# Create and enter build directory
mkdir build && cd build
# Generate cmake business
# Note that we install as root but run in the read-only file system without root.
# We install into /usr so we can access the binaries
# We select to set native architecture optimization off.
# This causes problems with many osg job sites.
cmake -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" -DCMAKE_Fortran_FLAGS=-fallow-argument-mismatch -DCMAKE_POLICY_VERSION_MINIMUM=3.5 ..
# Install the module
make install
cd $SCRIPT_DIR/..
