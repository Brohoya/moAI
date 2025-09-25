# Installation
The code of this project needs to run on Linux or WSL on Windows.

1. Clone the repository
```
git clone https://github.com/brohoya/moAI
cd moAI
```

2. Create the Conda environment
```
conda env create -f conda_env.yaml

```

3. Install dependencies
```
sudo apt-get update
sudo apt-get install -y \
  libgl1-mesa-dri mesa-utils libglx-mesa0 libopengl0 libegl1 \
  libx11-6 libxext6 libxrender1 libxcb1 libxcb-xinerama0 libxcb-cursor0 \
  libxkbcommon0 libxkbcommon-x11-0 qtbase5-dev
```

4. Clone MegaPose6d and create megapose module
```
git clone https://github.com/megapose6d/megapose6d.git
cd megapose6d && git submodule update --init
pip install -e .
```

5. Set environment variables (optional)
For convenience, the MegaPose data directory can be changed by setting the environment variable MEGAPOSE_DATA_DIR. For example the data for the inference example will be downloaded to MEGAPOSE_DATA_DIR/examples. If not set manually, the directory local_data/ under the project root will be used.












sudo apt-get update
sudo apt-get install -y \
  libgl1-mesa-dri mesa-utils libglx-mesa0 libopengl0 libegl1 \
  libx11-6 libxext6 libxrender1 libxcb1 libxcb-xinerama0 libxcb-cursor0 \
  libxkbcommon0 libxkbcommon-x11-0 qtbase5-dev