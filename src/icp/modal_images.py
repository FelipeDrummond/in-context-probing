"""Modal image for Isaac Sim 5.1 / Isaac Lab 2.3.2 (Python 3.11), headless.

Carried over from the earlier RoTO project, where this image was built and run on L4s.
"""

import modal

ISAACSIM = "5.1.0"
ISAACLAB = "2.3.2.post1"

isaac_image = (
  modal.Image.from_registry("nvidia/cuda:12.8.1-runtime-ubuntu22.04", add_python="3.11")
  .apt_install(
    # X/GL libs Kit loads even when headless, plus the Vulkan loader.
    "libglu1-mesa", "libgl1", "libegl1", "libxrender1", "libxt6", "libsm6",
    "libice6", "libxrandr2", "libxi6", "libxinerama1", "libxcursor1", "libvulkan1",
    "libgomp1",  # OpenMP runtime; Isaac's USD libraries fail to load without it
  )
  .pip_install(
    "torch==2.7.0", "torchvision==0.22.0",
    index_url="https://download.pytorch.org/whl/cu128",
  )
  .pip_install(
    f"isaaclab[isaacsim,all]=={ISAACLAB}",
    f"isaacsim[all,extscache]=={ISAACSIM}",
    extra_index_url="https://pypi.nvidia.com",
  )
  .env({
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "ACCEPT_EULA": "Y",
    "PRIVACY_CONSENT": "Y",
    "NVIDIA_DRIVER_CAPABILITIES": "all",
  })
  # rsl_rl imports GitPython, which fails without a git binary. Last, so earlier layers stay cached.
  .apt_install("git")
)

# Build steps must come before local files are added, so extend isaac_image, not this one.
icp_image = isaac_image.add_local_python_source("icp")
