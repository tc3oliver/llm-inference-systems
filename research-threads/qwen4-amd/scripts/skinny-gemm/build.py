import glob, os, subprocess, sys, time
from torch.utils.cpp_extension import load
subprocess.run([sys.executable, "/src/hipify.py", "-p", "/work/proj", "-o", "/work/hip", "/work/proj/rocm/wvsk_sweep.cu"], check=True,
               stdout=subprocess.DEVNULL)
src = (glob.glob("/work/hip/rocm/wvsk_sweep*.hip") + glob.glob("/work/hip/rocm/wvsk_sweep.cu"))[0]
print("SRC", src)
t = time.time()
m = load(name="wvsk_sweep", sources=[src], build_directory="/work/ext",
         extra_include_paths=["/work/hip", "/work/hip/rocm"],
         extra_cuda_cflags=["-O3", "--offload-arch=gfx942"] + (["-Rpass-analysis=kernel-resource-usage"] if os.environ.get("RESOURCE") else []),
         verbose=os.environ.get("V") == "1")
print("BUILT", round(time.time() - t), "s", m.__file__)
