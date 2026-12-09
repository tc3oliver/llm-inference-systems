import glob, subprocess, sys, time
from torch.utils.cpp_extension import load
subprocess.run([sys.executable, "/src/hipify.py", "-p", "/work/proj2", "-o", "/work/hip2", "/work/proj2/rocm/bind_upstream.cu",
                "/work/proj2/rocm/skinny_gemms_wvsplitk.cu"], check=True, stdout=subprocess.DEVNULL)
src = glob.glob("/work/hip2/rocm/bind_upstream*.hip")[0]
t = time.time()
m = load(name="wvsk_upstream", sources=[src], build_directory="/work/ext2", extra_include_paths=["/work/hip2", "/work/hip2/rocm"],
         extra_cuda_cflags=["-O3", "--offload-arch=gfx942"])
print("BUILT", round(time.time() - t), "s")
