"""
check_environment.py - CampusSecurityAI Environment & Hardware Verification
Validates Python runtime, core computer vision dependencies, GPU acceleration, and CPU fallback.
"""

import sys
import platform
import time

def print_section(title):
    print("\n" + "=" * 65)
    print(f" {title}")
    print("=" * 65)

def check_system():
    print_section("1. System & Runtime Information")
    print(f"OS:                {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Platform:          {platform.platform()}")
    print(f"Architecture:      {platform.machine()}")
    print(f"Python Version:    {sys.version.split()[0]} ({sys.version})")
    print(f"Python Executable: {sys.executable}")

def check_dependencies():
    print_section("2. Package Dependencies")
    status = {}

    # PyTorch
    try:
        import torch
        status['torch'] = torch.__version__
        print(f"[PASS] PyTorch:      {torch.__version__}")
    except ImportError as e:
        status['torch'] = None
        print(f"[FAIL] PyTorch:      NOT INSTALLED ({e})")

    # Torchvision
    try:
        import torchvision
        status['torchvision'] = torchvision.__version__
        print(f"[PASS] Torchvision:  {torchvision.__version__}")
    except ImportError as e:
        status['torchvision'] = None
        print(f"[WARN] Torchvision:  NOT INSTALLED ({e})")

    # OpenCV
    try:
        import cv2
        status['opencv'] = cv2.__version__
        print(f"[PASS] OpenCV (cv2): {cv2.__version__}")
    except ImportError as e:
        status['opencv'] = None
        print(f"[FAIL] OpenCV (cv2): NOT INSTALLED ({e})")

    # Ultralytics
    try:
        import ultralytics
        status['ultralytics'] = ultralytics.__version__
        print(f"[PASS] Ultralytics:  {ultralytics.__version__}")
    except ImportError as e:
        status['ultralytics'] = None
        print(f"[FAIL] Ultralytics:  NOT INSTALLED ({e})")

    # NumPy
    try:
        import numpy as np
        status['numpy'] = np.__version__
        print(f"[PASS] NumPy:        {np.__version__}")
    except ImportError as e:
        status['numpy'] = None
        print(f"[FAIL] NumPy:        NOT INSTALLED ({e})")

    return status

def check_cuda_and_gpu():
    print_section("3. Hardware & GPU Acceleration")
    try:
        import torch
    except ImportError:
        print("[FAIL] Cannot check CUDA/GPU: PyTorch is not installed.")
        return False

    cuda_available = torch.cuda.is_available()
    cuda_build_version = torch.version.cuda
    device_count = torch.cuda.device_count()

    print(f"CUDA Available:          {cuda_available}")
    print(f"PyTorch CUDA Build:      {cuda_build_version if cuda_build_version else 'None (CPU build)'}")
    print(f"CUDA Device Count:       {device_count}")

    if cuda_available and device_count > 0:
        for idx in range(device_count):
            gpu_name = torch.cuda.get_device_name(idx)
            props = torch.cuda.get_device_properties(idx)
            total_mem_gb = props.total_memory / (1024 ** 3)
            print(f"Device [{idx}]:              {gpu_name}")
            print(f"  - Compute Capability:  {props.major}.{props.minor}")
            print(f"  - Total VRAM:          {total_mem_gb:.2f} GB")
            print(f"  - Multi-Processors:    {props.multi_processor_count}")
        return True
    else:
        print("[INFO] No CUDA-enabled GPU available to PyTorch.")
        return False

def verify_computations():
    print_section("4. Tensor Computation Verification")
    try:
        import torch
    except ImportError:
        print("[FAIL] Cannot run computations: PyTorch is not installed.")
        return False, False

    # CPU Computation Test
    cpu_ok = False
    try:
        t0 = time.perf_counter()
        cpu_a = torch.randn(500, 500, device='cpu')
        cpu_b = torch.randn(500, 500, device='cpu')
        cpu_c = torch.matmul(cpu_a, cpu_b)
        elapsed_cpu = (time.perf_counter() - t0) * 1000
        assert not torch.isnan(cpu_c).any(), "NaN in CPU result"
        print(f"[PASS] CPU Computation: Verified 500x500 matmul in {elapsed_cpu:.2f} ms")
        cpu_ok = True
    except Exception as e:
        print(f"[FAIL] CPU Computation failed: {e}")

    # GPU Computation Test
    gpu_ok = False
    if torch.cuda.is_available():
        try:
            device = torch.device('cuda:0')
            # Warmup & actual tensor test
            t0 = time.perf_counter()
            gpu_a = torch.randn(500, 500, device=device)
            gpu_b = torch.randn(500, 500, device=device)
            gpu_c = torch.matmul(gpu_a, gpu_b)
            torch.cuda.synchronize(device)
            elapsed_gpu = (time.perf_counter() - t0) * 1000
            assert not torch.isnan(gpu_c).any(), "NaN in GPU result"
            print(f"[PASS] GPU Computation: Verified 500x500 matmul on {torch.cuda.get_device_name(0)} in {elapsed_gpu:.2f} ms")
            gpu_ok = True
        except Exception as e:
            print(f"[FAIL] GPU Computation failed during execution: {e}")
    else:
        print("[INFO] GPU computation skipped: CUDA is not available.")

    return cpu_ok, gpu_ok

def main():
    print("=" * 65)
    print(" CampusSecurityAI - Environment Verification Tool")
    print("=" * 65)

    check_system()
    pkg_status = check_dependencies()
    cuda_present = check_cuda_and_gpu()
    cpu_ok, gpu_ok = verify_computations()

    print_section("5. Overall Environment Summary")
    has_core_pkgs = all([
        pkg_status.get('torch'),
        pkg_status.get('opencv'),
        pkg_status.get('ultralytics'),
        pkg_status.get('numpy')
    ])

    if has_core_pkgs:
        print("[STATUS] Core packages: OK")
    else:
        print("[STATUS] Core packages: INCOMPLETE")

    if cpu_ok:
        print("[STATUS] CPU fallback: OPERATIONAL")
    else:
        print("[STATUS] CPU fallback: FAILED")

    if cuda_present and gpu_ok:
        print("[STATUS] GPU Acceleration: ACTIVE & VERIFIED")
    elif cuda_present and not gpu_ok:
        print("[STATUS] GPU Acceleration: ERROR (Hardware detected but tensor execution failed)")
    else:
        print("[STATUS] GPU Acceleration: NOT AVAILABLE (Operating on CPU Fallback)")

    print("=" * 65)

    # Return exit code: 0 if essential parts work, 1 if critical dependencies or fallback fail
    if has_core_pkgs and cpu_ok:
        print(">> Environment verification PASSED.")
        return 0
    else:
        print(">> Environment verification FAILED.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
