"""Checks that this computer can run the local ECG digitizer: Python, packages, model files, CPU/GPU, RAM.
    python check_install.py
"""
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ok = True
print(f"Python {sys.version.split()[0]} ({sys.platform})")
if sys.version_info < (3, 10) or sys.version_info >= (3, 13):
    print("  ! Tested with Python 3.10-3.12. Other versions may fail to install PyTorch.")
for mod, pipname in [("torch", "torch"), ("torchvision", "torchvision"), ("numpy", "numpy"), ("scipy", "scipy"),
                     ("cv2", "opencv-python-headless"), ("PIL", "pillow"), ("fitz", "pymupdf"), ("matplotlib", "matplotlib"),
                     ("yaml", "pyyaml"), ("yacs", "yacs"), ("skimage", "scikit-image"), ("sklearn", "scikit-learn"),
                     ("networkx", "networkx"), ("torch_tps", "torch-tps"), ("psutil", "psutil"), ("tqdm", "tqdm")]:
    try:
        m = importlib.import_module(mod)
        print(f"  ok   {pipname:24s} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  MISSING {pipname:21s} -> pip install -r requirements.txt   ({type(e).__name__})")
for f in ["ecg_digitizer/openecg/weights/segmentation_unet_finetuned_main_v1.pt",
          "ecg_digitizer/openecg/weights/lead_name_unet_weights_07072025.pt"]:
    p = os.path.join(HERE, f)
    print(f"  {'ok  ' if os.path.exists(p) else 'MISSING'} {f} ({os.path.getsize(p) / 2**20:.0f} MB)" if os.path.exists(p) else f"  MISSING {f}")
    ok &= os.path.exists(p)
try:
    sys.path.insert(0, HERE)
    from ecg_digitizer.engine import hardware
    hw = hardware()
    print(f"  device: {hw['device'].upper()}" + (f" ({hw.get('gpu')}, {hw.get('gpu_memory_gb')} GB)" if hw["device"] == "cuda" else
                                                  f" ({hw.get('cpu_threads')} threads)") + f", internal resolution {hw['resample_size']} px")
    if "ram_total_gb" in hw:
        print(f"  RAM: {hw['ram_total_gb']} GB total, {hw['ram_free_gb']} GB free" +
              ("   ! less than 4 GB free: close other programs before running" if hw["ram_free_gb"] < 4 else ""))
except Exception as e:  # noqa: BLE001
    ok = False
    print(f"  hardware check failed: {e}")
print("\nREADY" if ok else "\nNOT READY: fix the items above")
sys.exit(0 if ok else 1)
