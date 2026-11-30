"""Windows CPU-only service benchmark; does not simulate Linux cgroup accounting."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT.parent / 'pawsadaan-ai-service-v2'
sys.path.insert(0, str(ROOT / 'runs/render_cpu_packages'))
sys.path.insert(0, str(SERVICE))
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['AI_SERVICE_TOKEN'] = 'local-memory-check-only'

class MemoryCounters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in [
            'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
            'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage']]

kernel = ctypes.WinDLL('kernel32', use_last_error=True)
psapi = ctypes.WinDLL('psapi', use_last_error=True)
kernel.GetCurrentProcess.restype = wintypes.HANDLE
psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

def memory(stage):
    result = MemoryCounters()
    result.cb = ctypes.sizeof(result)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(result), result.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    print(json.dumps(dict(stage=stage,
        resident_mib=round(result.WorkingSetSize / 2**20, 1),
        peak_resident_mib=round(result.PeakWorkingSetSize / 2**20, 1),
        private_committed_mib=round(result.PrivateUsage / 2**20, 1))), flush=True)

if sys.argv[1] == 'prepare':
    from PIL import Image
    for size in [(640,480), (4000,3000), (5000,4000)]:
        path = ROOT / 'runs' / f'memory-check-{size[0]}x{size[1]}.jpg'
        Image.new('RGB', size, (70,110,90)).save(path)
    sys.exit(0)

memory('python')
started = time.perf_counter()
import torch
from fastapi.testclient import TestClient
from main import app
print(json.dumps(dict(torch_version=torch.__version__, torch_path=torch.__file__,
                      cuda_build=torch.version.cuda)), flush=True)
assert torch.version.cuda is None
memory('imports')
with TestClient(app) as client:
    memory('model_ready')
    print(json.dumps(dict(startup_seconds=round(time.perf_counter()-started,3))), flush=True)
    path = ROOT / 'runs' / f'memory-check-{sys.argv[1]}.jpg'
    for iteration in range(3):
        started = time.perf_counter()
        with path.open('rb') as image:
            response = client.post('/embed',files={'file':('sample.jpg',image,'image/jpeg')},
                headers={'X-PawSaDaan-AI-Token':'local-memory-check-only'})
        response.raise_for_status()
        assert len(response.json()['embedding']) == 512
        print(json.dumps(dict(image=sys.argv[1],iteration=iteration+1,
                             seconds=round(time.perf_counter()-started,3))),flush=True)
        memory('after_inference')
