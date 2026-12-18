"""Allow one WearGait analysis per Windows session without creating a lock file."""
import ctypes
import os
from ctypes import wintypes

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'

def single_worker(n):
    if n!=1:
        raise ValueError("WearGait is restricted to one worker.")
    return 1

def claim():
    """Keep the handle until process exit. Windows clears it on crashes too."""
    if os.name!='nt':
        return None
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    create=k.CreateMutexW
    create.argtypes=[ctypes.c_void_p,wintypes.BOOL,wintypes.LPCWSTR]
    create.restype=wintypes.HANDLE
    ctypes.set_last_error(0)
    handle=create(None,False,r'Local\WearGait_V1_185_analysis')
    err=ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(err)
    if err==183:
        k.CloseHandle.argtypes=[wintypes.HANDLE]
        k.CloseHandle(handle)
        raise SystemExit("Another WearGait job is active. No new job started.")
    return handle
