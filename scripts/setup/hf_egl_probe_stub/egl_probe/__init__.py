"""Pure-Python stand-in for egl_probe / hf-egl-probe.

The original compiles a C++ helper that test-renders on every EGL device to find usable ones. Here we only
count the EGL devices through libEGL's eglQueryDevicesEXT. Our runs choose the render device explicitly
with MUJOCO_EGL_DEVICE_ID (env.sh: CUDA_VISIBLE_DEVICES), so the per-device render test is not needed.
"""

import ctypes


def get_available_devices():
    try:
        egl = ctypes.CDLL("libEGL.so.1")
    except OSError:
        return []
    get_proc = egl.eglGetProcAddress
    get_proc.restype = ctypes.c_void_p
    get_proc.argtypes = [ctypes.c_char_p]
    addr = get_proc(b"eglQueryDevicesEXT")
    if not addr:
        return []
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))(addr)
    n = ctypes.c_int(0)
    if not query(0, None, ctypes.byref(n)):
        return []
    return list(range(n.value))
