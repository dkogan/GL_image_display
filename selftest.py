r'''Helpers for the GL_image_display self-tests (Python version)

This is the Python counterpart of selftest.h: it has the same test image, the
same pixel probes and the same tolerance. The self-tests render a known image
into a real window on the real graphics hardware, read the framebuffer back, and
probe individual pixels. See selftest.h for a description of the frames. Used by
GL_image_display-test-fltk.py --check, which "make test" runs

Failures are counted in selftest.failures, and printed to stderr as they happen

Written by Claude

'''

import sys
import ctypes
import ctypes.util
import numpy as np

N          = 128     # image is NxN
TOLERANCE  = 0      # per-channel, out of 255. 0 means exact
LINE_Y     = 16
LINE_X0    = 80
LINE_X1    = 120

# GL entry points. Python's fltk doesn't expose glReadPixels(), and PyOpenGL
# isn't a dependency, so I talk to libGL directly. The right context has been
# made current by the time I call these
libGL = ctypes.CDLL(ctypes.util.find_library('GL') or 'libGL.so.1')
libGL.glGetString.restype = ctypes.c_char_p
GL_VENDOR, GL_RENDERER, GL_VERSION = 0x1F00, 0x1F01, 0x1F02
GL_RGB, GL_UNSIGNED_BYTE, GL_PACK_ALIGNMENT = 0x1907, 0x1401, 0x0D05

blue    = (  0,  0,255)
green   = (  0,255,  0)
white   = (255,255,255)
magenta = (255,  0,255)
red     = (255,  0,  0)
black   = (  0,  0,  0)

failures = 0
def fail(msg):
    global failures
    failures += 1
    print(f"FAIL: {msg}", file=sys.stderr)


def make_image():
    # BGR; blue top-left, green top-right, white bottom-left, magenta bottom-right
    image = np.zeros((N,N,3), dtype=np.uint8)
    for (y,x),rgb in ((( 0, 0),blue),
                      (( 0,N//2),green),
                      ((N//2, 0),white),
                      ((N//2,N//2),magenta)):
        image[y:y+N//2, x:x+N//2, :] = rgb[::-1]
    return image


def read_frame(widget):
    r'''Returns a (H,W,3) RGB array, top row first

    Must be called right after rendering, before any buffer swap. I call
    widget.draw() directly, which renders into the current buffer
    '''
    widget.make_current()
    widget.draw()

    w,h = widget.pixel_w(), widget.pixel_h()
    buf = (ctypes.c_ubyte * (w*h*3))()
    libGL.glFinish()
    libGL.glPixelStorei(GL_PACK_ALIGNMENT, 1)
    libGL.glReadPixels(0,0, w,h, GL_RGB, GL_UNSIGNED_BYTE, buf)
    err = libGL.glGetError()
    if err != 0:
        fail(f"GL error {err:#x} while reading the framebuffer")
    return np.frombuffer(buf, dtype=np.uint8).reshape(h,w,3)[::-1]


def probe(frame, name, x,y, expected):
    h,w = frame.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        fail(f"{name}: probe ({x},{y}) outside the {w}x{h} viewport")
        return
    p = frame[y,x].astype(int)
    if np.any(np.abs(p - np.array(expected)) > TOLERANCE):
        fail(f"{name}: pixel ({x},{y}) is {tuple(p)}; expected {expected} +- {TOLERANCE}")


def check_frame(frame, kind, name):
    nfail0 = failures
    h,w = frame.shape[:2]
    sq  = min(w,h)
    x0  = (w - sq)//2
    y0  = (h - sq)//2

    def P(name, fx,fy, color):
        probe(frame, name, x0 + int(fx*sq), y0 + int(fy*sq), color)

    if kind == 'zoomed':
        for n,fx,fy in (('center',       0.50,0.50),
                        ('top-left',     0.05,0.05),
                        ('top-right',    0.95,0.05),
                        ('bottom-left',  0.05,0.95),
                        ('bottom-right', 0.95,0.95)):
            P(f"zoomed {n}", fx,fy, blue)
    else:
        f = (kind == 'flipped')
        P("top-left quadrant",     0.25,0.25, magenta if f else blue)
        P("top-right quadrant",    0.75,0.25, white   if f else green)
        P("bottom-left quadrant",  0.25,0.75, green   if f else white)
        P("bottom-right quadrant", 0.75,0.75, blue    if f else magenta)

        if kind == 'normal':
            fx = (0.5*(LINE_X0+LINE_X1) + 0.5)/N
            fy = (LINE_Y + 0.5)/N
            xl = x0 + int(fx*sq)
            yl = y0 + int(fy*sq)
            found = any(np.all(np.abs(frame[yl+dy,xl].astype(int) - red) <= TOLERANCE)
                        for dy in range(-2,3))
            if not found:
                fail(f"overlay line: no red pixel near ({xl},{yl})")
            probe(frame, "above overlay line", xl, yl - sq//16, green)
            probe(frame, "below overlay line", xl, yl + sq//16, green)

    if kind != 'zoomed':
        if x0 > 0:
            P("letterbox left",  -0.02,0.5, black)
            P("letterbox right",  1.02,0.5, black)
        if y0 > 0:
            P("letterbox top",    0.5,-0.02, black)
            P("letterbox bottom", 0.5, 1.02, black)

    print(("FAIL" if failures > nfail0 else "ok  "), name)


def print_gl_info():
    r'''Print the GL vendor/renderer/version. The context must be current'''
    for n,k in (('GL_VENDOR',GL_VENDOR),('GL_RENDERER',GL_RENDERER),('GL_VERSION',GL_VERSION)):
        print(f"{n+':':<12} {libGL.glGetString(k).decode()}")
