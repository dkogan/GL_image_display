#!/usr/bin/python3

# This is the Python Fl_Gl_Image_Widget FLTK widget sample program. The C++ test
# program is separate, and lives in GL_image_display-test-fltk.cc
#
# Interactive: GL_image_display-test-fltk.py image
# Self-test:   GL_image_display-test-fltk.py --check
#
# The self-test renders known images into the same window, reads the
# framebuffer back and checks pixel values. It exits nonzero on any failure. It
# does the same checks as the C++ version: see selftest.h for details.
# "make test" runs it
# Written by Claude

import sys
from fltk import *
from Fl_Gl_Image_Widget import Fl_Gl_Image_Widget

import numpy as np

import selftest

# The window is created by make_window(), which sets this
status = None


class Fl_Gl_Image_Widget_Derived(Fl_Gl_Image_Widget):

    def handle(self, event):
        if event == FL_ENTER:
            return 1
        if event == FL_MOVE:
            try:
                qi = self.map_pixel_image_from_viewport( (Fl.event_x(),Fl.event_y()), )
                status.value(f"{qi[0]:.2f},{qi[1]:.2f}")
            except:
                status.value("")
        if event == FL_PUSH:
            try:
                x,y = self.map_pixel_image_from_viewport( (Fl.event_x(),Fl.event_y()), )
            except:
                return super().handle(event)

            self.set_lines( dict(points =
                                 np.array( (((x - 50, y),
                                             (x + 50, y)),
                                            ((x,      y - 50),
                                             (x,      y + 50))),
                                           dtype=np.float32),
                                 color_rgb = np.array((1,0,0), dtype=np.float32) ))
            self.redraw()

        return super().handle(event)


def make_window(double_buffered = True):
    global status
    window = Fl_Window(800, 600, "Image display with Fl_Gl_Image_Widget")
    image  = Fl_Gl_Image_Widget_Derived(0,0, 800,580, double_buffered)
    status = Fl_Output(0,580,800,20)
    window.resizable(image)
    window.end()
    return window, image


def run_interactive(image_filename):
    window, image = make_window()
    window.show()

    if 1:
        image.update_image(image_filename   = image_filename,
                           decimation_level = 0)
    else:
        import cv2
        image.update_image(image_data       = cv2.imread(image_filename),
                           decimation_level = 0)

    Fl.run()


######################### self-test #########################

def selftest_run(double_buffered):
    print(f"--- double_buffered={double_buffered} ---")

    window, widget = make_window(double_buffered)

    N     = selftest.N
    image = selftest.make_image()
    line  = dict(points    = np.array((((selftest.LINE_X0,selftest.LINE_Y),
                                        (selftest.LINE_X1,selftest.LINE_Y)),),
                                      dtype=np.float32),
                 color_rgb = np.array((1,0,0), dtype=np.float32))

    # Before show(): deferred until the GL context exists
    if not widget.update_image(image_data = image, decimation_level = 0):
        selftest.fail("update_image() before show()")
        return
    widget.set_lines(line)

    window.show()
    for i in range(50):
        Fl.wait(0.01)
        if widget.valid():
            break
    else:
        selftest.fail("the window never drew")
        return

    widget.make_current()
    if double_buffered:
        selftest.print_gl_info()

    c = (N-1)/2
    widget.set_panzoom(c,c, N)
    selftest.check_frame(selftest.read_frame(widget), 'normal', 'normal')

    widget.update_image(image_data = image, decimation_level = 0, flip_x = True, flip_y = True)
    widget.set_lines()
    selftest.check_frame(selftest.read_frame(widget), 'flipped', 'flipped')

    widget.update_image(image_data = image, decimation_level = 0)
    widget.set_panzoom((N//2-1)/2, (N//2-1)/2, N//2)
    selftest.check_frame(selftest.read_frame(widget), 'zoomed', 'zoomed')

    # The coordinate mapping should agree with what was rendered
    x,y = widget.map_pixel_viewport_from_image(((N//2-1)/2, (N//2-1)/2))
    if abs(x - (widget.pixel_w()-1)/2) > 1 or abs(y - (widget.pixel_h()-1)/2) > 1:
        selftest.fail(f"map_pixel_viewport_from_image() gave ({x},{y}); expected the viewport center")

    window.hide()



def run_selftest():
    # The widget is double-buffered by default, but the library has a
    # single-buffered mode as a workaround for some drivers. Test both
    selftest_run(True)
    selftest_run(False)

    if selftest.failures:
        print(f"Python FLTK self-test FAILED: {selftest.failures} failed checks", file=sys.stderr)
        sys.exit(1)
    print("Python FLTK self-test passed")


if len(sys.argv) == 2 and sys.argv[1] == '--check':
    run_selftest()
elif len(sys.argv) == 2:
    run_interactive(sys.argv[1])
else:
    print("Need image to display on the commandline, or --check to run the self-test",
          file=sys.stderr)
    sys.exit(1)
