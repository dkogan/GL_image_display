#pragma once

// self-test stuff. Written by Claude

// Shared pieces of the GL_image_display self-tests (the glut and C++/FLTK
// versions; the Python version re-implements the same checks). These tests
// render a known synthetic image into a real window on the real graphics
// hardware, read the framebuffer back, and probe individual pixels. They exit
// with a nonzero status if anything is wrong. Run them with "make test"
//
// The test image is square, with 4 differently-colored quadrants. The overlay is
// one red horizontal line segment in the upper half. Frames rendered:
//
//   FRAME_NORMAL:  as-is
//   FRAME_FLIPPED: flip_x and flip_y: the quadrants swap diagonally
//   FRAME_ZOOMED:  zoomed into the top-left quadrant: it fills the viewport
//
// Pixel probes use a small color tolerance, to allow for different drivers and
// texture-filtering implementations. The image is shown at the largest square
// that fits in the viewport, centered; anything outside is expected to be black

// This must be included BEFORE any FLTK header: epoxy wants to be first
#include <epoxy/gl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "GL_image_display.h"

#define SELFTEST_IMAGE_N 128   // image is NxN
#define SELFTEST_TOLERANCE 0   // per-channel, out of 255. 0 means exact

// image-pixel coordinates of the horizontal line segment: y = LINE_Y, x in
// [LINE_X0,LINE_X1]. It is entirely inside the top-right quadrant, and entirely
// outside the zoomed-in view
#define SELFTEST_LINE_Y  16
#define SELFTEST_LINE_X0 80
#define SELFTEST_LINE_X1 120

typedef enum { FRAME_NORMAL, FRAME_FLIPPED, FRAME_ZOOMED } selftest_frame_t;

static const uint8_t selftest_blue[3]    = {  0,  0,255};
static const uint8_t selftest_green[3]   = {  0,255,  0};
static const uint8_t selftest_white[3]   = {255,255,255};
static const uint8_t selftest_magenta[3] = {255,  0,255};
static const uint8_t selftest_red[3]     = {255,  0,  0};
static const uint8_t selftest_black[3]   = {  0,  0,  0};

// Fills a SELFTEST_IMAGE_N x SELFTEST_IMAGE_N contiguous BGR image: blue
// top-left, green top-right, white bottom-left, magenta bottom-right
static inline
void selftest_make_image(uint8_t* bgr)
{
    for(int y=0; y<SELFTEST_IMAGE_N; y++)
        for(int x=0; x<SELFTEST_IMAGE_N; x++)
        {
            const uint8_t* rgb =
                y < SELFTEST_IMAGE_N/2 ?
                (x < SELFTEST_IMAGE_N/2 ? selftest_blue  : selftest_green) :
                (x < SELFTEST_IMAGE_N/2 ? selftest_white : selftest_magenta);
            uint8_t* p = &bgr[3*(y*SELFTEST_IMAGE_N + x)];
            p[0] = rgb[2];
            p[1] = rgb[1];
            p[2] = rgb[0];
        }
}

// Reads back the current framebuffer, returning a malloc()ed WxHx3 RGB buffer
// with the TOP row first, or NULL on error. The context must be current. Reads
// whatever GL_READ_BUFFER is: this is the back buffer for a double-buffered
// window, so it must be called after rendering and BEFORE the buffer swap
static inline
uint8_t* selftest_readback(int W, int H)
{
    uint8_t* bottomup = (uint8_t*)malloc((size_t)W*H*3);
    uint8_t* topdown  = (uint8_t*)malloc((size_t)W*H*3);
    if(!bottomup || !topdown)
        return NULL;

    glFinish();
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0,0, W,H, GL_RGB, GL_UNSIGNED_BYTE, bottomup);
    for(int y=0; y<H; y++)
        memcpy(&topdown[3*W*y], &bottomup[3*W*(H-1-y)], (size_t)3*W);
    free(bottomup);
    return topdown;
}

// Drains and reports the GL error queue. Returns the number of errors. Note
// that the library itself already assert()s on GL errors
static inline
int selftest_drain_gl_errors(const char* where)
{
    int N = 0;
    GLenum e;
    while((e = glGetError()) != GL_NO_ERROR && N < 100)
    {
        fprintf(stderr, "FAIL: GL error %#x at %s\n", e, where);
        N++;
    }
    return N;
}

static inline
void selftest_print_gl_info(void)
{
    printf("GL_VENDOR:   %s\nGL_RENDERER: %s\nGL_VERSION:  %s\n",
           (const char*)glGetString(GL_VENDOR),
           (const char*)glGetString(GL_RENDERER),
           (const char*)glGetString(GL_VERSION));
}

static inline
int selftest_probe(const uint8_t* rgb, int W, int H,
                   const char* name,
                   int x, int y,
                   const uint8_t* expected)
{
    if(x < 0 || x >= W || y < 0 || y >= H)
    {
        fprintf(stderr, "FAIL: %s: probe (%d,%d) outside the %dx%d viewport\n",
                name, x,y,W,H);
        return 1;
    }
    const uint8_t* p = &rgb[3*(y*W + x)];
    for(int i=0; i<3; i++)
    {
        int d = (int)p[i] - (int)expected[i];
        if(d < -SELFTEST_TOLERANCE || d > SELFTEST_TOLERANCE)
        {
            fprintf(stderr,
                    "FAIL: %s: pixel (%d,%d) is (%d,%d,%d); expected (%d,%d,%d) +- %d\n",
                    name, x,y, p[0],p[1],p[2],
                    expected[0],expected[1],expected[2], SELFTEST_TOLERANCE);
            return 1;
        }
    }
    return 0;
}

// Checks a top-down WxHx3 RGB frame. Returns the number of failed checks
static inline
int selftest_check_frame(const uint8_t* rgb, int W, int H,
                         selftest_frame_t frame,
                         const char* frame_name)
{
    int N = 0;

    // The image is displayed in the largest centered square
    const int sq = W < H ? W : H;
    const int x0 = (W - sq)/2;
    const int y0 = (H - sq)/2;

#define PROBE(name, fx, fy, color) \
    N += selftest_probe(rgb,W,H, name, x0 + (int)((fx)*sq), y0 + (int)((fy)*sq), color)

    if(frame == FRAME_ZOOMED)
    {
        // The top-left quadrant (blue) fills the square
        PROBE("zoomed center",       0.50, 0.50, selftest_blue);
        PROBE("zoomed top-left",     0.05, 0.05, selftest_blue);
        PROBE("zoomed top-right",    0.95, 0.05, selftest_blue);
        PROBE("zoomed bottom-left",  0.05, 0.95, selftest_blue);
        PROBE("zoomed bottom-right", 0.95, 0.95, selftest_blue);
    }
    else
    {
        const bool f = (frame == FRAME_FLIPPED);
        PROBE("top-left quadrant",     0.25, 0.25, f ? selftest_magenta : selftest_blue);
        PROBE("top-right quadrant",    0.75, 0.25, f ? selftest_white   : selftest_green);
        PROBE("bottom-left quadrant",  0.25, 0.75, f ? selftest_green   : selftest_white);
        PROBE("bottom-right quadrant", 0.75, 0.75, f ? selftest_blue    : selftest_magenta);

        if(frame == FRAME_NORMAL)
        {
            // The overlay line. Lines are 1 pixel wide, so I look for a red
            // pixel in a small vertical window around where it should be, and
            // check that the pixels farther away are the quadrant color
            const double fx = (0.5*(SELFTEST_LINE_X0 + SELFTEST_LINE_X1) + 0.5) / SELFTEST_IMAGE_N;
            const double fy = ((double)SELFTEST_LINE_Y + 0.5) / SELFTEST_IMAGE_N;
            const int    xl = x0 + (int)(fx*sq);
            const int    yl = y0 + (int)(fy*sq);

            bool found = false;
            for(int dy=-2; dy<=2 && !found; dy++)
            {
                const uint8_t* p = &rgb[3*((yl+dy)*W + xl)];
                found = p[0] >= 255-SELFTEST_TOLERANCE &&
                        p[1] <=     SELFTEST_TOLERANCE &&
                        p[2] <=     SELFTEST_TOLERANCE;
            }
            if(!found)
            {
                fprintf(stderr, "FAIL: overlay line: no red pixel near (%d,%d)\n", xl, yl);
                N++;
            }
            N += selftest_probe(rgb,W,H, "above overlay line", xl, yl - sq/16, selftest_green);
            N += selftest_probe(rgb,W,H, "below overlay line", xl, yl + sq/16, selftest_green);
        }
    }

    // When zoomed in, the image extends past the square, so there's no letterbox
    if(frame != FRAME_ZOOMED && x0 > 0)
    {
        PROBE("letterbox left",  -0.02, 0.5, selftest_black);
        PROBE("letterbox right",  1.02, 0.5, selftest_black);
    }
    if(frame != FRAME_ZOOMED && y0 > 0)
    {
        PROBE("letterbox top",    0.5, -0.02, selftest_black);
        PROBE("letterbox bottom", 0.5,  1.02, selftest_black);
    }
#undef PROBE

    printf("%s %s\n", N ? "FAIL" : "ok  ", frame_name);
    return N;
}
