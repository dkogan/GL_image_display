// Tests the one-time GLUT-based opengl render.
//
// Interactive: GL_image_display-test-glut image [image2]
// Self-test:   GL_image_display-test-glut --check
//
// The self-test renders known images into a real window, reads the framebuffer
// back and checks pixel values (see selftest.h). It exits nonzero on any
// failure. "make test" runs it
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <getopt.h>
#include <string.h>
#include <math.h>
#include <epoxy/gl.h>
#include <GL/freeglut.h>

#include "GL_image_display.h"
#include "util.h"

#include "selftest.h"

static GL_image_display_context_t ctx;
static char**                     images;
static int                        i_image;


static
void timerfunc(int cookie __attribute__((unused)))
{
    i_image = 1 - i_image;

    if( !GL_image_display_update_image(&ctx,0,
                                       images[i_image],
                                       NULL,0,0,0,0) )
    {
        fprintf(stderr, "GL_image_display_update_image() failed\n");
        return;
    }

    glutPostRedisplay();
    glutTimerFunc(1000, timerfunc, 0);
}

static
void window_display(void)
{
    GL_image_display_redraw(&ctx);
    glutSwapBuffers();
}

static
void window_keyPressed(unsigned char key,
                       int x __attribute__((unused)) ,
                       int y __attribute__((unused)) )
{
    switch (key)
    {
    case 'q':
    case 27:
        // Need both to avoid a segfault. This works differently with
        // different opengl drivers
#ifndef __APPLE__
        glutExit();
#endif
        exit(0);
    }

    glutPostRedisplay();
}

static
void _GL_image_display_resized(int width, int height)
{
    GL_image_display_resize_viewport(&ctx, width, height);
}

static
int render_and_check(selftest_frame_t frame, const char* name)
{
    if(!GL_image_display_redraw(&ctx))
    {
        fprintf(stderr, "FAIL: GL_image_display_redraw() failed for '%s'\n", name);
        return 1;
    }
    int N = selftest_drain_gl_errors(name);

    int w = glutGet(GLUT_WINDOW_WIDTH);
    int h = glutGet(GLUT_WINDOW_HEIGHT);
    uint8_t* rgb = selftest_readback(w,h);
    if(rgb == NULL)
    {
        fprintf(stderr, "FAIL: couldn't read the framebuffer\n");
        return 1;
    }
    N += selftest_drain_gl_errors("glReadPixels");
    N += selftest_check_frame(rgb, w,h, frame, name);
    free(rgb);
    return N;
}

// Assumes GL_image_display_init() has been called, and the glut callbacks have
// been registered
static
int run_selftest(void)
{
    static const int W = 800;
    static const int H = 600;

    int N = 0;

    selftest_print_gl_info();

    // The window is created at some default size. I want a non-square window
    // to test the letterboxing. The window manager may or may not honor this,
    // so I use whatever size I end up with. The reshape callback tells the
    // library about the viewport
    glutReshapeWindow(W,H);
    for(int i=0; i<20; i++)
    {
        glutMainLoopEvent();
        glutPostRedisplay();
    }
    int w = glutGet(GLUT_WINDOW_WIDTH);
    int h = glutGet(GLUT_WINDOW_HEIGHT);
    printf("window size: %dx%d\n", w,h);

    uint8_t image[SELFTEST_IMAGE_N*SELFTEST_IMAGE_N*3];
    selftest_make_image(image);

    const float line_points[] = { SELFTEST_LINE_X0, SELFTEST_LINE_Y,
                                  SELFTEST_LINE_X1, SELFTEST_LINE_Y };
    const GL_image_display_line_segments_t line =
        { .segments = {.Nsegments = 1, .color_rgb = {1.f,0.f,0.f}},
          .points   = line_points };

    const double c = (SELFTEST_IMAGE_N-1)/2.;

    ////// Normal
    if(!GL_image_display_update_image2(&ctx, 0, false,false,
                                       NULL, (char*)image,
                                       SELFTEST_IMAGE_N,SELFTEST_IMAGE_N, 24, 0) ||
       !GL_image_display_set_panzoom(&ctx, c,c, SELFTEST_IMAGE_N) ||
       !GL_image_display_set_lines(&ctx, &line, 1))
    {
        fprintf(stderr, "FAIL: setting up the normal frame\n");
        return 1;
    }
    N += render_and_check(FRAME_NORMAL, "normal");

    ////// Flipped
    if(!GL_image_display_update_image2(&ctx, 0, true,true,
                                       NULL, (char*)image,
                                       SELFTEST_IMAGE_N,SELFTEST_IMAGE_N, 24, 0) ||
       !GL_image_display_set_lines(&ctx, NULL, 0))
    {
        fprintf(stderr, "FAIL: setting up the flipped frame\n");
        return 1;
    }
    N += render_and_check(FRAME_FLIPPED, "flipped");

    ////// Zoomed to the top-left quadrant
    if(!GL_image_display_update_image2(&ctx, 0, false,false,
                                       NULL, (char*)image,
                                       SELFTEST_IMAGE_N,SELFTEST_IMAGE_N, 24, 0) ||
       !GL_image_display_set_panzoom(&ctx,
                                     (SELFTEST_IMAGE_N/2-1)/2., (SELFTEST_IMAGE_N/2-1)/2.,
                                     SELFTEST_IMAGE_N/2))
    {
        fprintf(stderr, "FAIL: setting up the zoomed frame\n");
        return 1;
    }
    N += render_and_check(FRAME_ZOOMED, "zoomed");

    GL_image_display_deinit(&ctx);

    if(N)
    {
        fprintf(stderr, "GLUT self-test FAILED: %d failed checks\n", N);
        return 1;
    }
    printf("GLUT self-test passed\n");
    return 0;
}

int main(int argc, char* argv[])
{
    const bool selftest = (argc == 2 && 0 == strcmp(argv[1], "--check"));

    if(!selftest && argc != 2 && argc != 3)
    {
        fprintf(stderr,
                "Need one or two images on the commandline. If two, I flip between them at 1Hz.\nOr pass --check to run the self-test\n");
        return 1;
    }

    if( !GL_image_display_init( &ctx, true) )
        return 1;

    glutDisplayFunc (window_display);
    glutKeyboardFunc(window_keyPressed);
    glutReshapeFunc (_GL_image_display_resized);

    if(selftest)
        return run_selftest();

    images = &argv[1];
    i_image = 0;

    if( !GL_image_display_update_image(&ctx,0,
                                          images[i_image],
                                          NULL,0,0,0,0) )
    {
        fprintf(stderr, "GL_image_display_update_image() failed\n");
        return 1;
    }

    if( !GL_image_display_set_panzoom(&ctx, 1580, 900, 3500) )
    {
        fprintf(stderr, "GL_image_display_set_panzoom() failed\n");
        return 1;
    }

    if( !GL_image_display_set_lines(&ctx,
                                    ((const GL_image_display_line_segments_t[]) {
                                        { .segments = {.Nsegments = 1,
                                                       .color_rgb = {1.f,0.f,0.f}},
                                          .points   = ((float[]){63, 113,
                                                                 937,557})},
                                        { .segments = {.Nsegments = 2,
                                                       .color_rgb = {0.f,1.f,0.f}},
                                          .points   = ((float[]){1749,645,
                                                                 1597,100,
                                                                 1597,100,
                                                                 1247,224})}
                                    }),
                                    2 ))
    {
        fprintf(stderr, "GL_image_display_set_lines() failed\n");
        return 1;
    }

    if(argc == 3)
        glutTimerFunc(1000, timerfunc, 0);

    glutMainLoop();

    return 0;
}
