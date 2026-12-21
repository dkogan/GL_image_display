// This is the C++ Fl_Gl_Image_Widget FLTK widget sample program. The Python
// test program is separate, and lives in GL_image_display-test-fltk.py
//
// Interactive: GL_image_display-test-fltk image0 image1 image2 image3
// Self-test:   GL_image_display-test-fltk --check
//
// The self-test renders known images into the same window, reads the
// framebuffer back and checks pixel values (see selftest.h). It exits
// nonzero on any failure. "make test" runs it.
// The self-test written by Claude

// selftest.h includes epoxy, which must come before FLTK's GL headers
extern "C"
{
#include "selftest.h"
#include "util.h"
}

#include <FL/Fl.H>
#include <FL/Fl_Double_Window.H>
#include <FL/Fl_Output.H>
#include <math.h>
#include <string.h>

#include "Fl_Gl_Image_Widget.hh"



#define WINDOW_W   800
#define WINDOW_H   600
#define STATUS_H   20
#define DECIMATION 2


class Fl_Gl_Image_Widget_Derived;

static Fl_Double_Window*           g_window;
static Fl_Gl_Image_Widget_Derived* g_gl_widgets[4];
static Fl_Output*                  g_status_text;

static const char*const* g_images;


static
void update_status(double image_pixel_x,
                   double image_pixel_y);

class Fl_Gl_Image_Widget_Derived : public Fl_Gl_Image_Widget
{
public:
    // Used by the self-test only: if selftest_capture is set, the next draw()
    // reads back the rendered frame into selftest_rgb, and clears the flag
    bool     selftest_capture = false;
    uint8_t* selftest_rgb     = NULL;
    int      selftest_w       = 0;
    int      selftest_h       = 0;
    int      selftest_gl_errors = 0;

    Fl_Gl_Image_Widget_Derived(int x, int y, int w, int h, bool double_buffered) :
        Fl_Gl_Image_Widget(x,y,w,h, double_buffered)
    {}

    void draw(void)
    {
        Fl_Gl_Image_Widget::draw();

        if(!selftest_capture || !m_ctx.did_init)
            return;

        // Still inside draw(), so the buffer swap hasn't happened yet: the
        // frame we just rendered is what glReadPixels() sees
        selftest_gl_errors += selftest_drain_gl_errors("draw()");
        free(selftest_rgb);
        selftest_w   = pixel_w();
        selftest_h   = pixel_h();
        selftest_rgb = selftest_readback(selftest_w, selftest_h);
        selftest_gl_errors += selftest_drain_gl_errors("glReadPixels");
        selftest_capture = false;
    }


    /* These override the pan/zoom commands to pan/zoom all the widgets together
       if SHIFT is depressed */
    bool process_mousewheel_zoom(double dy,
                                 double x,
                                 double y,
                                 double viewport_width,
                                 double viewport_height)
    {
        if(!(Fl::event_state() & FL_SHIFT))
        {
            // We do the normal thing because shift is not pressed: the user
            // didn't ask us to do anything special with this pan/zoom call
            return
                Fl_Gl_Image_Widget::
                process_mousewheel_zoom(dy, x,y,viewport_width,viewport_height);
        }

        // All the widgets should pan/zoom together
        int Nwidgets = (int)(sizeof(g_gl_widgets)/sizeof(g_gl_widgets[0]));
        bool result = true;
        for(int i=0; i<Nwidgets; i++)
        {
            g_gl_widgets[i]->make_current();

            // I need to fake a mousewheel-zoom event in another widget, and
            // I need to determine a fake center point. I select the same
            // point, relatively, in the window
            double viewport_width_new  = (double)g_gl_widgets[i]->pixel_w();
            double viewport_height_new = (double)g_gl_widgets[i]->pixel_h();

            result = result &&
                g_gl_widgets[i]->
                Fl_Gl_Image_Widget::
                process_mousewheel_zoom(dy,
                                        (x + 0.5)/viewport_width  * viewport_width_new  - 0.5,
                                        (y + 0.5)/viewport_height * viewport_height_new - 0.5,
                                        viewport_width_new,
                                        viewport_height_new);
        }

        make_current();

        return result;
    }

    bool process_mousewheel_pan(double dx,
                                double dy,
                                double viewport_width,
                                double viewport_height)
    {
        if(!(Fl::event_state() & FL_SHIFT))
        {
            // We do the normal thing because shift is not pressed: the user
            // didn't ask us to do anything special with this pan/zoom call
            return
                Fl_Gl_Image_Widget::
                process_mousewheel_pan(dx,dy,viewport_width,viewport_height);
        }

        // All the widgets should pan/zoom together
        int Nwidgets = (int)(sizeof(g_gl_widgets)/sizeof(g_gl_widgets[0]));
        bool result = true;
        for(int i=0; i<Nwidgets; i++)
        {
            g_gl_widgets[i]->make_current();

            double viewport_width_new  = (double)g_gl_widgets[i]->pixel_w();
            double viewport_height_new = (double)g_gl_widgets[i]->pixel_h();

            result = result &&
                g_gl_widgets[i]->
                Fl_Gl_Image_Widget::
                process_mousewheel_pan(dx, dy,
                                       viewport_width_new,
                                       viewport_height_new);
        }

        make_current();

        return result;
    }

    bool process_mousedrag_pan(double dx,
                               double dy,
                               double viewport_width,
                               double viewport_height)
    {
        if(!(Fl::event_state() & FL_SHIFT))
        {
            // We do the normal thing because shift is not pressed: the user
            // didn't ask us to do anything special with this pan/zoom call
            return
                Fl_Gl_Image_Widget::
                process_mousedrag_pan(dx,dy,viewport_width,viewport_height);
        }

        // All the widgets should pan/zoom together
        int Nwidgets = (int)(sizeof(g_gl_widgets)/sizeof(g_gl_widgets[0]));
        bool result = true;
        for(int i=0; i<Nwidgets; i++)
        {
            g_gl_widgets[i]->make_current();

            double viewport_width_new  = (double)g_gl_widgets[i]->pixel_w();
            double viewport_height_new = (double)g_gl_widgets[i]->pixel_h();

            result = result &&
                g_gl_widgets[i]->
                Fl_Gl_Image_Widget::
                process_mousedrag_pan(dx, dy,
                                      viewport_width_new,
                                      viewport_height_new);
        }

        make_current();

        return result;
    }

    bool process_keyboard_panzoom(void)
    {
        if(!(Fl::event_state() & FL_SHIFT))
        {
            // We do the normal thing because shift is not pressed: the user
            // didn't ask us to do anything special with this pan/zoom call
            return
                Fl_Gl_Image_Widget::
                process_keyboard_panzoom();
        }

        // All the widgets should pan/zoom together
        int Nwidgets = (int)(sizeof(g_gl_widgets)/sizeof(g_gl_widgets[0]));
        bool result = true;
        for(int i=0; i<Nwidgets; i++)
        {
            g_gl_widgets[i]->make_current();

            result = result &&
                g_gl_widgets[i]->
                Fl_Gl_Image_Widget::
                process_keyboard_panzoom();
        }

        make_current();

        return result;
    }


    int handle(int event)
    {
        switch(event)
        {
        case FL_ENTER:
            // I want FL_MOVE events and I want to make sure the parent widget
            // does its procesing. This is required for the focus-follows-mouse
            // logic for the keyboard-based navigation to work
            Fl_Gl_Image_Widget::handle(event);
            return 1;

        case FL_MOVE:
            {
                double image_pixel_x, image_pixel_y;
                GL_image_display_map_pixel_image_from_viewport(&m_ctx,
                                                               &image_pixel_x,
                                                               &image_pixel_y,
                                                               (double)Fl::event_x(),
                                                               (double)Fl::event_y());
                update_status(image_pixel_x, image_pixel_y);
                // Let the other handlers run
                break;
            }

        case FL_PUSH:
            {
                double image_pixel_x, image_pixel_y;
                GL_image_display_map_pixel_image_from_viewport(&m_ctx,
                                                               &image_pixel_x,
                                                               &image_pixel_y,
                                                               (double)Fl::event_x(),
                                                               (double)Fl::event_y());
                const float pool[] = {(float)image_pixel_x - 50, (float)image_pixel_y,
                                      (float)image_pixel_x + 50, (float)image_pixel_y,

                                      (float)image_pixel_x,      (float)image_pixel_y - 50,
                                      (float)image_pixel_x,      (float)image_pixel_y + 50};

                const GL_image_display_line_segments_t cross =
                    { .segments = {.Nsegments = 2,
                                   .color_rgb = {1.f,0.f,0.f}},
                      .points   = pool };
                if( !set_lines(&cross, 1))
                {
                    fprintf(stderr, "GL_image_display_set_lines() failed\n");
                }

                redraw();
                break;
            }

        default: ;
        }

        return Fl_Gl_Image_Widget::handle(event);
    }
};




static
void timer_callback(void* cookie __attribute__((unused)))
{
    static int c = 0;
    for(int i=0; i<2; i++)
        for(int j=0; j<2; j++)
        {
            if(!g_gl_widgets[2*i+j]->update_image2(DECIMATION,
                                                   false, false,
                                                   g_images[(2*i+j + c)%4]))
            {
                MSG("Couldn't update the image. Giving up.");
                g_window->hide();
                return;
            }
        }

    Fl::repeat_timeout(1.0, timer_callback);

    c++;
}

static
void update_status(double image_pixel_x,
                   double image_pixel_y)
{
    char str[1024];
    int str_written = 0;

#define append(fmt, ...)                                                \
    {                                                                   \
        int Navailable = sizeof(str) - str_written;                     \
        int Nwritten = snprintf(&str[str_written], Navailable,          \
                               fmt, ##__VA_ARGS__);                     \
        if(Navailable <= Nwritten)                                      \
        {                                                               \
            MSG("Static buffer overflow. Increase buffer size. update_status() setting empty string"); \
            g_status_text->static_value("");                            \
            return;                                                     \
        }                                                               \
        str_written += Nwritten;                                        \
    }

    if(image_pixel_x > 0)
    {
        append("Pixel (%.2f,%.2f) ",
               image_pixel_x, image_pixel_y);
    }

    g_status_text->value(str);
#undef append
}

static
void make_window(bool double_buffered)
{
    g_window = new Fl_Double_Window( WINDOW_W, WINDOW_H, "OpenGL image visualizer" );

    Fl_Group* images = new Fl_Group(0,0,WINDOW_W,WINDOW_H-STATUS_H);
    {
        int w = WINDOW_W/2;
        int h = (WINDOW_H - STATUS_H)/2;
        int y = 0;

        g_gl_widgets[0] = new Fl_Gl_Image_Widget_Derived(0, y,
                                                         w, h,
                                                         double_buffered);
        g_gl_widgets[1] = new Fl_Gl_Image_Widget_Derived(w, y,
                                                         WINDOW_W-w, h,
                                                         double_buffered);
        y = h;
        h = WINDOW_H - STATUS_H - y;
        g_gl_widgets[2] = new Fl_Gl_Image_Widget_Derived(0, y,
                                                         w, h,
                                                         double_buffered);
        g_gl_widgets[3] = new Fl_Gl_Image_Widget_Derived(w, y,
                                                         WINDOW_W-w, h,
                                                         double_buffered);

    }
    images->end();

    {
        g_status_text = new Fl_Output(0, WINDOW_H-STATUS_H,
                                      WINDOW_W, STATUS_H);
    }

    g_window->resizable(images);
    g_window->end();
}

/////////////////////////// self-test ///////////////////////////

// Draws all the widgets, capturing their frames. Returns true if they all drew
static
bool selftest_render_all(void)
{
    for(Fl_Gl_Image_Widget_Derived* w : g_gl_widgets)
    {
        w->selftest_capture = true;
        w->redraw();
    }

    for(int i=0; i<200; i++)
    {
        bool pending = false;
        for(Fl_Gl_Image_Widget_Derived* w : g_gl_widgets)
            pending = pending || w->selftest_capture;
        if(!pending)
            return true;
        Fl::wait(0.01);
    }
    return false;
}

// Each widget shows a different case, so that all of them are tested in one
// pass through the event loop
static const struct
{
    selftest_frame_t frame;
    const char*      name;
} g_selftest_cases[4] = {
    { FRAME_NORMAL,  "widget 0: normal"  },
    { FRAME_FLIPPED, "widget 1: flipped" },
    { FRAME_ZOOMED,  "widget 2: zoomed"  },
    { FRAME_NORMAL,  "widget 3: normal"  } };

static
int selftest_run(bool double_buffered)
{
    printf("--- double_buffered=%d ---\n", (int)double_buffered);

    make_window(double_buffered);

    uint8_t image[SELFTEST_IMAGE_N*SELFTEST_IMAGE_N*3];
    selftest_make_image(image);

    const float line_points[] = { SELFTEST_LINE_X0, SELFTEST_LINE_Y,
                                  SELFTEST_LINE_X1, SELFTEST_LINE_Y };
    const GL_image_display_line_segments_t line =
        { .segments = {.Nsegments = 1, .color_rgb = {1.f,0.f,0.f}},
          .points   = line_points };

    // update_image() and set_lines() before show() are deferred until the GL
    // context exists. That's a code path worth testing
    for(int i=0; i<4; i++)
        if(!g_gl_widgets[i]->update_image2(0, false,false, NULL, (const char*)image,
                                           SELFTEST_IMAGE_N,SELFTEST_IMAGE_N, 24, 0) ||
           !g_gl_widgets[i]->set_lines(&line, 1))
        {
            MSG("FAIL: update_image2()/set_lines() before show()");
            return 1;
        }

    g_window->show();

    // The first draw() creates the GL contexts, so I can print the GL info only
    // after it. I also can't set the pan/zoom until then
    if(!selftest_render_all())
    {
        MSG("FAIL: the window never drew");
        return 1;
    }
    if(double_buffered)
    {
        g_gl_widgets[0]->make_current();
        selftest_print_gl_info();
    }

    // Now that the contexts exist, reconfigure each widget for its case. These
    // calls are applied immediately
    const double c = (SELFTEST_IMAGE_N-1)/2.;
    for(int i=0; i<4; i++)
    {
        const selftest_frame_t frame = g_selftest_cases[i].frame;
        const bool flip = (frame == FRAME_FLIPPED);
        if(!g_gl_widgets[i]->update_image2(0, flip,flip, NULL, (const char*)image,
                                           SELFTEST_IMAGE_N,SELFTEST_IMAGE_N, 24, 0) ||
           !(frame == FRAME_NORMAL ?
             g_gl_widgets[i]->set_lines(&line, 1) :
             g_gl_widgets[i]->set_lines(NULL,  0)) ||
           !(frame == FRAME_ZOOMED ?
             g_gl_widgets[i]->set_panzoom((SELFTEST_IMAGE_N/2-1)/2., (SELFTEST_IMAGE_N/2-1)/2.,
                                          SELFTEST_IMAGE_N/2) :
             g_gl_widgets[i]->set_panzoom(c,c, SELFTEST_IMAGE_N)))
        {
            MSG("FAIL: setting up '%s'", g_selftest_cases[i].name);
            return 1;
        }
    }

    if(!selftest_render_all())
    {
        MSG("FAIL: the widgets never redrew");
        return 1;
    }

    int N = 0;
    for(int i=0; i<4; i++)
    {
        Fl_Gl_Image_Widget_Derived* w = g_gl_widgets[i];
        if(w->selftest_rgb == NULL)
        {
            fprintf(stderr, "FAIL: no frame was captured for '%s'\n",
                    g_selftest_cases[i].name);
            N++;
            continue;
        }
        N += selftest_check_frame(w->selftest_rgb, w->selftest_w, w->selftest_h,
                                  g_selftest_cases[i].frame,
                                  g_selftest_cases[i].name);
        N += w->selftest_gl_errors;
    }

    // The coordinate-mapping functions should agree with what was rendered: in
    // the zoomed widget the center of the top-left quadrant is at the viewport
    // center
    {
        Fl_Gl_Image_Widget_Derived* w = g_gl_widgets[2];
        double x,y;
        if(!w->map_pixel_viewport_from_image(&x,&y,
                                             (SELFTEST_IMAGE_N/2-1)/2.,
                                             (SELFTEST_IMAGE_N/2-1)/2.) ||
           fabs(x - (w->pixel_w()-1)/2.) > 1 ||
           fabs(y - (w->pixel_h()-1)/2.) > 1)
        {
            fprintf(stderr,
                    "FAIL: map_pixel_viewport_from_image() gave (%f,%f); expected the viewport center\n",
                    x,y);
            N++;
        }
    }

    for(Fl_Gl_Image_Widget_Derived* w : g_gl_widgets)
        free(w->selftest_rgb);
    g_window->hide();
    delete g_window;
    return N;
}

static
int run_selftest(void)
{
    int N = 0;

    // The widget is double-buffered by default, but the library has a
    // single-buffered mode as a workaround for some drivers. Test both
    N += selftest_run(true);
    N += selftest_run(false);

    if(N)
    {
        fprintf(stderr, "FLTK self-test FAILED: %d failed checks\n", N);
        return 1;
    }
    printf("FLTK self-test passed\n");
    return 0;
}

int main(int argc, char** argv)
{
    if(argc == 2 && 0 == strcmp(argv[1], "--check"))
        return run_selftest();

    if(argc != 5)
    {
        MSG("ERROR: Need 4 images on the commandline, or --check to run the self-test");
        return 1;
    }

    g_images = (const char*const*)&argv[1];

    Fl::lock();

    make_window(true);
    g_window->show();

    Fl::add_timeout(1.0, timer_callback);

    Fl::run();

    return 0;
}
