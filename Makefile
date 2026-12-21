include choose_mrbuild.mk
include $(MRBUILD_MK)/Makefile.common.header

# If true, we compile stb_image into GL_image_display.o. If false, we link to an
# external libstb.so. We default to building it ourselves on macos and using the
# library otherwise. "0" or undefined means "false"; everything else means
# "true". This is the same option that mrcal has
USE_LOCAL_STB_IMPLEMENTATION ?= $(COND_DARWIN)
#
# "override" so that "make USE_LOCAL_STB_IMPLEMENTATION=0" works too
ifeq ($(strip $(USE_LOCAL_STB_IMPLEMENTATION)),0)
  override USE_LOCAL_STB_IMPLEMENTATION :=
endif

PROJECT_NAME := GL_image_display
ABI_VERSION  := 0
TAIL_VERSION := 1

LDLIBS += \
  $(if $(COND_DARWIN),-framework OpenGL -lepoxy -framework GLUT,-lGL -lepoxy -lglut) \
  $(if $(USE_LOCAL_STB_IMPLEMENTATION),,-lstb) \
  -lm \
  -pthread

CFLAGS    += --std=gnu99
CCXXFLAGS += -Wno-missing-field-initializers -Wno-unused-parameter

################# library ###############
LIB_SOURCES := GL_image_display.c
ifneq ($(USE_LOCAL_STB_IMPLEMENTATION),)
# STB_IMAGE_STATIC makes the stbi_...() functions static, so
# libGL_image_display doesn't export them. Other libraries in the same process
# (libmrcal, for instance) might have their own copy of stb_image. We don't call
# most of these static functions, so I silence the unused-function warnings
GL_image_display.o: CFLAGS += -DSTB_IMAGE_IMPLEMENTATION=1 -DSTB_IMAGE_STATIC=1 -Wno-unused-function
endif
GL_image_display.o: $(foreach w,image line,$(foreach t,vertex geometry fragment,$w.$t.glsl.h))

%.glsl.h: %.glsl
	< $< sed 's/.*/"&\\n"/g' > $@.tmp && mv $@.tmp $@

EXTRA_CLEAN += *.glsl.h

BIN_SOURCES += \
  GL_image_display-test-glut.c


################ FLTK widget library #############
# This needs mrbuild >= 1.20
$(eval $(call MRBUILD_ADD_LIBRARY, libGL_image_display_fltk,Fl_Gl_Image_Widget.cc))

# mrbuild >= 1.22 names macOS libraries libxxx.ABI.TAIL.dylib, and provides
# MRBUILD_LIBSO_FULL to get the name. Older mrbuild doesn't have it, and uses
# libxxx.$(SO).ABI.TAIL everywhere
LIB_TARGET_SO_FULL_FLTK := $(or $(call MRBUILD_LIBSO_FULL,libGL_image_display_fltk),libGL_image_display_fltk.$(SO).$(ABI_VERSION).$(TAIL_VERSION))

$(LIB_TARGET_SO_FULL_FLTK): lib$(PROJECT_NAME).$(SO)
$(LIB_TARGET_SO_FULL_FLTK): LDLIBS += -lfltk_gl -lfltk

############### FLTK test application ############
BIN_SOURCES += \
  GL_image_display-test-fltk.cc
CXXFLAGS_FLTK := $(shell fltk-config --use-images --cxxflags)
CXXFLAGS += $(CXXFLAGS_FLTK)

GL_image_display-test-fltk: $(LIB_TARGET_SO_FULL_FLTK)
GL_image_display-test-fltk: LDLIBS += -lfltk_gl -lfltk

############### Self-tests ############
# These render known images into real windows on the real graphics hardware,
# read the framebuffer back, and check pixel values. They need a working
# display, so they're not an AUTOMATED test. Run "make test" to check on your
# hardware
.PHONY: test
test: \
  GL_image_display-test-glut \
  GL_image_display-test-fltk \
  Fl_Gl_Image_Widget.py \
  _Fl_Gl_Image_Widget$(PY_EXT_SUFFIX)
	./GL_image_display-test-glut --check && \
	./GL_image_display-test-fltk --check && \
	python3 GL_image_display-test-fltk.py --check && \
	echo "All self-tests passed"

############### FLTK widget Python wrapper ############
install all: Fl_Gl_Image_Widget.py _Fl_Gl_Image_Widget$(PY_EXT_SUFFIX)
%.py %_pywrap.h %_pywrap.cc: %.i
	swig \
	  -w302 -w312 -w325 -w362 -w389 -w401 -w473 -w509 \
	  -I/usr/include/ \
	  $(SWIG_FLAGS) \
	  -DFL_EXPORT="" \
	  -DFL_OVERRIDE="" \
	  -DPYTHON \
	  -DPYTHON3 \
	  -python \
	  -c++ \
	  -keyword \
	  -shadow \
	  -fastdispatch \
	  -outdir . \
	  -o $*_pywrap.cc \
	  $<

EXTRA_CLEAN += Fl_Gl_Image_Widget.py *_pywrap.h *_pywrap.cc
Fl_Gl_Image_Widget.py Fl_Gl_Image_Widget_pywrap.cc: Fl_Gl_Image_Widget.hh

Fl_Gl_Image_Widget_pywrap.o: CXXFLAGS += $(PY_MRBUILD_CFLAGS)
_Fl_Gl_Image_Widget$(PY_EXT_SUFFIX): Fl_Gl_Image_Widget_pywrap.o $(LIB_TARGET_SO_FULL_FLTK)
	$(PY_MRBUILD_LINKER) $(LDFLAGS) $(PY_MRBUILD_LDFLAGS) $^ -o $@

# The python libraries (compiled ones and ones written in python) all live in
# mrcal/
DIST_PY3_MODULES := Fl_Gl_Image_Widget.py _Fl_Gl_Image_Widget$(PY_EXT_SUFFIX)

DIST_INCLUDE := \
  Fl_Gl_Image_Widget.hh \
  GL_image_display.h

# I don't ship any binaries
DIST_BIN := ""

DIST_DOC := \
  GL_image_display-test-fltk.cc \
  GL_image_display-test-fltk.py \
  GL_image_display-test-glut.c \
  selftest.h \
  selftest.py


include $(MRBUILD_MK)/Makefile.common.footer
