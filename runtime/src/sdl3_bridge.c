/*
 * sdl3_bridge.c - Clean-room SDL3 (3.4.8) SysV AMD64 bridge for Fields of Mistria.
 *
 * Bridges all 60 SDL3 functions imported by FieldsOfMistria to native host/Android SDL3,
 * handles GLES 3.0 context selection on Android (activating glow's native #version 300 es path),
 * maps touch & virtual gamepad inputs, handles lifecycle pause/resume, and tracks FPS.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ol.h"
#include <SDL3/SDL.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

int ol_gles_mode = 0;
volatile uint64_t ol_swap_frames = 0;

static SDL_Window   *g_main_win = NULL;
static SDL_GLContext g_gl_ctx = NULL;
static int           g_win_w = 1280;
static int           g_win_h = 720;
static int           g_fps_cap = 0;
static int           g_max_frames = 0;
static char          g_screenshot_path[512];
static int           g_screenshot_frame = 0;
static uint64_t      g_fps_t0_ns = 0;
static uint64_t      g_fps_frames0 = 0;
static uint64_t      g_last_swap_ns = 0;
static int           g_virtual_gp_opened = 0;
static SDL_JoystickID g_virtual_gp_id = 0;
static SDL_Gamepad  *g_virtual_gp = NULL;

extern void fom_capture_screenshot(const char *path, int w, int h);

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void init_sdl3_env(void)
{
    static int inited = 0;
    if (inited) return;
    inited = 1;
#ifdef __ANDROID__
    ol_gles_mode = 1;
#else
    if (getenv("FOM_FORCE_GLES") && atoi(getenv("FOM_FORCE_GLES")) != 0) ol_gles_mode = 1;
#endif
    if (getenv("FOM_FPS_CAP")) g_fps_cap = atoi(getenv("FOM_FPS_CAP"));
    if (getenv("FOM_MAX_FRAMES")) g_max_frames = atoi(getenv("FOM_MAX_FRAMES"));
    if (getenv("FOM_SCREENSHOT")) {
        snprintf(g_screenshot_path, sizeof g_screenshot_path, "%s", getenv("FOM_SCREENSHOT"));
        g_screenshot_frame = getenv("FOM_SCREENSHOT_FRAME") ? atoi(getenv("FOM_SCREENSHOT_FRAME")) : 60;
    }
}

/* ---- Virtual input injection from Android Java UI ---- */
void fom_inject_key(int scancode, int keycode, int down)
{
    SDL_Event ev;
    memset(&ev, 0, sizeof ev);
    ev.type = down ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
    ev.key.windowID = g_main_win ? SDL_GetWindowID(g_main_win) : 0;
    ev.key.scancode = (SDL_Scancode)scancode;
    ev.key.key = (SDL_Keycode)keycode;
    ev.key.down = (down != 0);
    SDL_PushEvent(&ev);
}

static void ensure_virtual_gamepad(void)
{
    if (g_virtual_gp_opened) return;
    g_virtual_gp_opened = 1;
    SDL_VirtualJoystickDesc desc;
    SDL_INIT_INTERFACE(&desc);
    desc.type = SDL_JOYSTICK_TYPE_GAMEPAD;
    desc.naxes = SDL_GAMEPAD_AXIS_COUNT;
    desc.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
    desc.name = "FieldsOfMistria TouchPad";
    g_virtual_gp_id = SDL_AttachVirtualJoystick(&desc);
    if (g_virtual_gp_id) {
        g_virtual_gp = SDL_OpenGamepad(g_virtual_gp_id);
        ol_log("[input] attached virtual SDL3 gamepad id=%u", (unsigned)g_virtual_gp_id);
    }
}

void fom_inject_gamepad_button(int button, int down)
{
    ensure_virtual_gamepad();
    if (!g_virtual_gp) return;
    SDL_Joystick *j = SDL_GetGamepadJoystick(g_virtual_gp);
    if (j) SDL_SetJoystickVirtualButton(j, button, down != 0);
}

void fom_inject_gamepad_axis(int axis, int16_t value)
{
    ensure_virtual_gamepad();
    if (!g_virtual_gp) return;
    SDL_Joystick *j = SDL_GetGamepadJoystick(g_virtual_gp);
    if (j) SDL_SetJoystickVirtualAxis(j, axis, value);
}

void fom_inject_touch_mouse(float norm_x, float norm_y, int button, int state)
{
    if (!g_main_win) return;
    int w = g_win_w, h = g_win_h;
    SDL_GetWindowSize(g_main_win, &w, &h);
    float x = norm_x * (float)w;
    float y = norm_y * (float)h;

    SDL_Event mv;
    memset(&mv, 0, sizeof mv);
    mv.type = SDL_EVENT_MOUSE_MOTION;
    mv.motion.windowID = SDL_GetWindowID(g_main_win);
    mv.motion.x = x;
    mv.motion.y = y;
    mv.motion.state = state ? SDL_BUTTON_MASK(button) : 0;
    SDL_PushEvent(&mv);

    if (button > 0) {
        SDL_Event mb;
        memset(&mb, 0, sizeof mb);
        mb.type = state ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
        mb.button.windowID = SDL_GetWindowID(g_main_win);
        mb.button.button = (Uint8)button;
        mb.button.down = (state != 0);
        mb.button.clicks = 1;
        mb.button.x = x;
        mb.button.y = y;
        SDL_PushEvent(&mb);
    }
}

void fom_inject_wheel(int delta)
{
    if (!g_main_win || delta == 0) return;
    SDL_Event ev;
    memset(&ev, 0, sizeof ev);
    ev.type = SDL_EVENT_MOUSE_WHEEL;
    ev.wheel.windowID = SDL_GetWindowID(g_main_win);
    ev.wheel.y = (float)delta;
    ev.wheel.direction = SDL_MOUSEWHEEL_NORMAL;
    SDL_PushEvent(&ev);
}

/* ---- SDL3 Lifecycle & Subsystems ---- */
static void imp_SDL_Init(SeCpu *c)
{
    init_sdl3_env();
    SDL_InitFlags flags = (SDL_InitFlags)AU(0);
    /* Keep audio ready so FMOD's ALSA shim can open an SDL3 AudioStream */
    flags |= SDL_INIT_AUDIO;
    bool ok = SDL_Init(flags);
    ol_log("[sdl3] SDL_Init(%#x) -> %d (video=%s, gles=%d)",
           (unsigned)flags, (int)ok,
           SDL_GetCurrentVideoDriver() ? SDL_GetCurrentVideoDriver() : "none",
           ol_gles_mode);
    RET(ok ? 1 : 0);
}

static void imp_SDL_InitSubSystem(SeCpu *c)
{
    init_sdl3_env();
    bool ok = SDL_InitSubSystem((SDL_InitFlags)AU(0));
    RET(ok ? 1 : 0);
}

static void imp_SDL_QuitSubSystem(SeCpu *c)
{
    SDL_QuitSubSystem((SDL_InitFlags)AU(0));
    RETV();
}

static void imp_SDL_Quit(SeCpu *c)
{
    ol_log("[sdl3] SDL_Quit (frames=%llu)", (unsigned long long)ol_swap_frames);
    SDL_Quit();
    RETV();
}

static void imp_SDL_GetError(SeCpu *c)
{
    const char *e = SDL_GetError();
    if (e && e[0]) ol_log("[sdl3] SDL_GetError() -> '%s' (from rip=%#llx)", e, (unsigned long long)c->rip);
    RET((uint64_t)(uintptr_t)(e ? e : ""));
}

static void imp_SDL_free(SeCpu *c)
{
    SDL_free(AP(0));
    RETV();
}

/* ---- Properties ---- */
static void imp_SDL_CreateProperties(SeCpu *c)  { RET((uint64_t)SDL_CreateProperties()); }
static void imp_SDL_DestroyProperties(SeCpu *c) { SDL_DestroyProperties((SDL_PropertiesID)AU(0)); RETV(); }
static void imp_SDL_SetNumberProperty(SeCpu *c)
{
    bool ok = SDL_SetNumberProperty((SDL_PropertiesID)AU(0), AS(1), (Sint64)AL(2));
    RET(ok ? 1 : 0);
}
static void imp_SDL_SetStringProperty(SeCpu *c)
{
    bool ok = SDL_SetStringProperty((SDL_PropertiesID)AU(0), AS(1), AS(2));
    RET(ok ? 1 : 0);
}

/* ---- Displays & Windows ---- */
static void imp_SDL_GetPrimaryDisplay(SeCpu *c)
{
    RET((uint64_t)SDL_GetPrimaryDisplay());
}

static void imp_SDL_GetDisplayForWindow(SeCpu *c)
{
    RET((uint64_t)SDL_GetDisplayForWindow((SDL_Window *)AP(0)));
}

static void imp_SDL_GetDesktopDisplayMode(SeCpu *c)
{
    const SDL_DisplayMode *m = SDL_GetDesktopDisplayMode((SDL_DisplayID)AU(0));
    RET((uint64_t)(uintptr_t)m);
}

static void imp_SDL_CreateWindowWithProperties(SeCpu *c)
{
    init_sdl3_env();
    SDL_PropertiesID props = (SDL_PropertiesID)AU(0);
    /* Ensure OpenGL flag is set and adjust size on Android/requested resolution */
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_OPENGL_BOOLEAN, true);
#ifdef __ANDROID__
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_FULLSCREEN_BOOLEAN, true);
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_RESIZABLE_BOOLEAN, true);
#endif
    const char *rw = getenv("FOM_RES_W");
    const char *rh = getenv("FOM_RES_H");
    if (rw && rh && atoi(rw) >= 320 && atoi(rh) >= 240) {
        SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, atoi(rw));
        SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, atoi(rh));
    }
    SDL_Window *w = SDL_CreateWindowWithProperties(props);
    if (w) {
        g_main_win = w;
        SDL_GetWindowSize(w, &g_win_w, &g_win_h);
        int pw = 0, ph = 0;
        SDL_GetWindowSizeInPixels(w, &pw, &ph);
        ol_log("[sdl3] created window %p logical=%dx%d pixels=%dx%d (gles=%d)",
               (void *)w, g_win_w, g_win_h, pw, ph, ol_gles_mode);
    } else {
        ol_log("[sdl3] SDL_CreateWindowWithProperties FAILED: %s", SDL_GetError());
    }
    RET((uint64_t)(uintptr_t)w);
}

static void imp_SDL_DestroyWindow(SeCpu *c)
{
    SDL_Window *w = (SDL_Window *)AP(0);
    if (w == g_main_win) g_main_win = NULL;
    SDL_DestroyWindow(w);
    RETV();
}

static void imp_SDL_GetWindowID(SeCpu *c)           { RET((uint64_t)SDL_GetWindowID((SDL_Window *)AP(0))); }
static void imp_SDL_GetWindowFlags(SeCpu *c)        { RET((uint64_t)SDL_GetWindowFlags((SDL_Window *)AP(0))); }
static void imp_SDL_GetWindowTitle(SeCpu *c)        { RET((uint64_t)(uintptr_t)SDL_GetWindowTitle((SDL_Window *)AP(0))); }
static void imp_SDL_SetWindowTitle(SeCpu *c)        { RET(SDL_SetWindowTitle((SDL_Window *)AP(0), AS(1)) ? 1 : 0); }
static void imp_SDL_GetWindowPixelDensity(SeCpu *c) { RETF(SDL_GetWindowPixelDensity((SDL_Window *)AP(0))); }
static void imp_SDL_GetWindowSize(SeCpu *c)         { RET(SDL_GetWindowSize((SDL_Window *)AP(0), (int *)AP(1), (int *)AP(2)) ? 1 : 0); }
static void imp_SDL_GetWindowSizeInPixels(SeCpu *c) { RET(SDL_GetWindowSizeInPixels((SDL_Window *)AP(0), (int *)AP(1), (int *)AP(2)) ? 1 : 0); }
static void imp_SDL_SetWindowSize(SeCpu *c)
{
#ifdef __ANDROID__
    (void)c;
    RET(1); /* Keep native Android fullscreen surface geometry fixed */
#else
    RET(SDL_SetWindowSize((SDL_Window *)AP(0), AI(1), AI(2)) ? 1 : 0);
#endif
}
static void imp_SDL_SetWindowPosition(SeCpu *c)
{
#ifdef __ANDROID__
    (void)c;
    RET(1);
#else
    RET(SDL_SetWindowPosition((SDL_Window *)AP(0), AI(1), AI(2)) ? 1 : 0);
#endif
}
static void imp_SDL_SetWindowFullscreen(SeCpu *c)
{
#ifdef __ANDROID__
    (void)c;
    RET(1);
#else
    RET(SDL_SetWindowFullscreen((SDL_Window *)AP(0), AI(1) != 0) ? 1 : 0);
#endif
}
static void imp_SDL_SetWindowFullscreenMode(SeCpu *c)
{
#ifdef __ANDROID__
    (void)c;
    RET(1);
#else
    RET(SDL_SetWindowFullscreenMode((SDL_Window *)AP(0), (const SDL_DisplayMode *)AP(1)) ? 1 : 0);
#endif
}
static void imp_SDL_ShowWindow(SeCpu *c)    { RET(SDL_ShowWindow((SDL_Window *)AP(0)) ? 1 : 0); }
static void imp_SDL_RaiseWindow(SeCpu *c)   { RET(SDL_RaiseWindow((SDL_Window *)AP(0)) ? 1 : 0); }
static void imp_SDL_SyncWindow(SeCpu *c)    { RET(SDL_SyncWindow((SDL_Window *)AP(0)) ? 1 : 0); }
static void imp_SDL_GetKeyboardFocus(SeCpu *c) { RET((uint64_t)(uintptr_t)SDL_GetKeyboardFocus()); }
static void imp_SDL_GetMouseFocus(SeCpu *c)    { RET((uint64_t)(uintptr_t)SDL_GetMouseFocus()); }
static void imp_SDL_Metal_DestroyView(SeCpu *c){ (void)c; RETV(); }

static void imp_SDL_ShowSimpleMessageBox(SeCpu *c)
{
    ol_log("[sdl3] MessageBox(%#x): %s — %s", AU(0), AS(1) ? AS(1) : "", AS(2) ? AS(2) : "");
    RET(1);
}

/* ---- OpenGL / GLES3 Context ---- */
static void imp_SDL_GL_SetAttribute(SeCpu *c)
{
    init_sdl3_env();
    SDL_GLAttr attr = (SDL_GLAttr)AI(0);
    int val = AI(1);
    if (ol_gles_mode) {
        if (attr == SDL_GL_CONTEXT_PROFILE_MASK) val = SDL_GL_CONTEXT_PROFILE_ES;
        else if (attr == SDL_GL_CONTEXT_MAJOR_VERSION) val = 3;
        else if (attr == SDL_GL_CONTEXT_MINOR_VERSION) val = 0;
        else if (attr == SDL_GL_CONTEXT_FLAGS) val = 0;
    }
    bool ok = SDL_GL_SetAttribute(attr, val);
    RET(ok ? 1 : 0);
}

static void imp_SDL_GL_CreateContext(SeCpu *c)
{
    init_sdl3_env();
    SDL_Window *w = (SDL_Window *)AP(0);
    if (ol_gles_mode) {
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_ES);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
    }
    SDL_GLContext ctx = SDL_GL_CreateContext(w);
    if (ctx) {
        g_gl_ctx = ctx;
        typedef const unsigned char *(*PFN_gs)(uint32_t);
        PFN_gs gs = (PFN_gs)SDL_GL_GetProcAddress("glGetString");
        const char *ver = gs ? (const char *)gs(0x1F02) : "?";
        const char *ren = gs ? (const char *)gs(0x1F01) : "?";
        const char *ven = gs ? (const char *)gs(0x1F00) : "?";
        ol_log("[gl] context=%p vendor='%s' renderer='%s' version='%s' (gles=%d)",
               (void *)ctx, ven ? ven : "?", ren ? ren : "?", ver ? ver : "?", ol_gles_mode);
        g_fps_t0_ns = now_ns();
        g_fps_frames0 = 0;
        g_last_swap_ns = g_fps_t0_ns;
    } else {
        ol_log("[gl] SDL_GL_CreateContext FAILED: %s", SDL_GetError());
    }
    RET((uint64_t)(uintptr_t)ctx);
}

static void imp_SDL_GL_DestroyContext(SeCpu *c)
{
    SDL_GLContext ctx = (SDL_GLContext)AP(0);
    if (ctx == g_gl_ctx) g_gl_ctx = NULL;
    RET(SDL_GL_DestroyContext(ctx) ? 1 : 0);
}

static void imp_SDL_GL_GetProcAddress(SeCpu *c)
{
    const char *name = AS(0);
    uint64_t p = ol_gl_get_proc(name);
    RET(p);
}

static void imp_SDL_GL_SetSwapInterval(SeCpu *c)
{
    int iv = AI(0);
    bool ok = SDL_GL_SetSwapInterval(iv);
    if (!ok) {
        ol_log("[sdl3] SDL_GL_SetSwapInterval(%d) failed: %s — falling back", iv, SDL_GetError());
        if (iv == -1) ok = SDL_GL_SetSwapInterval(1);
        if (!ok) ok = SDL_GL_SetSwapInterval(0);
        ok = true; /* never fail startup on swap interval unsupported */
    }
    RET(ok ? 1 : 0);
}

static void imp_SDL_GL_GetSwapInterval(SeCpu *c)
{
    RET(SDL_GL_GetSwapInterval((int *)AP(0)) ? 1 : 0);
}

static void imp_SDL_GL_SwapWindow(SeCpu *c)
{
    SDL_Window *w = (SDL_Window *)AP(0);
    uint64_t f = __atomic_add_fetch(&ol_swap_frames, 1, __ATOMIC_RELAXED);

    if (g_screenshot_path[0] && (int)f == g_screenshot_frame) {
        int pw = g_win_w, ph = g_win_h;
        if (w) SDL_GetWindowSizeInPixels(w, &pw, &ph);
        fom_capture_screenshot(g_screenshot_path, pw, ph);
    }

    bool ok = SDL_GL_SwapWindow(w);

    uint64_t t = now_ns();
    if (g_fps_cap > 0) {
        uint64_t target_ns = 1000000000ULL / (uint64_t)g_fps_cap;
        uint64_t dt = t - g_last_swap_ns;
        if (dt < target_ns) {
            struct timespec ts;
            uint64_t rem = target_ns - dt;
            ts.tv_sec = (time_t)(rem / 1000000000ULL);
            ts.tv_nsec = (long)(rem % 1000000000ULL);
            nanosleep(&ts, NULL);
            t = now_ns();
        }
    }
    g_last_swap_ns = t;

    if (f == 1 || f == 10 || (t - g_fps_t0_ns) >= 10000000000ULL) {
        double secs = (double)(t - g_fps_t0_ns) / 1e9;
        double fps = secs > 0.05 ? (double)(f - g_fps_frames0) / secs : 0.0;
        uint64_t comp = 0, cached = 0;
        w64_jit_stats(&comp, &cached);
        ol_log("[fps] frame=%llu avg_fps=%.1f jit_compiled=%llu jit_cached=%llu",
               (unsigned long long)f, fps, (unsigned long long)comp, (unsigned long long)cached);
        if (f >= 10) {
            g_fps_t0_ns = t;
            g_fps_frames0 = f;
        }
    }

    if (g_max_frames > 0 && (int)f >= g_max_frames) {
        ol_log("[host] reached FOM_MAX_FRAMES=%d, exiting cleanly", g_max_frames);
        _exit(0);
    }
    RET(ok ? 1 : 0);
}

/* ---- Events, Text Input, Clipboard, Cursors, Surfaces ---- */
static void imp_SDL_PollEvent(SeCpu *c)
{
    SDL_Event *ev = (SDL_Event *)AP(0);
    SDL_Event tmp;
    SDL_Event *dst = ev ? ev : &tmp;
    for (;;) {
        if (!SDL_PollEvent(dst)) RET(0);
#ifndef __ANDROID__
        // On Android the Activity controls audio even while guest polling stops.
        if (dst->type == SDL_EVENT_WILL_ENTER_BACKGROUND) {
            ol_log("[lifecycle] WILL_ENTER_BACKGROUND -> pause audio");
            fom_audio_set_paused(1);
        } else if (dst->type == SDL_EVENT_DID_ENTER_FOREGROUND) {
            ol_log("[lifecycle] DID_ENTER_FOREGROUND -> resume audio");
            fom_audio_set_paused(0);
        }
#else
        /* Map Android Hardware Back (AC_BACK) to Escape for in-game pause/back menu */
        if ((dst->type == SDL_EVENT_KEY_DOWN || dst->type == SDL_EVENT_KEY_UP) &&
            dst->key.scancode == SDL_SCANCODE_AC_BACK) {
            dst->key.scancode = SDL_SCANCODE_ESCAPE;
            dst->key.key = SDLK_ESCAPE;
        }
        /* Pass single-finger taps through as mouse motion/clicks so PC menus are never trapped */
        if (dst->type == SDL_EVENT_FINGER_DOWN || dst->type == SDL_EVENT_FINGER_UP ||
            dst->type == SDL_EVENT_FINGER_MOTION) {
            int w = g_win_w, h = g_win_h;
            if (g_main_win) SDL_GetWindowSize(g_main_win, &w, &h);
            float mx = dst->tfinger.x * (float)w;
            float my = dst->tfinger.y * (float)h;
            if (dst->type == SDL_EVENT_FINGER_MOTION) {
                memset(dst, 0, sizeof *dst);
                dst->type = SDL_EVENT_MOUSE_MOTION;
                dst->motion.windowID = g_main_win ? SDL_GetWindowID(g_main_win) : 0;
                dst->motion.x = mx;
                dst->motion.y = my;
                dst->motion.state = SDL_BUTTON_LMASK;
            } else {
                bool is_down = (dst->type == SDL_EVENT_FINGER_DOWN);
                /* Push preceding mouse motion so hover/hit-test aligns before click */
                SDL_Event mv;
                memset(&mv, 0, sizeof mv);
                mv.type = SDL_EVENT_MOUSE_MOTION;
                mv.motion.windowID = g_main_win ? SDL_GetWindowID(g_main_win) : 0;
                mv.motion.x = mx;
                mv.motion.y = my;
                SDL_PushEvent(&mv);

                memset(dst, 0, sizeof *dst);
                dst->type = is_down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
                dst->button.windowID = g_main_win ? SDL_GetWindowID(g_main_win) : 0;
                dst->button.button = SDL_BUTTON_LEFT;
                dst->button.down = is_down;
                dst->button.clicks = 1;
                dst->button.x = mx;
                dst->button.y = my;
            }
        }
#endif
        RET(1);
    }
}

static void imp_SDL_StartTextInput(SeCpu *c)   { RET(SDL_StartTextInput((SDL_Window *)AP(0)) ? 1 : 0); }
static void imp_SDL_StopTextInput(SeCpu *c)    { RET(SDL_StopTextInput((SDL_Window *)AP(0)) ? 1 : 0); }
static void imp_SDL_SetTextInputArea(SeCpu *c) { RET(SDL_SetTextInputArea((SDL_Window *)AP(0), (const SDL_Rect *)AP(1), AI(2)) ? 1 : 0); }
static void imp_SDL_GetClipboardText(SeCpu *c) { RET((uint64_t)(uintptr_t)SDL_GetClipboardText()); }
static void imp_SDL_SetClipboardText(SeCpu *c) { RET(SDL_SetClipboardText(AS(0)) ? 1 : 0); }

static void imp_SDL_CreateSurfaceFrom(SeCpu *c)
{
    SDL_Surface *s = SDL_CreateSurfaceFrom(AI(0), AI(1), (SDL_PixelFormat)AU(2), AP(3), AI(4));
    RET((uint64_t)(uintptr_t)s);
}
static void imp_SDL_DestroySurface(SeCpu *c)      { SDL_DestroySurface((SDL_Surface *)AP(0)); RETV(); }
static void imp_SDL_GetPixelFormatDetails(SeCpu *c){ RET((uint64_t)(uintptr_t)SDL_GetPixelFormatDetails((SDL_PixelFormat)AU(0))); }
static void imp_SDL_CreateColorCursor(SeCpu *c)   { RET((uint64_t)(uintptr_t)SDL_CreateColorCursor((SDL_Surface *)AP(0), AI(1), AI(2))); }
static void imp_SDL_DestroyCursor(SeCpu *c)       { SDL_DestroyCursor((SDL_Cursor *)AP(0)); RETV(); }
static void imp_SDL_SetCursor(SeCpu *c)           { RET(SDL_SetCursor((SDL_Cursor *)AP(0)) ? 1 : 0); }
static void imp_SDL_ShowCursor(SeCpu *c)          { RET(SDL_ShowCursor() ? 1 : 0); }
static void imp_SDL_HideCursor(SeCpu *c)          { RET(SDL_HideCursor() ? 1 : 0); }

/* ---- Gamepads ---- */
static void imp_SDL_IsGamepad(SeCpu *c)     { RET(SDL_IsGamepad((SDL_JoystickID)AU(0)) ? 1 : 0); }
static void imp_SDL_OpenGamepad(SeCpu *c)   { RET((uint64_t)(uintptr_t)SDL_OpenGamepad((SDL_JoystickID)AU(0))); }
static void imp_SDL_CloseGamepad(SeCpu *c)  { SDL_CloseGamepad((SDL_Gamepad *)AP(0)); RETV(); }
static void imp_SDL_GetGamepadName(SeCpu *c){ RET((uint64_t)(uintptr_t)SDL_GetGamepadName((SDL_Gamepad *)AP(0))); }
static void imp_SDL_RumbleGamepad(SeCpu *c) { RET(SDL_RumbleGamepad((SDL_Gamepad *)AP(0), (Uint16)AU(1), (Uint16)AU(2), AU(3)) ? 1 : 0); }

static void imp_SDL_GetGamepadGUIDForID(SeCpu *c)
{
    /* SDL_GUID is struct { Uint8 data[16]; } -> SysV AMD64 returns 16-byte struct in RAX:RDX! */
    SDL_GUID g = SDL_GetGamepadGUIDForID((SDL_JoystickID)AU(0));
    uint64_t lo = 0, hi = 0;
    memcpy(&lo, g.data + 0, 8);
    memcpy(&hi, g.data + 8, 8);
    c->r[R_RAX] = lo;
    c->r[R_RDX] = hi;
}

static const ol_export_t g_sdl3_exports[] = {
    {"SDL_Init", imp_SDL_Init},
    {"SDL_InitSubSystem", imp_SDL_InitSubSystem},
    {"SDL_QuitSubSystem", imp_SDL_QuitSubSystem},
    {"SDL_Quit", imp_SDL_Quit},
    {"SDL_GetError", imp_SDL_GetError},
    {"SDL_free", imp_SDL_free},

    {"SDL_CreateProperties", imp_SDL_CreateProperties},
    {"SDL_DestroyProperties", imp_SDL_DestroyProperties},
    {"SDL_SetNumberProperty", imp_SDL_SetNumberProperty},
    {"SDL_SetStringProperty", imp_SDL_SetStringProperty},

    {"SDL_GetPrimaryDisplay", imp_SDL_GetPrimaryDisplay},
    {"SDL_GetDisplayForWindow", imp_SDL_GetDisplayForWindow},
    {"SDL_GetDesktopDisplayMode", imp_SDL_GetDesktopDisplayMode},
    {"SDL_CreateWindowWithProperties", imp_SDL_CreateWindowWithProperties},
    {"SDL_DestroyWindow", imp_SDL_DestroyWindow},
    {"SDL_GetWindowID", imp_SDL_GetWindowID},
    {"SDL_GetWindowFlags", imp_SDL_GetWindowFlags},
    {"SDL_GetWindowTitle", imp_SDL_GetWindowTitle},
    {"SDL_SetWindowTitle", imp_SDL_SetWindowTitle},
    {"SDL_GetWindowPixelDensity", imp_SDL_GetWindowPixelDensity},
    {"SDL_GetWindowSize", imp_SDL_GetWindowSize},
    {"SDL_GetWindowSizeInPixels", imp_SDL_GetWindowSizeInPixels},
    {"SDL_SetWindowSize", imp_SDL_SetWindowSize},
    {"SDL_SetWindowPosition", imp_SDL_SetWindowPosition},
    {"SDL_SetWindowFullscreen", imp_SDL_SetWindowFullscreen},
    {"SDL_SetWindowFullscreenMode", imp_SDL_SetWindowFullscreenMode},
    {"SDL_ShowWindow", imp_SDL_ShowWindow},
    {"SDL_RaiseWindow", imp_SDL_RaiseWindow},
    {"SDL_SyncWindow", imp_SDL_SyncWindow},
    {"SDL_GetKeyboardFocus", imp_SDL_GetKeyboardFocus},
    {"SDL_GetMouseFocus", imp_SDL_GetMouseFocus},
    {"SDL_Metal_DestroyView", imp_SDL_Metal_DestroyView},
    {"SDL_ShowSimpleMessageBox", imp_SDL_ShowSimpleMessageBox},

    {"SDL_GL_SetAttribute", imp_SDL_GL_SetAttribute},
    {"SDL_GL_CreateContext", imp_SDL_GL_CreateContext},
    {"SDL_GL_DestroyContext", imp_SDL_GL_DestroyContext},
    {"SDL_GL_GetProcAddress", imp_SDL_GL_GetProcAddress},
    {"SDL_GL_SetSwapInterval", imp_SDL_GL_SetSwapInterval},
    {"SDL_GL_GetSwapInterval", imp_SDL_GL_GetSwapInterval},
    {"SDL_GL_SwapWindow", imp_SDL_GL_SwapWindow},

    {"SDL_PollEvent", imp_SDL_PollEvent},
    {"SDL_StartTextInput", imp_SDL_StartTextInput},
    {"SDL_StopTextInput", imp_SDL_StopTextInput},
    {"SDL_SetTextInputArea", imp_SDL_SetTextInputArea},
    {"SDL_GetClipboardText", imp_SDL_GetClipboardText},
    {"SDL_SetClipboardText", imp_SDL_SetClipboardText},

    {"SDL_CreateSurfaceFrom", imp_SDL_CreateSurfaceFrom},
    {"SDL_DestroySurface", imp_SDL_DestroySurface},
    {"SDL_GetPixelFormatDetails", imp_SDL_GetPixelFormatDetails},
    {"SDL_CreateColorCursor", imp_SDL_CreateColorCursor},
    {"SDL_DestroyCursor", imp_SDL_DestroyCursor},
    {"SDL_SetCursor", imp_SDL_SetCursor},
    {"SDL_ShowCursor", imp_SDL_ShowCursor},
    {"SDL_HideCursor", imp_SDL_HideCursor},

    {"SDL_IsGamepad", imp_SDL_IsGamepad},
    {"SDL_OpenGamepad", imp_SDL_OpenGamepad},
    {"SDL_CloseGamepad", imp_SDL_CloseGamepad},
    {"SDL_GetGamepadName", imp_SDL_GetGamepadName},
    {"SDL_GetGamepadGUIDForID", imp_SDL_GetGamepadGUIDForID},
    {"SDL_RumbleGamepad", imp_SDL_RumbleGamepad},
    {NULL, NULL}
};

void ol_register_sdl3(void)
{
    ol_register(g_sdl3_exports);
}
