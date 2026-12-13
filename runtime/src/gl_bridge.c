/*
 * gl_bridge.c - Clean-room OpenGL 3.3 Core & OpenGL ES 3.0+ bridge for Fields of Mistria.
 *
 * Fields of Mistria's Rust renderer (`glow`) natively supports `#version 300 es` when
 * `glGetString(GL_VERSION)` reports OpenGL ES 3.x. This bridge preserves genuine GLES
 * identity while providing safety wrappers (no-op debug callbacks, GLES clear/depth/polygon
 * compatibility, fallback `#version 330` -> `#version 300 es` rewrite, and host screenshots).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ol.h"
#include <SDL3/SDL.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *name; ol_fn fn; } gl_thunk_t;
extern const gl_thunk_t gl_thunks[];
extern const unsigned gl_thunk_count;

int ol_glcheck = 0;

void *gl_host_proc(const char *name)
{
    return (void *)SDL_GL_GetProcAddress(name);
}

void gl_check(const char *n)
{
    typedef uint32_t (*PFN_ge)(void);
    static PFN_ge p_ge;
    if (!p_ge) p_ge = (PFN_ge)SDL_GL_GetProcAddress("glGetError");
    if (!p_ge) return;
    uint32_t e = p_ge();
    if (e != 0) {
        static int errs = 0;
        if (errs < 64) {
            ol_log("[gl-err] %s -> %#x", n, e);
            errs++;
        }
    }
}

static ol_fn find_gl_thunk(const char *name)
{
    unsigned lo = 0, hi = gl_thunk_count;
    while (lo < hi) {
        unsigned mid = lo + ((hi - lo) >> 1);
        int cmp = strcmp(gl_thunks[mid].name, name);
        if (cmp == 0) return gl_thunks[mid].fn;
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

static void imp_glNoop(SeCpu *c) { (void)c; RETV(); }

static void imp_glGetString(SeCpu *c)
{
    typedef const unsigned char *(*PFN_gs)(uint32_t);
    static PFN_gs p;
    if (!p) p = (PFN_gs)SDL_GL_GetProcAddress("glGetString");
    const unsigned char *s = p ? p(AU(0)) : NULL;
    RET((uint64_t)(uintptr_t)s);
}

static void imp_glGetStringi(SeCpu *c)
{
    typedef const unsigned char *(*PFN_gsi)(uint32_t, uint32_t);
    static PFN_gsi p;
    if (!p) p = (PFN_gsi)SDL_GL_GetProcAddress("glGetStringi");
    const unsigned char *s = p ? p(AU(0), AU(1)) : NULL;
    RET((uint64_t)(uintptr_t)s);
}

static void imp_glClearDepth(SeCpu *c)
{
    if (ol_gles_mode) {
        typedef void (*PFN_cdf)(float);
        static PFN_cdf pf;
        if (!pf) pf = (PFN_cdf)SDL_GL_GetProcAddress("glClearDepthf");
        if (pf) pf((float)AD(0));
    } else {
        typedef void (*PFN_cd)(double);
        static PFN_cd pd;
        if (!pd) pd = (PFN_cd)SDL_GL_GetProcAddress("glClearDepth");
        if (pd) pd(AD(0));
    }
    RETV();
}

static void imp_glDepthRange(SeCpu *c)
{
    if (ol_gles_mode) {
        typedef void (*PFN_drf)(float, float);
        static PFN_drf pf;
        if (!pf) pf = (PFN_drf)SDL_GL_GetProcAddress("glDepthRangef");
        if (pf) pf((float)AD(0), (float)AD(1));
    } else {
        typedef void (*PFN_dr)(double, double);
        static PFN_dr pd;
        if (!pd) pd = (PFN_dr)SDL_GL_GetProcAddress("glDepthRange");
        if (pd) pd(AD(0), AD(1));
    }
    RETV();
}

static void imp_glPolygonMode(SeCpu *c)
{
    if (ol_gles_mode) RETV();
    typedef void (*PFN_pm)(uint32_t, uint32_t);
    static PFN_pm p;
    if (!p) p = (PFN_pm)SDL_GL_GetProcAddress("glPolygonMode");
    if (p) p(AU(0), AU(1));
    RETV();
}

static void imp_glShaderSource(SeCpu *c)
{
    typedef void (*PFN_ss)(uint32_t, int32_t, const char *const *, const int32_t *);
    static PFN_ss p_ss;
    if (!p_ss) p_ss = (PFN_ss)SDL_GL_GetProcAddress("glShaderSource");
    if (!p_ss) RETV();

    uint32_t shader = AU(0);
    int32_t count = AI(1);
    const char *const *strings = (const char *const *)AP(2);
    const int32_t *lengths = (const int32_t *)AP(3);

    if (!ol_gles_mode || count <= 0 || !strings) {
        p_ss(shader, count, strings, lengths);
        RETV();
    }

    /* Concatenate sources and check if any shader still carries desktop `#version 330` on GLES */
    size_t total = 0;
    for (int32_t i = 0; i < count; i++) {
        if (!strings[i]) continue;
        total += (lengths && lengths[i] >= 0) ? (size_t)lengths[i] : strlen(strings[i]);
    }
    char *joined = malloc(total + 128);
    if (!joined) { p_ss(shader, count, strings, lengths); RETV(); }
    size_t pos = 0;
    for (int32_t i = 0; i < count; i++) {
        if (!strings[i]) continue;
        size_t l = (lengths && lengths[i] >= 0) ? (size_t)lengths[i] : strlen(strings[i]);
        memcpy(joined + pos, strings[i], l);
        pos += l;
    }
    joined[pos] = 0;

    const char *v330 = strstr(joined, "#version 330");
    if (v330) {
        const char *nl = strchr(v330, '\n');
        const char *rest = nl ? (nl + 1) : (v330 + strlen(v330));
        size_t hdr_len = (size_t)(v330 - joined);
        const char *es_hdr = "#version 300 es\nprecision highp float;\nprecision highp int;\n";
        size_t out_sz = hdr_len + strlen(es_hdr) + strlen(rest) + 1;
        char *out = malloc(out_sz);
        if (out) {
            memcpy(out, joined, hdr_len);
            strcpy(out + hdr_len, es_hdr);
            strcat(out, rest);
            const char *ptrs[1] = { out };
            p_ss(shader, 1, ptrs, NULL);
            free(out);
            free(joined);
            RETV();
        }
    }

    const char *ptrs[1] = { joined };
    int32_t len1[1] = { (int32_t)pos };
    p_ss(shader, 1, ptrs, len1);
    free(joined);
    RETV();
}

static void imp_glCompileShader(SeCpu *c)
{
    typedef void (*PFN_cs)(uint32_t);
    typedef void (*PFN_gsiv)(uint32_t, uint32_t, int32_t *);
    typedef void (*PFN_gsil)(uint32_t, int32_t, int32_t *, char *);
    static PFN_cs p_cs;
    static PFN_gsiv p_iv;
    static PFN_gsil p_il;
    if (!p_cs) p_cs = (PFN_cs)SDL_GL_GetProcAddress("glCompileShader");
    if (!p_iv) p_iv = (PFN_gsiv)SDL_GL_GetProcAddress("glGetShaderiv");
    if (!p_il) p_il = (PFN_gsil)SDL_GL_GetProcAddress("glGetShaderInfoLog");
    uint32_t sh = AU(0);
    if (p_cs) p_cs(sh);
    if (p_iv && p_il) {
        int32_t ok = 1;
        p_iv(sh, 0x8B81 /* GL_COMPILE_STATUS */, &ok);
        if (!ok) {
            char logbuf[1024] = {0};
            p_il(sh, sizeof logbuf - 1, NULL, logbuf);
            ol_log("[gl] shader %u compile failed: %s", sh, logbuf);
        }
    }
    RETV();
}

void fom_capture_screenshot(const char *path, int w, int h)
{
    if (!path || !*path || w <= 0 || h <= 0) return;
    typedef void (*PFN_rp)(int32_t, int32_t, int32_t, int32_t, uint32_t, uint32_t, void *);
    PFN_rp p_rp = (PFN_rp)SDL_GL_GetProcAddress("glReadPixels");
    if (!p_rp) return;
    uint8_t *rgba = malloc((size_t)w * (size_t)h * 4);
    if (!rgba) return;
    p_rp(0, 0, w, h, 0x1908 /* GL_RGBA */, 0x1401 /* GL_UNSIGNED_BYTE */, rgba);

    FILE *f = fopen(path, "wb");
    if (f) {
        fprintf(f, "P6\n%d %d\n255\n", w, h);
        uint64_t nonblack = 0;
        for (int y = h - 1; y >= 0; y--) {
            const uint8_t *row = rgba + (size_t)y * (size_t)w * 4;
            for (int x = 0; x < w; x++) {
                uint8_t rgb[3] = { row[x * 4 + 0], row[x * 4 + 1], row[x * 4 + 2] };
                if (rgb[0] | rgb[1] | rgb[2]) nonblack++;
                fwrite(rgb, 1, 3, f);
            }
        }
        fclose(f);
        ol_log("[gl] captured screenshot %dx%d -> %s (nonblack=%llu/%llu)",
               w, h, path, (unsigned long long)nonblack, (unsigned long long)((uint64_t)w * (uint64_t)h));
    }
    free(rgba);
}

// Adreno rejects GL_BGRA uploads into RGBA8 storage. The engine uses
// tightly packed BGRA8 atlas pixels. Keep the source buffer unmodified.
static void imp_glTexSubImage2D(SeCpu *c)
{
    typedef void (*Upload)(uint32_t, int, int, int, int, int, uint32_t, uint32_t, const void *);
    typedef void (*GetInt)(uint32_t, int *);
    static Upload upload;
    static GetInt get;
    static unsigned char *s_rgba_buf = NULL;
    static size_t s_rgba_cap = 0;
    if (!upload) upload = (Upload)SDL_GL_GetProcAddress("glTexSubImage2D");
    if (!get) get = (GetInt)SDL_GL_GetProcAddress("glGetIntegerv");
    int w = AI(4), h = AI(5);
    uint32_t fmt = AU(6), type = AU(7);
    const void *data = AP(8);
    if (ol_gles_mode && fmt == 0x80e1 && type == 0x1401 && data && w > 0 && h > 0) {
        int pbo = 0, row = 0, skipRows = 0, skipPixels = 0, alignment = 4;
        get(0x88ef, &pbo); // GL_PIXEL_UNPACK_BUFFER_BINDING
        get(0x0cf2, &row);
        get(0x0cf3, &skipRows);
        get(0x0cf4, &skipPixels);
        get(0x0cf5, &alignment);
        if (!pbo && (!row || row == w) && !skipRows && !skipPixels &&
                (alignment <= 4 || !(w & 1))) {
            size_t pixels = (size_t)w * (size_t)h;
            size_t size = pixels * 4;
            if (size > s_rgba_cap) {
                unsigned char *nb = realloc(s_rgba_buf, size);
                if (nb) {
                    s_rgba_buf = nb;
                    s_rgba_cap = size;
                }
            }
            if (s_rgba_buf && size <= s_rgba_cap) {
                const uint32_t *src32 = (const uint32_t *)data;
                uint32_t *dst32 = (uint32_t *)s_rgba_buf;
                if (((uintptr_t)data & 3u) == 0) {
                    for (size_t i = 0; i < pixels; i++) {
                        uint32_t p = src32[i];
                        dst32[i] = (p & 0xFF00FF00u) | ((p & 0x00FF0000u) >> 16) | ((p & 0x000000FFu) << 16);
                    }
                } else {
                    const unsigned char *src = (const unsigned char *)data;
                    for (size_t i = 0; i < size; i += 4) {
                        s_rgba_buf[i] = src[i + 2];
                        s_rgba_buf[i + 1] = src[i + 1];
                        s_rgba_buf[i + 2] = src[i];
                        s_rgba_buf[i + 3] = src[i + 3];
                    }
                }
                fmt = 0x1908; // GL_RGBA
                data = s_rgba_buf;
            }
        }
    }
    upload(AU(0), AI(1), AI(2), AI(3), w, h, fmt, type, data);
    if (ol_glcheck) gl_check("glTexSubImage2D");
    RETV();
}

static const ol_export_t g_gl_manual[] = {
    {"glTexSubImage2D", imp_glTexSubImage2D},
    {"glGetString", imp_glGetString},
    {"glGetStringi", imp_glGetStringi},
    {"glShaderSource", imp_glShaderSource},
    {"glCompileShader", imp_glCompileShader},
    {"glClearDepth", imp_glClearDepth},
    {"glDepthRange", imp_glDepthRange},
    {"glPolygonMode", imp_glPolygonMode},
    {"glDebugMessageCallback", imp_glNoop},
    {"glDebugMessageCallbackARB", imp_glNoop},
    {"glDebugMessageCallbackKHR", imp_glNoop},
    {NULL, NULL}
};

void ol_register_gl(void)
{
    if (getenv("OL_GLCHECK") && atoi(getenv("OL_GLCHECK")) != 0) ol_glcheck = 1;
    ol_register(g_gl_manual);
}

uint64_t ol_gl_get_proc(const char *name)
{
    if (!name || !*name) return 0;
    for (const ol_export_t *e = g_gl_manual; e->name; e++) {
        if (strcmp(e->name, name) == 0) return ol_hostfn(e->name, e->fn);
    }
    ol_fn f = find_gl_thunk(name);
    if (!f) return 0;
    if (!gl_host_proc(name)) return 0;
    return ol_hostfn(name, f);
}

uint64_t ol_gl_get_thunk_lazy(const char *name)
{
    if (!name || !*name) return 0;
    for (const ol_export_t *e = g_gl_manual; e->name; e++) {
        if (strcmp(e->name, name) == 0) return ol_hostfn(e->name, e->fn);
    }
    ol_fn f = find_gl_thunk(name);
    return f ? ol_hostfn(name, f) : 0;
}
