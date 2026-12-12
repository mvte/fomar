/*
 * fmod_steam_bridge.c - Clean-room runtime bridges for Fields of Mistria:
 *   1. Guest-aware dlopen / dlsym / dlclose routing libasound.so.2 (ALSA) for libfmod.so.14
 *      and rejecting libpulse.so.0 so FMOD 2.03 uses the simple synchronous ALSA backend.
 *   2. ALSA (snd_pcm_*) shim -> SDL3 AudioStream (Android AAudio with adaptive buffer &
 *      soft limiter; paced silent sink on headless host) with 10s queue telemetry.
 *   3. Offline Steamworks Flat C API (SteamAPI_InitFlat, ManualDispatch, ISteamApps,
 *      ISteamUserStats, ISteamUtils, ISteamScreenshots, ISteamNetworkingSockets).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ol.h"
#include <SDL3/SDL.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * 1. ALSA (libasound.so.2) -> SDL3 AudioStream / Paced Sink for libfmod.so.14
 * ============================================================================ */
#define ALSA_HANDLE_SENTINEL ((void *)(uintptr_t)0xA15A0001ULL)
#define SELF_HANDLE_SENTINEL ((void *)(uintptr_t)0x5E1F0001ULL)

/* Standard ALSA snd_pcm_format_t values (x86-64 Linux) */
#define ALSA_FMT_S16_LE   2
#define ALSA_FMT_S24_LE   6
#define ALSA_FMT_S32_LE   10
#define ALSA_FMT_FLOAT_LE 14

/* Standard ALSA snd_pcm_state_t values */
#define ALSA_STATE_OPEN     0
#define ALSA_STATE_SETUP    1
#define ALSA_STATE_PREPARED 2
#define ALSA_STATE_RUNNING  3

typedef struct {
    int format;
    unsigned int rate;
    unsigned int channels;
    unsigned long period_frames;
    unsigned long buffer_frames;
} alsa_hw_t;

typedef struct {
    int state;
    int nonblock;
    alsa_hw_t hw;
    SDL_AudioStream *stream;
    int audio_ok;
    int bps;
    uint64_t stat_t0_ns;
    uint64_t stat_frames, stat_enqueued, stat_dropped;
    uint64_t retry_after_ns;
    int stat_initial_queue, stalled;
    int      q_min, q_max;
} alsa_pcm_t;

static pthread_mutex_t g_audio_mu = PTHREAD_MUTEX_INITIALIZER;
static alsa_pcm_t     *g_active_pcm = NULL;
static _Atomic int     g_audio_paused = 0;

static uint64_t audio_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

void fom_audio_set_paused(int paused)
{
    pthread_mutex_lock(&g_audio_mu);
    g_audio_paused = paused ? 1 : 0;
    if (g_active_pcm && g_active_pcm->stream) {
        if (paused) SDL_PauseAudioStreamDevice(g_active_pcm->stream);
        else SDL_ResumeAudioStreamDevice(g_active_pcm->stream);
    }
    pthread_mutex_unlock(&g_audio_mu);
}

static void imp_snd_asoundlib_version(SeCpu *c)
{
    static const char v[] = "1.2.10";
    RET((uint64_t)(uintptr_t)v);
}

static void imp_snd_strerror(SeCpu *c)
{
    static const char ok[] = "Success";
    RET((uint64_t)(uintptr_t)ok);
}

static const char *g_alsa_hints[] = { "NAMEdefault\nDESCDefault Android Audio Output\nIOIDOutput\n", NULL };

static void imp_snd_device_name_hint(SeCpu *c)
{
    /* snd_device_name_hint(int card, const char *iface, void ***hints) */
    const char *iface = AS(1);
    void ***out = (void ***)AP(2);
    if (!out) RET(-EINVAL);
    if (iface && strcmp(iface, "pcm") != 0) {
        *out = NULL;
        RET(-ENOENT);
    }
    *out = (void **)g_alsa_hints;
    RET(0);
}

static void imp_snd_device_name_get_hint(SeCpu *c)
{
    const char *hint = (const char *)AP(0);
    const char *id = AS(1);
    if (!hint || !id) RET(0);
    if (!strcmp(id, "NAME")) RET((uint64_t)(uintptr_t)strdup("default"));
    if (!strcmp(id, "DESC")) RET((uint64_t)(uintptr_t)strdup("Android Audio Output"));
    if (!strcmp(id, "IOID")) RET((uint64_t)(uintptr_t)strdup("Output"));
    RET(0);
}

static void imp_snd_device_name_free_hint(SeCpu *c) { (void)c; RET(0); }

static void imp_snd_pcm_open(SeCpu *c)
{
    /* snd_pcm_open(snd_pcm_t **pcmp, const char *name, snd_pcm_stream_t stream, int mode) */
    alsa_pcm_t **out = (alsa_pcm_t **)AP(0);
    const char *name = AS(1);
    int stream = AI(2); /* 0 = PLAYBACK, 1 = CAPTURE */
    int mode = AI(3);
    if (!out || stream != 0) RET(-ENODEV); /* playback only */
    alsa_pcm_t *p = calloc(1, sizeof *p);
    p->state = ALSA_STATE_OPEN;
    p->nonblock = (mode & 1) ? 1 : 0;
    p->hw.format = ALSA_FMT_S16_LE;
    p->hw.rate = 48000;
    p->hw.channels = 2;
    p->hw.period_frames = 1024;
    p->hw.buffer_frames = 4096;
    p->bps = 2;
    p->stat_t0_ns = audio_now_ns();
    p->q_min = 0x7fffffff;
    ol_log("[audio] ALSA snd_pcm_open('%s', stream=%d, mode=%#x) -> %p",
           name ? name : "default", stream, mode, (void *)p);
    *out = p;
    RET(0);
}

static void imp_snd_pcm_close(SeCpu *c)
{
    alsa_pcm_t *p = (alsa_pcm_t *)AP(0);
    if (p) {
        pthread_mutex_lock(&g_audio_mu);
        if (g_active_pcm == p) g_active_pcm = NULL;
        if (p->stream) {
            SDL_DestroyAudioStream(p->stream);
            p->stream = NULL;
        }
        pthread_mutex_unlock(&g_audio_mu);
        free(p);
    }
    RET(0);
}

static void imp_snd_pcm_nonblock(SeCpu *c)
{
    alsa_pcm_t *p = (alsa_pcm_t *)AP(0);
    if (p) p->nonblock = AI(1);
    RET(0);
}

static void imp_snd_pcm_hw_params_sizeof(SeCpu *c) { (void)c; RET(sizeof(alsa_hw_t)); }
static void imp_snd_pcm_sw_params_sizeof(SeCpu *c) { (void)c; RET(64); }

static void imp_snd_pcm_hw_params_any(SeCpu *c)
{
    alsa_hw_t *hw = (alsa_hw_t *)AP(1);
    if (hw) {
        hw->format = ALSA_FMT_S16_LE;
        hw->rate = 48000;
        hw->channels = 2;
        hw->period_frames = 1024;
        hw->buffer_frames = 4096;
    }
    RET(0);
}

static void imp_snd_pcm_hw_params_set_access(SeCpu *c) { (void)c; RET(0); }

static void imp_snd_pcm_hw_params_set_format(SeCpu *c)
{
    alsa_hw_t *hw = (alsa_hw_t *)AP(1);
    int fmt = AI(2);
    if (fmt != ALSA_FMT_S16_LE && fmt != ALSA_FMT_FLOAT_LE && fmt != ALSA_FMT_S32_LE) {
        RET(-EINVAL);
    }
    if (hw) hw->format = fmt;
    RET(0);
}

static void imp_snd_pcm_hw_params_test_rate(SeCpu *c)
{
    unsigned int rate = AU(2);
    RET((rate >= 8000 && rate <= 96000) ? 0 : -EINVAL);
}

static void imp_snd_pcm_hw_params_set_rate(SeCpu *c)
{
    alsa_hw_t *hw = (alsa_hw_t *)AP(1);
    if (hw) hw->rate = AU(2);
    RET(0);
}

static void imp_snd_pcm_hw_params_set_channels(SeCpu *c)
{
    alsa_hw_t *hw = (alsa_hw_t *)AP(1);
    unsigned int ch = AU(2);
    if (ch < 1 || ch > 8) RET(-EINVAL);
    if (hw) hw->channels = ch;
    RET(0);
}

static void imp_snd_pcm_hw_params_set_period_size_near(SeCpu *c)
{
    alsa_hw_t *hw = (alsa_hw_t *)AP(1);
    unsigned long *val = (unsigned long *)AP(2);
    int *dir = (int *)AP(3);
    if (dir) *dir = 0;
    if (val) {
        if (*val < 256) *val = 512;
        if (*val > 4096) *val = 2048;
        if (hw) hw->period_frames = *val;
    }
    RET(0);
}

static void imp_snd_pcm_hw_params_set_buffer_size_near(SeCpu *c)
{
    alsa_hw_t *hw = (alsa_hw_t *)AP(1);
    unsigned long *val = (unsigned long *)AP(2);
    if (val) {
        if (*val < 2048) *val = 4096;
        if (hw) hw->buffer_frames = *val;
    }
    RET(0);
}

static void reset_audio_stats(alsa_pcm_t *p, int queued)
{
    p->stat_t0_ns = audio_now_ns();
    p->stat_frames = p->stat_enqueued = p->stat_dropped = 0;
    p->stat_initial_queue = queued;
    p->q_min = INT32_MAX;
    p->q_max = 0;
}

static void open_playback_locked(alsa_pcm_t *p)
{
    SDL_AudioSpec spec;
    spec.freq = (int)p->hw.rate;
    spec.channels = (int)p->hw.channels;
    if (p->hw.format == ALSA_FMT_FLOAT_LE) spec.format = SDL_AUDIO_F32;
    else if (p->hw.format == ALSA_FMT_S32_LE) spec.format = SDL_AUDIO_S32;
    else spec.format = SDL_AUDIO_S16;

    if (p->stream) { SDL_DestroyAudioStream(p->stream); p->stream = NULL; }
    p->audio_ok = p->stalled = 0;
    reset_audio_stats(p, 0);
    if (SDL_WasInit(SDL_INIT_AUDIO)) {
        p->stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, NULL, NULL);
        if (p->stream) {
            int dev_frames = 0;
            SDL_AudioSpec dev_spec;
            SDL_AudioDeviceID dev = SDL_GetAudioStreamDevice(p->stream);
            SDL_GetAudioDeviceFormat(dev, &dev_spec, &dev_frames);
            if (dev_frames > 0 && (unsigned long)(dev_frames * 3) > p->hw.buffer_frames) {
                p->hw.buffer_frames = (unsigned long)(dev_frames * 3);
            }
            if (!g_audio_paused) SDL_ResumeAudioStreamDevice(p->stream);
            p->audio_ok = 1;
            ol_log("[audio] SDL3 AudioStream ready: driver=%s rate=%u ch=%u fmt=%d dev_frames=%d buf=%lu",
                   SDL_GetCurrentAudioDriver() ? SDL_GetCurrentAudioDriver() : "?",
                   p->hw.rate, p->hw.channels, p->hw.format, dev_frames, p->hw.buffer_frames);
        } else {
            ol_log("[audio] SDL3 audio unavailable (%s) -> paced silent sink", SDL_GetError());
        }
    }
    p->retry_after_ns = p->stream ? 0 : audio_now_ns() + 10000000000ULL;
}

// Only the mixer replaces the stream. Lifecycle pauses always take precedence.
static void recover_playback(alsa_pcm_t *p)
{
    pthread_mutex_lock(&g_audio_mu);
    if (g_active_pcm == p && !g_audio_paused) {
        uint64_t now = audio_now_ns();
        if (p->stream && SDL_GetAudioStreamDevice(p->stream) &&
            SDL_AudioStreamDevicePaused(p->stream) && SDL_ResumeAudioStreamDevice(p->stream)) {
            ol_log("[audio] resumed unexpectedly paused SDL device");
        } else if (now >= p->retry_after_ns &&
                   (!p->stream || p->stat_dropped >= p->hw.rate)) {
            // At least one second of lost audio in the sampling window.
            ol_log("[audio] reopening SDL output after %llu dropped frames",
                   (unsigned long long)p->stat_dropped);
            open_playback_locked(p);
            p->retry_after_ns = audio_now_ns() + 10000000000ULL;
        }
    }
    pthread_mutex_unlock(&g_audio_mu);
}

static void imp_snd_pcm_hw_params(SeCpu *c)
{
    alsa_pcm_t *p = (alsa_pcm_t *)AP(0);
    alsa_hw_t *hw = (alsa_hw_t *)AP(1);
    if (!p || !hw) RET(-EINVAL);
    p->hw = *hw;
    if (p->hw.rate == 0) p->hw.rate = 48000;
    if (p->hw.channels == 0) p->hw.channels = 2;
    p->bps = (p->hw.format == ALSA_FMT_S16_LE) ? 2 : 4;
    p->state = ALSA_STATE_PREPARED;

    pthread_mutex_lock(&g_audio_mu);
    open_playback_locked(p);
    g_active_pcm = p;
    pthread_mutex_unlock(&g_audio_mu);
    RET(0);
}

static void imp_snd_pcm_sw_params_current(SeCpu *c)            { (void)c; RET(0); }
static void imp_snd_pcm_sw_params_set_avail_min(SeCpu *c)      { (void)c; RET(0); }
static void imp_snd_pcm_sw_params_set_start_threshold(SeCpu *c){ (void)c; RET(0); }
static void imp_snd_pcm_sw_params(SeCpu *c)                    { (void)c; RET(0); }

static void imp_snd_pcm_prepare(SeCpu *c)
{
    alsa_pcm_t *p = (alsa_pcm_t *)AP(0);
    if (p) p->state = ALSA_STATE_PREPARED;
    RET(0);
}
static void imp_snd_pcm_start(SeCpu *c)
{
    alsa_pcm_t *p = (alsa_pcm_t *)AP(0);
    if (p) p->state = ALSA_STATE_RUNNING;
    RET(0);
}
static void imp_snd_pcm_drop(SeCpu *c)
{
    alsa_pcm_t *p = (alsa_pcm_t *)AP(0);
    if (p) {
        p->state = ALSA_STATE_SETUP;
        pthread_mutex_lock(&g_audio_mu);
        if (p->stream) SDL_ClearAudioStream(p->stream);
        p->stalled = 0;
        reset_audio_stats(p, 0);
        pthread_mutex_unlock(&g_audio_mu);
    }
    RET(0);
}
static void imp_snd_pcm_resume(SeCpu *c) { (void)c; RET(0); }
static void imp_snd_pcm_state(SeCpu *c)
{
    alsa_pcm_t *p = (alsa_pcm_t *)AP(0);
    RET(p ? p->state : ALSA_STATE_OPEN);
}

static void imp_snd_pcm_avail_update(SeCpu *c)
{
    alsa_pcm_t *p = (alsa_pcm_t *)AP(0);
    if (!p) RET(-EINVAL);
    int frame_bytes = (int)p->hw.channels * p->bps;
    if (frame_bytes <= 0) frame_bytes = 4;
    pthread_mutex_lock(&g_audio_mu);
    long target = (long)(p->hw.buffer_frames > 4096 ? p->hw.buffer_frames : 4096);
    if (p->stream && p->audio_ok) {
        int queued_bytes = SDL_GetAudioStreamQueued(p->stream);
        int queued_frames = queued_bytes / frame_bytes;
        long avail = target - queued_frames;
        if (avail < 0) avail = 0;
        pthread_mutex_unlock(&g_audio_mu);
        RET((int64_t)avail);
    }
    pthread_mutex_unlock(&g_audio_mu);
    RET((int64_t)p->hw.period_frames);
}

static void imp_snd_pcm_writei(SeCpu *c)
{
    alsa_pcm_t *p = (alsa_pcm_t *)AP(0);
    const void *buf = AP(1);
    unsigned long frames = (unsigned long)A(2);
    if (!p || !buf || frames == 0) RET(0);
    p->state = ALSA_STATE_RUNNING;

    int frame_bytes = (int)p->hw.channels * p->bps;
    size_t total_bytes = (size_t)frames * (size_t)frame_bytes;

    if (p->stream && p->audio_ok && !g_audio_paused) {
        /* Back-pressure so FMOD mixer thread paces cleanly to real playback rate */
        int target_frames = (int)(p->hw.buffer_frames > 4096 ? p->hw.buffer_frames : 4096);
        // Allow the normal buffer plus one mixer block. If playback stops,
        // acknowledge but discard late writes instead of accumulating stale audio.
        // After the initial grace period, pace retries at the mixer's block rate.
        uint64_t budget = p->stalled ? frames * 1000000000ULL / p->hw.rate : 80000000ULL;
        uint64_t deadline = audio_now_ns() + budget;
        int queued = 0;
        while (!g_audio_paused &&
               ((queued = SDL_GetAudioStreamQueued(p->stream)) < 0 || queued / frame_bytes > target_frames)) {
            uint64_t now = audio_now_ns();
            if (now >= deadline) break;
            uint64_t left = deadline - now;
            struct timespec ts = { 0, (long)(left < 2000000 ? left : 2000000) };
            nanosleep(&ts, NULL);
        }
        p->stalled = queued < 0 || queued / frame_bytes > target_frames;
        unsigned long accepted = 0;
        int writable = !p->stalled && !g_audio_paused;
        if (writable && p->hw.format == ALSA_FMT_FLOAT_LE) {
            /* Soft limiter to prevent mobile speaker clipping */
            float tmp[2048];
            const float *src = (const float *)buf;
            size_t total_samples = (size_t)frames * (size_t)p->hw.channels;
            size_t done = 0;
            while (done < total_samples) {
                size_t chunk = total_samples - done;
                if (chunk > 2048) chunk = 2048;
                for (size_t i = 0; i < chunk; i++) {
                    float v = src[done + i];
                    if (v > 0.95f || v < -0.95f) v = tanhf(v);
                    tmp[i] = v;
                }
                if (!SDL_PutAudioStreamData(p->stream, tmp, (int)(chunk * sizeof(float)))) break;
                done += chunk;
            }
            accepted = done / p->hw.channels;
        } else if (writable &&
                   SDL_PutAudioStreamData(p->stream, buf, (int)total_bytes)) {
            accepted = frames;
        }
        p->stat_enqueued += accepted;
        p->stat_dropped += frames - accepted;
        int qf = SDL_GetAudioStreamQueued(p->stream) / frame_bytes;
        if (qf < p->q_min) p->q_min = qf;
        if (qf > p->q_max) p->q_max = qf;
    } else {
        /* Paced silent sink (headless host or backgrounded app) */
        struct timespec ts;
        uint64_t ns = ((uint64_t)frames * 1000000000ULL) / (uint64_t)(p->hw.rate ? p->hw.rate : 48000);
        ts.tv_sec = (time_t)(ns / 1000000000ULL);
        ts.tv_nsec = (long)(ns % 1000000000ULL);
        nanosleep(&ts, NULL);
    }

    p->stat_frames += frames;
    if (!g_audio_paused && (p->stalled || !p->stream)) recover_playback(p);
    uint64_t now = audio_now_ns();
    if (now - p->stat_t0_ns >= 10000000000ULL) {
        double dt = (double)(now - p->stat_t0_ns) / 1e9;
        double khz = dt > 0.1 ? ((double)p->stat_frames / dt) / 1000.0 : 0.0;
        int queued = p->stream ? SDL_GetAudioStreamQueued(p->stream) / frame_bytes : 0;
        // Input frames pulled from SDL, not a hardware playback counter.
        int64_t pulled = (int64_t)p->stat_enqueued + p->stat_initial_queue - queued;
        ol_log("[audio] submitted=%.1f kHz sdl_pull=%.1f kHz dropped=%llu q_frames=%d..%d (target=%u Hz)",
               khz, (double)pulled / dt / 1000.0, (unsigned long long)p->stat_dropped,
               p->q_min == INT32_MAX ? 0 : p->q_min, p->q_max, p->hw.rate);
        reset_audio_stats(p, queued);
    }

    RET((int64_t)frames);
}

static void imp_snd_pcm_readi(SeCpu *c)
{
    void *buf = AP(1);
    unsigned long frames = (unsigned long)A(2);
    alsa_pcm_t *p = (alsa_pcm_t *)AP(0);
    if (buf && p && frames > 0) memset(buf, 0, frames * p->hw.channels * (size_t)p->bps);
    RET((int64_t)frames);
}

static const ol_export_t g_alsa_exports[] = {
    {"snd_asoundlib_version", imp_snd_asoundlib_version},
    {"snd_strerror", imp_snd_strerror},
    {"snd_device_name_hint", imp_snd_device_name_hint},
    {"snd_device_name_get_hint", imp_snd_device_name_get_hint},
    {"snd_device_name_free_hint", imp_snd_device_name_free_hint},
    {"snd_pcm_open", imp_snd_pcm_open},
    {"snd_pcm_close", imp_snd_pcm_close},
    {"snd_pcm_nonblock", imp_snd_pcm_nonblock},
    {"snd_pcm_hw_params_sizeof", imp_snd_pcm_hw_params_sizeof},
    {"snd_pcm_hw_params_any", imp_snd_pcm_hw_params_any},
    {"snd_pcm_hw_params_set_access", imp_snd_pcm_hw_params_set_access},
    {"snd_pcm_hw_params_set_format", imp_snd_pcm_hw_params_set_format},
    {"snd_pcm_hw_params_test_rate", imp_snd_pcm_hw_params_test_rate},
    {"snd_pcm_hw_params_set_rate", imp_snd_pcm_hw_params_set_rate},
    {"snd_pcm_hw_params_set_channels", imp_snd_pcm_hw_params_set_channels},
    {"snd_pcm_hw_params_set_period_size_near", imp_snd_pcm_hw_params_set_period_size_near},
    {"snd_pcm_hw_params_set_buffer_size_near", imp_snd_pcm_hw_params_set_buffer_size_near},
    {"snd_pcm_hw_params", imp_snd_pcm_hw_params},
    {"snd_pcm_sw_params_sizeof", imp_snd_pcm_sw_params_sizeof},
    {"snd_pcm_sw_params_current", imp_snd_pcm_sw_params_current},
    {"snd_pcm_sw_params_set_avail_min", imp_snd_pcm_sw_params_set_avail_min},
    {"snd_pcm_sw_params_set_start_threshold", imp_snd_pcm_sw_params_set_start_threshold},
    {"snd_pcm_sw_params", imp_snd_pcm_sw_params},
    {"snd_pcm_prepare", imp_snd_pcm_prepare},
    {"snd_pcm_start", imp_snd_pcm_start},
    {"snd_pcm_drop", imp_snd_pcm_drop},
    {"snd_pcm_resume", imp_snd_pcm_resume},
    {"snd_pcm_state", imp_snd_pcm_state},
    {"snd_pcm_avail_update", imp_snd_pcm_avail_update},
    {"snd_pcm_writei", imp_snd_pcm_writei},
    {"snd_pcm_readi", imp_snd_pcm_readi},
    {NULL, NULL}
};

/* ============================================================================
 * 2. Guest-aware dlopen / dlsym / dlclose
 * ============================================================================ */
static void imp_dlopen(SeCpu *c)
{
    const char *name = AS(0);
    if (!name) RET((uint64_t)(uintptr_t)SELF_HANDLE_SENTINEL);
    if (strstr(name, "asound")) {
        ol_log("[dl] dlopen('%s') -> ALSA shim", name);
        RET((uint64_t)(uintptr_t)ALSA_HANDLE_SENTINEL);
    }
    if (strstr(name, "pulse")) {
        /* Force libfmod.so.14 to fall cleanly through to our ALSA shim */
        ol_log("[dl] dlopen('%s') -> NULL (preferring ALSA->SDL3 audio backend)", name);
        RET(0);
    }
    ol_log("[dl] dlopen('%s') -> NULL", name);
    RET(0);
}

static void imp_dlclose(SeCpu *c) { (void)c; RET(0); }

static void imp_dlsym(SeCpu *c)
{
    void *handle = AP(0);
    const char *sym = AS(1);
    if (!sym || !*sym) RET(0);

    if (handle == ALSA_HANDLE_SENTINEL) {
        for (const ol_export_t *e = g_alsa_exports; e->name; e++) {
            if (strcmp(e->name, sym) == 0) RET(ol_hostfn(e->name, e->fn));
        }
        ol_log("[dl] ALSA dlsym missing: %s", sym);
        RET(0);
    }

    uint64_t gva = ol_find_guest_sym(sym);
    if (gva) RET(gva);
    ol_fn fn = ol_find_export(sym);
    if (fn) RET(ol_hostfn(sym, fn));
    if (sym[0] == 'g' && sym[1] == 'l' && sym[2] >= 'A' && sym[2] <= 'Z') {
        RET(ol_gl_get_proc(sym));
    }
    RET(0);
}

/* ============================================================================
 * 3. Offline Steamworks Flat C API stubs (26 symbols imported by FieldsOfMistria)
 * ============================================================================ */
static void imp_SteamAPI_InitFlat(SeCpu *c)
{
    /* k_ESteamAPIInitResult_OK = 0; return 0 so offline mode proceeds seamlessly */
    ol_log("[steam] SteamAPI_InitFlat -> 0 (offline clean-room stub)");
    RET(0);
}
static void imp_SteamAPI_Shutdown(SeCpu *c)                     { (void)c; RETV(); }
static void imp_SteamGameServer_Shutdown(SeCpu *c)              { (void)c; RETV(); }
static void imp_SteamAPI_GetHSteamPipe(SeCpu *c)                { (void)c; RET(1); }
static void imp_SteamGameServer_GetHSteamPipe(SeCpu *c)         { (void)c; RET(0); }
static void imp_SteamAPI_ManualDispatch_Init(SeCpu *c)          { (void)c; RETV(); }
static void imp_SteamAPI_ManualDispatch_RunFrame(SeCpu *c)      { (void)c; RETV(); }
static void imp_SteamAPI_ManualDispatch_GetNextCallback(SeCpu *c){ (void)c; RET(0); }
static void imp_SteamAPI_ManualDispatch_FreeLastCallback(SeCpu *c){ (void)c; RETV(); }
static void imp_SteamAPI_ManualDispatch_GetAPICallResult(SeCpu *c){ (void)c; RET(0); }

static void imp_SteamAPI_SteamApps_v009(SeCpu *c)        { (void)c; RET(0x57EA0001ULL); }
static void imp_SteamAPI_SteamUserStats_v013(SeCpu *c)   { (void)c; RET(0x57EA0002ULL); }
static void imp_SteamAPI_SteamUtils_v010(SeCpu *c)       { (void)c; RET(0x57EA0003ULL); }
static void imp_SteamAPI_SteamScreenshots_v003(SeCpu *c) { (void)c; RET(0x57EA0004ULL); }

static void imp_SteamApps_GetLang(SeCpu *c)
{
    const char *env = getenv("FOM_STEAM_LANG");
    RET((uint64_t)(uintptr_t)(env && *env ? env : "english"));
}
static void imp_SteamUtils_IsBigPicture(SeCpu *c)  { (void)c; RET(0); }
static void imp_SteamUtils_IsSteamDeck(SeCpu *c)   { (void)c; RET(0); }
static void imp_SteamUtils_ShowKeyboard(SeCpu *c)
{
    SDL_Window *w = SDL_GetKeyboardFocus();
    if (w) SDL_StartTextInput(w);
    RET(1);
}
static void imp_SteamUserStats_GetAch(SeCpu *c)
{
    uint8_t *pb = (uint8_t *)AP(2);
    if (pb) *pb = 0;
    RET(1);
}
static void imp_SteamRet1(SeCpu *c) { (void)c; RET(1); }
static void imp_SteamRet0(SeCpu *c) { (void)c; RET(0); }
static void imp_SteamVoid(SeCpu *c) { (void)c; RETV(); }

static const ol_export_t g_fmod_steam_exports[] = {
    {"dlopen", imp_dlopen},
    {"dlclose", imp_dlclose},
    {"dlsym", imp_dlsym},

    {"SteamAPI_InitFlat", imp_SteamAPI_InitFlat},
    {"SteamAPI_Shutdown", imp_SteamAPI_Shutdown},
    {"SteamGameServer_Shutdown", imp_SteamGameServer_Shutdown},
    {"SteamAPI_GetHSteamPipe", imp_SteamAPI_GetHSteamPipe},
    {"SteamGameServer_GetHSteamPipe", imp_SteamGameServer_GetHSteamPipe},
    {"SteamAPI_ManualDispatch_Init", imp_SteamAPI_ManualDispatch_Init},
    {"SteamAPI_ManualDispatch_RunFrame", imp_SteamAPI_ManualDispatch_RunFrame},
    {"SteamAPI_ManualDispatch_GetNextCallback", imp_SteamAPI_ManualDispatch_GetNextCallback},
    {"SteamAPI_ManualDispatch_FreeLastCallback", imp_SteamAPI_ManualDispatch_FreeLastCallback},
    {"SteamAPI_ManualDispatch_GetAPICallResult", imp_SteamAPI_ManualDispatch_GetAPICallResult},
    {"SteamAPI_SteamApps_v009", imp_SteamAPI_SteamApps_v009},
    {"SteamAPI_SteamUserStats_v013", imp_SteamAPI_SteamUserStats_v013},
    {"SteamAPI_SteamUtils_v010", imp_SteamAPI_SteamUtils_v010},
    {"SteamAPI_SteamScreenshots_v003", imp_SteamAPI_SteamScreenshots_v003},
    {"SteamAPI_ISteamApps_GetCurrentGameLanguage", imp_SteamApps_GetLang},
    {"SteamAPI_ISteamUtils_IsSteamInBigPictureMode", imp_SteamUtils_IsBigPicture},
    {"SteamAPI_ISteamUtils_IsSteamRunningOnSteamDeck", imp_SteamUtils_IsSteamDeck},
    {"SteamAPI_ISteamUtils_ShowFloatingGamepadTextInput", imp_SteamUtils_ShowKeyboard},
    {"SteamAPI_ISteamUserStats_GetAchievement", imp_SteamUserStats_GetAch},
    {"SteamAPI_ISteamUserStats_SetAchievement", imp_SteamRet1},
    {"SteamAPI_ISteamUserStats_StoreStats", imp_SteamRet1},
    {"SteamAPI_ISteamUserStats_ResetAllStats", imp_SteamRet1},
    {"SteamAPI_ISteamScreenshots_HookScreenshots", imp_SteamVoid},
    {"SteamAPI_ISteamScreenshots_AddScreenshotToLibrary", imp_SteamRet0},
    {"SteamAPI_ISteamNetworkingSockets_CloseConnection", imp_SteamRet1},
    {"SteamAPI_ISteamNetworkingSockets_CloseListenSocket", imp_SteamRet1},
    {NULL, NULL}
};

void ol_register_fmod_steam(void)
{
    ol_register(g_fmod_steam_exports);
}
