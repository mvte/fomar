// Exercise the actual ALSA write path against SDL3 without any game files.
// Run with SDL_AUDIO_DRIVER=dummy. Link with SDL3 and --gc-sections.
#include <assert.h>
#include <stdarg.h>
#include "../runtime/src/fmod_steam_bridge.c"

void ol_log(const char *fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
    puts("");
}

static SDL_AtomicInt audible_blocks;

static void SDLCALL postmix(void *data, const SDL_AudioSpec *spec, float *buf, int bytes)
{
    (void)data;
    (void)spec;
    for (int i = 0; i < bytes / (int)sizeof(float); i++) {
        if (fabsf(buf[i]) > 0.01f) {
            SDL_AtomicIncRef(&audible_blocks);
            break;
        }
    }
}

static void watch_mix(alsa_pcm_t *p)
{
    SDL_SetAtomicInt(&audible_blocks, 0);
    assert(SDL_SetAudioPostmixCallback(SDL_GetAudioStreamDevice(p->stream), postmix, NULL));
}

static int submit(alsa_pcm_t *p)
{
    static int16_t block[1024 * 2];
    for (int i = 0; i < 2048; i++) block[i] = (i & 32) ? 4096 : -4096;
    SeCpu cpu = {0};
    cpu.r[R_RDI] = (uintptr_t)p;
    cpu.r[R_RSI] = (uintptr_t)block;
    cpu.r[R_RDX] = 1024;
    imp_snd_pcm_writei(&cpu);
    assert(cpu.r[R_RAX] == 1024);
    return SDL_GetAudioStreamQueued(p->stream) / 4;
}

int main(void)
{
    assert(SDL_Init(SDL_INIT_AUDIO));
    SDL_AudioSpec spec = { .format = SDL_AUDIO_S16, .channels = 2, .freq = 48000 };
    alsa_pcm_t p = { .hw = { ALSA_FMT_S16_LE, 48000, 2, 1024, 4096 },
                     .audio_ok = 1, .bps = 2, .q_min = INT32_MAX };
    // No playback device bound. Let a slow reader take 160 frames per write.
    p.stream = SDL_CreateAudioStream(&spec, &spec);
    assert(p.stream);
    p.stat_t0_ns = audio_now_ns();
    for (int i = 0; i < 5; i++) assert(submit(&p) == (i + 1) * 1024);
    int16_t drain[160 * 2];
    int peak = 0;
    uint64_t start = audio_now_ns();
    for (int i = 0; i < 24; i++) {
        assert(SDL_GetAudioStreamData(p.stream, drain, sizeof drain) == sizeof drain);
        int queued = submit(&p);
        if (queued > peak) peak = queued;
    }
    printf("slow reader: %.1f kHz submitted, peak=%d frames, remaining=%d bytes\n",
           24 * 1024 * 1e6 / (audio_now_ns() - start), peak, SDL_GetAudioStreamQueued(p.stream));
    fflush(stdout);
    assert(peak <= 5120);
    for (int i = 0; i < 8; i++) assert(submit(&p) <= 5120);
    assert(p.stat_dropped > 0);
    assert(p.stat_enqueued + p.stat_dropped == p.stat_frames);
    assert(p.stat_enqueued - SDL_GetAudioStreamQueued(p.stream) / 4 == 24 * 160);
    assert(SDL_ClearAudioStream(p.stream));
    assert(submit(&p) == 1024 && !p.stalled);
    puts("stalled reader bounded, exact frame accounting and recovery passed");
    SDL_DestroyAudioStream(p.stream);

    // Exercise normal pacing and a real pause/resume on SDL's dummy backend.
    p.stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, NULL, NULL);
    assert(p.stream);
    assert(SDL_ResumeAudioStreamDevice(p.stream));
    reset_audio_stats(&p, 0);
    start = audio_now_ns();
    for (int i = 0; i < 150; i++) assert(submit(&p) <= 5120);
    double rate = (p.stat_enqueued - SDL_GetAudioStreamQueued(p.stream) / 4) *
                  1e6 / (audio_now_ns() - start);
    printf("dummy: SDL pull %.1f kHz, dropped=%llu, peak=%d frames\n",
           rate, (unsigned long long)p.stat_dropped, p.q_max);
    assert(rate > 40 && rate < 56 && !p.stat_dropped);
    g_active_pcm = &p;
    fom_audio_set_paused(1);
    assert(SDL_AudioStreamDevicePaused(p.stream));
    watch_mix(&p);
    for (int i = 0; i < 10; i++) submit(&p);
    assert(SDL_AudioStreamDevicePaused(p.stream) && !SDL_GetAtomicInt(&audible_blocks));
    fom_audio_set_paused(0);
    for (int i = 0; i < 15; i++) submit(&p);
    assert(SDL_GetAtomicInt(&audible_blocks) > 0);
    puts("lifecycle pause respected, nonzero postmix after resume");

    // No lifecycle pause: the mixer must recover without a manual resume.
    assert(SDL_PauseAudioStreamDevice(p.stream));
    watch_mix(&p);
    for (int i = 0; i < 20; i++) assert(submit(&p) <= 5120);
    printf("unexpected pause: paused=%d nonzero postmix blocks=%d\n",
           SDL_AudioStreamDevicePaused(p.stream), SDL_GetAtomicInt(&audible_blocks));
    assert(!SDL_AudioStreamDevicePaused(p.stream) && SDL_GetAtomicInt(&audible_blocks) > 0);
    SDL_DestroyAudioStream(p.stream);

    // Simulate a disconnected sink with a real SDL stream and no reader.
    p.stream = SDL_CreateAudioStream(&spec, &spec);
    assert(p.stream);
    for (int i = 0; i < 160 && !SDL_GetAudioStreamDevice(p.stream); i++)
        assert(submit(&p) <= 5120);
    assert(SDL_GetAudioStreamDevice(p.stream));
    watch_mix(&p);
    reset_audio_stats(&p, 0);
    start = audio_now_ns();
    int remaining = 0;
    for (int i = 0; i < 550; i++) {
        remaining = submit(&p);
        assert(remaining >= 0 && remaining <= 5120 && !p.stat_dropped);
    }
    rate = (550 * 1024 - remaining) * 1e6 / (audio_now_ns() - start);
    printf("recovered SDL pull %.1f kHz over 550 writes\n", rate);
    assert(rate > 40 && rate < 56);
    printf("recovered nonzero postmix blocks=%d\n", SDL_GetAtomicInt(&audible_blocks));
    assert(SDL_GetAtomicInt(&audible_blocks) > 100);
    g_active_pcm = NULL;
    SDL_DestroyAudioStream(p.stream);
    SDL_Quit();
    return 0;
}
