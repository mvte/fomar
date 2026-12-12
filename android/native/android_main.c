/*
 * android_main.c - SDL3 Android ARM64 entry point for Fields of Mistria Clean-Room Runtime.
 *
 * SDLActivity runs SDL_main on SDLThread with arguments from MistriaActivity.getArguments():
 *   argv[1] = game directory (FieldsOfMistria, assets.zip, Maybe.toml, libfmod*.so.14)
 *   argv[2] = writable user directory (jit_cache, runtime.log)
 *   argv[3] = accessible home/save directory (Android/media/<pkg> or userDir fallback)
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ol.h"
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <android/fdsan.h>
#include <android/log.h>
#include <jni.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/system_properties.h>
#include <unistd.h>

static void mkdir_p(const char *path)
{
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0775);
            *p = '/';
        }
    }
    mkdir(tmp, 0775);
}

JNIEXPORT void JNICALL
Java_ch_plum_fieldsofmistria_MistriaActivity_nativeSetAudioPaused(
    JNIEnv *env, jclass cls, jboolean paused)
{
    (void)env; (void)cls;
    fom_audio_set_paused(paused ? 1 : 0);
}

/* ---- JNI input bridge called from MistriaActivity touch overlay ---- */
JNIEXPORT void JNICALL
Java_ch_plum_fieldsofmistria_MistriaActivity_nativeInjectKey(
    JNIEnv *env, jclass cls, jint scancode, jboolean down)
{
    (void)env; (void)cls;
    SDL_Keycode kc = SDL_GetKeyFromScancode((SDL_Scancode)scancode, SDL_KMOD_NONE, false);
    fom_inject_key((int)scancode, (int)kc, down ? 1 : 0);
}

JNIEXPORT void JNICALL
Java_ch_plum_fieldsofmistria_MistriaActivity_nativeInjectWheel(
    JNIEnv *env, jclass cls, jint delta)
{
    (void)env; (void)cls;
    fom_inject_wheel((int)delta);
}

JNIEXPORT void JNICALL
Java_ch_plum_fieldsofmistria_MistriaActivity_nativeInjectGamepadButton(
    JNIEnv *env, jclass cls, jint button, jboolean down)
{
    (void)env; (void)cls;
    fom_inject_gamepad_button((int)button, down ? 1 : 0);
}

JNIEXPORT void JNICALL
Java_ch_plum_fieldsofmistria_MistriaActivity_nativeInjectGamepadAxis(
    JNIEnv *env, jclass cls, jint axis, jshort value)
{
    (void)env; (void)cls;
    fom_inject_gamepad_axis((int)axis, (int16_t)value);
}

static void env_from_property(void)
{
    char v[PROP_VALUE_MAX] = "";
    __system_property_get("debug.fieldsofmistria.env", v);
    if (!v[0]) return;
    char *save = NULL;
    for (char *t = strtok_r(v, ";", &save); t; t = strtok_r(NULL, ";", &save)) {
        char *eq = strchr(t, '=');
        if (!eq) continue;
        *eq = 0;
        setenv(t, eq + 1, 1);
        __android_log_print(ANDROID_LOG_INFO, "fieldsofmistria", "env %s=%s", t, eq + 1);
    }
}

typedef struct {
    int argc;
    char *argv[16];
    char exe_path[1280];
    int rc;
} game_launch_t;

static void *game_thread(void *vp)
{
    game_launch_t *gl = (game_launch_t *)vp;
    if (ol_load_fom_modules(ol_gamedir) != 0) {
        ol_log("[android] failed to load Fields of Mistria ELF64 modules from %s", ol_gamedir);
        gl->rc = 2;
        return NULL;
    }
    gl->rc = ol_run(gl->argc, gl->argv);
    return NULL;
}

__attribute__((visibility("default"))) int SDL_main(int argc, char *argv[])
{
    android_fdsan_set_error_level(ANDROID_FDSAN_ERROR_LEVEL_DISABLED);
    env_from_property();

    snprintf(ol_gamedir, sizeof ol_gamedir, "%s",
             argc > 1 ? argv[1] : "/sdcard/Android/data/ch.plum.fieldsofmistria/files/game");
    snprintf(ol_userdir, sizeof ol_userdir, "%s",
             argc > 2 ? argv[2] : "/sdcard/Android/data/ch.plum.fieldsofmistria/files/user");
    const char *home_dir = (argc > 3 && argv[3][0]) ? argv[3] : ol_userdir;

    mkdir_p(ol_userdir);
    mkdir_p(home_dir);

    char logp[1200];
    snprintf(logp, sizeof logp, "%s/runtime.log", ol_userdir);
    unlink(logp);
    setenv("OL_LOGFILE", logp, 0);

    char xdg_data[1200], xdg_cfg[1200], xdg_cache[1200];
    snprintf(xdg_data, sizeof xdg_data, "%s/data", home_dir);
    snprintf(xdg_cfg, sizeof xdg_cfg, "%s/config", home_dir);
    snprintf(xdg_cache, sizeof xdg_cache, "%s/cache", ol_userdir);
    mkdir_p(xdg_data);
    mkdir_p(xdg_cfg);
    mkdir_p(xdg_cache);

    /* Fields of Mistria stores saves/settings in $HOME/FieldsOfMistria/ */
    setenv("HOME", home_dir, 1);
    setenv("XDG_DATA_HOME", xdg_data, 1);
    setenv("XDG_CONFIG_HOME", xdg_cfg, 1);
    setenv("XDG_CACHE_HOME", xdg_cache, 1);

    if (getenv("OL_TRACE")) ol_trace = atoi(getenv("OL_TRACE"));
    ol_gles_mode = 1;

    /* Prevent duplicate SDL3 synthetic mouse events; our sdl3_bridge.c translates
       single-finger open-area taps cleanly into mouse hover + click once. */
    SDL_SetHint(SDL_HINT_TOUCH_MOUSE_EVENTS, "0");
    SDL_SetHint(SDL_HINT_MOUSE_TOUCH_EVENTS, "0");
    SDL_SetHint(SDL_HINT_ORIENTATIONS, "LandscapeLeft LandscapeRight");

    if (chdir(ol_gamedir) != 0) {
        ol_log("[android] warning: chdir(%s) failed", ol_gamedir);
    }

    ol_log("=== Fields of Mistria Android ARM64 Clean-Room Runtime ===");
    ol_log("[android] game=%s user=%s home=%s", ol_gamedir, ol_userdir, home_dir);

    ol_register_libc();
    ol_register_sdl3();
    ol_register_gl();
    ol_register_fmod_steam();

    static game_launch_t gl;
    memset(&gl, 0, sizeof gl);
    snprintf(gl.exe_path, sizeof gl.exe_path, "%s/FieldsOfMistria", ol_gamedir);
    gl.argv[gl.argc++] = gl.exe_path;
    gl.argv[gl.argc] = NULL;

    /* Dedicated pthread with 16 MiB host stack for Cranelift ARM64 JIT compilation. */
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 16u << 20);
    pthread_t th;
    if (pthread_create(&th, &at, game_thread, &gl) != 0) {
        ol_log("[android] pthread_create failed");
        return 1;
    }
    pthread_attr_destroy(&at);
    pthread_join(th, NULL);

    ol_log("[android] game exited rc=%d", gl.rc);
    _exit(gl.rc);
    return gl.rc;
}
