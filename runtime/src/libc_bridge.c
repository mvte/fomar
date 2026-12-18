/*
 * libc_bridge.c - Clean-room Linux x86-64 glibc/libm/pthread/Rust-std/socket/POSIX
 * bridge for Fields of Mistria (works on Linux x86-64 host and Android ARM64 Bionic).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ol.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <locale.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <pwd.h>
#include <sched.h>
#include <semaphore.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <wchar.h>
#include <wctype.h>

extern char **environ;

/* From fmt_sysv.c */
extern void ol_imp_printf(SeCpu *c);
extern void ol_imp_printf_chk(SeCpu *c);
extern void ol_imp_fprintf(SeCpu *c);
extern void ol_imp_sprintf(SeCpu *c);
extern void ol_imp_snprintf(SeCpu *c);
extern void ol_imp_vsprintf(SeCpu *c);
extern void ol_imp_vsnprintf(SeCpu *c);
extern void ol_imp_vswprintf(SeCpu *c);
extern void ol_imp_sscanf(SeCpu *c);
extern void ol_imp_swscanf(SeCpu *c);

/* ---- CRT startup & C++ / Rust ABI ---- */
typedef struct { uint64_t fn, arg, dso; } atexit_ent_t;
static atexit_ent_t g_atexit[2048];
static int g_natexit;
static pthread_mutex_t g_atexit_mu = PTHREAD_MUTEX_INITIALIZER;

static void imp_cxa_atexit(SeCpu *c)
{
    pthread_mutex_lock(&g_atexit_mu);
    if (g_natexit < 2048) {
        g_atexit[g_natexit].fn = A(0);
        g_atexit[g_natexit].arg = A(1);
        g_atexit[g_natexit].dso = A(2);
        g_natexit++;
    }
    pthread_mutex_unlock(&g_atexit_mu);
    RET(0);
}

static void imp_cxa_finalize(SeCpu *c) { (void)c; RETV(); }

typedef struct { uint64_t fn, obj; } tls_atexit_t;
static __thread tls_atexit_t t_tls_atexit[128];
static __thread int t_ntls_atexit;

static void run_thread_atexit(SeCpu *c)
{
    while (t_ntls_atexit > 0) {
        t_ntls_atexit--;
        uint64_t fn = t_tls_atexit[t_ntls_atexit].fn;
        uint64_t obj = t_tls_atexit[t_ntls_atexit].obj;
        if (fn) ol_call(c, fn, 1, obj);
    }
}

static void imp_cxa_thread_atexit_impl(SeCpu *c)
{
    if (t_ntls_atexit < 128) {
        t_tls_atexit[t_ntls_atexit].fn = A(0);
        t_tls_atexit[t_ntls_atexit].obj = A(1);
        t_ntls_atexit++;
    }
    RET(0);
}

static void imp_tls_get_addr(SeCpu *c)
{
    const uint64_t *ti = (const uint64_t *)AP(0);
    if (!ti) RET(0);
    void *p = ol_tls_get_addr_impl(ti[0], ti[1]);
    RET((uint64_t)(uintptr_t)p);
}

static void imp_libc_start_main(SeCpu *c)
{
    /* __libc_start_main(main, argc, ubp_av, init, fini, rtld_fini, stack_end) */
    uint64_t main_va = A(0);
    int argc = AI(1);
    uint64_t argv_va = A(2);
    uint64_t init_va = A(3);
    static char *empty_env[1] = { NULL };
    uint64_t envp_va = environ ? (uint64_t)(uintptr_t)environ : (uint64_t)(uintptr_t)empty_env;

    if (init_va) {
        ol_log("[crt] running __libc_csu_init at %#llx", (unsigned long long)init_va);
        ol_call(c, init_va, 3, (uint64_t)argc, argv_va, envp_va);
    } else {
        ol_run_exe_inits(c, argc, argv_va, envp_va);
    }
    ol_log("[crt] calling main at %#llx (argc=%d)", (unsigned long long)main_va, argc);
    uint64_t rc = ol_call(c, main_va, 3, (uint64_t)argc, argv_va, envp_va);
    ol_log("[crt] main returned %d", (int)rc);
    _exit((int)rc);
}

static pthread_mutex_t g_guard_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_guard_cv = PTHREAD_COND_INITIALIZER;
static void imp_cxa_guard_acquire(SeCpu *c)
{
    uint8_t *g = (uint8_t *)AP(0);
    if (!g) RET(0);
    if (__atomic_load_n(g, __ATOMIC_ACQUIRE) != 0) RET(0);
    pthread_mutex_lock(&g_guard_mu);
    while (g[0] == 0 && g[1] != 0) {
        pthread_cond_wait(&g_guard_cv, &g_guard_mu);
    }
    int do_init = 0;
    if (g[0] == 0) {
        g[1] = 1;
        do_init = 1;
    }
    pthread_mutex_unlock(&g_guard_mu);
    RET(do_init);
}
static void imp_cxa_guard_release(SeCpu *c)
{
    uint8_t *g = (uint8_t *)AP(0);
    pthread_mutex_lock(&g_guard_mu);
    if (g) { __atomic_store_n(g, 1, __ATOMIC_RELEASE); g[1] = 0; }
    pthread_cond_broadcast(&g_guard_cv);
    pthread_mutex_unlock(&g_guard_mu);
    RETV();
}
static void imp_cxa_guard_abort(SeCpu *c)
{
    uint8_t *g = (uint8_t *)AP(0);
    pthread_mutex_lock(&g_guard_mu);
    if (g) g[1] = 0;
    pthread_cond_broadcast(&g_guard_cv);
    pthread_mutex_unlock(&g_guard_mu);
    RETV();
}
static void imp_cxa_pure_virtual(SeCpu *c) { ol_fatal(c, "pure virtual method called"); }
static void imp_cxa_begin_catch(SeCpu *c)  { RET(A(0)); }
static void imp_cxa_end_catch(SeCpu *c)    { RETV(); }
static void imp_cxa_call_unexpected(SeCpu *c) { ol_fatal(c, "__cxa_call_unexpected"); }
static void imp_gxx_personality(SeCpu *c)  { RET(0); }

/* libgcc_s / Rust _Unwind_* stubs */
static void imp_unwind_resume(SeCpu *c)    { ol_fatal(c, "guest Rust/C++ panic (_Unwind_Resume)"); }
static void imp_unwind_backtrace(SeCpu *c) { (void)c; RET(5); /* _URC_END_OF_STACK */ }
static void imp_unwind_ret0(SeCpu *c)      { (void)c; RET(0); }
static void imp_unwind_getipinfo(SeCpu *c) { if (AP(1)) *(int *)AP(1) = 0; RET(0); }
static void imp_unwind_void(SeCpu *c)      { (void)c; RETV(); }

/* ZSTD optional trace hooks */
static void imp_zstd_trace_begin(SeCpu *c) { (void)c; RET(0); }
static void imp_zstd_trace_end(SeCpu *c)   { (void)c; RETV(); }

/* dl_iterate_phdr / dladdr */
static void imp_dl_iterate_phdr(SeCpu *c)
{
    int r = ol_dl_iterate_phdr_guest(c, A(0), A(1));
    RET((int64_t)r);
}
static void imp_dladdr(SeCpu *c)
{
    void *out = AP(1);
    if (out) memset(out, 0, 32);
    RET(0);
}

/* ---- Memory & C++ new/delete ---- */
static void imp_malloc(SeCpu *c)  { RET((uint64_t)(uintptr_t)malloc((size_t)A(0))); }
static void imp_calloc(SeCpu *c)  { RET((uint64_t)(uintptr_t)calloc((size_t)A(0), (size_t)A(1))); }
static void imp_realloc(SeCpu *c) { RET((uint64_t)(uintptr_t)realloc(AP(0), (size_t)A(1))); }
static void imp_free(SeCpu *c)    { free(AP(0)); RETV(); }
static void imp_new(SeCpu *c)     { size_t n = (size_t)A(0); RET((uint64_t)(uintptr_t)malloc(n ? n : 1)); }
static void imp_delete(SeCpu *c)  { free(AP(0)); RETV(); }
static void imp_posix_memalign(SeCpu *c)
{
    void *ptr = NULL;
    int r = posix_memalign(&ptr, (size_t)A(1), (size_t)A(2));
    if (r == 0 && AP(0)) *(void **)AP(0) = ptr;
    RET((int64_t)r);
}

static void imp_memcpy(SeCpu *c)  { RET((uint64_t)(uintptr_t)memcpy(AP(0), AP(1), (size_t)A(2))); }
static void imp_memmove(SeCpu *c) { RET((uint64_t)(uintptr_t)memmove(AP(0), AP(1), (size_t)A(2))); }
static void imp_memset(SeCpu *c)  { RET((uint64_t)(uintptr_t)memset(AP(0), AI(1), (size_t)A(2))); }
static void imp_memcmp(SeCpu *c)  { RET((int64_t)memcmp(AP(0), AP(1), (size_t)A(2))); }
static void imp_bcmp(SeCpu *c)    { RET((int64_t)memcmp(AP(0), AP(1), (size_t)A(2))); }
static void imp_memchr(SeCpu *c)  { RET((uint64_t)(uintptr_t)memchr(AP(0), AI(1), (size_t)A(2))); }
static void imp_memcpy_chk(SeCpu *c) { RET((uint64_t)(uintptr_t)memcpy(AP(0), AP(1), (size_t)A(2))); }

static void imp_mmap64(SeCpu *c)
{
    void *addr = AP(0);
    size_t len = (size_t)A(1);
    int prot = AI(2), flags = AI(3), fd = AI(4);
    off_t off = (off_t)AL(5);
    void *r = mmap(addr, len, prot, flags, fd, off);
    RET((uint64_t)(uintptr_t)r);
}
static void imp_mprotect(SeCpu *c) { RET((int64_t)mprotect(AP(0), (size_t)A(1), AI(2))); }
static void imp_munmap(SeCpu *c)   { RET((int64_t)munmap(AP(0), (size_t)A(1))); }

/* ---- Strings ---- */
static void imp_strlen(SeCpu *c)      { RET(strlen(AS(0))); }
static void imp_strcmp(SeCpu *c)      { RET((int64_t)strcmp(AS(0), AS(1))); }
static void imp_strncmp(SeCpu *c)     { RET((int64_t)strncmp(AS(0), AS(1), (size_t)A(2))); }
static void imp_strcasecmp(SeCpu *c)  { RET((int64_t)strcasecmp(AS(0), AS(1))); }
static void imp_strncasecmp(SeCpu *c) { RET((int64_t)strncasecmp(AS(0), AS(1), (size_t)A(2))); }
static void imp_strcpy(SeCpu *c)      { RET((uint64_t)(uintptr_t)strcpy((char *)AP(0), AS(1))); }
static void imp_strncpy(SeCpu *c)     { RET((uint64_t)(uintptr_t)strncpy((char *)AP(0), AS(1), (size_t)A(2))); }
static void imp_strncpy_chk(SeCpu *c) { RET((uint64_t)(uintptr_t)strncpy((char *)AP(0), AS(1), (size_t)A(2))); }
static void imp_strcat(SeCpu *c)      { RET((uint64_t)(uintptr_t)strcat((char *)AP(0), AS(1))); }
static void imp_strncat(SeCpu *c)     { RET((uint64_t)(uintptr_t)strncat((char *)AP(0), AS(1), (size_t)A(2))); }
static void imp_strchr(SeCpu *c)      { RET((uint64_t)(uintptr_t)strchr(AS(0), AI(1))); }
static void imp_strrchr(SeCpu *c)     { RET((uint64_t)(uintptr_t)strrchr(AS(0), AI(1))); }
static void imp_strstr(SeCpu *c)      { RET((uint64_t)(uintptr_t)strstr(AS(0), AS(1))); }
static void imp_strspn(SeCpu *c)      { RET(strspn(AS(0), AS(1))); }
static void imp_strcspn(SeCpu *c)     { RET(strcspn(AS(0), AS(1))); }
static void imp_strdup(SeCpu *c)      { RET((uint64_t)(uintptr_t)strdup(AS(0))); }
static void imp_strerror(SeCpu *c)    { RET((uint64_t)(uintptr_t)strerror(AI(0))); }
static void imp_xpg_strerror_r(SeCpu *c)
{
    int err = AI(0);
    char *buf = (char *)AP(1);
    size_t sz = (size_t)A(2);
    const char *msg = strerror(err);
    if (!buf || sz == 0) RET(ERANGE);
    snprintf(buf, sz, "%s", msg ? msg : "unknown error");
    RET(0);
}
static void imp_strtol(SeCpu *c)      { RET((uint64_t)strtol(AS(0), (char **)AP(1), AI(2))); }
static void imp_strtoul(SeCpu *c)     { RET((uint64_t)strtoul(AS(0), (char **)AP(1), AI(2))); }
static void imp_strtoull(SeCpu *c)    { RET((uint64_t)strtoull(AS(0), (char **)AP(1), AI(2))); }
static void imp_strtod(SeCpu *c)      { RETD(strtod(AS(0), (char **)AP(1))); }
static void imp_setlocale(SeCpu *c)   { RET((uint64_t)(uintptr_t)setlocale(AI(0), AS(1))); }

/* ---- Math ---- */
static void imp_sin(SeCpu *c)    { RETD(sin(AD(0))); }
static void imp_sinf(SeCpu *c)   { RETF(sinf(AF(0))); }
static void imp_cos(SeCpu *c)    { RETD(cos(AD(0))); }
static void imp_cosf(SeCpu *c)   { RETF(cosf(AF(0))); }
static void imp_tan(SeCpu *c)    { RETD(tan(AD(0))); }
static void imp_tanf(SeCpu *c)   { RETF(tanf(AF(0))); }
static void imp_asin(SeCpu *c)   { RETD(asin(AD(0))); }
static void imp_asinf(SeCpu *c)  { RETF(asinf(AF(0))); }
static void imp_acos(SeCpu *c)   { RETD(acos(AD(0))); }
static void imp_acosf(SeCpu *c)  { RETF(acosf(AF(0))); }
static void imp_atan(SeCpu *c)   { RETD(atan(AD(0))); }
static void imp_atanf(SeCpu *c)  { RETF(atanf(AF(0))); }
static void imp_atan2(SeCpu *c)  { RETD(atan2(AD(0), AD(1))); }
static void imp_atan2f(SeCpu *c) { RETF(atan2f(AF(0), AF(1))); }
static void imp_exp(SeCpu *c)    { RETD(exp(AD(0))); }
static void imp_expf(SeCpu *c)   { RETF(expf(AF(0))); }
static void imp_exp2f(SeCpu *c)  { RETF(exp2f(AF(0))); }
static void imp_log(SeCpu *c)    { RETD(log(AD(0))); }
static void imp_logf(SeCpu *c)   { RETF(logf(AF(0))); }
static void imp_log10(SeCpu *c)  { RETD(log10(AD(0))); }
static void imp_log10f(SeCpu *c) { RETF(log10f(AF(0))); }
static void imp_pow(SeCpu *c)    { RETD(pow(AD(0), AD(1))); }
static void imp_powf(SeCpu *c)   { RETF(powf(AF(0), AF(1))); }
static void imp_sqrt(SeCpu *c)   { RETD(sqrt(AD(0))); }
static void imp_sqrtf(SeCpu *c)  { RETF(sqrtf(AF(0))); }
static void imp_ceilf(SeCpu *c)  { RETF(ceilf(AF(0))); }
static void imp_floor(SeCpu *c)  { RETD(floor(AD(0))); }
static void imp_floorf(SeCpu *c) { RETF(floorf(AF(0))); }
static void imp_roundf(SeCpu *c) { RETF(roundf(AF(0))); }
static void imp_rintf(SeCpu *c)  { RETF(rintf(AF(0))); }
static void imp_fmod(SeCpu *c)   { RETD(fmod(AD(0), AD(1))); }
static void imp_fmodf(SeCpu *c)  { RETF(fmodf(AF(0), AF(1))); }
static void imp_hypotf(SeCpu *c) { RETF(hypotf(AF(0), AF(1))); }
static void imp_ldexp(SeCpu *c)  { RETD(ldexp(AD(0), AI(0))); }
static void imp_ldexpf(SeCpu *c) { RETF(ldexpf(AF(0), AI(0))); }
static void imp_modf(SeCpu *c)   { RETD(modf(AD(0), (double *)AP(0))); }
static void imp_modff(SeCpu *c)  { RETF(modff(AF(0), (float *)AP(0))); }
static void imp_sincos(SeCpu *c) {
    double s = sin(AD(0)), co = cos(AD(0));
    if (AP(0)) *(double *)AP(0) = s;
    if (AP(1)) *(double *)AP(1) = co;
    RETV();
}
static void imp_sincosf(SeCpu *c) {
    float s = sinf(AF(0)), co = cosf(AF(0));
    if (AP(0)) *(float *)AP(0) = s;
    if (AP(1)) *(float *)AP(1) = co;
    RETV();
}

/* ---- Files, stdio, POSIX I/O, stat64 & statx translation ---- */
typedef struct {
    uint64_t st_dev;
    uint64_t st_ino;
    uint64_t st_nlink;
    uint32_t st_mode;
    uint32_t st_uid;
    uint32_t st_gid;
    uint32_t __pad0;
    uint64_t st_rdev;
    int64_t  st_size;
    int64_t  st_blksize;
    int64_t  st_blocks;
    int64_t  st_atim_sec, st_atim_nsec;
    int64_t  st_mtim_sec, st_mtim_nsec;
    int64_t  st_ctim_sec, st_ctim_nsec;
    int64_t  __reserved[3];
} glibc_stat64_t;
_Static_assert(sizeof(glibc_stat64_t) == 144, "glibc x86-64 struct stat must be 144 bytes");

typedef struct {
    int64_t  tv_sec;
    uint32_t tv_nsec;
    int32_t  __reserved;
} glibc_statx_ts_t;

typedef struct {
    uint32_t stx_mask;
    uint32_t stx_blksize;
    uint64_t stx_attributes;
    uint32_t stx_nlink;
    uint32_t stx_uid;
    uint32_t stx_gid;
    uint16_t stx_mode;
    uint16_t __spare0[1];
    uint64_t stx_ino;
    uint64_t stx_size;
    uint64_t stx_blocks;
    uint64_t stx_attributes_mask;
    glibc_statx_ts_t stx_atime;
    glibc_statx_ts_t stx_btime;
    glibc_statx_ts_t stx_ctime;
    glibc_statx_ts_t stx_mtime;
    uint32_t stx_rdev_major;
    uint32_t stx_rdev_minor;
    uint32_t stx_dev_major;
    uint32_t stx_dev_minor;
    uint64_t stx_mnt_id;
    uint32_t stx_dio_mem_align;
    uint32_t stx_dio_offset_align;
    uint64_t __spare3[12];
} glibc_statx_t;
_Static_assert(sizeof(glibc_statx_t) == 256, "Linux struct statx must be 256 bytes");

static void copy_stat_to_glibc(glibc_stat64_t *dst, const struct stat *src)
{
    memset(dst, 0, sizeof *dst);
    dst->st_dev = (uint64_t)src->st_dev;
    dst->st_ino = (uint64_t)src->st_ino;
    dst->st_nlink = (uint64_t)src->st_nlink;
    dst->st_mode = (uint32_t)src->st_mode;
    dst->st_uid = (uint32_t)src->st_uid;
    dst->st_gid = (uint32_t)src->st_gid;
    dst->st_rdev = (uint64_t)src->st_rdev;
    dst->st_size = (int64_t)src->st_size;
    dst->st_blksize = (int64_t)src->st_blksize;
    dst->st_blocks = (int64_t)src->st_blocks;
    dst->st_atim_sec  = (int64_t)src->st_atim.tv_sec;
    dst->st_atim_nsec = (int64_t)src->st_atim.tv_nsec;
    dst->st_mtim_sec  = (int64_t)src->st_mtim.tv_sec;
    dst->st_mtim_nsec = (int64_t)src->st_mtim.tv_nsec;
    dst->st_ctim_sec  = (int64_t)src->st_ctim.tv_sec;
    dst->st_ctim_nsec = (int64_t)src->st_ctim.tv_nsec;
}

static int do_statx_compat(int dirfd_v, const char *path, int flags, unsigned mask, glibc_statx_t *out)
{
    (void)mask;
    if (!out) { errno = EFAULT; return -1; }
    struct stat st;
    int r;
    if ((flags & 0x1000 /* AT_EMPTY_PATH */) && (!path || !path[0])) {
        r = fstat(dirfd_v, &st);
    } else {
        int f = (flags & 0x100) ? AT_SYMLINK_NOFOLLOW : 0;
        r = fstatat(dirfd_v, path ? path : "", &st, f);
    }
    if (r != 0) return -1;
    memset(out, 0, sizeof *out);
    out->stx_mask = 0x7ffu; /* STATX_BASIC_STATS */
    out->stx_blksize = (uint32_t)st.st_blksize;
    out->stx_nlink = (uint32_t)st.st_nlink;
    out->stx_uid = (uint32_t)st.st_uid;
    out->stx_gid = (uint32_t)st.st_gid;
    out->stx_mode = (uint16_t)st.st_mode;
    out->stx_ino = (uint64_t)st.st_ino;
    out->stx_size = (uint64_t)st.st_size;
    out->stx_blocks = (uint64_t)st.st_blocks;
    out->stx_atime.tv_sec = (int64_t)st.st_atim.tv_sec;
    out->stx_atime.tv_nsec = (uint32_t)st.st_atim.tv_nsec;
    out->stx_ctime.tv_sec = (int64_t)st.st_ctim.tv_sec;
    out->stx_ctime.tv_nsec = (uint32_t)st.st_ctim.tv_nsec;
    out->stx_mtime.tv_sec = (int64_t)st.st_mtim.tv_sec;
    out->stx_mtime.tv_nsec = (uint32_t)st.st_mtim.tv_nsec;
    out->stx_btime = out->stx_mtime;
    return 0;
}

static int translate_open_flags(int x86_flags)
{
    int f = x86_flags & 3;
    if (x86_flags & 0100)      f |= O_CREAT;
    if (x86_flags & 0200)      f |= O_EXCL;
    if (x86_flags & 0400)      f |= O_NOCTTY;
    if (x86_flags & 01000)     f |= O_TRUNC;
    if (x86_flags & 02000)     f |= O_APPEND;
    if (x86_flags & 04000)     f |= O_NONBLOCK;
    if (x86_flags & 0200000)   f |= O_DIRECTORY;
    if (x86_flags & 0400000)   f |= O_NOFOLLOW;
    if (x86_flags & 02000000)  f |= O_CLOEXEC;
    return f;
}

// The Linux loader probes both Maybe.toml and maybe.toml and rejects
// multiple matches. Android emulated storage aliases the two names.
// The importer always installs the canonical mixed-case file.
static int config_alias(const char *path)
{
#ifdef __ANDROID__
    if (path) {
        const char *base = strrchr(path, '/');
        if (!strcmp(base ? base + 1 : path, "maybe.toml")) {
            errno = ENOENT;
            return 1;
        }
    }
#else
    (void)path;
#endif
    return 0;
}

static void imp_stat64(SeCpu *c)
{
    if (config_alias(AS(0))) RET((int64_t)-1);

    struct stat st;
    int r = stat(AS(0), &st);
    if (r == 0 && AP(1)) copy_stat_to_glibc((glibc_stat64_t *)AP(1), &st);
    RET((int64_t)r);
}
static void imp_lstat64(SeCpu *c)
{
    if (config_alias(AS(0))) RET((int64_t)-1);

    struct stat st;
    int r = lstat(AS(0), &st);
    if (r == 0 && AP(1)) copy_stat_to_glibc((glibc_stat64_t *)AP(1), &st);
    RET((int64_t)r);
}
static void imp_fstat64(SeCpu *c)
{
    struct stat st;
    int r = fstat(AI(0), &st);
    if (r == 0 && AP(1)) copy_stat_to_glibc((glibc_stat64_t *)AP(1), &st);
    RET((int64_t)r);
}
static void imp_fstatat64(SeCpu *c)
{
    if (config_alias(AS(1))) RET((int64_t)-1);

    struct stat st;
    int r = fstatat(AI(0), AS(1), &st, AI(3));
    if (r == 0 && AP(2)) copy_stat_to_glibc((glibc_stat64_t *)AP(2), &st);
    RET((int64_t)r);
}
static void imp_statx(SeCpu *c)
{
    if (config_alias(AS(1))) RET((int64_t)-1);

    RET((int64_t)do_statx_compat(AI(0), AS(1), AI(2), AU(3), (glibc_statx_t *)AP(4)));
}
static void imp_xstat(SeCpu *c)
{
    if (config_alias(AS(1))) RET((int64_t)-1);

    struct stat st;
    int r = stat(AS(1), &st);
    if (r == 0 && AP(2)) copy_stat_to_glibc((glibc_stat64_t *)AP(2), &st);
    RET((int64_t)r);
}
static void imp_fxstat(SeCpu *c)
{
    struct stat st;
    int r = fstat(AI(1), &st);
    if (r == 0 && AP(2)) copy_stat_to_glibc((glibc_stat64_t *)AP(2), &st);
    RET((int64_t)r);
}

static void imp_fopen(SeCpu *c)   { RET((uint64_t)(uintptr_t)fopen(AS(0), AS(1))); }
static void imp_fclose(SeCpu *c)  { RET((int64_t)fclose((FILE *)AP(0))); }
static void imp_fread(SeCpu *c)   { RET(fread(AP(0), (size_t)A(1), (size_t)A(2), (FILE *)AP(3))); }
static void imp_fwrite(SeCpu *c)  { RET(fwrite(AP(0), (size_t)A(1), (size_t)A(2), (FILE *)AP(3))); }
static void imp_fseek(SeCpu *c)   { RET((int64_t)fseek((FILE *)AP(0), (long)AL(1), AI(2))); }
static void imp_fseeko64(SeCpu *c){ RET((int64_t)fseeko((FILE *)AP(0), (off_t)AL(1), AI(2))); }
static void imp_ftell(SeCpu *c)   { RET((int64_t)ftell((FILE *)AP(0))); }
static void imp_ftello64(SeCpu *c){ RET((int64_t)ftello((FILE *)AP(0))); }
static void imp_feof(SeCpu *c)    { RET((int64_t)feof((FILE *)AP(0))); }
static void imp_fgets(SeCpu *c)   { RET((uint64_t)(uintptr_t)fgets((char *)AP(0), AI(1), (FILE *)AP(2))); }
static void imp_fputc(SeCpu *c)   { RET((int64_t)fputc(AI(0), (FILE *)AP(1))); }
static void imp_fputs(SeCpu *c)   { RET((int64_t)fputs(AS(0), (FILE *)AP(1))); }
static void imp_fflush(SeCpu *c)  { RET((int64_t)fflush((FILE *)AP(0))); }
static void imp_rewind(SeCpu *c)  { rewind((FILE *)AP(0)); RETV(); }
static void imp_puts(SeCpu *c)    { RET((int64_t)puts(AS(0))); }

static void imp_open(SeCpu *c)
{
    if (config_alias(AS(0))) RET((int64_t)-1);

    int fl = translate_open_flags(AI(1));
    int r = (fl & O_CREAT) ? open(AS(0), fl, (mode_t)AU(2)) : open(AS(0), fl);
    RET((int64_t)r);
}
static void imp_openat64(SeCpu *c)
{
    if (config_alias(AS(1))) RET((int64_t)-1);

    int fl = translate_open_flags(AI(2));
    int r = (fl & O_CREAT) ? openat(AI(0), AS(1), fl, (mode_t)AU(3)) : openat(AI(0), AS(1), fl);
    RET((int64_t)r);
}
static void imp_close(SeCpu *c)   { RET((int64_t)close(AI(0))); }
static void imp_read(SeCpu *c)    { RET((int64_t)read(AI(0), AP(1), (size_t)A(2))); }
static void imp_write(SeCpu *c)
{
    if (AI(0) == 2 && A(2)) ol_log("[guest stderr] %.*s", (int)(A(2) > 2048 ? 2048 : A(2)), AS(1));
    RET((int64_t)write(AI(0), AP(1), (size_t)A(2)));
}
static void imp_writev(SeCpu *c)  { RET((int64_t)writev(AI(0), (const struct iovec *)AP(1), AI(2))); }
static void imp_lseek(SeCpu *c)   { RET((int64_t)lseek(AI(0), (off_t)AL(1), AI(2))); }
static void imp_access(SeCpu *c)  {
    if (config_alias(AS(0))) RET((int64_t)-1);
 RET((int64_t)access(AS(0), AI(1))); }
static void imp_unlink(SeCpu *c)  { RET((int64_t)unlink(AS(0))); }
static void imp_unlinkat(SeCpu *c){ RET((int64_t)unlinkat(AI(0), AS(1), AI(2))); }
static void imp_rename(SeCpu *c)  { RET((int64_t)rename(AS(0), AS(1))); }
static void imp_mkdir(SeCpu *c)   { RET((int64_t)mkdir(AS(0), (mode_t)AU(1))); }
static void imp_rmdir(SeCpu *c)   { RET((int64_t)rmdir(AS(0))); }
static void imp_chdir(SeCpu *c)   { RET((int64_t)chdir(AS(0))); }
static void imp_fchmod(SeCpu *c)  { RET((int64_t)fchmod(AI(0), (mode_t)AU(1))); }
static void imp_dup(SeCpu *c)     { RET((int64_t)dup(AI(0))); }
static void imp_dup2(SeCpu *c)    { RET((int64_t)dup2(AI(0), AI(1))); }
static void imp_pipe2(SeCpu *c)   { RET((int64_t)pipe2((int *)AP(0), translate_open_flags(AI(1)))); }
static void imp_isatty(SeCpu *c)  { RET((int64_t)isatty(AI(0))); }
static void imp_getcwd(SeCpu *c)  { RET((uint64_t)(uintptr_t)getcwd((char *)AP(0), (size_t)A(1))); }
static void imp_realpath(SeCpu *c){ RET((uint64_t)(uintptr_t)realpath(AS(0), (char *)AP(1))); }

static void imp_readlink(SeCpu *c)
{
    const char *p = AS(0);
    char *buf = (char *)AP(1);
    size_t sz = (size_t)A(2);
    /* Crucial for Rust std::env::current_exe(): point /proc/self/exe to <ol_gamedir>/FieldsOfMistria */
    if (p && (!strcmp(p, "/proc/self/exe") || !strcmp(p, "/proc/thread-self/exe")) && ol_gamedir[0]) {
        char exe[1280];
        snprintf(exe, sizeof exe, "%s/FieldsOfMistria", ol_gamedir);
        size_t len = strlen(exe);
        if (len > sz) len = sz;
        if (buf && len > 0) memcpy(buf, exe, len);
        RET((int64_t)len);
    }
    RET((int64_t)readlink(p, buf, sz));
}

static void imp_copy_file_range(SeCpu *c)
{
    int fd_in = AI(0), fd_out = AI(2);
    int64_t *off_in = (int64_t *)AP(1);
    int64_t *off_out = (int64_t *)AP(3);
    size_t len = (size_t)A(4);
    uint8_t buf[16384];
    size_t chunk = len < sizeof(buf) ? len : sizeof(buf);
    ssize_t r = off_in ? pread(fd_in, buf, chunk, (off_t)*off_in) : read(fd_in, buf, chunk);
    if (r <= 0) RET((int64_t)r);
    ssize_t w = off_out ? pwrite(fd_out, buf, (size_t)r, (off_t)*off_out) : write(fd_out, buf, (size_t)r);
    if (w > 0) {
        if (off_in) *off_in += w;
        if (off_out) *off_out += w;
    }
    RET((int64_t)w);
}

static void imp_sendfile64(SeCpu *c)
{
    int out_fd = AI(0), in_fd = AI(1);
    int64_t *off = (int64_t *)AP(2);
    size_t cnt = (size_t)A(3);
    uint8_t buf[16384];
    size_t chunk = cnt < sizeof(buf) ? cnt : sizeof(buf);
    ssize_t r = off ? pread(in_fd, buf, chunk, (off_t)*off) : read(in_fd, buf, chunk);
    if (r <= 0) RET((int64_t)r);
    ssize_t w = write(out_fd, buf, (size_t)r);
    if (w > 0 && off) *off += w;
    RET((int64_t)w);
}

static void imp_splice(SeCpu *c) { (void)c; errno = EINVAL; RET(-1); }

static void imp_opendir(SeCpu *c)   { RET((uint64_t)(uintptr_t)opendir(AS(0))); }
static void imp_fdopendir(SeCpu *c) { RET((uint64_t)(uintptr_t)fdopendir(AI(0))); }
static void imp_dirfd(SeCpu *c)     { RET((int64_t)dirfd((DIR *)AP(0))); }
static void imp_closedir(SeCpu *c)  { RET((int64_t)closedir((DIR *)AP(0))); }

typedef struct {
    uint64_t d_ino;
    int64_t  d_off;
    uint16_t d_reclen;
    uint8_t  d_type;
    char     d_name[256];
} glibc_dirent_t;

static __thread glibc_dirent_t t_dirent;
static void imp_readdir(SeCpu *c)
{
    struct dirent *d = readdir((DIR *)AP(0));
    if (!d) RET(0);
    memset(&t_dirent, 0, sizeof t_dirent);
    t_dirent.d_ino = (uint64_t)d->d_ino;
    t_dirent.d_off = (int64_t)d->d_off;
    t_dirent.d_reclen = (uint16_t)sizeof(t_dirent);
    t_dirent.d_type = d->d_type;
    strncpy(t_dirent.d_name, d->d_name, sizeof(t_dirent.d_name) - 1);
    RET((uint64_t)(uintptr_t)&t_dirent);
}

static void imp_fcntl(SeCpu *c)
{
    int fd = AI(0), cmd = AI(1);
    long arg = (long)AL(2);
    if (cmd == F_SETFL) arg = translate_open_flags((int)arg);
    RET((int64_t)fcntl(fd, cmd, arg));
}
static void imp_ioctl(SeCpu *c) { RET((int64_t)ioctl(AI(0), (unsigned long)A(1), AP(2))); }
static void imp_poll(SeCpu *c)  { RET((int64_t)poll((struct pollfd *)AP(0), (nfds_t)A(1), AI(2))); }

/* ---- Time, random, env, process & sys ---- */
static void imp_clock_gettime(SeCpu *c)   { RET((int64_t)clock_gettime(AI(0), (struct timespec *)AP(1))); }
static void imp_clock_nanosleep(SeCpu *c) { RET((int64_t)clock_nanosleep(AI(0), AI(1), (const struct timespec *)AP(2), (struct timespec *)AP(3))); }
static void imp_nanosleep(SeCpu *c)       { RET((int64_t)nanosleep((const struct timespec *)AP(0), (struct timespec *)AP(1))); }
static void imp_gettimeofday(SeCpu *c)    { RET((int64_t)gettimeofday((struct timeval *)AP(0), AP(1))); }
static void imp_time(SeCpu *c)            { RET((int64_t)time((time_t *)AP(0))); }
static void imp_sleep(SeCpu *c)           { RET(sleep(AU(0))); }
static void imp_usleep(SeCpu *c)          { RET((int64_t)usleep(AU(0))); }
static void imp_pause(SeCpu *c)           { RET((int64_t)pause()); }

static ssize_t do_getrandom(void *buf, size_t len)
{
    if (!buf || len == 0) return 0;
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        ssize_t r = read(fd, buf, len);
        close(fd);
        if (r > 0) return r;
    }
    uint8_t *p = (uint8_t *)buf;
    for (size_t i = 0; i < len; i++) p[i] = (uint8_t)(rand() & 0xFF);
    return (ssize_t)len;
}
static void imp_getrandom(SeCpu *c) { RET((int64_t)do_getrandom(AP(0), (size_t)A(1))); }

static void imp_getenv(SeCpu *c)
{
    const char *k = AS(0);
    if (k && ol_userdir[0]) {
        if (!strcmp(k, "HOME") || !strcmp(k, "XDG_DATA_HOME") || !strcmp(k, "XDG_CONFIG_HOME")) {
            RET((uint64_t)(uintptr_t)ol_userdir);
        }
    }
    RET((uint64_t)(uintptr_t)getenv(k));
}
static void imp_setenv(SeCpu *c)  { RET((int64_t)setenv(AS(0), AS(1), AI(2))); }
static void imp_getpid(SeCpu *c)  { RET((int64_t)getpid()); }
static void imp_gettid(SeCpu *c)  { RET((int64_t)syscall(SYS_gettid)); }
static void imp_getuid(SeCpu *c)  { RET((uint64_t)getuid()); }
static void imp_geteuid(SeCpu *c) { RET((uint64_t)geteuid()); }

static void imp_getpwuid_r(SeCpu *c)
{
    /* glibc x86-64 struct passwd layout == LP64 host layout */
    uid_t uid = (uid_t)AU(0);
    struct passwd *pwd = (struct passwd *)AP(1);
    char *buf = (char *)AP(2);
    size_t buflen = (size_t)A(3);
    struct passwd **res = (struct passwd **)AP(4);
    if (!pwd || !buf || buflen < 128) {
        if (res) *res = NULL;
        RET(ERANGE);
    }
    const char *home = ol_userdir[0] ? ol_userdir : (getenv("HOME") ? getenv("HOME") : "/tmp");
    size_t pos = 0;
    size_t n1 = (size_t)snprintf(buf + pos, buflen - pos, "player") + 1;
    char *name_p = buf + pos; pos += n1;
    size_t n2 = (size_t)snprintf(buf + pos, buflen - pos, "x") + 1;
    char *pass_p = buf + pos; pos += n2;
    size_t n3 = (size_t)snprintf(buf + pos, buflen - pos, "%s", home) + 1;
    char *dir_p = buf + pos; pos += n3;
    char *sh_p = buf + pos;
    if (pos + 8 < buflen) snprintf(sh_p, buflen - pos, "/bin/sh");
    else sh_p = pass_p;

    memset(pwd, 0, sizeof *pwd);
    pwd->pw_name = name_p;
    pwd->pw_passwd = pass_p;
    pwd->pw_uid = uid;
    pwd->pw_gid = getgid();
    pwd->pw_gecos = name_p;
    pwd->pw_dir = dir_p;
    pwd->pw_shell = sh_p;
    if (res) *res = pwd;
    RET(0);
}

static void imp_uname(SeCpu *c)
{
    /* glibc struct utsname: 6 fields x 65 bytes = 390 bytes (same on x86-64 & ARM64 Linux) */
    struct utsname *u = (struct utsname *)AP(0);
    if (!u) { errno = EFAULT; RET(-1); }
    int r = uname(u);
    if (r == 0) strncpy(u->machine, "x86_64", sizeof(u->machine) - 1);
    RET((int64_t)r);
}

static void imp_getauxval(SeCpu *c)
{
    static uint8_t s_rand[16] = { 0x42,0x19,0x7e,0xa5,0x33,0x91,0x5c,0xd0,0x11,0x88,0xfe,0x27,0x64,0x0b,0x9c,0xe3 };
    unsigned long t = (unsigned long)A(0);
    switch (t) {
    case 6:  RET((uint64_t)sysconf(_SC_PAGESIZE)); /* AT_PAGESZ */
    case 16: RET(0);                                /* AT_HWCAP */
    case 23: RET(0);                                /* AT_SECURE */
    case 25: RET((uint64_t)(uintptr_t)s_rand);      /* AT_RANDOM */
    default: RET(0);
    }
}

static void imp_gnu_get_libc_version(SeCpu *c)
{
    static const char v[] = "2.35";
    RET((uint64_t)(uintptr_t)v);
}

static void imp_errno_location(SeCpu *c) { RET((uint64_t)(uintptr_t)&errno); }
static void imp_abort(SeCpu *c)          { ol_fatal(c, "guest called abort()"); }
static void imp_exit(SeCpu *c)           { ol_log("[exit] guest exit(%d)", AI(0)); _exit(AI(0)); }
static void imp__exit(SeCpu *c)          { ol_log("[exit] guest _exit(%d)", AI(0)); _exit(AI(0)); }

static void imp_sysconf(SeCpu *c)
{
    int name = AI(0);
    switch (name) {
    case 2:  RET(sysconf(_SC_CLK_TCK));
    case 30: RET(sysconf(_SC_PAGESIZE));
    case 83: RET(sysconf(_SC_NPROCESSORS_CONF));
    case 84: RET(sysconf(_SC_NPROCESSORS_ONLN));
    case 85: RET(sysconf(_SC_PHYS_PAGES));
    default: RET(sysconf(name));
    }
}

static void imp_syscall(SeCpu *c)
{
    long num = (long)AL(0);
    switch (num) {
    case 186: /* x86-64 SYS_gettid */
        RET((int64_t)syscall(SYS_gettid));
    case 202: /* x86-64 SYS_futex (args: uaddr, op, val, timeout/val2, uaddr2, val3) */
        RET((int64_t)syscall(SYS_futex, AP(1), AI(2), AI(3), AP(4), AP(5), AI(6)));
    case 217: /* x86-64 SYS_getdents64 */
        /* Linux arm64 and x86-64 share the linux_dirent64 wire layout. */
        RET((int64_t)syscall(SYS_getdents64, AI(1), AP(2), AU(3)));
    case 318: /* x86-64 SYS_getrandom */
        RET((int64_t)do_getrandom(AP(1), (size_t)A(2)));
    case 332: /* x86-64 SYS_statx */
        RET((int64_t)do_statx_compat(AI(1), AS(2), AI(3), AU(4), (glibc_statx_t *)AP(5)));
    case 24:  /* x86-64 SYS_sched_yield */
        RET((int64_t)sched_yield());
    case 35:  /* x86-64 SYS_nanosleep */
        RET((int64_t)nanosleep((const struct timespec *)AP(1), (struct timespec *)AP(2)));
    case 39:  /* x86-64 SYS_getpid */
        RET((int64_t)getpid());
    case 228: /* x86-64 SYS_clock_gettime */
        RET((int64_t)clock_gettime(AI(1), (struct timespec *)AP(2)));
    case 230: /* x86-64 SYS_clock_nanosleep */
        RET((int64_t)clock_nanosleep(AI(1), AI(2), (const struct timespec *)AP(3), (struct timespec *)AP(4)));
    default:
        if (num != 434 && num != 435 && num != 324) { /* quiet on pidfd/clone3/membarrier probes */
            ol_log("[sys] unhandled x86-64 syscall(%ld)", num);
        }
        errno = ENOSYS;
        RET(-1);
    }
}

/* Safe signal stubs — never register guest x86-64 code addresses as native ARM64 signal handlers */
static void imp_sigaction(SeCpu *c)   { if (AP(2)) memset(AP(2), 0, 152); RET(0); }
static void imp_sigaltstack(SeCpu *c) { if (AP(1)) memset(AP(1), 0, 24); RET(0); }
static void imp_sigemptyset(SeCpu *c) { if (AP(0)) memset(AP(0), 0, 128); RET(0); }
static void imp_sigaddset(SeCpu *c)   { (void)c; RET(0); }
static void imp_signal(SeCpu *c)      { (void)c; RET(0); }

/* Process spawn stubs (safe ENOSYS on Android) */
static void imp_enosys(SeCpu *c)      { (void)c; errno = ENOSYS; RET(-1); }
static void imp_ret0(SeCpu *c)        { (void)c; RET(0); }

/* qsort with guest comparator */
static __thread uint64_t t_qsort_cmp;
static __thread SeCpu   *t_qsort_cpu;
static int qsort_trampoline(const void *a, const void *b)
{
    return (int)(int32_t)ol_call(t_qsort_cpu, t_qsort_cmp, 2,
                                 (uint64_t)(uintptr_t)a, (uint64_t)(uintptr_t)b);
}
static void imp_qsort(SeCpu *c)
{
    uint64_t prev_cmp = t_qsort_cmp;
    SeCpu   *prev_cpu = t_qsort_cpu;
    t_qsort_cmp = A(3);
    t_qsort_cpu = c;
    qsort(AP(0), (size_t)A(1), (size_t)A(2), qsort_trampoline);
    t_qsort_cmp = prev_cmp;
    t_qsort_cpu = prev_cpu;
    RETV();
}

/* ---- Pthreads & Semaphores ---- */
#define OL_MUTEX_MAGIC 0x4F4C4D58u
#define OL_COND_MAGIC  0x4F4C4356u
#define OL_SEM_MAGIC   0x4F4C534Du

typedef struct { uint32_t magic; uint32_t flags; pthread_mutex_t *m; } ol_mutex_wrap_t;
typedef struct { uint32_t magic; uint32_t flags; pthread_cond_t  *cv; } ol_cond_wrap_t;
typedef struct { uint32_t magic; uint32_t flags; sem_t           *s; } ol_sem_wrap_t;

static pthread_mutex_t g_sync_init_mu = PTHREAD_MUTEX_INITIALIZER;

static pthread_mutex_t *get_mutex(void *p)
{
    ol_mutex_wrap_t *w = (ol_mutex_wrap_t *)p;
    if (__atomic_load_n(&w->magic, __ATOMIC_ACQUIRE) == OL_MUTEX_MAGIC) return w->m;
    pthread_mutex_lock(&g_sync_init_mu);
    if (w->magic != OL_MUTEX_MAGIC) {
        int kind = 0;
        memcpy(&kind, (const uint8_t *)p + 16, 4);
        pthread_mutex_t *m = calloc(1, sizeof *m);
        pthread_mutexattr_t attr;
        pthread_mutexattr_init(&attr);
        if (kind == 1) pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
        pthread_mutex_init(m, &attr);
        pthread_mutexattr_destroy(&attr);
        w->m = m;
        __atomic_store_n(&w->magic, OL_MUTEX_MAGIC, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_sync_init_mu);
    return w->m;
}

static sem_t *get_sem(void *p)
{
    ol_sem_wrap_t *w = (ol_sem_wrap_t *)p;
    if (__atomic_load_n(&w->magic, __ATOMIC_ACQUIRE) == OL_SEM_MAGIC) return w->s;
    return NULL;
}

static void imp_pthread_mutexattr_init(SeCpu *c)    { if (AP(0)) *(int *)AP(0) = 0; RET(0); }
static void imp_pthread_mutexattr_destroy(SeCpu *c) { RET(0); }
static void imp_pthread_mutexattr_settype(SeCpu *c) { if (AP(0)) *(int *)AP(0) = AI(1); RET(0); }
static void imp_pthread_mutex_init(SeCpu *c)
{
    ol_mutex_wrap_t *w = (ol_mutex_wrap_t *)AP(0);
    int gtype = AP(1) ? *(int *)AP(1) : 0;
    pthread_mutex_t *m = calloc(1, sizeof *m);
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    if (gtype == 1) pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    else if (gtype == 2) pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_ERRORCHECK);
    int r = pthread_mutex_init(m, &attr);
    pthread_mutexattr_destroy(&attr);
    w->m = m;
    __atomic_store_n(&w->magic, OL_MUTEX_MAGIC, __ATOMIC_RELEASE);
    RET(r);
}
static void imp_pthread_mutex_destroy(SeCpu *c)
{
    ol_mutex_wrap_t *w = (ol_mutex_wrap_t *)AP(0);
    if (w && w->magic == OL_MUTEX_MAGIC) {
        pthread_mutex_destroy(w->m);
        free(w->m);
        w->magic = 0; w->m = NULL;
    }
    RET(0);
}
static void imp_pthread_mutex_lock(SeCpu *c)    { RET(pthread_mutex_lock(get_mutex(AP(0)))); }
static void imp_pthread_mutex_trylock(SeCpu *c) { RET(pthread_mutex_trylock(get_mutex(AP(0)))); }
static void imp_pthread_mutex_unlock(SeCpu *c)  { RET(pthread_mutex_unlock(get_mutex(AP(0)))); }

static void imp_sem_init(SeCpu *c)
{
    ol_sem_wrap_t *w = (ol_sem_wrap_t *)AP(0);
    sem_t *s = calloc(1, sizeof *s);
    int r = sem_init(s, AI(1), AU(2));
    w->s = s;
    __atomic_store_n(&w->magic, OL_SEM_MAGIC, __ATOMIC_RELEASE);
    RET(r);
}
static void imp_sem_destroy(SeCpu *c)
{
    ol_sem_wrap_t *w = (ol_sem_wrap_t *)AP(0);
    if (w && w->magic == OL_SEM_MAGIC) {
        sem_destroy(w->s); free(w->s); w->magic = 0; w->s = NULL;
    }
    RET(0);
}
static void imp_sem_wait(SeCpu *c) { sem_t *s = get_sem(AP(0)); RET(s ? sem_wait(s) : -1); }
static void imp_sem_post(SeCpu *c) { sem_t *s = get_sem(AP(0)); RET(s ? sem_post(s) : -1); }

/* Guest thread creation + pthread_key destructors */
#define MAX_PKEYS 256
static pthread_key_t g_pkeys[MAX_PKEYS];
static uint64_t      g_pkey_dtors[MAX_PKEYS];
static int           g_pkey_used[MAX_PKEYS];
static pthread_mutex_t g_pkey_mu = PTHREAD_MUTEX_INITIALIZER;

static void run_pkey_dtors(SeCpu *c)
{
    for (int iter = 0; iter < 4; iter++) {
        int any = 0;
        for (int i = 0; i < MAX_PKEYS; i++) {
            if (!g_pkey_used[i] || !g_pkey_dtors[i]) continue;
            void *val = pthread_getspecific(g_pkeys[i]);
            if (val) {
                pthread_setspecific(g_pkeys[i], NULL);
                ol_call(c, g_pkey_dtors[i], 1, (uint64_t)(uintptr_t)val);
                any = 1;
            }
        }
        if (!any) break;
    }
}

typedef struct { uint64_t fn, arg; } thread_start_t;
static void *guest_thread_entry(void *vp)
{
    thread_start_t ts = *(thread_start_t *)vp;
    free(vp);
    SeCpu *c = calloc(1, sizeof *c);
    ol_thread_attach(c);
    uint64_t rv = ol_call(c, ts.fn, 1, ts.arg);
    run_thread_atexit(c);
    run_pkey_dtors(c);
    ol_thread_detach();
    free(c);
    return (void *)(uintptr_t)rv;
}

typedef struct {
    int    detachstate;
    int    _pad;
    size_t stacksize;
    void  *stackaddr;
    size_t guardsize;
} ol_pattr_t;

static void imp_pthread_attr_init(SeCpu *c)           { if (AP(0)) memset(AP(0), 0, sizeof(ol_pattr_t)); RET(0); }
static void imp_pthread_attr_destroy(SeCpu *c)        { RET(0); }
static void imp_pthread_attr_setdetachstate(SeCpu *c) { if (AP(0)) ((ol_pattr_t *)AP(0))->detachstate = AI(1); RET(0); }
static void imp_pthread_attr_setstacksize(SeCpu *c)   { if (AP(0)) ((ol_pattr_t *)AP(0))->stacksize = (size_t)A(1); RET(0); }
static void imp_pthread_getattr_np(SeCpu *c)
{
    ol_pattr_t *a = (ol_pattr_t *)AP(1);
    if (a) {
        memset(a, 0, sizeof *a);
        ol_thread_stack_info(&a->stackaddr, &a->stacksize);
        a->guardsize = 4096;
    }
    RET(0);
}
static void imp_pthread_attr_getstack(SeCpu *c)
{
    ol_pattr_t *a = (ol_pattr_t *)AP(0);
    void **addr_out = (void **)AP(1);
    size_t *sz_out = (size_t *)AP(2);
    void *sa = a ? a->stackaddr : NULL;
    size_t ss = a ? a->stacksize : 0;
    if (!sa) ol_thread_stack_info(&sa, &ss);
    if (addr_out) *addr_out = sa;
    if (sz_out) *sz_out = ss;
    RET(0);
}
static void imp_pthread_attr_getguardsize(SeCpu *c)
{
    ol_pattr_t *a = (ol_pattr_t *)AP(0);
    size_t *g = (size_t *)AP(1);
    if (g) *g = (a && a->guardsize) ? a->guardsize : 4096;
    RET(0);
}

static void imp_pthread_create(SeCpu *c)
{
    pthread_t *tid_out = (pthread_t *)AP(0);
    ol_pattr_t *ga = (ol_pattr_t *)AP(1);
    thread_start_t *ts = malloc(sizeof *ts);
    ts->fn = A(2);
    ts->arg = A(3);
    pthread_attr_t ha;
    pthread_attr_init(&ha);
    pthread_attr_setstacksize(&ha, 4u << 20);
    if (ga && ga->detachstate == 1) pthread_attr_setdetachstate(&ha, PTHREAD_CREATE_DETACHED);
    pthread_t th = 0;
    int r = pthread_create(&th, &ha, guest_thread_entry, ts);
    pthread_attr_destroy(&ha);
    if (r == 0 && tid_out) *tid_out = th;
    if (r != 0) free(ts);
    RET(r);
}
static void imp_pthread_join(SeCpu *c)          { RET(pthread_join((pthread_t)A(0), (void **)AP(1))); }
static void imp_pthread_detach(SeCpu *c)        { RET(pthread_detach((pthread_t)A(0))); }
static void imp_pthread_self(SeCpu *c)          { RET((uint64_t)pthread_self()); }
static void imp_pthread_setname_np(SeCpu *c)    { RET(0); }
static void imp_pthread_setschedparam(SeCpu *c) { RET(0); }
static void imp_sched_yield(SeCpu *c)           { RET(sched_yield()); }
static void imp_sched_getaffinity(SeCpu *c)
{
    size_t sz = (size_t)A(1);
    uint8_t *mask = (uint8_t *)AP(2);
    if (!mask || sz == 0) { errno = EINVAL; RET(-1); }
    memset(mask, 0, sz);
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 4;
    if (n > (long)(sz * 8)) n = (long)(sz * 8);
    for (long i = 0; i < n; i++) mask[i / 8] |= (uint8_t)(1u << (i & 7));
    RET(0);
}

static void imp_pthread_key_create(SeCpu *c)
{
    uint32_t *out = (uint32_t *)AP(0);
    uint64_t dtor = A(1);
    pthread_mutex_lock(&g_pkey_mu);
    int slot = -1;
    for (int i = 0; i < MAX_PKEYS; i++) {
        if (!g_pkey_used[i]) { slot = i; break; }
    }
    if (slot < 0) { pthread_mutex_unlock(&g_pkey_mu); RET(EAGAIN); }
    pthread_key_t k = 0;
    int r = pthread_key_create(&k, NULL);
    if (r == 0) {
        g_pkey_used[slot] = 1;
        g_pkeys[slot] = k;
        g_pkey_dtors[slot] = dtor;
        if (out) *out = (uint32_t)slot;
    }
    pthread_mutex_unlock(&g_pkey_mu);
    RET(r);
}
static void imp_pthread_key_delete(SeCpu *c)
{
    uint32_t slot = AU(0);
    if (slot >= MAX_PKEYS) RET(EINVAL);
    pthread_mutex_lock(&g_pkey_mu);
    int r = EINVAL;
    if (g_pkey_used[slot]) {
        r = pthread_key_delete(g_pkeys[slot]);
        g_pkey_used[slot] = 0;
        g_pkey_dtors[slot] = 0;
    }
    pthread_mutex_unlock(&g_pkey_mu);
    RET(r);
}
static void imp_pthread_getspecific(SeCpu *c)
{
    uint32_t slot = AU(0);
    if (slot >= MAX_PKEYS || !g_pkey_used[slot]) RET(0);
    RET((uint64_t)(uintptr_t)pthread_getspecific(g_pkeys[slot]));
}
static void imp_pthread_setspecific(SeCpu *c)
{
    uint32_t slot = AU(0);
    if (slot >= MAX_PKEYS || !g_pkey_used[slot]) RET(EINVAL);
    RET(pthread_setspecific(g_pkeys[slot], AP(1)));
}

/* ---- Sockets ---- */
static void imp_socket(SeCpu *c)      { RET((int64_t)socket(AI(0), AI(1), AI(2))); }
static void imp_socketpair(SeCpu *c)  { RET((int64_t)socketpair(AI(0), AI(1), AI(2), (int *)AP(3))); }
static void imp_bind(SeCpu *c)        { RET((int64_t)bind(AI(0), (const struct sockaddr *)AP(1), (socklen_t)AU(2))); }
static void imp_listen(SeCpu *c)      { RET((int64_t)listen(AI(0), AI(1))); }
static void imp_accept(SeCpu *c)      { RET((int64_t)accept(AI(0), (struct sockaddr *)AP(1), (socklen_t *)AP(2))); }
static void imp_connect(SeCpu *c)     { RET((int64_t)connect(AI(0), (const struct sockaddr *)AP(1), (socklen_t)AU(2))); }
static void imp_send(SeCpu *c)        { RET((int64_t)send(AI(0), AP(1), (size_t)A(2), AI(3))); }
static void imp_sendmsg(SeCpu *c)     { RET((int64_t)sendmsg(AI(0), (const struct msghdr *)AP(1), AI(2))); }
static void imp_recv(SeCpu *c)        { RET((int64_t)recv(AI(0), AP(1), (size_t)A(2), AI(3))); }
static void imp_recvmsg(SeCpu *c)     { RET((int64_t)recvmsg(AI(0), (struct msghdr *)AP(1), AI(2))); }
static void imp_shutdown(SeCpu *c)    { RET((int64_t)shutdown(AI(0), AI(1))); }
static void imp_select(SeCpu *c)      { RET((int64_t)select(AI(0), (fd_set *)AP(1), (fd_set *)AP(2), (fd_set *)AP(3), (struct timeval *)AP(4))); }
static void imp_getpeername(SeCpu *c) { RET((int64_t)getpeername(AI(0), (struct sockaddr *)AP(1), (socklen_t *)AP(2))); }
static void imp_getsockopt(SeCpu *c)  { RET((int64_t)getsockopt(AI(0), AI(1), AI(2), AP(3), (socklen_t *)AP(4))); }
static void imp_setsockopt(SeCpu *c)  { RET((int64_t)setsockopt(AI(0), AI(1), AI(2), AP(3), (socklen_t)AU(4))); }
static void imp_gethostname(SeCpu *c) { RET((int64_t)gethostname((char *)AP(0), (size_t)A(1))); }
static void imp_getaddrinfo(SeCpu *c) { RET((int64_t)getaddrinfo(AS(0), AS(1), (const struct addrinfo *)AP(2), (struct addrinfo **)AP(3))); }
static void imp_freeaddrinfo(SeCpu *c){ freeaddrinfo((struct addrinfo *)AP(0)); RETV(); }
static void imp_gai_strerror(SeCpu *c){ RET((uint64_t)(uintptr_t)gai_strerror(AI(0))); }

static const ol_export_t g_libc_exports[] = {
    {"__libc_start_main", imp_libc_start_main},
    {"__cxa_atexit", imp_cxa_atexit},
    {"__cxa_finalize", imp_cxa_finalize},
    {"__cxa_thread_atexit_impl", imp_cxa_thread_atexit_impl},
    {"__tls_get_addr", imp_tls_get_addr},
    {"__cxa_guard_acquire", imp_cxa_guard_acquire},
    {"__cxa_guard_release", imp_cxa_guard_release},
    {"__cxa_guard_abort", imp_cxa_guard_abort},
    {"__cxa_pure_virtual", imp_cxa_pure_virtual},
    {"__cxa_begin_catch", imp_cxa_begin_catch},
    {"__cxa_end_catch", imp_cxa_end_catch},
    {"__cxa_call_unexpected", imp_cxa_call_unexpected},
    {"__gxx_personality_v0", imp_gxx_personality},
    {"_Znwm", imp_new}, {"_Znam", imp_new}, {"_ZdlPv", imp_delete}, {"_ZdaPv", imp_delete},

    {"_Unwind_Resume", imp_unwind_resume},
    {"_Unwind_Backtrace", imp_unwind_backtrace},
    {"_Unwind_FindEnclosingFunction", imp_unwind_ret0},
    {"_Unwind_GetCFA", imp_unwind_ret0},
    {"_Unwind_GetDataRelBase", imp_unwind_ret0},
    {"_Unwind_GetIP", imp_unwind_ret0},
    {"_Unwind_GetIPInfo", imp_unwind_getipinfo},
    {"_Unwind_GetLanguageSpecificData", imp_unwind_ret0},
    {"_Unwind_GetRegionStart", imp_unwind_ret0},
    {"_Unwind_GetTextRelBase", imp_unwind_ret0},
    {"_Unwind_SetGR", imp_unwind_void},
    {"_Unwind_SetIP", imp_unwind_void},

    {"ZSTD_trace_decompress_begin", imp_zstd_trace_begin},
    {"ZSTD_trace_decompress_end", imp_zstd_trace_end},
    {"dl_iterate_phdr", imp_dl_iterate_phdr},
    {"dladdr", imp_dladdr},

    {"malloc", imp_malloc}, {"calloc", imp_calloc}, {"realloc", imp_realloc}, {"free", imp_free},
    {"posix_memalign", imp_posix_memalign},
    {"mmap64", imp_mmap64}, {"mmap", imp_mmap64}, {"mprotect", imp_mprotect}, {"munmap", imp_munmap},
    {"memcpy", imp_memcpy}, {"__memcpy_chk", imp_memcpy_chk}, {"memmove", imp_memmove},
    {"memset", imp_memset}, {"memcmp", imp_memcmp}, {"bcmp", imp_bcmp}, {"memchr", imp_memchr},

    {"strlen", imp_strlen}, {"strcmp", imp_strcmp}, {"strncmp", imp_strncmp},
    {"strcasecmp", imp_strcasecmp}, {"strncasecmp", imp_strncasecmp},
    {"strcpy", imp_strcpy}, {"strncpy", imp_strncpy}, {"__strncpy_chk", imp_strncpy_chk},
    {"strcat", imp_strcat}, {"strncat", imp_strncat}, {"strchr", imp_strchr},
    {"strrchr", imp_strrchr}, {"strstr", imp_strstr}, {"strspn", imp_strspn},
    {"strcspn", imp_strcspn}, {"strdup", imp_strdup}, {"strerror", imp_strerror},
    {"__xpg_strerror_r", imp_xpg_strerror_r},
    {"strtol", imp_strtol}, {"strtoul", imp_strtoul}, {"strtoull", imp_strtoull}, {"strtod", imp_strtod},
    {"setlocale", imp_setlocale},

    {"sin", imp_sin}, {"sinf", imp_sinf}, {"cos", imp_cos}, {"cosf", imp_cosf},
    {"tan", imp_tan}, {"tanf", imp_tanf}, {"asin", imp_asin}, {"asinf", imp_asinf},
    {"acos", imp_acos}, {"acosf", imp_acosf}, {"atan", imp_atan}, {"atanf", imp_atanf},
    {"atan2", imp_atan2}, {"atan2f", imp_atan2f}, {"exp", imp_exp}, {"expf", imp_expf},
    {"exp2f", imp_exp2f}, {"log", imp_log}, {"logf", imp_logf}, {"log10", imp_log10}, {"log10f", imp_log10f},
    {"pow", imp_pow}, {"powf", imp_powf}, {"sqrt", imp_sqrt}, {"sqrtf", imp_sqrtf},
    {"ceilf", imp_ceilf}, {"floor", imp_floor}, {"floorf", imp_floorf}, {"roundf", imp_roundf},
    {"rintf", imp_rintf}, {"fmod", imp_fmod}, {"fmodf", imp_fmodf}, {"hypotf", imp_hypotf},
    {"ldexp", imp_ldexp}, {"ldexpf", imp_ldexpf}, {"modf", imp_modf}, {"modff", imp_modff},
    {"sincos", imp_sincos}, {"sincosf", imp_sincosf},

    {"printf", ol_imp_printf}, {"__printf_chk", ol_imp_printf_chk},
    {"fprintf", ol_imp_fprintf}, {"sprintf", ol_imp_sprintf}, {"snprintf", ol_imp_snprintf},
    {"vsprintf", ol_imp_vsprintf}, {"vsnprintf", ol_imp_vsnprintf}, {"vswprintf", ol_imp_vswprintf},
    {"__isoc99_sscanf", ol_imp_sscanf}, {"sscanf", ol_imp_sscanf}, {"swscanf", ol_imp_swscanf},

    {"stat64", imp_stat64}, {"lstat64", imp_lstat64}, {"fstat64", imp_fstat64},
    {"fstatat64", imp_fstatat64}, {"statx", imp_statx}, {"__xstat", imp_xstat}, {"__fxstat", imp_fxstat},
    {"fopen", imp_fopen}, {"fopen64", imp_fopen}, {"fclose", imp_fclose},
    {"fread", imp_fread}, {"fwrite", imp_fwrite}, {"fseek", imp_fseek}, {"fseeko64", imp_fseeko64},
    {"ftell", imp_ftell}, {"ftello64", imp_ftello64}, {"feof", imp_feof},
    {"fgets", imp_fgets}, {"fputc", imp_fputc}, {"fputs", imp_fputs},
    {"fflush", imp_fflush}, {"rewind", imp_rewind}, {"puts", imp_puts},
    {"open", imp_open}, {"open64", imp_open}, {"__open_2", imp_open}, {"openat64", imp_openat64},
    {"close", imp_close}, {"read", imp_read}, {"write", imp_write}, {"writev", imp_writev},
    {"lseek", imp_lseek}, {"lseek64", imp_lseek}, {"access", imp_access},
    {"unlink", imp_unlink}, {"unlinkat", imp_unlinkat}, {"rename", imp_rename},
    {"mkdir", imp_mkdir}, {"rmdir", imp_rmdir}, {"chdir", imp_chdir}, {"fchmod", imp_fchmod},
    {"dup", imp_dup}, {"dup2", imp_dup2}, {"pipe2", imp_pipe2}, {"isatty", imp_isatty},
    {"getcwd", imp_getcwd}, {"readlink", imp_readlink}, {"realpath", imp_realpath},
    {"copy_file_range", imp_copy_file_range}, {"sendfile64", imp_sendfile64}, {"splice", imp_splice},
    {"opendir", imp_opendir}, {"fdopendir", imp_fdopendir}, {"dirfd", imp_dirfd},
    {"readdir", imp_readdir}, {"readdir64", imp_readdir}, {"closedir", imp_closedir},
    {"fcntl", imp_fcntl}, {"ioctl", imp_ioctl}, {"poll", imp_poll},

    {"clock_gettime", imp_clock_gettime}, {"clock_nanosleep", imp_clock_nanosleep},
    {"nanosleep", imp_nanosleep}, {"gettimeofday", imp_gettimeofday}, {"time", imp_time},
    {"sleep", imp_sleep}, {"usleep", imp_usleep}, {"pause", imp_pause},
    {"getrandom", imp_getrandom}, {"getenv", imp_getenv}, {"setenv", imp_setenv},
    {"getpid", imp_getpid}, {"gettid", imp_gettid}, {"getuid", imp_getuid}, {"geteuid", imp_geteuid},
    {"getpwuid_r", imp_getpwuid_r}, {"uname", imp_uname}, {"getauxval", imp_getauxval},
    {"gnu_get_libc_version", imp_gnu_get_libc_version}, {"__errno_location", imp_errno_location},
    {"abort", imp_abort}, {"exit", imp_exit}, {"_exit", imp__exit},
    {"sysconf", imp_sysconf}, {"syscall", imp_syscall}, {"qsort", imp_qsort},

    {"sigaction", imp_sigaction}, {"sigaltstack", imp_sigaltstack},
    {"sigemptyset", imp_sigemptyset}, {"sigaddset", imp_sigaddset}, {"signal", imp_signal},
    {"fork", imp_enosys}, {"execvp", imp_enosys}, {"chroot", imp_enosys},
    {"setuid", imp_ret0}, {"setgid", imp_ret0}, {"setgroups", imp_ret0},
    {"setpgid", imp_ret0}, {"setsid", imp_ret0}, {"waitpid", imp_enosys}, {"waitid", imp_enosys},
    {"__res_init", imp_ret0},
    {"pidfd_getpid", imp_enosys}, {"pidfd_spawnp", imp_enosys},
    {"posix_spawn_file_actions_init", imp_ret0}, {"posix_spawn_file_actions_destroy", imp_ret0},
    {"posix_spawn_file_actions_addchdir", imp_ret0}, {"posix_spawn_file_actions_addchdir_np", imp_ret0},
    {"posix_spawn_file_actions_adddup2", imp_ret0},
    {"posix_spawnattr_init", imp_ret0}, {"posix_spawnattr_destroy", imp_ret0},
    {"posix_spawnattr_setflags", imp_ret0}, {"posix_spawnattr_setpgroup", imp_ret0},
    {"posix_spawnattr_setsigdefault", imp_ret0}, {"posix_spawnp", imp_enosys},

    {"pthread_attr_init", imp_pthread_attr_init}, {"pthread_attr_destroy", imp_pthread_attr_destroy},
    {"pthread_attr_setdetachstate", imp_pthread_attr_setdetachstate},
    {"pthread_attr_setstacksize", imp_pthread_attr_setstacksize},
    {"pthread_getattr_np", imp_pthread_getattr_np},
    {"pthread_attr_getstack", imp_pthread_attr_getstack},
    {"pthread_attr_getguardsize", imp_pthread_attr_getguardsize},
    {"pthread_create", imp_pthread_create}, {"pthread_join", imp_pthread_join},
    {"pthread_detach", imp_pthread_detach}, {"pthread_self", imp_pthread_self},
    {"pthread_setname_np", imp_pthread_setname_np}, {"pthread_setschedparam", imp_pthread_setschedparam},
    {"sched_yield", imp_sched_yield}, {"sched_getaffinity", imp_sched_getaffinity},
    {"pthread_key_create", imp_pthread_key_create}, {"pthread_key_delete", imp_pthread_key_delete},
    {"pthread_getspecific", imp_pthread_getspecific}, {"pthread_setspecific", imp_pthread_setspecific},
    {"pthread_mutexattr_init", imp_pthread_mutexattr_init}, {"pthread_mutexattr_destroy", imp_pthread_mutexattr_destroy},
    {"pthread_mutexattr_settype", imp_pthread_mutexattr_settype},
    {"pthread_mutex_init", imp_pthread_mutex_init}, {"pthread_mutex_destroy", imp_pthread_mutex_destroy},
    {"pthread_mutex_lock", imp_pthread_mutex_lock}, {"pthread_mutex_trylock", imp_pthread_mutex_trylock},
    {"pthread_mutex_unlock", imp_pthread_mutex_unlock},
    {"sem_init", imp_sem_init}, {"sem_destroy", imp_sem_destroy}, {"sem_wait", imp_sem_wait}, {"sem_post", imp_sem_post},

    {"socket", imp_socket}, {"socketpair", imp_socketpair}, {"bind", imp_bind}, {"listen", imp_listen},
    {"accept", imp_accept}, {"connect", imp_connect}, {"send", imp_send}, {"sendmsg", imp_sendmsg},
    {"recv", imp_recv}, {"recvmsg", imp_recvmsg}, {"shutdown", imp_shutdown}, {"select", imp_select},
    {"getpeername", imp_getpeername}, {"getsockopt", imp_getsockopt}, {"setsockopt", imp_setsockopt},
    {"gethostname", imp_gethostname}, {"getaddrinfo", imp_getaddrinfo},
    {"freeaddrinfo", imp_freeaddrinfo}, {"gai_strerror", imp_gai_strerror},
    {NULL, NULL}
};

void ol_register_libc(void)
{
    ol_register_data("environ", &environ);
    ol_register_data("stdin", &stdin);
    ol_register_data("stdout", &stdout);
    ol_register_data("stderr", &stderr);
    ol_register(g_libc_exports);
}
