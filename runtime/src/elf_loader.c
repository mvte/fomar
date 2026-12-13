/*
 * elf_loader.c - Clean-room multi-module Linux x86-64 ELF64 dynamic loader,
 *                cross-module PLT/GOT/TLS linker, Cranelift JIT bridge,
 *                and symbolized backtraces for Fields of Mistria.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ol.h"
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __ANDROID__
#include <android/log.h>
#endif

uint64_t ol_image_base, ol_image_size, ol_code_lo, ol_code_hi, ol_entry;
char ol_gamedir[1024];
char ol_userdir[1024];
int  ol_trace;

/* ------------------------------------------------------------------ logging */
static pthread_mutex_t g_log_mu = PTHREAD_MUTEX_INITIALIZER;
static FILE   *g_logf;
static size_t  g_log_bytes;
static int     g_log_capped;
#define FOM_LOG_CAP_BYTES (4u * 1024u * 1024u)

void ol_log(const char *fmt, ...)
{
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    pthread_mutex_lock(&g_log_mu);
#ifdef __ANDROID__
    __android_log_write(ANDROID_LOG_INFO, "FieldsOfMistria", buf);
#endif
    fputs(buf, stderr);
    if (buf[0] && buf[strlen(buf) - 1] != '\n') fputc('\n', stderr);
    if (!g_logf) {
        const char *p = getenv("OL_LOGFILE");
        if (p && *p) g_logf = fopen(p, "a");
    }
    if (g_logf && !g_log_capped) {
        size_t n = strlen(buf);
        if (g_log_bytes + n + 2 > FOM_LOG_CAP_BYTES) {
            fputs("\n[log] session log cap (4 MiB) reached; truncating further file logs\n", g_logf);
            fflush(g_logf);
            g_log_capped = 1;
        } else {
            fputs(buf, g_logf);
            if (n > 0 && buf[n - 1] != '\n') { fputc('\n', g_logf); n++; }
            fflush(g_logf);
            g_log_bytes += n;
        }
    }
    pthread_mutex_unlock(&g_log_mu);
}

static void jit_log_cb(const char *msg)
{
    if (msg) ol_log("%s", msg);
}

/* ------------------------------------------------------------------ loaded modules */
#define MAX_MODS 16

typedef struct {
    char     name[64];
    uint32_t mod_id; /* 1-based */
    int      is_exe;
    uint64_t bias;
    uint64_t base, size;
    uint64_t code_lo, code_hi;
    uint64_t plt_lo, plt_hi;
    uint64_t entry;
    uint64_t init_va, init_sz;
    uint64_t init_array_va, init_array_sz;
    /* Saved program headers for dl_iterate_phdr */
    Elf64_Phdr *phdrs;
    uint16_t    phnum;
    /* PT_TLS */
    uint8_t *tls_template;
    size_t   tls_filesz;
    size_t   tls_memsz;
    size_t   tls_tpoff; /* positive byte offset below fs_base */
    /* Temp ELF file mapping kept during 2-pass link */
    uint8_t *file;
    size_t   file_sz;
    const Elf64_Shdr *s_dynsym, *s_dynstr, *s_relaplt, *s_reladyn, *s_eh_frame;
} ol_mod_t;

static ol_mod_t g_mods[MAX_MODS];
static int      g_nmods = 0;
static size_t   g_tls_total = 0;

static int va_in_any_code(uint64_t va)
{
    for (int i = 0; i < g_nmods; i++) {
        if (va >= g_mods[i].code_lo && va < g_mods[i].code_hi) return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------ backtrace symbol table */
typedef struct { uint64_t addr, size; const char *name; } sym_t;
static sym_t *g_syms;
static size_t g_nsyms, g_syms_cap;

static void add_bt_sym(uint64_t addr, uint64_t size, const char *name)
{
    if (g_nsyms >= g_syms_cap) {
        g_syms_cap = g_syms_cap ? g_syms_cap * 2 : 16384;
        g_syms = realloc(g_syms, g_syms_cap * sizeof(sym_t));
    }
    g_syms[g_nsyms].addr = addr;
    g_syms[g_nsyms].size = size;
    g_syms[g_nsyms].name = name;
    g_nsyms++;
}

static int cmp_sym(const void *a, const void *b)
{
    uint64_t aa = ((const sym_t *)a)->addr;
    uint64_t bb = ((const sym_t *)b)->addr;
    return (aa > bb) - (aa < bb);
}

const char *ol_sym_name(uint64_t va, uint64_t *off_out)
{
    if (!g_syms || !g_nsyms) return NULL;
    size_t lo = 0, hi = g_nsyms;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (g_syms[mid].addr <= va) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return NULL;
    const sym_t *s = &g_syms[lo - 1];
    uint64_t end = s->size ? s->addr + s->size : s->addr + 0x10000;
    if (va >= s->addr && va < end) {
        if (off_out) *off_out = va - s->addr;
        return s->name;
    }
    return NULL;
}

void ol_backtrace(SeCpu *c)
{
    if (!c) return;
    uint64_t off = 0;
    const char *sn = ol_sym_name(c->rip, &off);
    ol_log("  rip %#llx (%s+%#llx) rsp %#llx rdi %#llx rsi %#llx rdx %#llx rcx %#llx rax %#llx",
           (unsigned long long)c->rip, sn ? sn : "?", (unsigned long long)off,
           (unsigned long long)c->r[R_RSP], (unsigned long long)c->r[R_RDI],
           (unsigned long long)c->r[R_RSI], (unsigned long long)c->r[R_RDX],
           (unsigned long long)c->r[R_RCX], (unsigned long long)c->r[R_RAX]);
    uint64_t rsp = c->r[R_RSP];
    if (rsp < 0x10000) return;
    int shown = 0;
    for (uint64_t p = rsp; p < rsp + 0x4000 && shown < 20; p += 8) {
        uint64_t v = 0;
        memcpy(&v, (const void *)(uintptr_t)p, 8);
        if (va_in_any_code(v)) {
            uint64_t soff = 0;
            const char *fn = ol_sym_name(v, &soff);
            ol_log("  [rsp+%#llx] %#llx %s+%#llx",
                   (unsigned long long)(p - rsp), (unsigned long long)v,
                   fn ? fn : "?", (unsigned long long)soff);
            shown++;
        }
    }
}

void ol_fatal(SeCpu *c, const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    ol_log("FATAL: %s", buf);
    ol_backtrace(c);
    fflush(stderr);
    _exit(3);
}

/* ------------------------------------------------------------------ HLE export, data & guest symbol tables */
#define EXP_HT_SIZE  8192
#define DATA_HT_SIZE 2048
#define GSYM_HT_SIZE 65536

static struct { const char *name; ol_fn fn; } g_exp_ht[EXP_HT_SIZE];
static struct { const char *name; void *addr; } g_data_ht[DATA_HT_SIZE];
static struct {
    const char *name;
    uint64_t va;
    uint32_t mod_id;
    uint8_t  is_weak;
    uint8_t  st_type;
} g_gsym_ht[GSYM_HT_SIZE];
static size_t g_gsym_count = 0;

static uint32_t str_hash(const char *s)
{
    uint32_t h = 2166136261u;
    for (; *s; s++) { h ^= (uint8_t)*s; h *= 16777619u; }
    return h;
}

void ol_register(const ol_export_t *tab)
{
    for (; tab->name; tab++) {
        uint32_t h = str_hash(tab->name) & (EXP_HT_SIZE - 1);
        while (g_exp_ht[h].name && strcmp(g_exp_ht[h].name, tab->name) != 0)
            h = (h + 1) & (EXP_HT_SIZE - 1);
        g_exp_ht[h].name = tab->name;
        g_exp_ht[h].fn = tab->fn;
    }
}

ol_fn ol_find_export(const char *name)
{
    if (!name) return NULL;
    uint32_t h = str_hash(name) & (EXP_HT_SIZE - 1);
    while (g_exp_ht[h].name) {
        if (strcmp(g_exp_ht[h].name, name) == 0) return g_exp_ht[h].fn;
        h = (h + 1) & (EXP_HT_SIZE - 1);
    }
    return NULL;
}

void ol_register_data(const char *name, void *addr)
{
    if (!name) return;
    uint32_t h = str_hash(name) & (DATA_HT_SIZE - 1);
    while (g_data_ht[h].name && strcmp(g_data_ht[h].name, name) != 0)
        h = (h + 1) & (DATA_HT_SIZE - 1);
    g_data_ht[h].name = name;
    g_data_ht[h].addr = addr;
}

void *ol_find_data(const char *name)
{
    if (!name) return NULL;
    uint32_t h = str_hash(name) & (DATA_HT_SIZE - 1);
    while (g_data_ht[h].name) {
        if (strcmp(g_data_ht[h].name, name) == 0) return g_data_ht[h].addr;
        h = (h + 1) & (DATA_HT_SIZE - 1);
    }
    return NULL;
}

static void register_guest_sym(const char *name, uint64_t va, uint32_t mod_id, uint8_t is_weak, uint8_t st_type)
{
    if (!name || !name[0]) return;
    if (g_gsym_count >= GSYM_HT_SIZE - 1024) ol_fatal(NULL, "guest symbol table full (%zu)", g_gsym_count);
    uint32_t h = str_hash(name) & (GSYM_HT_SIZE - 1);
    while (g_gsym_ht[h].name) {
        if (strcmp(g_gsym_ht[h].name, name) == 0) {
            if (g_gsym_ht[h].is_weak && !is_weak) {
                g_gsym_ht[h].va = va;
                g_gsym_ht[h].mod_id = mod_id;
                g_gsym_ht[h].is_weak = 0;
                g_gsym_ht[h].st_type = st_type;
            }
            return;
        }
        h = (h + 1) & (GSYM_HT_SIZE - 1);
    }
    g_gsym_ht[h].name = name;
    g_gsym_ht[h].va = va;
    g_gsym_ht[h].mod_id = mod_id;
    g_gsym_ht[h].is_weak = is_weak;
    g_gsym_ht[h].st_type = st_type;
    g_gsym_count++;
}

static int find_guest_sym_full(const char *name, uint64_t *va_out, uint32_t *mod_out, uint8_t *type_out)
{
    if (!name || !name[0]) return 0;
    uint32_t h = str_hash(name) & (GSYM_HT_SIZE - 1);
    while (g_gsym_ht[h].name) {
        if (strcmp(g_gsym_ht[h].name, name) == 0) {
            if (va_out) *va_out = g_gsym_ht[h].va;
            if (mod_out) *mod_out = g_gsym_ht[h].mod_id;
            if (type_out) *type_out = g_gsym_ht[h].st_type;
            return 1;
        }
        h = (h + 1) & (GSYM_HT_SIZE - 1);
    }
    return 0;
}

uint64_t ol_find_guest_sym(const char *name)
{
    uint64_t va = 0;
    return find_guest_sym_full(name, &va, NULL, NULL) ? va : 0;
}

/* ------------------------------------------------------------------ HLE slots & thread watch */
typedef struct { const char *name; ol_fn fn; } slot_t;
static slot_t g_slots[OL_HLE_SLOTS];
static uint32_t g_nslots = 1;
static pthread_mutex_t g_slot_mu = PTHREAD_MUTEX_INITIALIZER;
static __thread uint32_t t_cur_slot;

typedef struct {
    int used;
    long tid;
    const char *volatile cur_fn;
    const char *volatile last_fn;
    volatile uint64_t last_ret;
    volatile uint64_t calls;
    volatile uint64_t arg0, arg1;
} thr_watch_t;

static thr_watch_t g_thr_watch[64];
static pthread_mutex_t g_thr_mu = PTHREAD_MUTEX_INITIALIZER;
static __thread int t_wslot = -1;

static int get_wslot(void)
{
    if (t_wslot >= 0) return t_wslot;
    pthread_mutex_lock(&g_thr_mu);
    for (int i = 0; i < 64; i++) {
        if (!g_thr_watch[i].used) {
            g_thr_watch[i].used = 1;
            g_thr_watch[i].tid = (long)gettid();
            t_wslot = i;
            break;
        }
    }
    pthread_mutex_unlock(&g_thr_mu);
    return t_wslot;
}

void ol_dump_threads(void)
{
    for (int i = 0; i < 64; i++) {
        if (!g_thr_watch[i].used) continue;
        uint64_t off = 0;
        const char *sym = ol_sym_name(g_thr_watch[i].last_ret, &off);
        ol_log("[watch] tid=%ld calls=%llu in=%s last=%s from=%#llx (%s+%#llx) a0=%#llx a1=%#llx",
               g_thr_watch[i].tid,
               (unsigned long long)g_thr_watch[i].calls,
               g_thr_watch[i].cur_fn ? g_thr_watch[i].cur_fn : "-",
               g_thr_watch[i].last_fn ? g_thr_watch[i].last_fn : "-",
               (unsigned long long)g_thr_watch[i].last_ret,
               sym ? sym : "?", (unsigned long long)off,
               (unsigned long long)g_thr_watch[i].arg0,
               (unsigned long long)g_thr_watch[i].arg1);
    }
}

const char *ol_current_hostfn(void)
{
    return (t_cur_slot < g_nslots && g_slots[t_cur_slot].name) ? g_slots[t_cur_slot].name : "?";
}

static void unimpl_import(SeCpu *c)
{
    ol_fatal(c, "unimplemented import '%s'", ol_current_hostfn());
}

uint64_t ol_hostfn(const char *name, ol_fn fn)
{
    pthread_mutex_lock(&g_slot_mu);
    for (uint32_t i = 1; i < g_nslots; i++) {
        if (g_slots[i].fn == (fn ? fn : unimpl_import) && g_slots[i].name && strcmp(g_slots[i].name, name) == 0) {
            pthread_mutex_unlock(&g_slot_mu);
            return OL_HLE_VA(i);
        }
    }
    if (g_nslots >= OL_HLE_SLOTS) {
        pthread_mutex_unlock(&g_slot_mu);
        ol_fatal(NULL, "out of HLE slots (%u)", g_nslots);
    }
    uint32_t idx = g_nslots++;
    g_slots[idx].name = strdup(name);
    g_slots[idx].fn = fn ? fn : unimpl_import;
    pthread_mutex_unlock(&g_slot_mu);
    return OL_HLE_VA(idx);
}

const char *ol_hostfn_name(uint64_t va)
{
    if (!OL_IS_HLE(va)) return NULL;
    uint32_t idx = (uint32_t)((va - OL_HLE_BASE) / OL_HLE_STRIDE);
    return idx < g_nslots ? g_slots[idx].name : NULL;
}

static void dispatch_slot(SeCpu *c, uint32_t idx)
{
    slot_t *s = &g_slots[idx];
    if (__builtin_expect(ol_trace, 0)) {
        ol_log("[imp] %s(rdi=%#llx rsi=%#llx rdx=%#llx)",
               s->name ? s->name : "?",
               (unsigned long long)c->r[R_RDI],
               (unsigned long long)c->r[R_RSI],
               (unsigned long long)c->r[R_RDX]);
        int ws = get_wslot();
        const char *prev_fn = NULL;
        if (ws >= 0) {
            uint64_t ret_va = 0;
            memcpy(&ret_va, (const void *)(uintptr_t)c->r[R_RSP], 8);
            prev_fn = g_thr_watch[ws].cur_fn;
            g_thr_watch[ws].cur_fn = s->name;
            g_thr_watch[ws].last_fn = s->name;
            g_thr_watch[ws].last_ret = ret_va;
            g_thr_watch[ws].arg0 = c->r[R_RDI];
            g_thr_watch[ws].arg1 = c->r[R_RSI];
            g_thr_watch[ws].calls++;
        }
        uint32_t prev = t_cur_slot;
        t_cur_slot = idx;
        s->fn(c);
        t_cur_slot = prev;
        if (ws >= 0) g_thr_watch[ws].cur_fn = prev_fn;
        return;
    }
    uint32_t prev = t_cur_slot;
    t_cur_slot = idx;
    s->fn(c);
    t_cur_slot = prev;
}

/* ------------------------------------------------------------------ CPUID / XGETBV */
static int32_t se_cpuid_cb(void *ctx, uint32_t leaf, uint32_t subleaf, uint32_t *out)
{
    (void)ctx; (void)subleaf;
    out[0] = out[1] = out[2] = out[3] = 0;
    switch (leaf) {
    case 0:
        out[0] = 1;
        out[1] = 0x756e6547u; /* GenuineIntel */
        out[3] = 0x49656e69u;
        out[2] = 0x6c65746eu;
        break;
    case 1:
        /* Conservative x86-64 SSE2/SSE3/SSSE3/SSE4.1/SSE4.2/POPCNT; NO AVX/OSXSAVE */
        out[0] = 0x000306A9u;
        out[1] = 0x00040800u;
        out[2] = (1u << 0) | (1u << 9) | (1u << 19) | (1u << 20) | (1u << 23);
        out[3] = (1u << 0) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 8) | (1u << 11)
               | (1u << 15) | (1u << 23) | (1u << 24) | (1u << 25) | (1u << 26);
        break;
    case 0x80000000u:
        out[0] = 0x80000001u;
        break;
    case 0x80000001u:
        out[2] = 1u;
        out[3] = (1u << 29) | (1u << 20) | (1u << 11);
        break;
    default:
        break;
    }
    return 1;
}

static int32_t se_xgetbv_cb(void *ctx, uint32_t xcr, uint64_t *out)
{
    (void)ctx;
    *out = (xcr == 0) ? 0x3ull : 0ull;
    return 1;
}

/* ------------------------------------------------------------------ JIT -> Host / Cross-Module PLT bridge */
static void run_init_section(SeCpu *sc, uint64_t init_va, uint64_t init_sz, uint64_t code_lo, uint64_t code_hi)
{
    const uint8_t *b = (const uint8_t *)(uintptr_t)init_va;
    for (uint64_t off = 0; off + 5 <= init_sz; off++) {
        if (b[off] == 0xE8) {
            int32_t rel = 0;
            memcpy(&rel, b + off + 1, 4);
            uint64_t callee = init_va + off + 5ull + (uint64_t)(int64_t)rel;
            if (callee >= code_lo && callee < code_hi) {
                ol_call(sc, callee, 0);
            }
            off += 4;
        }
    }
}

#define PLT_CACHE_BITS 12
#define PLT_CACHE_SIZE (1u << PLT_CACHE_BITS)
#define PLT_CACHE_MASK (PLT_CACHE_SIZE - 1u)
static struct { uint64_t plt_va; uint64_t dst; } g_plt_cache[PLT_CACHE_SIZE];
static pthread_mutex_t g_plt_mu = PTHREAD_MUTEX_INITIALIZER;

static inline uint64_t plt_cache_lookup(uint64_t target)
{
    uint32_t h = (uint32_t)((target * 0x9E3779B97F4A7C15ULL) >> (64 - PLT_CACHE_BITS)) & PLT_CACHE_MASK;
    for (uint32_t probe = 0; probe < 8; probe++) {
        uint32_t idx = (h + probe) & PLT_CACHE_MASK;
        uint64_t k = __atomic_load_n(&g_plt_cache[idx].plt_va, __ATOMIC_ACQUIRE);
        if (k == target) return g_plt_cache[idx].dst;
        if (k == 0) return 0;
    }
    return 0;
}

static void plt_cache_insert(uint64_t target, uint64_t dst)
{
    pthread_mutex_lock(&g_plt_mu);
    uint32_t h = (uint32_t)((target * 0x9E3779B97F4A7C15ULL) >> (64 - PLT_CACHE_BITS)) & PLT_CACHE_MASK;
    for (uint32_t probe = 0; probe < 8; probe++) {
        uint32_t idx = (h + probe) & PLT_CACHE_MASK;
        uint64_t k = g_plt_cache[idx].plt_va;
        if (k == target) break;
        if (k == 0) {
            g_plt_cache[idx].dst = dst;
            __atomic_store_n(&g_plt_cache[idx].plt_va, target, __ATOMIC_RELEASE);
            break;
        }
    }
    pthread_mutex_unlock(&g_plt_mu);
}

static int32_t se_dispatch_bridge(SeCpu *sc, uint64_t target)
{
    /* 1. Fast path: direct HLE sentinel slot (most common via GOT indirect calls/jumps) */
    uint32_t slot = 0;
    if (__builtin_expect(OL_IS_HLE(target), 1)) {
        slot = (uint32_t)((target - OL_HLE_BASE) / OL_HLE_STRIDE);
    } else {
        /* 2. Fast lock-free O(1) PLT->destination cache */
        uint64_t cached = plt_cache_lookup(target);
        if (__builtin_expect(cached != 0, 1)) {
            if (OL_IS_HLE(cached)) {
                slot = (uint32_t)((cached - OL_HLE_BASE) / OL_HLE_STRIDE);
            } else {
                return w64_jit_call(sc, cached);
            }
        } else {
            /* 3. Check .init section call */
            for (int i = 0; i < g_nmods; i++) {
                if (g_mods[i].init_va && target == g_mods[i].init_va && g_mods[i].init_sz > 0) {
                    uint64_t ret_addr = 0;
                    memcpy(&ret_addr, (const void *)(uintptr_t)sc->r[R_RSP], 8);
                    run_init_section(sc, g_mods[i].init_va, g_mods[i].init_sz, g_mods[i].code_lo, g_mods[i].code_hi);
                    sc->r[R_RSP] += 8;
                    sc->rip = ret_addr;
                    return SE_OK;
                }
            }
            /* 4. PLT stub inside ANY loaded module: follow `ff 25 disp32` (or endbr64 + ff 25) -> GOT entry */
            for (int i = 0; i < g_nmods; i++) {
                if (target >= g_mods[i].plt_lo && target < g_mods[i].plt_hi) {
                    const uint8_t *b = (const uint8_t *)(uintptr_t)target;
                    size_t skip = 0;
                    if (b[0] == 0xF3 && b[1] == 0x0F && b[2] == 0x1E && b[3] == 0xFA) skip = 4; /* endbr64 */
                    if (b[skip] == 0xFF && b[skip + 1] == 0x25) {
                        int32_t disp = 0;
                        memcpy(&disp, b + skip + 2, 4);
                        uint64_t got_va = target + skip + 6ull + (uint64_t)(int64_t)disp;
                        uint64_t dst = 0;
                        memcpy(&dst, (const void *)(uintptr_t)got_va, 8);
                        if (OL_IS_HLE(dst)) {
                            plt_cache_insert(target, dst);
                            slot = (uint32_t)((dst - OL_HLE_BASE) / OL_HLE_STRIDE);
                            break;
                        }
                        if (va_in_any_code(dst)) {
                            plt_cache_insert(target, dst);
                            return w64_jit_call(sc, dst);
                        }
                    }
                    break;
                }
            }
        }
    }

    if (__builtin_expect(!slot || slot >= g_nslots, 0)) {
        ol_fatal(sc, "dispatch to unknown target %#llx", (unsigned long long)target);
    }

    uint64_t ret_addr = 0;
    memcpy(&ret_addr, (const void *)(uintptr_t)sc->r[R_RSP], 8);
    dispatch_slot(sc, slot);
    sc->r[R_RSP] += 8;
    sc->rip = ret_addr;
    return SE_OK;
}

/* ------------------------------------------------------------------ Thread CPU, TLS & Host->Guest call */
static __thread SeCpu   *t_cpu;
static __thread uint8_t *t_stack;
static __thread size_t   t_stack_sz;
static __thread uint8_t *t_tcb_mem;
#define TCB_TOTAL_SZ 65536
#define TCB_MID      32768

void ol_thread_stack_info(void **addr_out, size_t *size_out)
{
    if (!t_stack) (void)ol_thread_cpu();
    if (addr_out) *addr_out = t_stack;
    if (size_out) *size_out = t_stack_sz;
}

void *ol_tls_get_addr_impl(uint64_t mod_id, uint64_t offset)
{
    SeCpu *c = ol_thread_cpu();
    if (mod_id >= 1 && mod_id <= (uint64_t)g_nmods) {
        const ol_mod_t *m = &g_mods[mod_id - 1];
        return (uint8_t *)(uintptr_t)(c->fs_base) - m->tls_tpoff + offset;
    }
    return (uint8_t *)(uintptr_t)(c->fs_base) - 4096 + offset;
}

void ol_thread_attach(SeCpu *c)
{
    if (!t_stack) {
        t_stack_sz = 16u << 20;
        t_stack = mmap(NULL, t_stack_sz, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (t_stack == MAP_FAILED) ol_fatal(NULL, "guest stack mmap failed");
    }
    if (!t_tcb_mem) {
        t_tcb_mem = calloc(1, TCB_TOTAL_SZ);
        uint64_t fs_va = (uint64_t)(uintptr_t)(t_tcb_mem + TCB_MID);
        uint64_t self = fs_va;
        uint64_t canary = 0x59a3f71c84e2b900ULL;
        memcpy(t_tcb_mem + TCB_MID + 0x00, &self, 8);
        memcpy(t_tcb_mem + TCB_MID + 0x10, &self, 8);
        memcpy(t_tcb_mem + TCB_MID + 0x28, &canary, 8);
        for (int i = 0; i < g_nmods; i++) {
            if (g_mods[i].tls_template && g_mods[i].tls_filesz > 0 && g_mods[i].tls_tpoff <= TCB_MID) {
                memcpy(t_tcb_mem + TCB_MID - g_mods[i].tls_tpoff,
                       g_mods[i].tls_template, g_mods[i].tls_filesz);
            }
        }
    }
    memset(c, 0, sizeof *c);
    c->r[R_RSP] = ((uint64_t)(uintptr_t)(t_stack + t_stack_sz) - 256ull) & ~15ull;
    c->flags = 0x202;
    c->defined_flags = 0x8D5;
    c->mxcsr = 0x1F80;
    c->fs_base = (uint64_t)(uintptr_t)(t_tcb_mem + TCB_MID);
    c->dispatch = se_dispatch_bridge;
    c->cpuid = se_cpuid_cb;
    c->xgetbv = se_xgetbv_cb;
    c->call_limit = 16384;
    c->step_limit = UINT64_MAX;
    c->error = SE_OK;
    t_cpu = c;
}

void ol_thread_detach(void)
{
    if (t_stack) { munmap(t_stack, t_stack_sz); t_stack = NULL; t_stack_sz = 0; }
    if (t_tcb_mem) { free(t_tcb_mem); t_tcb_mem = NULL; }
    t_cpu = NULL;
}

SeCpu *ol_thread_cpu(void)
{
    if (!t_cpu) {
        SeCpu *c = calloc(1, sizeof *c);
        ol_thread_attach(c);
    }
    return t_cpu;
}

uint64_t ol_callv(SeCpu *c, uint64_t target, int n_int, const uint64_t *iargs, int n_fp, const double *fargs)
{
    if (!c) c = ol_thread_cpu();
    if (!target) ol_fatal(c, "ol_call to NULL");

    uint64_t saved_r[16];
    uint8_t  saved_xmm[16][16];
    uint64_t saved_rip = c->rip, saved_flags = c->flags;
    uint32_t saved_depth = c->call_depth;
    int32_t  saved_err = c->error;
    memcpy(saved_r, c->r, sizeof saved_r);
    memcpy(saved_xmm, c->xmm, sizeof saved_xmm);

    uint64_t rsp = (c->r[R_RSP] - 128ull) & ~15ull;
    int stack_args = n_int > 6 ? (n_int - 6) : 0;
    if (stack_args & 1) rsp -= 8;
    for (int i = stack_args - 1; i >= 0; i--) {
        rsp -= 8;
        memcpy((void *)(uintptr_t)rsp, &iargs[6 + i], 8);
    }
    uint64_t sentinel_ret = 0xDEADC0DE00000001ULL;
    rsp -= 8;
    memcpy((void *)(uintptr_t)rsp, &sentinel_ret, 8);
    c->r[R_RSP] = rsp;

    static const int ireg[6] = { R_RDI, R_RSI, R_RDX, R_RCX, R_R8, R_R9 };
    for (int i = 0; i < n_int && i < 6; i++) c->r[ireg[i]] = iargs[i];
    for (int i = 0; i < n_fp && i < 8; i++) {
        memset(c->xmm[i], 0, 16);
        memcpy(c->xmm[i], &fargs[i], 8);
    }
    c->error = SE_OK;

    int32_t rc = w64_jit_call(c, target);
    uint64_t ret = c->r[R_RAX];
    if (rc != SE_OK) {
        ol_fatal(c, "JIT execution failed rc=%d err=%d target=%#llx rip=%#llx",
                 rc, c->error, (unsigned long long)target, (unsigned long long)c->rip);
    }

    memcpy(c->r, saved_r, sizeof saved_r);
    memcpy(c->xmm, saved_xmm, sizeof saved_xmm);
    c->rip = saved_rip;
    c->flags = saved_flags;
    c->call_depth = saved_depth;
    c->error = saved_err;
    return ret;
}

uint64_t ol_call(SeCpu *c, uint64_t target, int n_int, ...)
{
    uint64_t iargs[16];
    va_list ap;
    va_start(ap, n_int);
    for (int i = 0; i < n_int && i < 16; i++) iargs[i] = va_arg(ap, uint64_t);
    va_end(ap);
    return ol_callv(c, target, n_int, iargs, 0, NULL);
}

/* ------------------------------------------------------------------ dl_iterate_phdr for guest Rust unwind/backtrace */
typedef struct {
    uint64_t    dlpi_addr;
    const char *dlpi_name;
    const void *dlpi_phdr;
    uint16_t    dlpi_phnum;
    uint16_t    _pad0[3];
    uint64_t    dlpi_adds;
    uint64_t    dlpi_subs;
    uint64_t    dlpi_tls_modid;
    void       *dlpi_tls_data;
} glibc_dl_phdr_info_t;

int ol_dl_iterate_phdr_guest(SeCpu *c, uint64_t cb_va, uint64_t data_va)
{
    if (!cb_va) return 0;
    for (int i = 0; i < g_nmods; i++) {
        glibc_dl_phdr_info_t info;
        memset(&info, 0, sizeof info);
        info.dlpi_addr = g_mods[i].bias;
        info.dlpi_name = g_mods[i].is_exe ? "" : g_mods[i].name;
        info.dlpi_phdr = g_mods[i].phdrs;
        info.dlpi_phnum = g_mods[i].phnum;
        info.dlpi_adds = (uint64_t)g_nmods;
        info.dlpi_tls_modid = g_mods[i].mod_id;
        int r = (int)(int32_t)ol_call(c, cb_va, 3,
                                      (uint64_t)(uintptr_t)&info,
                                      (uint64_t)sizeof(info),
                                      data_va);
        if (r != 0) return r;
    }
    return 0;
}

/* ------------------------------------------------------------------ Multi-ELF64 loader */
static int map_one_elf(const char *path, const char *name, uint64_t fixed_bias, int is_exe)
{
    if (g_nmods >= MAX_MODS) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { ol_log("[elf] cannot open %s: %s", path, strerror(errno)); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(Elf64_Ehdr)) { close(fd); return -1; }
    size_t fsz = (size_t)st.st_size;
    uint8_t *file = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (file == MAP_FAILED) { ol_log("[elf] mmap file failed for %s", path); return -1; }

    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)file;
    if (memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0 || eh->e_ident[EI_CLASS] != ELFCLASS64 ||
        eh->e_machine != EM_X86_64) {
        ol_log("[elf] not an x86-64 ELF64 binary: %s", path);
        munmap(file, fsz);
        return -1;
    }

    ol_mod_t *m = &g_mods[g_nmods];
    memset(m, 0, sizeof *m);
    snprintf(m->name, sizeof m->name, "%s", name);
    m->mod_id = (uint32_t)(g_nmods + 1);
    m->is_exe = is_exe;
    m->bias = (eh->e_type == ET_DYN) ? fixed_bias : 0;
    m->file = file;
    m->file_sz = fsz;

    const Elf64_Phdr *ph = (const Elf64_Phdr *)(file + eh->e_phoff);
    m->phnum = eh->e_phnum;
    if (eh->e_phnum > 0) {
        m->phdrs = malloc((size_t)eh->e_phnum * sizeof(Elf64_Phdr));
        memcpy(m->phdrs, ph, (size_t)eh->e_phnum * sizeof(Elf64_Phdr));
    }

    uint64_t vmin = UINT64_MAX, vmax = 0;
    for (int i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type == PT_LOAD) {
            uint64_t lo = (m->bias + ph[i].p_vaddr) & ~0xFFFULL;
            uint64_t hi = (m->bias + ph[i].p_vaddr + ph[i].p_memsz + 0xFFFULL) & ~0xFFFULL;
            if (lo < vmin) vmin = lo;
            if (hi > vmax) vmax = hi;
        } else if (ph[i].p_type == PT_TLS && ph[i].p_memsz > 0) {
            m->tls_filesz = ph[i].p_filesz;
            m->tls_memsz = ph[i].p_memsz;
            size_t align = ph[i].p_align > 16 ? ph[i].p_align : 16;
            size_t sz = (ph[i].p_memsz + align - 1) & ~(align - 1);
            g_tls_total = (g_tls_total + sz + align - 1) & ~(align - 1);
            m->tls_tpoff = g_tls_total;
            if (ph[i].p_filesz > 0) {
                m->tls_template = malloc(ph[i].p_filesz);
                memcpy(m->tls_template, file + ph[i].p_offset, ph[i].p_filesz);
            }
        }
    }
    if (vmin >= vmax) { munmap(file, fsz); return -1; }

    size_t img_sz = (size_t)(vmax - vmin);
    int mflags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_FIXED_NOREPLACE
    mflags |= MAP_FIXED_NOREPLACE;
#else
    mflags |= MAP_FIXED;
#endif
    void *mapped = mmap((void *)(uintptr_t)vmin, img_sz, PROT_READ | PROT_WRITE, mflags, -1, 0);
    if (mapped == MAP_FAILED || (uint64_t)(uintptr_t)mapped != vmin) {
        ol_log("[elf] mmap %s at %#llx (%zu MB) failed: %s",
               name, (unsigned long long)vmin, img_sz >> 20, strerror(errno));
        munmap(file, fsz);
        return -1;
    }
    memset(mapped, 0, img_sz);

    for (int i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type != PT_LOAD) continue;
        if (ph[i].p_filesz > 0) {
            memcpy((void *)(uintptr_t)(m->bias + ph[i].p_vaddr),
                   file + ph[i].p_offset, ph[i].p_filesz);
        }
    }

    m->base = vmin;
    m->size = img_sz;
    m->entry = m->bias + eh->e_entry;

    const Elf64_Shdr *sh = (const Elf64_Shdr *)(file + eh->e_shoff);
    const char *shstr = (const char *)(file + sh[eh->e_shstrndx].sh_offset);
    const Elf64_Shdr *s_text = NULL, *s_fini = NULL, *s_init = NULL, *s_plt = NULL, *s_plt_got = NULL, *s_init_arr = NULL;

    for (int i = 0; i < eh->e_shnum; i++) {
        const char *nm = shstr + sh[i].sh_name;
        if (!strcmp(nm, ".text"))            s_text = &sh[i];
        else if (!strcmp(nm, ".init"))       s_init = &sh[i];
        else if (!strcmp(nm, ".fini"))       s_fini = &sh[i];
        else if (!strcmp(nm, ".plt"))        s_plt = &sh[i];
        else if (!strcmp(nm, ".plt.got"))    s_plt_got = &sh[i];
        else if (!strcmp(nm, ".init_array")) s_init_arr = &sh[i];
        else if (!strcmp(nm, ".dynsym"))     m->s_dynsym = &sh[i];
        else if (!strcmp(nm, ".dynstr"))     m->s_dynstr = &sh[i];
        else if (!strcmp(nm, ".rela.plt"))   m->s_relaplt = &sh[i];
        else if (!strcmp(nm, ".rela.dyn"))   m->s_reladyn = &sh[i];
        else if (!strcmp(nm, ".eh_frame"))   m->s_eh_frame = &sh[i];
    }

    if (!s_text || !m->s_dynsym || !m->s_dynstr) {
        ol_log("[elf] %s missing required sections", name);
        munmap(file, fsz);
        return -1;
    }

    uint64_t text_lo = m->bias + s_text->sh_addr;
    uint64_t text_hi = text_lo + s_text->sh_size;
    uint64_t fini_hi = s_fini ? (m->bias + s_fini->sh_addr + s_fini->sh_size) : 0;
    m->code_lo = text_lo;
    m->code_hi = (fini_hi > text_hi) ? fini_hi : text_hi;
    if (s_plt) {
        m->plt_lo = m->bias + s_plt->sh_addr;
        m->plt_hi = m->plt_lo + s_plt->sh_size;
    }
    if (s_plt_got) {
        uint64_t glo = m->bias + s_plt_got->sh_addr;
        uint64_t ghi = glo + s_plt_got->sh_size;
        if (!m->plt_lo || glo < m->plt_lo) m->plt_lo = glo;
        if (ghi > m->plt_hi) m->plt_hi = ghi;
    }
    if (s_init) {
        m->init_va = m->bias + s_init->sh_addr;
        m->init_sz = s_init->sh_size;
    }
    if (s_init_arr) {
        m->init_array_va = m->bias + s_init_arr->sh_addr;
        m->init_array_sz = s_init_arr->sh_size;
    }

    /* Export all defined dynamic symbols into global guest symbol table */
    const Elf64_Sym *dynsyms = (const Elf64_Sym *)(file + m->s_dynsym->sh_offset);
    size_t ndynsyms = m->s_dynsym->sh_size / sizeof(Elf64_Sym);
    const char *dynstr = (const char *)(uintptr_t)(m->bias + m->s_dynstr->sh_addr);
    int nexp = 0;
    for (size_t i = 0; i < ndynsyms; i++) {
        if (dynsyms[i].st_shndx == SHN_UNDEF || dynsyms[i].st_name == 0) continue;
        uint8_t bind = ELF64_ST_BIND(dynsyms[i].st_info);
        if (bind != STB_GLOBAL && bind != STB_WEAK) continue;
        uint8_t type = ELF64_ST_TYPE(dynsyms[i].st_info);
        const char *snm = dynstr + dynsyms[i].st_name;
        uint64_t sva = (type == STT_TLS) ? dynsyms[i].st_value : (m->bias + dynsyms[i].st_value);
        register_guest_sym(snm, sva, m->mod_id, bind == STB_WEAK ? 1 : 0, type);
        if (type == STT_FUNC && sva >= m->code_lo && sva < m->code_hi) {
            add_bt_sym(sva, dynsyms[i].st_size, snm);
        }
        nexp++;
    }

    if (is_exe) {
        ol_image_base = m->base;
        ol_image_size = m->size;
        ol_code_lo = m->code_lo;
        ol_code_hi = m->code_hi;
        ol_entry = m->entry;
    }

    ol_log("[elf] mapped %-20s id=%u base=%#llx sz=%zuMB code=%#llx..%#llx tls=%zu/%zu exp=%d",
           name, m->mod_id, (unsigned long long)m->base, (m->size + (1u << 20) - 1) >> 20,
           (unsigned long long)m->code_lo, (unsigned long long)m->code_hi,
           m->tls_filesz, m->tls_memsz, nexp);
    g_nmods++;
    return 0;
}

static uint64_t resolve_sym_for_reloc(const ol_mod_t *m, const Elf64_Sym *sym, const char *nm,
                                      uint32_t *mod_out, int *unimpl_cnt)
{
    if (mod_out) *mod_out = m->mod_id;
    if (!nm || !nm[0]) {
        return sym ? (m->bias + sym->st_value) : 0;
    }

    /* 1. Host data export (environ, stdin/stdout/stderr, etc.) */
    void *daddr = ol_find_data(nm);
    if (daddr) return (uint64_t)(uintptr_t)daddr;

    /* 2. Guest cross-module symbol table (libfmod <-> libfmodstudio <-> FieldsOfMistria) */
    uint64_t gva = 0;
    uint32_t gmod = 0;
    uint8_t  gtype = 0;
    if (find_guest_sym_full(nm, &gva, &gmod, &gtype)) {
        if (mod_out) *mod_out = gmod;
        return gva;
    }

    /* 3. Defined locally inside this module */
    if (sym && sym->st_shndx != SHN_UNDEF) {
        return m->bias + sym->st_value;
    }

    /* 4. Host HLE function export */
    ol_fn fn = ol_find_export(nm);
    if (fn) return ol_hostfn(nm, fn);
    if (nm[0] == 'g' && nm[1] == 'l' && nm[2] >= 'A' && nm[2] <= 'Z') {
        uint64_t gp = ol_gl_get_thunk_lazy(nm);
        if (gp) return gp;
    }

    /* 5. Weak undefined symbols -> 0 */
    if (sym && ELF64_ST_BIND(sym->st_info) == STB_WEAK) {
        return 0;
    }
    if (!strcmp(nm, "__gmon_start__") || !strcmp(nm, "_Jv_RegisterClasses") ||
        !strncmp(nm, "_ITM_", 5)) {
        return 0;
    }

    if (unimpl_cnt) (*unimpl_cnt)++;
    {
        static int ulog = 0;
        if (ulog < 128) { ol_log("[elf] UNRESOLVED: %s (in %s)", nm, m->name); ulog++; }
    }
    return ol_hostfn(nm, NULL);
}

static void apply_rela_table(const ol_mod_t *m, const Elf64_Shdr *s_rela,
                             const Elf64_Sym *dynsyms, size_t ndynsyms, const char *dynstr,
                             int *unimpl_cnt)
{
    if (!s_rela) return;
    const Elf64_Rela *rp = (const Elf64_Rela *)(m->file + s_rela->sh_offset);
    size_t nrp = s_rela->sh_size / sizeof(Elf64_Rela);

    for (size_t i = 0; i < nrp; i++) {
        uint32_t rt = ELF64_R_TYPE(rp[i].r_info);
        uint32_t si = ELF64_R_SYM(rp[i].r_info);
        const Elf64_Sym *sym = (si < ndynsyms) ? &dynsyms[si] : NULL;
        const char *nm = (sym && sym->st_name) ? (dynstr + sym->st_name) : "";
        uint64_t loc = m->bias + rp[i].r_offset;

        switch (rt) {
        case R_X86_64_NONE:
            break;
        case R_X86_64_RELATIVE: {
            uint64_t val = m->bias + (uint64_t)rp[i].r_addend;
            memcpy((void *)(uintptr_t)loc, &val, 8);
            break;
        }
        case R_X86_64_64: {
            uint64_t val = resolve_sym_for_reloc(m, sym, nm, NULL, unimpl_cnt) + (uint64_t)rp[i].r_addend;
            memcpy((void *)(uintptr_t)loc, &val, 8);
            break;
        }
        case R_X86_64_GLOB_DAT:
        case R_X86_64_JUMP_SLOT: {
            uint64_t val = resolve_sym_for_reloc(m, sym, nm, NULL, unimpl_cnt);
            memcpy((void *)(uintptr_t)loc, &val, 8);
            break;
        }
        case R_X86_64_COPY: {
            uint64_t src = resolve_sym_for_reloc(m, sym, nm, NULL, unimpl_cnt);
            if (src && sym && sym->st_size > 0) {
                memcpy((void *)(uintptr_t)loc, (const void *)(uintptr_t)src, sym->st_size);
            }
            break;
        }
        case R_X86_64_TPOFF64: {
            uint32_t tmod = m->mod_id;
            uint64_t sym_off = 0;
            if (nm[0] && find_guest_sym_full(nm, &sym_off, &tmod, NULL)) {
                /* resolved */
            } else if (sym) {
                sym_off = sym->st_value;
            }
            const ol_mod_t *tm = (tmod >= 1 && tmod <= (uint32_t)g_nmods) ? &g_mods[tmod - 1] : m;
            int64_t val = -(int64_t)tm->tls_tpoff + (int64_t)sym_off + rp[i].r_addend;
            memcpy((void *)(uintptr_t)loc, &val, 8);
            break;
        }
        case R_X86_64_DTPMOD64: {
            uint32_t tmod = m->mod_id;
            if (nm[0]) find_guest_sym_full(nm, NULL, &tmod, NULL);
            uint64_t val = (uint64_t)tmod;
            memcpy((void *)(uintptr_t)loc, &val, 8);
            break;
        }
        case R_X86_64_DTPOFF64: {
            uint64_t sym_off = sym ? sym->st_value : 0;
            if (nm[0]) find_guest_sym_full(nm, &sym_off, NULL, NULL);
            uint64_t val = sym_off + (uint64_t)rp[i].r_addend;
            memcpy((void *)(uintptr_t)loc, &val, 8);
            break;
        }
        default:
            ol_log("[elf] %s: unhandled reloc type %u sym=%s at %#llx",
                   m->name, rt, nm, (unsigned long long)loc);
            break;
        }
    }
}

/* Parse DWARF .eh_frame FDEs to give Cranelift exact function ranges on stripped ELFs */
static uint64_t *parse_eh_ranges(const ol_mod_t *m, size_t *out_count)
{
    *out_count = 0;
    if (!m->s_eh_frame || m->s_eh_frame->sh_size < 16) return NULL;
    const uint8_t *ef = m->file + m->s_eh_frame->sh_offset;
    size_t esz = m->s_eh_frame->sh_size;
    uint64_t ef_va = m->bias + m->s_eh_frame->sh_addr;

    size_t cap = 4096, cnt = 0;
    uint64_t *ranges = malloc(cap * 2 * sizeof(uint64_t));
    size_t pos = 0;

    while (pos + 4 <= esz) {
        uint32_t len32 = 0;
        memcpy(&len32, ef + pos, 4);
        if (len32 == 0) break;
        size_t hdr_sz = 4;
        uint64_t rec_len = len32;
        if (len32 == 0xffffffffu) {
            if (pos + 12 > esz) break;
            memcpy(&rec_len, ef + pos + 4, 8);
            hdr_sz = 12;
        }
        size_t next = pos + hdr_sz + (size_t)rec_len;
        if (next > esz || pos + hdr_sz + 4 > esz) break;
        uint32_t cie_id = 0;
        memcpy(&cie_id, ef + pos + hdr_sz, 4);
        if (cie_id != 0) {
            size_t fde_pc = pos + hdr_sz + 4;
            if (fde_pc + 8 <= next) {
                int32_t pc_rel = 0;
                uint32_t pc_rng = 0;
                memcpy(&pc_rel, ef + fde_pc, 4);
                memcpy(&pc_rng, ef + fde_pc + 4, 4);
                uint64_t lo = ef_va + fde_pc + (uint64_t)(int64_t)pc_rel;
                uint64_t hi = lo + pc_rng;
                if (pc_rng > 0 && lo >= m->code_lo && hi <= m->code_hi) {
                    if (cnt >= cap) {
                        cap *= 2;
                        ranges = realloc(ranges, cap * 2 * sizeof(uint64_t));
                    }
                    ranges[cnt * 2 + 0] = lo;
                    ranges[cnt * 2 + 1] = hi;
                    cnt++;
                }
            }
        }
        pos = next;
    }
    *out_count = cnt;
    return ranges;
}

int ol_load_fom_modules(const char *gamedir)
{
    /* Map all 3 PIE/ET_DYN ELF64 modules at deterministic 64-bit VAs safely above ART's
     * 32-bit Java heap (0x200000000 = 8 GiB) and matching jit/src/bin/aot_compile.rs. */
    static const struct { const char *file; uint64_t bias; int is_exe; } k_mods[] = {
        { "FieldsOfMistria",    0x200000000ULL, 1 },
        { "libfmod.so.14",      0x202000000ULL, 0 },
        { "libfmodstudio.so.14",0x203000000ULL, 0 },
    };
    const int n = (int)(sizeof(k_mods) / sizeof(k_mods[0]));

    for (int i = 0; i < n; i++) {
        char path[1280];
        snprintf(path, sizeof path, "%s/%s", gamedir, k_mods[i].file);
        if (map_one_elf(path, k_mods[i].file, k_mods[i].bias, k_mods[i].is_exe) != 0) {
            ol_log("[elf] FATAL: failed to map %s", path);
            return -1;
        }
    }

    if (g_syms && g_nsyms > 1) qsort(g_syms, g_nsyms, sizeof(sym_t), cmp_sym);

    int total_unimpl = 0;
    for (int i = 0; i < g_nmods; i++) {
        ol_mod_t *m = &g_mods[i];
        const Elf64_Sym *dynsyms = (const Elf64_Sym *)(m->file + m->s_dynsym->sh_offset);
        size_t ndynsyms = m->s_dynsym->sh_size / sizeof(Elf64_Sym);
        const char *dynstr = (const char *)(m->file + m->s_dynstr->sh_offset);
        int unimpl = 0;
        apply_rela_table(m, m->s_relaplt, dynsyms, ndynsyms, dynstr, &unimpl);
        apply_rela_table(m, m->s_reladyn, dynsyms, ndynsyms, dynstr, &unimpl);
        total_unimpl += unimpl;
        if (unimpl > 0) ol_log("[elf] %s: %d unresolved external relocs", m->name, unimpl);
    }

    char cdir[1200];
    snprintf(cdir, sizeof cdir, "%s/jit_cache", ol_userdir[0] ? ol_userdir : ".");
    mkdir(cdir, 0777);
    w64_jit_set_log_hook((void *)(uintptr_t)jit_log_cb);

    for (int i = 0; i < g_nmods; i++) {
        ol_mod_t *m = &g_mods[i];
        size_t nr = 0;
        uint64_t *ranges = parse_eh_ranges(m, &nr);
        int rc;
        if (i == 0) {
            rc = ol_jit_init_elf(m->base, (const uint8_t *)(uintptr_t)m->base, m->size,
                                 m->code_lo, m->code_hi, ranges, nr, cdir);
        } else {
            rc = ol_jit_add_elf(m->base, (const uint8_t *)(uintptr_t)m->base, m->size,
                                m->code_lo, m->code_hi, ranges, nr);
        }
        free(ranges);
        munmap(m->file, m->file_sz);
        m->file = NULL;
        m->file_sz = 0;
        if (rc != 0) {
            ol_log("[jit] failed to register %s (%d)", m->name, rc);
            return -1;
        }
    }

    uint64_t comp = 0, cached = 0;
    w64_jit_stats(&comp, &cached);
    ol_log("[jit] Fields of Mistria Lazy JIT ready (%d modules, tls=%zuB, unimpl=%d, cached=%llu)",
           g_nmods, g_tls_total, total_unimpl, (unsigned long long)cached);
    return 0;
}

void ol_run_so_inits(void)
{
    SeCpu *c = ol_thread_cpu();
    /* Run libfmod.so.14 (idx 1) then libfmodstudio.so.14 (idx 2) constructors */
    for (int i = 1; i < g_nmods; i++) {
        ol_mod_t *m = &g_mods[i];
        ol_log("[init] running constructors for %s (.init=%#llx, .init_array=%zu entries)",
               m->name, (unsigned long long)m->init_va, (size_t)(m->init_array_sz / 8));
        if (m->init_va && m->init_sz > 0) {
            run_init_section(c, m->init_va, m->init_sz, m->code_lo, m->code_hi);
        }
        if (m->init_array_va && m->init_array_sz > 0) {
            size_t cnt = m->init_array_sz / 8;
            const uint64_t *arr = (const uint64_t *)(uintptr_t)m->init_array_va;
            for (size_t k = 0; k < cnt; k++) {
                uint64_t fn = arr[k];
                if (fn && fn != UINT64_MAX) {
                    ol_call(c, fn, 0);
                }
            }
        }
    }
    ol_log("[init] shared library constructors complete");
}

void ol_run_exe_inits(SeCpu *c, int argc, uint64_t argv_va, uint64_t envp_va)
{
    if (g_nmods <= 0) return;
    ol_mod_t *m = &g_mods[0];
    if (m->init_va && m->init_sz > 0) {
        run_init_section(c, m->init_va, m->init_sz, m->code_lo, m->code_hi);
    }
    if (m->init_array_va && m->init_array_sz > 0) {
        size_t cnt = m->init_array_sz / 8;
        const uint64_t *arr = (const uint64_t *)(uintptr_t)m->init_array_va;
        ol_log("[init] running %s .init_array (%zu entries)", m->name, cnt);
        for (size_t k = 0; k < cnt; k++) {
            uint64_t fn = arr[k];
            if (fn && fn != UINT64_MAX) {
                ol_call(c, fn, 3, (uint64_t)argc, argv_va, envp_va);
            }
        }
    }
}

int ol_run(int argc, char **argv)
{
    ol_run_so_inits();

    SeCpu *c = ol_thread_cpu();
    uint64_t rsp = (c->r[R_RSP] - 512ull) & ~15ull;
    uint64_t *sp = (uint64_t *)(uintptr_t)rsp;
    int k = 0;
    sp[k++] = (uint64_t)argc;
    for (int i = 0; i < argc; i++) sp[k++] = (uint64_t)(uintptr_t)argv[i];
    sp[k++] = 0;
    sp[k++] = 0;
    c->r[R_RSP] = rsp;
    c->r[R_RDX] = 0;

    ol_log("[run] entering FieldsOfMistria _start at %#llx (argc=%d argv[0]=%s)",
           (unsigned long long)ol_entry, argc, argc > 0 ? argv[0] : "");
    int32_t rc = w64_jit_call(c, ol_entry);
    ol_log("[run] _start returned rc=%d rax=%#llx", rc, (unsigned long long)c->r[R_RAX]);
    return (int)c->r[R_RAX];
}
