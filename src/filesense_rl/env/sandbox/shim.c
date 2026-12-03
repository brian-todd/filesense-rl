/*
 * FileSense sandbox shim, loaded into every model command via LD_PRELOAD.
 *
 * The episode tree is written to disk shifted into the real-time frame
 * (disk = spec + OFFSET), so timestamps the kernel assigns during the episode
 * (mkdir, touch, mv into a dir, ...) are consistent with the tree. This shim
 * shifts everything the model can observe back into the spec frame:
 *
 *   - clock reads (time, gettimeofday, clock_gettime, timespec_get) return
 *     real - OFFSET, so "now" starts at the spec's `now` and advances;
 *   - stat/statx results report atime/mtime/ctime/btime minus OFFSET;
 *   - explicit timestamps passed to utimensat & co. get OFFSET added, so
 *     `touch -d 2024-01-01` lands in the same frame;
 *   - untouched files (kernel ctime <= MAT_END) report the spec ctime stored
 *     in the user.filesense.ctime xattr (or mtime, if there is none);
 *   - sparse regular files report fully allocated blocks, and directories
 *     (every one, not only the tree's) report 4096 bytes like ext4, so
 *     du / ls -s / stat look normal and the same on any host.
 *
 * Environment: FILESENSE_OFFSET_S (whole seconds), FILESENSE_MAT_END_NS, and
 * FILESENSE_TREE_DEV. Time and block fixups apply only to the tree's filesystem, so
 * system files keep their fixed image timestamps instead of drifting with the offset.
 * Without the variables the shim only applies the block and directory-size fixups.
 *
 * Only display changes; verifiers read raw disk state without the shim.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/time.h>
#include <sys/xattr.h>
#include <time.h>
#include <utime.h>

#define NS_PER_S 1000000000LL
#define XATTR_CTIME "user.filesense.ctime"

static int64_t g_offset_s;            /* real - spec, whole seconds */
static int64_t g_mat_end_ns = INT64_MIN; /* real ns when the tree was written */
static long long g_tree_dev = -1;      /* st_dev of the tree; -1 = every filesystem */
static int g_ready;

static void init(void) {
    if (g_ready) return;
    const char *o = getenv("FILESENSE_OFFSET_S");
    const char *m = getenv("FILESENSE_MAT_END_NS");
    const char *d = getenv("FILESENSE_TREE_DEV");
    if (o) g_offset_s = strtoll(o, NULL, 10);
    if (m) g_mat_end_ns = strtoll(m, NULL, 10);
    if (d) g_tree_dev = strtoll(d, NULL, 10);
    g_ready = 1;
}

__attribute__((constructor)) static void shim_ctor(void) { init(); }

#define REAL(name)                                                   \
    static __typeof__(&name) real_##name;                            \
    if (!real_##name) real_##name = (__typeof__(&name))dlsym(RTLD_NEXT, #name)

/* ---------- where a stat call looked, so we can fetch the ctime xattr ---------- */

struct where {
    int fd;           /* >= 0: use fgetxattr on this fd */
    int dirfd;        /* for relative paths */
    const char *path;
    int nofollow;
};

static int lookup_ctime(const struct where *w, int64_t *out) {
    char buf[32];
    ssize_t n;
    int saved = errno;
    if (w->fd >= 0) {
        n = fgetxattr(w->fd, XATTR_CTIME, buf, sizeof buf - 1);
    } else {
        char tmp[PATH_MAX + 32];
        const char *p = (w->path && w->path[0]) ? w->path : ".";
        if (p[0] != '/' && w->dirfd != AT_FDCWD) {
            int len = snprintf(tmp, sizeof tmp, "/proc/self/fd/%d/%s", w->dirfd, p);
            if (len < 0 || (size_t)len >= sizeof tmp) {
                errno = saved;
                return -1;
            }
            p = tmp;
        }
        n = w->nofollow ? lgetxattr(p, XATTR_CTIME, buf, sizeof buf - 1)
                        : getxattr(p, XATTR_CTIME, buf, sizeof buf - 1);
    }
    errno = saved;
    if (n <= 0) return -1;
    buf[n] = '\0';
    char *end;
    long long v = strtoll(buf, &end, 10);
    if (end == buf) return -1;
    *out = v;
    return 0;
}

/* ---------- the one place display values are computed ---------- */

struct view {
    long long dev;
    mode_t mode;
    int64_t size, blocks;
    int64_t atime, mtime, ctime, btime; /* ns; btime < 0 means absent */
};

static void fix_view(struct view *v, const struct where *w) {
    init();
    /* Every directory, the tree's or the image's (`..` of home is /home): its size
     * otherwise depends on the host's Docker storage (8 bytes on btrfs, 4096 on ext4). */
    if (S_ISDIR(v->mode)) {
        v->size = 4096;
        v->blocks = 8;
    }
    if (g_tree_dev >= 0 && v->dev != g_tree_dev) return; /* not the tree: leave as is */
    if (S_ISREG(v->mode) && v->size > v->blocks * 512)
        v->blocks = ((v->size + 4095) / 4096) * 8;
    int64_t off = g_offset_s * NS_PER_S;
    int untouched = v->ctime <= g_mat_end_ns;
    v->atime -= off;
    v->mtime -= off;
    if (untouched) {
        int64_t spec_ctime;
        v->ctime = (!S_ISLNK(v->mode) && lookup_ctime(w, &spec_ctime) == 0) ? spec_ctime
                                                                              : v->mtime;
        if (v->btime >= 0) v->btime = v->ctime < v->mtime ? v->ctime : v->mtime;
    } else {
        v->ctime -= off;
        if (v->btime >= 0) v->btime -= off;
    }
}

static inline int64_t ts_ns(struct timespec t) { return (int64_t)t.tv_sec * NS_PER_S + t.tv_nsec; }

static inline struct timespec ns_ts(int64_t n) {
    struct timespec t;
    t.tv_sec = n / NS_PER_S;
    t.tv_nsec = n % NS_PER_S;
    if (t.tv_nsec < 0) {
        t.tv_nsec += NS_PER_S;
        t.tv_sec -= 1;
    }
    return t;
}

#define FIX_STAT(st, w)                                                        \
    do {                                                                       \
        struct view v_ = {(long long)(st)->st_dev, (st)->st_mode,             \
                          (st)->st_size, (st)->st_blocks,                      \
                          ts_ns((st)->st_atim), ts_ns((st)->st_mtim),          \
                          ts_ns((st)->st_ctim), -1};                           \
        fix_view(&v_, (w));                                                    \
        (st)->st_size = v_.size;                                               \
        (st)->st_blocks = v_.blocks;                                           \
        (st)->st_atim = ns_ts(v_.atime);                                       \
        (st)->st_mtim = ns_ts(v_.mtime);                                       \
        (st)->st_ctim = ns_ts(v_.ctime);                                       \
    } while (0)

static inline int64_t sx_ns(struct statx_timestamp t) { return t.tv_sec * NS_PER_S + t.tv_nsec; }

static inline struct statx_timestamp ns_sx(int64_t n) {
    struct timespec t = ns_ts(n);
    struct statx_timestamp s;
    memset(&s, 0, sizeof s);
    s.tv_sec = t.tv_sec;
    s.tv_nsec = (uint32_t)t.tv_nsec;
    return s;
}

/* ---------- stat family ---------- */

int stat(const char *path, struct stat *st) {
    REAL(stat);
    int r = real_stat(path, st);
    if (r == 0) {
        struct where w = {-1, AT_FDCWD, path, 0};
        FIX_STAT(st, &w);
    }
    return r;
}

int lstat(const char *path, struct stat *st) {
    REAL(lstat);
    int r = real_lstat(path, st);
    if (r == 0) {
        struct where w = {-1, AT_FDCWD, path, 1};
        FIX_STAT(st, &w);
    }
    return r;
}

int fstat(int fd, struct stat *st) {
    REAL(fstat);
    int r = real_fstat(fd, st);
    if (r == 0) {
        struct where w = {fd, AT_FDCWD, NULL, 0};
        FIX_STAT(st, &w);
    }
    return r;
}

static struct where at_where(int dirfd, const char *path, int flags) {
    struct where w = {-1, dirfd, path, (flags & AT_SYMLINK_NOFOLLOW) != 0};
    if ((flags & AT_EMPTY_PATH) && path && path[0] == '\0') {
        if (dirfd == AT_FDCWD) w.path = ".";
        else w.fd = dirfd;
    }
    return w;
}

int fstatat(int dirfd, const char *path, struct stat *st, int flags) {
    REAL(fstatat);
    int r = real_fstatat(dirfd, path, st, flags);
    if (r == 0) {
        struct where w = at_where(dirfd, path, flags);
        FIX_STAT(st, &w);
    }
    return r;
}

int stat64(const char *path, struct stat64 *st) {
    REAL(stat64);
    int r = real_stat64(path, st);
    if (r == 0) {
        struct where w = {-1, AT_FDCWD, path, 0};
        FIX_STAT(st, &w);
    }
    return r;
}

int lstat64(const char *path, struct stat64 *st) {
    REAL(lstat64);
    int r = real_lstat64(path, st);
    if (r == 0) {
        struct where w = {-1, AT_FDCWD, path, 1};
        FIX_STAT(st, &w);
    }
    return r;
}

int fstat64(int fd, struct stat64 *st) {
    REAL(fstat64);
    int r = real_fstat64(fd, st);
    if (r == 0) {
        struct where w = {fd, AT_FDCWD, NULL, 0};
        FIX_STAT(st, &w);
    }
    return r;
}

int fstatat64(int dirfd, const char *path, struct stat64 *st, int flags) {
    REAL(fstatat64);
    int r = real_fstatat64(dirfd, path, st, flags);
    if (r == 0) {
        struct where w = at_where(dirfd, path, flags);
        FIX_STAT(st, &w);
    }
    return r;
}

int statx(int dirfd, const char *path, int flags, unsigned int mask, struct statx *sx) {
    REAL(statx);
    int r = real_statx(dirfd, path, flags, mask, sx);
    if (r == 0) {
        struct where w = at_where(dirfd, path, flags);
        struct view v = {(long long)makedev(sx->stx_dev_major, sx->stx_dev_minor),
                         sx->stx_mode,
                         (int64_t)sx->stx_size,
                         (int64_t)sx->stx_blocks,
                         sx_ns(sx->stx_atime),
                         sx_ns(sx->stx_mtime),
                         sx_ns(sx->stx_ctime),
                         (sx->stx_mask & STATX_BTIME) ? sx_ns(sx->stx_btime) : -1};
        fix_view(&v, &w);
        sx->stx_size = (uint64_t)v.size;
        sx->stx_blocks = (uint64_t)v.blocks;
        sx->stx_atime = ns_sx(v.atime);
        sx->stx_mtime = ns_sx(v.mtime);
        sx->stx_ctime = ns_sx(v.ctime);
        if (sx->stx_mask & STATX_BTIME) sx->stx_btime = ns_sx(v.btime);
    }
    return r;
}

/* ---------- setting timestamps: explicit values move into the disk frame ---------- */

static void to_disk(struct timespec *t) {
    init();
    if (t->tv_nsec != UTIME_NOW && t->tv_nsec != UTIME_OMIT) t->tv_sec += g_offset_s;
}

int utimensat(int dirfd, const char *path, const struct timespec times[2], int flags) {
    REAL(utimensat);
    if (!times) return real_utimensat(dirfd, path, times, flags);
    struct timespec t[2] = {times[0], times[1]};
    to_disk(&t[0]);
    to_disk(&t[1]);
    return real_utimensat(dirfd, path, t, flags);
}

int futimens(int fd, const struct timespec times[2]) {
    REAL(futimens);
    if (!times) return real_futimens(fd, times);
    struct timespec t[2] = {times[0], times[1]};
    to_disk(&t[0]);
    to_disk(&t[1]);
    return real_futimens(fd, t);
}

#define SHIFT_TV(src, dst)                                  \
    struct timeval dst[2];                                  \
    if (src) {                                              \
        init();                                             \
        dst[0] = src[0];                                    \
        dst[1] = src[1];                                    \
        dst[0].tv_sec += g_offset_s;                        \
        dst[1].tv_sec += g_offset_s;                        \
    }

int utimes(const char *path, const struct timeval tv[2]) {
    REAL(utimes);
    SHIFT_TV(tv, t);
    return real_utimes(path, tv ? t : NULL);
}

int lutimes(const char *path, const struct timeval tv[2]) {
    REAL(lutimes);
    SHIFT_TV(tv, t);
    return real_lutimes(path, tv ? t : NULL);
}

int futimes(int fd, const struct timeval tv[2]) {
    REAL(futimes);
    SHIFT_TV(tv, t);
    return real_futimes(fd, tv ? t : NULL);
}

int utime(const char *path, const struct utimbuf *b) {
    REAL(utime);
    if (!b) return real_utime(path, b);
    init();
    struct utimbuf u = {b->actime + g_offset_s, b->modtime + g_offset_s};
    return real_utime(path, &u);
}

/* ---------- the clock: starts at the spec's `now` and advances ----------
 * glibc declares the out-pointers below nonnull, so they are not NULL-checked. */

int clock_gettime(clockid_t id, struct timespec *ts) {
    REAL(clock_gettime);
    int r = real_clock_gettime(id, ts);
    if (r == 0 && (id == CLOCK_REALTIME || id == CLOCK_REALTIME_COARSE)) {
        init();
        ts->tv_sec -= g_offset_s;
    }
    return r;
}

time_t time(time_t *out) {
    REAL(clock_gettime);
    struct timespec ts;
    real_clock_gettime(CLOCK_REALTIME, &ts);
    init();
    time_t v = ts.tv_sec - g_offset_s;
    if (out) *out = v;
    return v;
}

int gettimeofday(struct timeval *restrict tv, void *restrict tz) {
    REAL(gettimeofday);
    int r = real_gettimeofday(tv, tz);
    if (r == 0) {
        init();
        tv->tv_sec -= g_offset_s;
    }
    return r;
}

int timespec_get(struct timespec *ts, int base) {
    REAL(timespec_get);
    int r = real_timespec_get(ts, base);
    if (r == TIME_UTC) {
        init();
        ts->tv_sec -= g_offset_s;
    }
    return r;
}
