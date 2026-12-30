/* Minimal BOINC compatibility shim for standalone macOS builds.
 *
 * Implements the subset of the BOINC API used by period_search_BOINC.cpp.
 * The application runs in "standalone" mode: logical filenames map directly
 * to the current working directory and no scheduler/checkpointing is used.
 */
#include "boinc_api.h"
#include "mfile.h"
#include "util.h"

#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/time.h>

int boinc_init() {
    return 0;
}

void boinc_finish(int status) {
    exit(status);
}

int boinc_is_standalone() {
    return 1;
}

void boinc_fraction_done(double) {
}

double boinc_get_fraction_done() {
    return 0.0;
}

double boinc_worker_thread_cpu_time() {
    return 0.0;
}

void boinc_get_status(BOINC_STATUS* status) {
    if (status) {
        memset(status, 0, sizeof(*status));
    }
}

int boinc_time_to_checkpoint() {
    return 0;
}

void boinc_checkpoint_completed() {
}

char* boinc_msg_prefix(char* buf, int len) {
    if (buf && len > 0) {
        snprintf(buf, len, "[boinc] ");
    }
    return buf;
}

int boinc_resolve_filename(const char* logical_name, char* physical_name, int len) {
    if (!logical_name || !physical_name || len <= 0) {
        return -1;
    }
    snprintf(physical_name, len, "%s", logical_name);
    return 0;
}

int boinc_resolve_filename_s(const char* logical_name, std::string& physical_name) {
    if (!logical_name) {
        return -1;
    }
    physical_name = logical_name;
    return 0;
}

FILE* boinc_fopen(const char* path, const char* mode) {
    return fopen(path, mode);
}

int boinc_rename(const char* old_name, const char* new_name) {
    return rename(old_name, new_name);
}

void boinc_register_timer_callback(void (*)()) {
}

void* boinc_graphics_make_shmem(const char*, int) {
    return NULL;
}

void boinc_finish_diag() {
}

double dtime() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec / 1e6;
}

MFILE::MFILE() : f(NULL) {
}

MFILE::~MFILE() {
    if (f) {
        fclose(f);
        f = NULL;
    }
}

int MFILE::open(const char* path, const char* mode) {
    if (f) {
        fclose(f);
    }
    f = fopen(path, mode);
    return f ? 0 : 1;
}

int MFILE::printf(const char* fmt, ...) {
    if (!f) {
        return -1;
    }
    va_list ap;
    va_start(ap, fmt);
    int ret = vfprintf(f, fmt, ap);
    va_end(ap);
    return ret;
}

int MFILE::flush() {
    if (!f) {
        return -1;
    }
    return fflush(f);
}

int MFILE::close() {
    if (!f) {
        return -1;
    }
    int ret = fclose(f);
    f = NULL;
    return ret;
}
