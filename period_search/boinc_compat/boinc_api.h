/* Minimal BOINC compatibility shim for standalone macOS builds.
 *
 * Provides the subset of the BOINC API used by period_search_BOINC.cpp so the
 * application can be compiled and run without the full BOINC source tree.
 */
#ifndef BOINC_COMPAT_API_H
#define BOINC_COMPAT_API_H

#include <stdio.h>
#include <string>

struct BOINC_STATUS {
    int no_heartbeat;
    int suspended;
    int network_suspended;
    int quit_request;
    int abort_request;
    int graphics_request;
    int suspend_request;
    int network_suspend_request;
};

int boinc_init();
void boinc_finish(int status);
int boinc_is_standalone();
void boinc_fraction_done(double fraction_done);
double boinc_get_fraction_done();
double boinc_worker_thread_cpu_time();
void boinc_get_status(BOINC_STATUS* status);
int boinc_time_to_checkpoint();
void boinc_checkpoint_completed();
char* boinc_msg_prefix(char* buf, int len);
int boinc_resolve_filename(const char* logical_name, char* physical_name, int len);
int boinc_resolve_filename_s(const char* logical_name, std::string& physical_name);
FILE* boinc_fopen(const char* path, const char* mode);
int boinc_rename(const char* old_name, const char* new_name);
void boinc_register_timer_callback(void (*callback)());
void* boinc_graphics_make_shmem(const char* app_name, int size);
void boinc_finish_diag();

#endif
