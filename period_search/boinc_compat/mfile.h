/* Minimal BOINC compatibility shim for standalone macOS builds. */
#ifndef BOINC_COMPAT_MFILE_H
#define BOINC_COMPAT_MFILE_H

#include <stdio.h>

class MFILE {
public:
    MFILE();
    ~MFILE();
    int open(const char* path, const char* mode);
    int printf(const char* fmt, ...);
    int flush();
    int close();
private:
    FILE* f;
};

#endif
