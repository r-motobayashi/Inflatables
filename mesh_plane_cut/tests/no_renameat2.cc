#include <cerrno>
#include <cstdlib>
#include <sys/syscall.h>

extern "C" long __wrap_syscall(long number, ...) {
    if (number != SYS_renameat2)
        std::abort();
    errno = EINVAL;  // Lustre's response to the unsupported RENAME_NOREPLACE flag.
    return -1;
}
