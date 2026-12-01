#ifndef _SCR_FREESTANDING_UNISTD_H
#define _SCR_FREESTANDING_UNISTD_H

#include <stddef.h>
#include <sys/types.h>

char *getcwd(char *buf, size_t size);
int isatty(int fd);
pid_t getpid(void);

#endif
