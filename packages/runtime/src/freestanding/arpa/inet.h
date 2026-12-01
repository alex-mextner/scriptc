#ifndef _SCR_FREESTANDING_ARPA_INET_H
#define _SCR_FREESTANDING_ARPA_INET_H

#include <stdint.h>

#define AF_INET 2
#define AF_INET6 10

struct in_addr {
  uint32_t s_addr;
};

struct in6_addr {
  uint8_t s6_addr[16];
};

int inet_pton(int af, const char *restrict src, void *restrict dst);

#endif
