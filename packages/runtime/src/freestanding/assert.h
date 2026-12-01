#ifndef _SCR_FREESTANDING_ASSERT_H
#define _SCR_FREESTANDING_ASSERT_H

#ifdef NDEBUG
#define assert(expr) ((void)0)
#else
#define assert(expr) ((expr) ? (void)0 : __builtin_trap())
#endif

#ifndef static_assert
#define static_assert _Static_assert
#endif

#endif
