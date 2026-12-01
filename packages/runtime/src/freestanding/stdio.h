#ifndef _SCR_FREESTANDING_STDIO_H
#define _SCR_FREESTANDING_STDIO_H

#include <stdarg.h>
#include <stddef.h>

typedef struct _scr_freestanding_FILE FILE;

extern FILE *stdin;
extern FILE *stdout;
extern FILE *stderr;

#define EOF (-1)
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2

int snprintf(char *restrict str, size_t size, const char *restrict format, ...);
int vsnprintf(char *restrict str, size_t size, const char *restrict format, va_list ap);
int sprintf(char *restrict str, const char *restrict format, ...);
int vsprintf(char *restrict str, const char *restrict format, va_list ap);
int fprintf(FILE *restrict stream, const char *restrict format, ...);
int vfprintf(FILE *restrict stream, const char *restrict format, va_list ap);
int printf(const char *restrict format, ...);
size_t fwrite(const void *restrict ptr, size_t size, size_t nmemb, FILE *restrict stream);
size_t fread(void *restrict ptr, size_t size, size_t nmemb, FILE *restrict stream);
int fputs(const char *restrict s, FILE *restrict stream);
int fputc(int c, FILE *restrict stream);
int puts(const char *s);
int putchar(int c);
int fflush(FILE *stream);
FILE *fopen(const char *restrict pathname, const char *restrict mode);
int fclose(FILE *stream);
int ferror(FILE *stream);
void clearerr(FILE *stream);

#endif
