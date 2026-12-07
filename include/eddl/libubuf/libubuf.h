#pragma once

#include <stdint.h>

void *ubuf_create(size_t size, int pool);
uintptr_t ubuf_get_phys(void *buf);
size_t ubuf_get_size(void *buf);
int ubuf_sync(void);
int ubuf_destroy(void *);