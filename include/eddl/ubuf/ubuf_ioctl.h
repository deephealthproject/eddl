#pragma once
#define UBUF_GET_PHYS	_IOWR('b', 1, uint64_t)
#define UBUF_GET_SIZE	_IOWR('b', 2, uint64_t)
#define UBUF_SYNC	_IO('b', 3)

