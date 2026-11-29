import ctypes
import mmap
import os
from pathlib import Path


def discard_file_pages(stream, offset=0, length=0):
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(stream.fileno(), offset, length, os.POSIX_FADV_DONTNEED)


def release_private_mapping(array):
    array.flush()
    if hasattr(array._mmap, "madvise"):
        array._mmap.madvise(mmap.MADV_DONTNEED)
    if hasattr(os, "posix_fadvise"):
        with Path(array.filename).open("rb") as stream:
            discard_file_pages(stream)


def release_mapping_range(array, begin, end, *, write=False):
    if not isinstance(array.base, mmap.mmap) or not array.flags.c_contiguous:
        raise ValueError('范围释放需要完整连续的磁盘映射')
    if not 0 <= begin <= end <= array.nbytes:
        raise ValueError('映射释放范围超出数组')
    if begin == end:
        return 0
    mapping = array._mmap
    offset = array.offset % mmap.ALLOCATIONGRANULARITY
    first, last = offset+begin, offset+end
    if write:
        low = first//mmap.ALLOCATIONGRANULARITY*mmap.ALLOCATIONGRANULARITY
        high = min(len(mapping), ((last+mmap.PAGESIZE-1)//mmap.PAGESIZE)*mmap.PAGESIZE)
        mapping.flush(low, high-low)
    # 边界页可能含下一段数据，只回收完整完成的页。
    low = ((first+mmap.PAGESIZE-1)//mmap.PAGESIZE)*mmap.PAGESIZE
    high = last//mmap.PAGESIZE*mmap.PAGESIZE
    if high > low:
        if hasattr(mapping, 'madvise'):
            mapping.madvise(mmap.MADV_DONTNEED, low, high-low)
        with Path(array.filename).open('rb') as stream:
            discard_file_pages(stream, array.offset-offset+low, high-low)
    return end-begin


def release_process_working_set(mapped_bytes):
    if os.name == "nt" and mapped_bytes > 64 * 1024 ** 2:
        # 只回收当前进程的可分页工作集；已写回的映射保持有效。
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
        psapi.EmptyWorkingSet.restype = ctypes.c_int
        if not psapi.EmptyWorkingSet(kernel.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())
