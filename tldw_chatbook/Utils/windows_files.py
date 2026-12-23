"""Handle-relative Windows/NTFS operations for private storage and recovery.

This is a *local* os facade, never a patch to Python's os module. Names beneath
pinned directories use NtCreateFile(RootDirectory); every component refuses
reparse points. Security metadata is a conservative projection of the actual
owner SID and DACL, not Windows' synthetic POSIX permission bits. UID 1000 means
the process token user, UID 0 means SYSTEM/Administrators/TrustedInstaller.

Only local NTFS is supported. All native handles use FILE_WRITE_THROUGH. Directory barriers issue normal
NtFlushBuffersFileEx requests (data, metadata and device synchronization); files
additionally use FlushFileBuffers. Failures are propagated. See:
https://learn.microsoft.com/windows/win32/api/fileapi/nf-fileapi-createfilew
https://learn.microsoft.com/windows/win32/api/winternl/nf-winternl-ntcreatefile
https://learn.microsoft.com/windows/win32/api/winbase/ns-winbase-file_rename_info
"""

from __future__ import annotations

import contextlib
import ctypes as C
import errno
import functools
import ntpath
import os as _os
import platform
import re
import stat as _stat
import struct
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, BinaryIO

_U32 = C.c_uint32
_I32 = C.c_int32
_U16 = C.c_uint16
_P = C.c_void_p
_HANDLE = _P
_SYSTEM_SIDS = frozenset(
    {
        "S-1-5-18",
        "S-1-5-32-544",
        "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464",
    }
)
_OWNER_RIGHTS_SID = "S-1-3-4"
_READ_CONTROL = 0x20000
_WRITE_DAC = 0x40000
_DELETE = 0x10000
_SYNCHRONIZE = 0x100000
_READ_ATTRIBUTES = 0x80
_WRITE_ATTRIBUTES = 0x100
_WRITE_THROUGH = 2
_REPARSE = 0x400
_DIRECTORY = 0x10
_SHARE_ALL = 7
_SHARE_READ_WRITE = 3  # no FILE_SHARE_DELETE: the folder chain cannot move
_VOLUME_GUID_ROOT = r"\\\\\?\\Volume\{[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\}\\"
_FILE_RENAME_REPLACE_IF_EXISTS = 0x00000001
_FILE_RENAME_POSIX_SEMANTICS = 0x00000002
_FILE_RENAME_INFORMATION_EX = 65
_EPOCH_100NS = 116444736000000000
#: The largest security descriptor whose decoding is retained (see
#: _Native.security): also the buffer its ordinary read hands the kernel.
_SECURITY_DESCRIPTOR_BYTES = 4096


class _UnicodeString(C.Structure):
    _fields_ = [("Length", _U16), ("MaximumLength", _U16), ("Buffer", _P)]


class _ObjectAttributes(C.Structure):
    _fields_ = [
        ("Length", _U32),
        ("RootDirectory", _HANDLE),
        ("ObjectName", C.POINTER(_UnicodeString)),
        ("Attributes", _U32),
        ("SecurityDescriptor", _P),
        ("SecurityQualityOfService", _P),
    ]


class _IOStatus(C.Structure):
    _fields_ = [("Status", _P), ("Information", C.c_size_t)]


class _FileInfo(C.Structure):
    _fields_ = [
        ("attributes", _U32),
        ("created", _U32 * 2),
        ("accessed", _U32 * 2),
        ("written", _U32 * 2),
        ("volume", _U32),
        ("size_high", _U32),
        ("size_low", _U32),
        ("links", _U32),
        ("index_high", _U32),
        ("index_low", _U32),
    ]


class _BasicInfo(C.Structure):
    _fields_ = [
        ("created", C.c_int64),
        ("accessed", C.c_int64),
        ("written", C.c_int64),
        ("changed", C.c_int64),
        ("attributes", _U32),
    ]


class _RenameInfo(C.Structure):
    # Ex uses ULONG Flags; legacy BOOLEAN ReplaceIfExists occupies its low byte,
    # followed by zero padding to the same RootDirectory alignment.
    _fields_ = [
        ("flags", _U32),
        ("root", _HANDLE),
        ("length", _U32),
        ("name", _U16 * 1),
    ]


class _FileIdDescriptor(C.Structure):
    _fields_ = [("size", _U32), ("kind", _U32), ("identifier", C.c_uint64 * 2)]


class _Overlapped(C.Structure):
    _fields_ = [
        ("Internal", C.c_size_t),
        ("InternalHigh", C.c_size_t),
        ("Offset", _U32),
        ("OffsetHigh", _U32),
        ("hEvent", _HANDLE),
    ]


#: Names ``_component`` has accepted. Whether a name is one ordinary filename
#: depends on its characters alone, and the app asks about the same few dozen
#: names all day: one approved-edit turn split 7,656 paths and checked 108,960
#: components, about 2.4 us each by the character scans below, about a quarter
#: of a second of the turn
#: (TASK-40608, counted 2026-11-26). An accepted name now costs one set lookup.
#: Refused names are never remembered, and neither is a name longer than NTFS
#: allows for one component, so the set is bounded in size as well as in
#: count. Emptied when full: refilling costs one scan a name.
_ACCEPTED_COMPONENTS: set[str] = set()
_ACCEPTED_COMPONENTS_LIMIT = 4096
_COMPONENT_MAX_LENGTH = 255


def _component(name: str) -> str:
    """Require one unambiguous ordinary filename; reject NT namespaces and ADS."""
    if type(name) is str and name in _ACCEPTED_COMPONENTS:
        return name
    # Kept explicit for Python 3.11/3.12, which lack ntpath.isreserved.
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or any(char in name for char in '/\\:\x00<>|?*"')
        or any(ord(char) < 32 for char in name)
        or name[-1] in " ."
    ):
        raise ValueError("invalid_windows_component")
    base = name.split(".", 1)[0].upper()
    if base in {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} or (
        len(base) == 4 and base[:3] in {"COM", "LPT"} and base[3] in "123456789¹²³"
    ):
        raise ValueError("reserved_windows_component")
    if type(name) is str and len(name) <= _COMPONENT_MAX_LENGTH:
        if len(_ACCEPTED_COMPONENTS) >= _ACCEPTED_COMPONENTS_LIMIT:
            _ACCEPTED_COMPONENTS.clear()
        _ACCEPTED_COMPONENTS.add(name)
    return name


def _acl_mode(
    aces: list[tuple[int, int, int, str]],
    current_sid: str,
    *,
    is_directory: bool,
    owner_sid: str | None = None,
) -> int:
    """Conservatively project effective public grants; never assume deny order.

    Administrative principals are trusted like POSIX root. Public inherit-only
    grants set privacy exposure bits (044), requiring private leaves to harden
    before ordinary SQLite/pathlib children can inherit those grants. They do
    not set destructive ancestor bits (022), since they do not apply here. Unknown/callback/object ACEs fail privacy closed.
    A directory permitting additions alone is sticky-like: outsiders cannot
    remove existing children, so ancestor traversal may safely pin them.
    """
    mode = 0o700 if is_directory else 0o600
    public_add = False
    public_destructive = False
    for kind, flags, mask, sid in aces:
        # OWNER RIGHTS grants apply to this object's actual owner, not to all
        # users. CPython mkdir(0700) emits OW rather than an explicit user SID.
        # Resolve against the owner read from the same security descriptor; an
        # unavailable/untrusted owner never becomes a trusted principal here.
        if sid == _OWNER_RIGHTS_SID and owner_sid is not None:
            sid = owner_sid
        if flags & 8:  # INHERIT_ONLY_ACE
            if (
                is_directory
                and kind != 1
                and sid != current_sid
                and sid not in _SYSTEM_SIDS
            ):
                mode |= 0o044
            continue
        if kind == 1:  # A deny cannot expand access; ignoring it is conservative.
            continue
        if kind != 0:
            return mode | 0o077
        if sid == current_sid or sid in _SYSTEM_SIDS:
            continue
        if mask & (0x80000000 | 0x10000000 | 0x1 | 0x8):
            mode |= 0o044
        destructive = mask & (
            0x40000000
            | 0x10000000
            | _DELETE
            | _WRITE_DAC
            | 0x80000
            | 0x40
            | 0x10
            | 0x100
        )
        additions = mask & 0x6
        if destructive or additions:
            mode |= 0o022
        public_destructive |= bool(destructive)
        public_add |= bool(additions)
    if is_directory and public_add and not public_destructive:
        mode |= _stat.S_ISVTX
    return mode


class _Native:
    """Typed Windows ABI declarations, loaded only on native Windows."""

    def __init__(self):
        if _os.name != "nt":
            raise OSError(errno.ENOSYS, "native_windows_required")
        import msvcrt

        self.crt = msvcrt
        self.kernel = C.WinDLL("kernel32", use_last_error=True)
        self.advapi = C.WinDLL("advapi32", use_last_error=True)
        self.nt = C.WinDLL("ntdll", use_last_error=True)
        signatures = [
            (
                self.kernel,
                "OpenFileById",
                [_HANDLE, C.POINTER(_FileIdDescriptor), _U32, _U32, _P, _U32],
                _HANDLE,
            ),
            (
                self.nt,
                "NtSetInformationFile",
                [_HANDLE, C.POINTER(_IOStatus), _P, _U32, _U32],
                _I32,
            ),
            (
                self.nt,
                "NtFlushBuffersFileEx",
                [_HANDLE, _U32, _P, _U32, C.POINTER(_IOStatus)],
                _I32,
            ),
            (self.kernel, "CloseHandle", [_HANDLE], _I32),
            (
                self.kernel,
                "DuplicateHandle",
                [_HANDLE, _HANDLE, _HANDLE, C.POINTER(_HANDLE), _U32, _I32, _U32],
                _I32,
            ),
            (self.kernel, "LocalFree", [_P], _P),
            (self.kernel, "GetCurrentProcess", [], _HANDLE),
            (self.kernel, "GetFinalPathNameByHandleW", [_HANDLE, _P, _U32, _U32], _U32),
            (
                self.kernel,
                "GetFileInformationByHandle",
                [_HANDLE, C.POINTER(_FileInfo)],
                _I32,
            ),
            (
                self.kernel,
                "GetFileInformationByHandleEx",
                [_HANDLE, _I32, _P, _U32],
                _I32,
            ),
            (
                self.kernel,
                "SetFileInformationByHandle",
                [_HANDLE, _I32, _P, _U32],
                _I32,
            ),
            (self.kernel, "FlushFileBuffers", [_HANDLE], _I32),
            (self.kernel, "ReOpenFile", [_HANDLE, _U32, _U32, _U32], _HANDLE),
            (
                self.kernel,
                "GetVolumeInformationByHandleW",
                [_HANDLE, _P, _U32, _P, _P, _P, _P, _U32],
                _I32,
            ),
            (self.kernel, "GetFileType", [_HANDLE], _U32),
            (
                self.kernel,
                "LockFileEx",
                [_HANDLE, _U32, _U32, _U32, _U32, C.POINTER(_Overlapped)],
                _I32,
            ),
            (
                self.kernel,
                "UnlockFileEx",
                [_HANDLE, _U32, _U32, _U32, C.POINTER(_Overlapped)],
                _I32,
            ),
            (
                self.advapi,
                "OpenProcessToken",
                [_HANDLE, _U32, C.POINTER(_HANDLE)],
                _I32,
            ),
            (
                self.advapi,
                "GetTokenInformation",
                [_HANDLE, _I32, _P, _U32, C.POINTER(_U32)],
                _I32,
            ),
            (self.advapi, "ConvertSidToStringSidW", [_P, C.POINTER(_P)], _I32),
            (self.advapi, "GetSecurityDescriptorLength", [_P], _U32),
            (
                self.advapi,
                "GetSecurityDescriptorOwner",
                [_P, C.POINTER(_P), C.POINTER(_I32)],
                _I32,
            ),
            (
                self.advapi,
                "ConvertStringSecurityDescriptorToSecurityDescriptorW",
                [C.c_wchar_p, _U32, C.POINTER(_P), _P],
                _I32,
            ),
            (
                self.advapi,
                "GetSecurityInfo",
                [
                    _HANDLE,
                    _I32,
                    _U32,
                    C.POINTER(_P),
                    _P,
                    C.POINTER(_P),
                    _P,
                    C.POINTER(_P),
                ],
                _U32,
            ),
            (
                self.advapi,
                "SetSecurityInfo",
                [_HANDLE, _I32, _U32, _P, _P, _P, _P],
                _U32,
            ),
            (
                self.advapi,
                "GetSecurityDescriptorDacl",
                [_P, C.POINTER(_I32), C.POINTER(_P), C.POINTER(_I32)],
                _I32,
            ),
            (self.advapi, "GetAce", [_P, _U32, C.POINTER(_P)], _I32),
            (
                self.advapi,
                "GetKernelObjectSecurity",
                [_HANDLE, _U32, _P, _U32, C.POINTER(_U32)],
                _I32,
            ),
            (
                self.nt,
                "NtCreateFile",
                [
                    C.POINTER(_HANDLE),
                    _U32,
                    C.POINTER(_ObjectAttributes),
                    C.POINTER(_IOStatus),
                    _P,
                    _U32,
                    _U32,
                    _U32,
                    _U32,
                    _P,
                    _U32,
                ],
                _I32,
            ),
            (
                self.nt,
                "NtQueryInformationFile",
                [_HANDLE, C.POINTER(_IOStatus), _P, _U32, _U32],
                _I32,
            ),
            (
                self.nt,
                "NtQueryVolumeInformationFile",
                [_HANDLE, C.POINTER(_IOStatus), _P, _U32, _U32],
                _I32,
            ),
            (self.nt, "RtlNtStatusToDosError", [_I32], _U32),
        ]
        for dll, name, arguments, result in signatures:
            function = getattr(dll, name)
            function.argtypes, function.restype = arguments, result
        self.user_sid = self._user_sid()

    def check(self, result):
        if not result:
            raise C.WinError(C.get_last_error())
        return result

    def ntcheck(self, result):
        if result < 0:
            raise C.WinError(self.nt.RtlNtStatusToDosError(result))

    def sid_string(self, sid):
        output = _P()
        self.check(self.advapi.ConvertSidToStringSidW(sid, C.byref(output)))
        try:
            return C.wstring_at(output)
        finally:
            self.kernel.LocalFree(output)

    def _user_sid(self):
        token = _HANDLE()
        self.check(
            self.advapi.OpenProcessToken(
                self.kernel.GetCurrentProcess(), 8, C.byref(token)
            )
        )
        try:
            size = _U32()
            self.advapi.GetTokenInformation(token, 1, None, 0, C.byref(size))
            buffer = C.create_string_buffer(size.value)
            self.check(
                self.advapi.GetTokenInformation(token, 1, buffer, size, C.byref(size))
            )
            return self.sid_string(C.cast(buffer, C.POINTER(_P))[0])
        finally:
            self.kernel.CloseHandle(token)

    @contextlib.contextmanager
    def private_sd(self):
        descriptor = _P()
        sddl = f"O:{self.user_sid}D:P(A;OICI;FA;;;{self.user_sid})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
        self.check(
            self.advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl, 1, C.byref(descriptor), None
            )
        )
        try:
            yield descriptor
        finally:
            self.kernel.LocalFree(descriptor)

    def handle(self, fd):
        return self.crt.get_osfhandle(fd)

    def info(self, handle):
        value = _FileInfo()
        self.check(self.kernel.GetFileInformationByHandle(handle, C.byref(value)))
        if value.attributes & _REPARSE:
            raise OSError(errno.ELOOP, "windows_reparse_point_refused")
        if self.kernel.GetFileType(handle) != 1:
            raise OSError(errno.ENOTSUP, "windows_non_disk_object_refused")
        return value

    def ntfs(self, handle):
        name = C.create_unicode_buffer(32)
        flags = _U32()
        self.check(
            self.kernel.GetVolumeInformationByHandleW(
                handle, None, 0, None, None, C.byref(flags), name, len(name)
            )
        )
        if name.value != "NTFS":
            raise OSError(errno.ENOTSUP, "local_ntfs_required")
        device, status = (_U32 * 2)(), _IOStatus()
        self.ntcheck(
            self.nt.NtQueryVolumeInformationFile(
                handle, C.byref(status), device, C.sizeof(device), 4
            )
        )
        # FILE_FS_DEVICE_INFORMATION: Characteristics has FILE_REMOTE_DEVICE.
        if device[1] & 0x10:
            raise OSError(errno.ENOTSUP, "remote_filesystem_refused")

    def security(self, handle, is_directory, *, with_descriptor=False):
        """Read fresh security; reuse only decoding of byte-identical descriptors."""
        if not with_descriptor:
            # TASK-40608 (measured 2026-11-26): the ordinary read asks the
            # kernel for this object's owner and access list in one call, into
            # this call's own buffer. GetSecurityInfo below answers the same
            # question through the access control library, which also examines
            # the parent folder to mark inherited entries and adds the group:
            # 59 us a call against 3.5 us, about 4,400 times a Console turn.
            # Where the two differ it is in that mark (INHERITED_ACE) and the
            # group, and _acl_mode reads neither, so the owner and mode are the
            # same (Tests/Utils/test_windows_security_decode.py compares both
            # reads on real objects, this module's private folders included).
            # A descriptor that does not fit, one that is not self-relative, or
            # any refusal takes the original route, which also raises the
            # original error. The admission read keeps the library's bytes.
            buffer = C.create_string_buffer(_SECURITY_DESCRIPTOR_BYTES)
            if self.advapi.GetKernelObjectSecurity(
                handle, 5, buffer, _SECURITY_DESCRIPTOR_BYTES, C.byref(_U32())
            ):
                size = self.advapi.GetSecurityDescriptorLength(buffer)
                if (
                    20 <= size <= _SECURITY_DESCRIPTOR_BYTES
                    and struct.unpack_from("<H", buffer, 2)[0] & 0x8000
                ):
                    return self._decoded_security(
                        C.string_at(buffer, size), is_directory, self.user_sid
                    )
        owner, dacl, descriptor = _P(), _P(), _P()
        result = self.advapi.GetSecurityInfo(
            handle, 1, 5, C.byref(owner), None, C.byref(dacl), None, C.byref(descriptor)
        )
        if result:
            raise C.WinError(result)
        try:
            # GetSecurityInfo owns a complete valid descriptor. Self-relative
            # descriptors are contiguous; never retain its native pointers.
            # 128 entries of at most 4096 bytes bound retained descriptor data.
            control = struct.unpack_from("<H", C.string_at(descriptor, 4), 2)[0]
            if control & 0x8000:  # SE_SELF_RELATIVE
                size = self.advapi.GetSecurityDescriptorLength(descriptor)
                if 20 <= size <= 4096:
                    data = C.string_at(descriptor, size)
                    projected = self._decoded_security(
                        data, is_directory, self.user_sid
                    )
                    return (*projected, data) if with_descriptor else projected
            if with_descriptor:
                raise OSError(errno.EACCES, "windows_admission_descriptor_unavailable")
            return self._decode_security(owner, dacl, is_directory, self.user_sid)
        finally:
            self.kernel.LocalFree(descriptor)

    @functools.lru_cache(maxsize=128)  # noqa: B019 - _native already retains this process-lifetime singleton.
    def _decoded_security(self, data, is_directory, user_sid):
        """Decode immutable bytes, never a cached handle or filesystem decision."""
        descriptor = C.create_string_buffer(data)
        owner, dacl = _P(), _P()
        defaulted, present = _I32(), _I32()
        self.check(
            self.advapi.GetSecurityDescriptorOwner(
                descriptor, C.byref(owner), C.byref(defaulted)
            )
        )
        self.check(
            self.advapi.GetSecurityDescriptorDacl(
                descriptor, C.byref(present), C.byref(dacl), C.byref(defaulted)
            )
        )
        return self._decode_security(owner, dacl, is_directory, user_sid)

    def _decode_security(self, owner, dacl, is_directory, user_sid):
        """Conservatively project the native owner and ordered ACL entries."""
        sid = self.sid_string(owner)
        uid = 1000 if sid == user_sid else (0 if sid in _SYSTEM_SIDS else -1)
        if not dacl.value:
            return uid, 0o777
        header = C.string_at(dacl, 8)
        count = struct.unpack_from("<H", header, 4)[0]
        aces = []
        for index in range(count):
            ace = _P()
            self.check(self.advapi.GetAce(dacl, index, C.byref(ace)))
            kind, flags, length = struct.unpack("<BBH", C.string_at(ace, 4))
            if length < 8:
                raise OSError(errno.EACCES, "malformed_windows_acl")
            mask = struct.unpack("<I", C.string_at(ace.value + 4, 4))[0]
            trustee = self.sid_string(ace.value + 8) if kind in {0, 1} else ""
            aces.append((kind, flags, mask, trustee))
        return uid, _acl_mode(aces, user_sid, is_directory=is_directory, owner_sid=sid)

    def open_handle(
        self,
        name,
        *,
        parent=None,
        flags=0,
        directory=False,
        metadata=False,
        extra_access=0,
        share_mode=None,
        _metadata_record=None,
        share=_SHARE_ALL,
        walk=False,
        _info=None,
    ):
        effective_share = share if share_mode is None else share_mode
        access = _READ_CONTROL | _READ_ATTRIBUTES | _SYNCHRONIZE | extra_access
        if directory:
            access |= 1 | 0x20  # FILE_LIST_DIRECTORY | FILE_TRAVERSE
        elif not metadata:
            access |= 1 if flags & 3 != _os.O_WRONLY else 0
            if flags & 3 in {_os.O_WRONLY, _os.O_RDWR}:
                access |= 2 | 4 | _WRITE_ATTRIBUTES
        creating = bool(flags & _os.O_CREAT)
        if creating:
            access |= _WRITE_DAC
        disposition = 1
        if creating:
            disposition = 2 if flags & _os.O_EXCL else (5 if flags & _os.O_TRUNC else 3)
        elif flags & _os.O_TRUNC:
            disposition = 4
        options = 0x20 | _WRITE_THROUGH | 0x200000  # synchronous, no reparse following
        if directory:
            options |= 1
        elif not metadata and (flags & 3 or flags & (_os.O_CREAT | _os.O_TRUNC)):
            # A read-only open may select a file or directory; callers inspect
            # the pinned handle. Mutating opens must still select regular files.
            options |= 0x40
        raw = name.encode("utf-16-le")
        if len(raw) > 65532:
            raise ValueError("windows_path_too_long")
        buffer = C.create_string_buffer(raw + b"\x00\x00")
        unicode_name = _UnicodeString(len(raw), len(raw) + 2, C.addressof(buffer))
        with self.private_sd() if creating else contextlib.nullcontext(None) as sd:
            attributes = _ObjectAttributes(
                C.sizeof(_ObjectAttributes),
                parent,
                C.pointer(unicode_name),
                0x40,
                sd,
                None,
            )
            handle, status = _HANDLE(), _IOStatus()
            created = self.nt.NtCreateFile(
                C.byref(handle),
                access,
                C.byref(attributes),
                C.byref(status),
                None,
                0x80,
                effective_share,
                disposition,
                options,
                None,
                0,
            )
            if _metadata_record is not None and created >= 0:
                # Capture the birth before status/metadata validation can fail.
                _metadata_record.handle = handle.value
            self.ntcheck(created)
        try:
            info = self.info(handle)
            if _info is not None:
                # The caller stats this handle next: hand over what was just
                # read instead of asking for it again (see _walk_stat).
                _info.append(info)
            if _metadata_record is not None:
                _metadata_record.identity = (
                    info.volume,
                    (info.index_high << 32) | info.index_low,
                )
            if parent is None or not walk:
                self.ntfs(handle)
            # ``walk``: a folder opened below a parent handle only to open
            # names below it. It is on that parent's volume, because the only
            # way off it is a reparse point, which info() refused above, and
            # the name the caller asked about is queried itself when it is
            # opened. Querying every folder of every chain as well cost a
            # Console turn tens of seconds: each query is two more calls that
            # give up the interpreter lock (journey README 55-68 s with it,
            # about 11 s without; TASK-40608, 2026-11-22).
            return handle.value
        except BaseException:
            if _metadata_record is None:
                self.kernel.CloseHandle(handle)
            raise

    @contextlib.contextmanager
    def reopen(self, handle, access):
        """Reopen the live NTFS object by ID, including native directory handles.

        The original handle prevents file-ID reuse. The returned identity is
        checked before use; no pathname is resolved for rights acquisition.
        ReOpenFile fails on directories opened with NtCreateFile on supported
        Windows runners, while OpenFileById explicitly supports directory hints.
        """
        before = self.info(handle)
        descriptor = _FileIdDescriptor(
            C.sizeof(_FileIdDescriptor),
            0,
            (C.c_uint64 * 2)((before.index_high << 32) | before.index_low, 0),
        )
        value = self.kernel.OpenFileById(
            handle,
            C.byref(descriptor),
            access | _READ_ATTRIBUTES | _SYNCHRONIZE,
            _SHARE_ALL,
            None,
            0x02000000 | 0x00200000 | 0x80000000,
        )
        if value in {None, C.c_void_p(-1).value}:
            raise C.WinError(C.get_last_error())
        try:
            after = self.info(value)
            if (before.volume, before.index_high, before.index_low) != (
                after.volume,
                after.index_high,
                after.index_low,
            ):
                raise OSError(errno.ESTALE, "windows_reopen_identity_changed")
            yield value
        finally:
            self.kernel.CloseHandle(value)


# --- Pinned directory roots (TASK-40608 D1) ----------------------------------
# On Windows a directory handle opened without FILE_SHARE_DELETE stops that
# directory and every ancestor from being renamed, replaced or deleted while it
# is held. Files and child folders inside stay fully usable (measured on
# Windows 10, 2026-11-20). A walk below a pinned root therefore starts from its
# handle instead of reopening every folder from the drive root: the chain it
# skips cannot change while the pin is held. Pins are an optimization only; a
# failed or released pin falls back to the full walk.


class _Pin:
    __slots__ = ("handle", "borrowers", "released")

    def __init__(self, handle):
        self.handle = handle
        self.borrowers = 0
        self.released = False


_pin_lock = threading.Lock()
_pin_roots: tuple[str, ...] = ()
_pins: dict[tuple[str, ...], _Pin] = {}
# A pinned folder is stat'ed through its own handle on every call, so it is
# always fresh. Its strict ancestors keep their identity while the pin is held,
# and their stat results (every field, including size and times) are reused
# for up to this long: an owner or permission change on an ancestor is seen
# within this window (owner decision O3, 2026-11-20).
_PINNED_STAT_SECONDS = 1.0
_pinned_stats: dict[tuple[str, ...], tuple[float, object]] = {}
# Bumped whenever pins are released, so an ancestor stat computed before a
# release is never stored after it.
_pin_generation = 0
# The folders above each held pin, from the drive root down, kept open while
# the pins are held (see _keep_ancestors). A walk to any path starts at the
# deepest of these (or at a pin) instead of opening every folder from the
# drive root again. Closed with the pins.
_ancestors: dict[tuple[str, ...], _Pin] = {}


def _pin_key(drive, parts):
    # Exact component spelling. NTFS matches names with its own upcase table
    # (or exactly, in case-sensitive folders), which str.casefold() does not
    # reproduce: "Strasse" would match a pinned "Straße". Another spelling of
    # a pinned folder (ASCII case, 8.3 name) simply misses the pin and takes
    # the full walk.
    return (drive.upper(), *parts)


def _split_local(path):
    absolute = ntpath.abspath(_os.fspath(path))
    drive, tail = ntpath.splitdrive(absolute)
    if len(drive) != 2 or drive[1] != ":" or not drive[0].isalpha() or not tail.startswith("\\"):
        raise ValueError("local_absolute_drive_path_required")
    return drive, [_component(part) for part in tail.split("\\") if part]


def _close_pin_locked(pin):
    pin.released = True
    if pin.borrowers == 0 and pin.handle is not None:
        _native().kernel.CloseHandle(pin.handle)
        pin.handle = None


def _pin_one(path):
    drive, parts = _split_local(path)
    if not parts:
        return None
    native = _native()
    with _parent(path) as (parent, leaf):
        handle = native.open_handle(leaf, parent=parent, directory=True, share=_SHARE_READ_WRITE)
    try:
        if not native.info(handle).attributes & _DIRECTORY:
            raise NotADirectoryError(errno.ENOTDIR, "pinned_root_not_directory", _os.fspath(path))
    except BaseException:
        native.kernel.CloseHandle(handle)
        raise
    return _pin_key(drive, parts), _Pin(handle)


def set_pinned_roots(paths) -> None:
    """Pin exactly these folders (Windows only), releasing any previous pins.

    Args:
        paths: Absolute local folder paths, for example the profile data and
            config folders. An empty sequence releases every pin.
    """
    global _pin_roots
    release_pinned_roots()
    with _pin_lock:
        _pin_roots = tuple(_os.fspath(path) for path in paths)
    restore_pinned_roots()


def release_pinned_roots() -> None:
    """Close every pin (a backup or restore may replace these folders)."""
    global _pin_generation
    with _pin_lock:
        for pin in _pins.values():
            _close_pin_locked(pin)
        _pins.clear()
        # The folders above a pin are only known to stay put while it is held.
        for ancestor in _ancestors.values():
            _close_pin_locked(ancestor)
        _ancestors.clear()
        _pinned_stats.clear()
        _pin_generation += 1


def _covers_strictly_locked(key):
    return any(
        len(pin_key) > len(key)
        and pin_key[: len(key)] == key
        and not pin.released
        and pin.handle is not None
        for pin_key, pin in _pins.items()
    )


def _pinned_stat(path, compute):
    """Stat a pinned folder, or reuse a recent stat of an ancestor of one.

    A pinned folder is stat'ed through its pin handle on every call (no open,
    always fresh). A strict ancestor of a pinned folder reuses its last full
    walk for up to ``_PINNED_STAT_SECONDS``, except inside ``fresh_stats()``,
    where it is stat'ed now (and that result kept for later callers).

    Returns None when ``path`` is neither, so the caller runs its ordinary walk.
    """
    if not _pins:
        return None
    try:
        drive, parts = _split_local(path)
    except ValueError:
        return None
    key = _pin_key(drive, parts)
    now = time.monotonic()
    with _pin_lock:
        exact = _pins.get(key)
        if exact is not None and not exact.released and exact.handle is not None:
            exact.borrowers += 1
        else:
            exact = None
            if not _covers_strictly_locked(key):
                return None
            cached = _pinned_stats.get(key)
            if (
                cached is not None
                and now - cached[0] < _PINNED_STAT_SECONDS
                and not getattr(_fresh, "depth", 0)
            ):
                return cached[1]
            generation = _pin_generation
    if exact is not None:
        try:
            return compute(exact.handle)
        finally:
            _return_pin(exact)
    result = compute(None)
    with _pin_lock:
        if generation == _pin_generation and _covers_strictly_locked(key):
            _pinned_stats[key] = (now, result)
    return result


def restore_pinned_roots() -> None:
    """Take the configured pins again; a folder that cannot be pinned is skipped."""
    with _pin_lock:
        roots = _pin_roots
    for root in roots:
        try:
            pinned = _pin_one(root)
        except (OSError, ValueError):
            continue
        if pinned is None:
            continue
        key, pin = pinned
        with _pin_lock:
            if root not in _pin_roots or key in _pins:
                _close_pin_locked(pin)
                continue
            _pins[key] = pin
        _keep_ancestors(key)


def _keep_ancestors(key) -> None:
    """Keep the folders above the held pin ``key`` open for later walks.

    TASK-40608 (measured 2026-11-26): one Console turn opened the drive root
    2,093 times and each folder between it and the profile 420-1,530 times,
    10,600 of its 22,900 native opens, because every checked stat of a path
    beside or above a pin walked there from the drive root again.

    While a pin is held, no folder above it can be renamed, replaced or
    deleted (the reason a walk may start at the pin). The same holds for a
    handle to any of those folders, provided it is that folder: so the chain
    is walked here once, after the pin is held, and kept only when the walk
    ends at the pinned folder itself. A folder has one parent, so each handle
    of a walk that reaches the pin is the pin's ancestor at that depth, and
    none of them can become a reparse point while it has this child. Every
    name below a kept handle is still opened and checked on every call.

    Never raises: without kept ancestors a walk opens the chain as before.
    """
    native = _native()
    with _pin_lock:
        pin = _pins.get(key)
        if pin is None or pin.released or pin.handle is None:
            return
        pin.borrowers += 1
        generation = _pin_generation
    opened = []
    try:
        handle = native.open_handle("\\??\\" + key[0] + "\\", directory=True)
        opened.append(handle)
        for part in key[1:-1]:
            handle = native.open_handle(part, parent=handle, directory=True, walk=True)
            opened.append(handle)
        leaf = native.open_handle(key[-1], parent=handle, directory=True)
        try:
            found, held = native.info(leaf), native.info(pin.handle)
        finally:
            native.kernel.CloseHandle(leaf)
        if (found.volume, found.index_high, found.index_low) != (
            held.volume,
            held.index_high,
            held.index_low,
        ):
            return  # this spelling no longer leads to the pinned folder
        with _pin_lock:
            if generation != _pin_generation or pin.released:
                return
            for depth, ancestor in enumerate(opened):
                ancestor_key = key[: depth + 1]
                if ancestor_key not in _ancestors:
                    _ancestors[ancestor_key] = _Pin(ancestor)
                    opened[depth] = None
    except (OSError, ValueError):
        return
    finally:
        for ancestor in opened:
            if ancestor is not None:
                native.kernel.CloseHandle(ancestor)
        _return_pin(pin)


def pinned_roots() -> tuple[str, ...]:
    """Return the currently held pin keys, for diagnostics and tests."""
    with _pin_lock:
        return tuple("\\".join(key) for key, pin in _pins.items() if not pin.released)


def _borrow_pin(drive, parts):
    """Return ``(pin, depth)`` for the deepest held pin or kept ancestor of one.

    Depth 0 is the drive root, which is only ever a kept ancestor.
    """
    if not _pins:
        return None
    with _pin_lock:
        for depth in range(len(parts), -1, -1):
            key = _pin_key(drive, parts[:depth])
            for pin in (_pins.get(key), _ancestors.get(key)):
                if pin is not None and not pin.released and pin.handle is not None:
                    pin.borrowers += 1
                    return pin, depth
    return None


def pinned_start(path):
    """Find the deepest held pin that is ``path`` or one of its ancestors.

    Args:
        path: An absolute local folder path.

    Returns:
        ``(pin path, components below the drive root, release generation)``,
        or None when no held pin covers ``path``. The components use the pin's
        exact spelling; another spelling of the same folder is not covered.
    """
    if not _pins:
        return None
    try:
        drive, parts = _split_local(path)
    except ValueError:
        return None
    with _pin_lock:
        for depth in range(len(parts), 0, -1):
            pin = _pins.get(_pin_key(drive, parts[:depth]))
            if pin is not None and not pin.released and pin.handle is not None:
                covered = tuple(parts[:depth])
                return drive + "\\" + "\\".join(covered), covered, _pin_generation
    return None


#: Threads that must look now: no reuse of a recent look at the folders above
#: a pin (see ``fresh_stats``).
_fresh = threading.local()


@contextlib.contextmanager
def fresh_stats():
    """On this thread, reuse no recent look at the folders above a pin.

    Inside it a stat of a folder above a pin is taken now (``_pinned_stat``),
    and a checked walk does not start at a pin on the strength of an earlier
    walk (``pinned_walk_start``), so the folders above the pin are opened and
    checked again. ``storage_admission.fresh_observation()`` enters it, and so
    does the evidence layer for its own stats: that layer keeps its own
    one-second window, and a reused stat under it would make two seconds.
    Walks and opens still go through the held pin handles themselves, which
    is identity, not a look that can go stale.
    """
    depth = getattr(_fresh, "depth", 0)
    _fresh.depth = depth + 1
    try:
        yield
    finally:
        _fresh.depth = depth


def pinned_walk_start(path):
    """``pinned_start`` for a walk that would skip the folders above the pin.

    Returns:
        What ``pinned_start`` returns, or None inside ``fresh_stats()``, where
        the caller must walk from the drive root and check every folder.
    """
    if getattr(_fresh, "depth", 0):
        return None
    return pinned_start(path)


def is_pinned_root(path) -> bool:
    """Whether ``path`` is itself a folder this process currently holds pinned."""
    if not _pins:
        return False
    try:
        drive, parts = _split_local(path)
    except ValueError:
        return False
    with _pin_lock:
        pin = _pins.get(_pin_key(drive, parts))
        return pin is not None and not pin.released and pin.handle is not None


def _reopen_exact_pin(path):
    """Open a pinned folder itself through its pin; None when ``path`` is no pin.

    The pin handle names the folder by file ID, so no folder above it is
    opened. ``OpenFileById`` makes a new file object: sharing the pin's own
    one (``DuplicateHandle``) would share its directory enumeration state.
    """
    try:
        drive, parts = _split_local(path)
    except ValueError:
        return None
    key = _pin_key(drive, parts)
    with _pin_lock:
        pin = _pins.get(key)
        if pin is None or pin.released or pin.handle is None:
            return None
        pin.borrowers += 1
    try:
        native = _native()
        before = native.info(pin.handle)
        descriptor = _FileIdDescriptor(
            C.sizeof(_FileIdDescriptor),
            0,
            (C.c_uint64 * 2)((before.index_high << 32) | before.index_low, 0),
        )
        value = native.kernel.OpenFileById(
            pin.handle,
            C.byref(descriptor),
            _READ_CONTROL | _READ_ATTRIBUTES | _SYNCHRONIZE | 1 | 0x20,
            _SHARE_ALL,
            None,
            0x02000000 | 0x00200000 | 0x80000000,
        )
        if value in {None, C.c_void_p(-1).value}:
            return None  # the caller walks the path as before
        try:
            after = native.info(value)
            if (
                (before.volume, before.index_high, before.index_low)
                != (after.volume, after.index_high, after.index_low)
                or not after.attributes & _DIRECTORY
            ):
                raise OSError(errno.ESTALE, "windows_reopen_identity_changed")
        except BaseException:
            native.kernel.CloseHandle(value)
            raise
        return value
    except OSError:
        return None
    finally:
        _return_pin(pin)


def _return_pin(pin):
    with _pin_lock:
        pin.borrowers -= 1
        if pin.released and pin.borrowers == 0 and pin.handle is not None:
            _native().kernel.CloseHandle(pin.handle)
            pin.handle = None


@functools.lru_cache(maxsize=1)
def _native():
    return _Native()


@contextlib.contextmanager
def _parent(path, dir_fd=None):
    """Yield a pinned parent handle and validated leaf; walk local drive paths."""
    native = _native()
    raw = _os.fspath(path)
    if dir_fd is not None:
        yield native.handle(dir_fd), _component(raw)
        return
    absolute = ntpath.abspath(raw)
    drive, tail = ntpath.splitdrive(absolute)
    if (
        len(drive) != 2
        or drive[1] != ":"
        or not drive[0].isalpha()
        or not tail.startswith("\\")
    ):
        raise ValueError("local_absolute_drive_path_required")
    parts = [_component(part) for part in tail.split("\\") if part]
    # Start below the deepest pinned root, or kept folder above one, that
    # covers this parent chain. The drive root itself is always opened here:
    # its caller duplicates the handle, and a kept handle must not be shared.
    borrowed = _borrow_pin(drive, parts[:-1]) if parts else None
    if borrowed is None:
        handle, start, owned = native.open_handle("\\??\\" + drive + "\\", directory=True), 0, True
    else:
        handle, start, owned = borrowed[0].handle, borrowed[1], False
    try:
        for part in parts[start:-1]:
            successor = native.open_handle(part, parent=handle, directory=True, walk=True)
            if owned:
                native.kernel.CloseHandle(handle)
            handle, owned = successor, True
        yield handle, parts[-1] if parts else None
    finally:
        if owned:
            native.kernel.CloseHandle(handle)
        if borrowed is not None:
            _return_pin(borrowed[0])


class _AdmissionMetadataHandle:
    """One acquired native birth, retained when physical close is uncertain."""

    def __init__(self, native, path):
        self.native = native
        self.path = path
        self.handle = None
        self.identity = None
        self.close_error = None


class _AdmissionMetadataCloseError(OSError):
    def __init__(self, failed_handles):
        self.failed_handles = tuple(failed_handles)
        super().__init__(errno.EIO, "windows_admission_metadata_not_retired")


def _volume_root_name(handle: int) -> str:
    """Resolve the object actually opened for the DOS root to a volume GUID."""
    native = _native()
    buffer = C.create_unicode_buffer(64)  # a volume root needs only 49 characters
    size = native.check(
        native.kernel.GetFinalPathNameByHandleW(handle, buffer, len(buffer), 1)
    )
    if size >= len(buffer):
        raise ValueError("physical_volume_root_required")
    return buffer.value


class WindowsReadPin:
    """Hold a local NTFS file and its full name stable for a pathname consumer."""

    # An ambiguous close must never retry a potentially recycled identifier.
    # Keep custody even when an admission/readiness caller has gone away.
    _uncertain_closes: list[object] = []

    def __init__(self):
        self._handles: list[_AdmissionMetadataHandle] = []
        self.stream = None
        self._failed = False
        self.physical_path: Path | None = None

    def open(self, path: Path) -> None:
        """Open every component relative to its parent without following links."""
        if self._handles or self.stream is not None or self._failed:
            raise RuntimeError("windows_pin_in_use")
        if (
            not path.is_absolute()
            or len(path.drive) != 2
            or path.drive[1] != ":"
            or not path.name
        ):
            raise ValueError("local_absolute_drive_file_required")
        parts = [_component(part) for part in path.parts[1:]]
        native = _native()
        parent = None
        for index, name in enumerate(["\\??\\" + path.drive + "\\", *parts]):
            directory = index < len(parts)
            record = _AdmissionMetadataHandle(native, path)
            self._handles.append(record)
            parent = native.open_handle(
                name,
                parent=parent,
                directory=directory,
                share_mode=3 if directory else 1,
                _metadata_record=record,
            )
            if index == 0:
                root = _volume_root_name(parent)
                if not re.fullmatch(
                    _VOLUME_GUID_ROOT,
                    root,
                    re.IGNORECASE,
                ):
                    raise ValueError("physical_volume_root_required")
                self.physical_path = Path(root + "\\".join(parts))
        if native.info(parent).attributes & _DIRECTORY:
            raise ValueError("regular_file_required")
        fd = native.crt.open_osfhandle(parent, _os.O_RDONLY | _os.O_BINARY)
        self._handles[-1].handle = None  # ownership transferred to the CRT
        try:
            self.stream = _os.fdopen(fd, "rb")
        except BaseException:
            try:
                _os.close(fd)
            except OSError:
                self._failed = True
                self._uncertain_closes.append(fd)
            raise

    def verify_private(self) -> None:
        """Validate ownership and ACLs on the retained objects without reopening names."""
        from . import private_paths

        win = private_paths.os
        uid = win.geteuid()
        for record in self._handles[:-1]:
            info = win._stat_handle(record.handle)
            if not private_paths._trusted_directory_owner(info, uid) or (
                info.st_mode & 0o022 and not info.st_mode & _stat.S_ISVTX
            ):
                raise PermissionError("untrusted_private_ancestry")
        info = win.fstat(self.stream.fileno())
        if (
            private_paths._classify_private_file_stat(info, expected_uid=uid)
            or _stat.S_IMODE(info.st_mode) != 0o600
        ):
            raise PermissionError("private_file_required")

    def close(self) -> bool:
        """Close all acquired handles once, retaining uncertain closes."""
        if self.stream is not None:
            try:
                self.stream.close()
            except OSError:
                self._failed = True
                self._uncertain_closes.append(self.stream)
            self.stream = None
        while self._handles:
            record = self._handles.pop()
            if record.handle is not None:
                try:
                    record.native.check(record.native.kernel.CloseHandle(record.handle))
                except OSError:
                    self._failed = True
                    self._uncertain_closes.append(record)
        return not self._failed


class WindowsOS:
    """Bounded os-shaped facade used only by explicitly importing modules."""

    O_DIRECTORY = 0x10000000
    O_NOFOLLOW = 0x20000000
    O_NONBLOCK = 0x40000000
    O_NOCTTY = 0x08000000

    def __init__(self):
        # Private storage captures operation identity once for admission guards.
        # Cache bound methods so repeated lookup preserves that identity.
        for name, member in type(self).__dict__.items():
            if callable(member) and not name.startswith("__"):
                setattr(self, name, member.__get__(self, type(self)))

    def __getattr__(self, name):
        return getattr(_os, name)

    @property
    def supports_dir_fd(self):
        return {
            self.open,
            self.stat,
            self.mkdir,
            self.readlink,
            self.rename,
            self.replace,
            self.unlink,
            self.rmdir,
            self.link,
        }

    @property
    def supports_follow_symlinks(self):
        return {self.stat}

    def geteuid(self):
        """Return the token-user category used by verified SID projections."""
        _native()
        return 1000

    getuid = geteuid

    def open(self, path, flags, mode=0o777, *, dir_fd=None):
        native = _native()
        if (
            dir_fd is None
            and _pins
            and flags & self.O_DIRECTORY
            and not flags & (3 | _os.O_CREAT | _os.O_TRUNC)
        ):
            # A read-only open of a pinned folder itself needs no walk.
            handle = _reopen_exact_pin(path)
            if handle is not None:
                try:
                    return native.crt.open_osfhandle(
                        handle, (flags & _os.O_APPEND) | _os.O_BINARY
                    )
                except BaseException:
                    native.kernel.CloseHandle(handle)
                    raise
        with _parent(path, dir_fd) as (parent, leaf):
            if leaf is None:
                if not flags & self.O_DIRECTORY or flags & (_os.O_CREAT | _os.O_TRUNC):
                    raise ValueError("invalid_drive_root_open")
                process, duplicate = native.kernel.GetCurrentProcess(), _HANDLE()
                native.check(
                    native.kernel.DuplicateHandle(
                        process, parent, process, C.byref(duplicate), 0, False, 2
                    )
                )
                handle = duplicate.value
            else:
                handle = native.open_handle(
                    leaf,
                    parent=parent,
                    flags=flags,
                    directory=bool(flags & self.O_DIRECTORY),
                )
        try:
            return native.crt.open_osfhandle(
                handle, (flags & (3 | _os.O_APPEND)) | _os.O_BINARY
            )
        except BaseException:
            native.kernel.CloseHandle(handle)
            raise

    def mkdir(self, path, mode=0o777, *, dir_fd=None):
        fd = self.open(
            path, self.O_DIRECTORY | _os.O_CREAT | _os.O_EXCL, mode, dir_fd=dir_fd
        )
        _os.close(fd)

    def fstat(self, fd):
        return self._stat_handle(_native().handle(fd))

    def stat(self, path, *, dir_fd=None, follow_symlinks=True):
        if isinstance(path, int):
            return self.fstat(path)
        if dir_fd is None and _pins:
            pinned = _pinned_stat(
                path,
                lambda handle: self._stat_handle(handle)
                if handle is not None
                else self._walk_stat(path, follow_symlinks=follow_symlinks),
            )
            if pinned is not None:
                return pinned
        return self._walk_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    def _walk_stat(self, path, *, dir_fd=None, follow_symlinks=True):
        native = _native()
        with _parent(path, dir_fd) as (parent, leaf):
            if leaf is None:
                with native.reopen(
                    parent, _READ_CONTROL | _READ_ATTRIBUTES | _SYNCHRONIZE
                ) as handle:
                    return self._stat_handle(handle)
            # TASK-40608 (measured 2026-11-26): the open reads the handle's
            # information to refuse reparse points and non-disk objects, and
            # the stat read it again microseconds later, 3,500 times a Console
            # turn. One read serves both.
            opened = []
            handle = native.open_handle(leaf, parent=parent, metadata=True, _info=opened)
        try:
            return self._stat_handle(handle, _info=opened[0] if opened else None)
        finally:
            native.kernel.CloseHandle(handle)

    def stat_for_admission(self, path, *, follow_symlinks=False):
        """Read fresh metadata/descriptor with checked named-handle retirement."""
        if isinstance(path, int):
            # The caller retains ownership of this borrowed CRT descriptor.
            return self._stat_handle(_native().handle(path), with_descriptor=True)
        selected = Path(ntpath.abspath(_os.fspath(path)))
        observed = self.stat_many_for_admission((selected,))[selected]
        if observed is None:
            raise FileNotFoundError(errno.ENOENT, "windows_metadata_missing", path)
        return observed

    def stat_many_for_admission(self, paths):
        """Read fresh named associations and retire each owned birth once.

        Full component chains are validated before opening anything. Parents
        remain pinned while names are rechecked bottom-up; uncertain closes
        retain their exact birth records and refuse the observation.
        """
        selected = tuple(Path(path) for path in paths)
        nodes = sorted(
            {node for path in selected for node in (*path.parents, path)},
            key=lambda node: (len(node.parts), str(node)),
        )
        for node in nodes:
            if (
                not node.is_absolute()
                or len(node.drive) != 2
                or node.drive[1] != ":"
                or not node.drive[0].isalpha()
            ):
                raise ValueError("local_absolute_drive_path_required")
            # The prerequisite keeps full validation; OPT74 is not selected.
            for part in node.parts[1:]:
                _component(part)
        if not selected:
            return {}
        native = _native()
        parents = {node.parent for node in nodes if node.parent != node}
        targets = set(selected)
        handles, identities, observations = {}, {}, {}
        opened, failed = [], []

        def named_handle(node):
            record = _AdmissionMetadataHandle(native, node)
            opened.append(record)
            if node.parent == node:
                native.open_handle(
                    "\\??\\" + node.drive + "\\",
                    directory=True,
                    _metadata_record=record,
                )
            else:
                native.open_handle(
                    node.name,
                    parent=handles[node.parent].handle,
                    metadata=True,
                    directory=node in parents,
                    _metadata_record=record,
                    # A folder that is only on the way to a selected path.
                    walk=node in parents and node not in targets,
                )
            return record

        def close_handle(record):
            # Remove custody before calling: false/raising close is never retried.
            opened.remove(record)
            if record.handle is None:
                return
            try:
                closed = native.kernel.CloseHandle(record.handle)
            except BaseException as error:  # noqa: BLE001 - retain the exact failed close and drain later births.
                record.close_error = error
                failed.append(record)
            else:
                if not closed:
                    record.close_error = C.get_last_error()
                    failed.append(record)

        try:
            for node in nodes:
                if node.parent != node and handles[node.parent] is None:
                    handles[node] = None
                    continue
                try:
                    record = named_handle(node)
                except FileNotFoundError:
                    handles[node] = None
                    continue
                handles[node] = record
                identities[node] = record.identity
                if node not in parents:
                    close_handle(record)
                    handles[node] = None
                    if failed:
                        raise _AdmissionMetadataCloseError(failed)
            for node in reversed(nodes):
                if node.parent != node and handles[node.parent] is None:
                    observations[node] = None
                    continue
                try:
                    current = named_handle(node)
                except FileNotFoundError:
                    current = None
                if current is None:
                    observed = None
                else:
                    try:
                        observed = self._stat_handle(
                            current.handle, with_descriptor=True
                        )
                    finally:
                        close_handle(current)
                    if failed:
                        raise _AdmissionMetadataCloseError(failed)
                identity = (
                    None
                    if observed is None
                    else (observed[0].st_dev, observed[0].st_ino)
                )
                if identity != identities.get(node):
                    raise OSError(errno.ESTALE, "windows_admission_snapshot_changed")
                observations[node] = observed
            return {path: observations[path] for path in selected}
        finally:
            for record in reversed(tuple(opened)):
                close_handle(record)
            if failed:
                raise _AdmissionMetadataCloseError(failed)

    def _stat_handle(self, handle, *, with_descriptor=False, _info=None):
        native = _native()
        info = native.info(handle) if _info is None else _info
        if with_descriptor:
            uid, mode, descriptor = native.security(
                handle, bool(info.attributes & _DIRECTORY), with_descriptor=True
            )
        else:
            uid, mode = native.security(handle, bool(info.attributes & _DIRECTORY))
        basic = _BasicInfo()
        native.check(
            native.kernel.GetFileInformationByHandleEx(
                handle, 0, C.byref(basic), C.sizeof(basic)
            )
        )

        def ns(value):
            return (value - _EPOCH_100NS) * 100

        result = _os.stat_result(
            (
                (_stat.S_IFDIR if info.attributes & _DIRECTORY else _stat.S_IFREG)
                | mode,
                (info.index_high << 32) | info.index_low,
                info.volume,
                info.links,
                uid,
                uid,
                (info.size_high << 32) | info.size_low,
                ns(basic.accessed) // 1_000_000_000,
                ns(basic.written) // 1_000_000_000,
                ns(basic.changed) // 1_000_000_000,
            ),
            {
                "st_atime": ns(basic.accessed) / 1e9,
                "st_mtime": ns(basic.written) / 1e9,
                "st_ctime": ns(basic.changed) / 1e9,
                "st_atime_ns": ns(basic.accessed),
                "st_mtime_ns": ns(basic.written),
                "st_ctime_ns": ns(basic.changed),
                "st_file_attributes": info.attributes,
            },
        )
        return (result, descriptor) if with_descriptor else result

    def fchmod(self, fd, mode):
        if mode not in {0o600, 0o700}:
            raise ValueError("windows_private_modes_only")
        native, handle = _native(), _native().handle(fd)
        if (
            native.security(handle, bool(native.info(handle).attributes & _DIRECTORY))[
                0
            ]
            != 1000
        ):
            raise PermissionError(errno.EPERM, "windows_owner_mismatch")
        with (
            native.private_sd() as sd,
            native.reopen(handle, _READ_CONTROL | _WRITE_DAC) as writable,
        ):
            present, defaulted, dacl = _I32(), _I32(), _P()
            native.check(
                native.advapi.GetSecurityDescriptorDacl(
                    sd, C.byref(present), C.byref(dacl), C.byref(defaulted)
                )
            )
            result = native.advapi.SetSecurityInfo(
                writable, 1, 4 | 0x80000000, None, None, dacl, None
            )
            if result:
                raise C.WinError(result)

    def chmod(self, path, mode, *, dir_fd=None, follow_symlinks=True):
        native = _native()
        with _parent(path, dir_fd) as (parent, leaf):
            if leaf is None:
                raise PermissionError("cannot_harden_drive_root")
            handle = native.open_handle(leaf, parent=parent, metadata=True)
        try:
            fd = native.crt.open_osfhandle(handle, _os.O_RDONLY | _os.O_BINARY)
        except BaseException:
            native.kernel.CloseHandle(handle)
            raise
        try:
            self.fchmod(fd, mode)
        finally:
            _os.close(fd)

    def fsync(self, fd):
        if _native().info(_native().handle(fd)).attributes & _DIRECTORY:
            flush_directory(fd)
        else:
            flush_file(fd)

    def rename(self, src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        self._rename(src, dst, src_dir_fd, dst_dir_fd, False)

    def replace(self, src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        self._rename(src, dst, src_dir_fd, dst_dir_fd, True)

    def replace_open_target(
        self,
        src: str | _os.PathLike[str],
        dst: str | _os.PathLike[str],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        """Atomically replace while callers retain a share-delete target handle.

        Args:
            src: Source name relative to its retained directory.
            dst: Destination name relative to its retained directory.
            src_dir_fd: Optional retained source directory descriptor.
            dst_dir_fd: Optional retained destination directory descriptor.
        """
        self._rename(src, dst, src_dir_fd, dst_dir_fd, True, posix=True)

    def _rename(self, src, dst, src_fd, dst_fd, replace, *, link=False, posix=False):
        native = _native()
        with (
            _parent(src, src_fd) as (source, name),
            _parent(dst, dst_fd) as (target, new_name),
        ):
            if name is None or new_name is None:
                raise ValueError("cannot_rename_drive_root")
            handle = native.open_handle(
                name, parent=source, metadata=True, extra_access=_DELETE
            )
            try:
                _set_relative_name(
                    native,
                    handle,
                    target,
                    new_name,
                    flags=(_FILE_RENAME_REPLACE_IF_EXISTS if replace else 0)
                    | (_FILE_RENAME_POSIX_SEMANTICS if posix else 0),
                    information_class=11
                    if link
                    else (_FILE_RENAME_INFORMATION_EX if posix else 10),
                )

            finally:
                native.kernel.CloseHandle(handle)

    def link(self, src, dst, *, src_dir_fd=None, dst_dir_fd=None, follow_symlinks=True):
        self._rename(src, dst, src_dir_fd, dst_dir_fd, False, link=True)

    def unlink(self, path, *, dir_fd=None):
        self._delete(path, dir_fd, False)

    def rmdir(self, path, *, dir_fd=None):
        self._delete(path, dir_fd, True)

    def _delete(self, path, dir_fd, directory):
        native = _native()
        with _parent(path, dir_fd) as (parent, leaf):
            if leaf is None:
                raise ValueError("cannot_delete_drive_root")
            handle = native.open_handle(
                leaf, parent=parent, metadata=True, extra_access=_DELETE
            )
        try:
            actual = bool(native.info(handle).attributes & _DIRECTORY)
            if actual != directory:
                raise OSError(
                    errno.EISDIR if actual else errno.ENOTDIR,
                    "unexpected_windows_object_type",
                )
            _dispose_handle(native, handle)
        finally:
            native.kernel.CloseHandle(handle)

    def listdir(self, path="."):
        if not isinstance(path, int):
            fd = self.open(path, self.O_DIRECTORY | _os.O_RDONLY)
            try:
                return self.listdir(fd)
            finally:
                _os.close(fd)
        native, output = _native(), []
        buffer = C.create_string_buffer(65536)
        first = True
        # FILE_FULL_DIR_INFO has FileNameLength at offset 60, filename at 68.
        while True:
            okay = native.kernel.GetFileInformationByHandleEx(
                native.handle(path), 15 if first else 14, buffer, len(buffer)
            )
            first = False
            if not okay:
                if C.get_last_error() == 18:
                    return output
                raise C.WinError(C.get_last_error())
            offset = 0
            while True:
                next_offset = struct.unpack_from("<I", buffer, offset)[0]
                length = struct.unpack_from("<I", buffer, offset + 60)[0]
                if length % 2 or offset + 68 + length > len(buffer):
                    raise OSError(errno.EIO, "invalid_windows_directory_information")
                name = buffer[offset + 68 : offset + 68 + length].decode("utf-16-le")
                if name not in {".", ".."}:
                    output.append(name)
                if not next_offset:
                    break
                if next_offset < 68 or offset + next_offset >= len(buffer):
                    raise OSError(errno.EIO, "invalid_windows_directory_offset")
                offset += next_offset

    def scandir(self, path="."):
        # Recovery callers need names only. Intentionally no misleading path or
        # DirEntry.stat fallback that might follow names outside the pinned root.
        return contextlib.closing(_DirectoryNames(self.listdir(path)))

    def readlink(self, path, *, dir_fd=None):
        raise OSError(errno.ELOOP, "windows_reparse_points_are_never_traversed")

    def utime(self, path, times=None, *, ns=None, dir_fd=None, follow_symlinks=True):
        if not isinstance(path, int):
            native = _native()
            with _parent(path, dir_fd) as (parent, leaf):
                if leaf is None:
                    raise ValueError("cannot_change_drive_root_times")
                handle = native.open_handle(
                    leaf, parent=parent, metadata=True, extra_access=_WRITE_ATTRIBUTES
                )
            descriptor = native.crt.open_osfhandle(handle, _os.O_RDONLY | _os.O_BINARY)
            try:
                return self.utime(descriptor, times, ns=ns)
            finally:
                _os.close(descriptor)
        if ns is None:
            if times is None:
                import time

                ns = (time.time_ns(),) * 2
            else:
                ns = tuple(int(value * 1e9) for value in times)
        native = _native()
        with native.reopen(
            native.handle(path), _WRITE_ATTRIBUTES | _READ_ATTRIBUTES
        ) as handle:
            info = _BasicInfo(
                0, ns[0] // 100 + _EPOCH_100NS, ns[1] // 100 + _EPOCH_100NS, 0, 0
            )
            native.check(
                native.kernel.SetFileInformationByHandle(
                    handle, 0, C.byref(info), C.sizeof(info)
                )
            )

    def listxattr(self, fd):
        """Expose alternate data streams as nonordinary metadata, never omit them."""
        native = _native()
        buffer = C.create_string_buffer(65536)
        okay = native.kernel.GetFileInformationByHandleEx(
            native.handle(fd), 7, buffer, len(buffer)
        )
        # FileStreamInfo reports ERROR_HANDLE_EOF when no streams exist.
        # NTFS directories have no unnamed $DATA stream, unlike regular files.
        if not okay and C.get_last_error() == 38:
            return []
        native.check(okay)
        output, offset = [], 0
        while True:
            next_offset, length = struct.unpack_from("<II", buffer, offset)
            if length % 2 or offset + 24 + length > len(buffer):
                raise OSError(errno.EIO, "invalid_windows_stream_information")
            name = buffer[offset + 24 : offset + 24 + length].decode("utf-16-le")
            if name and name != "::$DATA":
                output.append(name)
            if not next_offset:
                return output
            if next_offset < 24 or offset + next_offset >= len(buffer):
                raise OSError(errno.EIO, "invalid_windows_stream_offset")
            offset += next_offset


class _DirectoryNames:
    def __init__(self, names):
        self._names = iter(names)

    def __iter__(self):
        return self

    def __next__(self):
        return SimpleNamespace(name=next(self._names))

    def close(self):
        pass  # Enumeration copied names while its caller-owned handle was pinned.


class WindowsLocks:
    """Cross-process cooperative shared/exclusive byte locks via LockFileEx."""

    LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8

    def flock(self, fd, operation):
        native, overlap = _native(), _Overlapped()
        if operation == self.LOCK_UN:
            native.check(
                native.kernel.UnlockFileEx(native.handle(fd), 0, 1, 0, C.byref(overlap))
            )
            return
        if operation & ~(
            self.LOCK_SH | self.LOCK_EX | self.LOCK_NB
        ) or operation & 3 not in {1, 2}:
            raise ValueError("invalid_windows_lock_operation")
        flags = (1 if operation & self.LOCK_NB else 0) | (
            2 if operation & self.LOCK_EX else 0
        )
        if not native.kernel.LockFileEx(
            native.handle(fd), flags, 0, 1, 0, C.byref(overlap)
        ):
            error = C.get_last_error()
            if error in {32, 33, 158}:
                raise BlockingIOError(errno.EAGAIN, "windows_lock_busy")
            raise C.WinError(error)


def volume_read_only(path) -> bool:
    """Whether the local NTFS volume holding ``path`` is mounted read-only.

    Read-only is a property of the volume, and this layer refuses reparse
    points, so the drive root answers for every path on the drive.

    Args:
        path: An absolute local drive path; it does not have to exist.

    Returns:
        True when the volume has ``FILE_READ_ONLY_VOLUME`` set.

    Raises:
        OSError: If the drive root cannot be opened or is not local NTFS.
        ValueError: If ``path`` is not an absolute local drive path.
    """
    drive, _ = _split_local(path)
    native = _native()
    handle = native.open_handle("\\??\\" + drive + "\\", directory=True)
    try:
        filesystem, flags = C.create_unicode_buffer(32), _U32()
        native.check(
            native.kernel.GetVolumeInformationByHandleW(
                handle, None, 0, None, None, C.byref(flags), filesystem, len(filesystem)
            )
        )
        return bool(flags.value & 0x80000)  # FILE_READ_ONLY_VOLUME
    finally:
        native.kernel.CloseHandle(handle)


def native_identity(fd: int) -> dict[str, str | int]:
    """Read the actual local-NTFS runtime/volume identity for capability checks."""
    native, handle = _native(), _native().handle(fd)
    native.info(handle)
    native.ntfs(handle)
    filesystem, flags = C.create_unicode_buffer(32), _U32()
    native.check(
        native.kernel.GetVolumeInformationByHandleW(
            handle, None, 0, None, None, C.byref(flags), filesystem, len(filesystem)
        )
    )
    if flags.value & 0x80000:  # FILE_READ_ONLY_VOLUME
        raise OSError(errno.EROFS, "windows_readonly_volume")
    return {
        "os": platform.system(),
        "release": platform.release(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "filesystem": filesystem.value,
        "flags": flags.value,
    }


def _set_relative_name(
    native, handle, target, new_name, *, flags=0, information_class=10
):
    encoded = new_name.encode("utf-16-le")
    size = C.sizeof(_RenameInfo) + len(encoded)
    buffer = C.create_string_buffer(size)
    info = _RenameInfo.from_buffer(buffer)
    info.flags, info.root, info.length = flags, target, len(encoded)
    C.memmove(C.addressof(buffer) + _RenameInfo.name.offset, encoded, len(encoded))
    status = _IOStatus()
    native.ntcheck(
        native.nt.NtSetInformationFile(
            handle,
            C.byref(status),
            buffer,
            size,
            information_class,
        )
    )


def _dispose_handle(native, handle):
    # Remove the visible name on close of the disposition handle.
    flags = _U32(1 | 2)  # FILE_DISPOSITION_DELETE | POSIX_SEMANTICS
    native.check(
        native.kernel.SetFileInformationByHandle(
            handle, 21, C.byref(flags), C.sizeof(flags)
        )
    )


def _private_identity(handle: int, *, directory: bool) -> tuple[int, int, int]:
    """Read the NTFS identity and exact FILETIME creation ticks from this handle."""
    native = _native()
    info = native.info(handle)
    if bool(info.attributes & _DIRECTORY) != directory or (
        not directory and info.links != 1
    ):
        raise OSError("unexpected_custody_object")
    uid, mode = native.security(handle, directory)
    if uid != 1000 or mode & 0o077:
        raise PermissionError("private_custody_object_required")
    return (
        info.volume,
        (info.index_high << 32) | info.index_low,
        (info.created[1] << 32) | info.created[0],
    )


def _final_name(handle: int, volume_format: int) -> str:
    native = _native()
    buffer = C.create_unicode_buffer(32768)
    size = native.check(
        native.kernel.GetFinalPathNameByHandleW(
            handle, buffer, len(buffer), volume_format
        )
    )
    if size >= len(buffer):
        raise OSError("custody_path_too_long")
    return buffer.value


@contextlib.contextmanager
def _hold_private_parent(parent_fd: int) -> Iterator[int]:
    """Lock names from the physical volume through the borrowed directory."""
    native = _native()
    original = native.handle(parent_fd)
    identity = _private_identity(original, directory=True)
    path = Path(_final_name(original, 1))  # VOLUME_NAME_GUID, FILE_NAME_NORMALIZED
    if not re.fullmatch(_VOLUME_GUID_ROOT, path.anchor, re.IGNORECASE):
        raise OSError("physical_volume_root_required")

    def close(handle):
        native.check(native.kernel.CloseHandle(handle))

    with contextlib.ExitStack() as stack:
        parent: Any = None
        for name in ("\\??\\" + path.anchor[4:], *map(_component, path.parts[1:])):
            parent = native.open_handle(
                name, parent=parent, directory=True, share_mode=3
            )
            stack.callback(close, parent)
            uid, mode = native.security(parent, True)
            if uid not in (0, 1000) or mode & 0o022 and not mode & _stat.S_ISVTX:
                raise PermissionError("unsafe_custody_directory")
        if _private_identity(parent, directory=True) != identity:
            raise OSError("custody_parent_changed")
        yield parent


class HeldRegularFile:
    """A seekable file and exclusive NTFS effect handle in one borrowed scope."""

    def __init__(
        self, parent_fd: int, parent_handle: int, stream: BinaryIO, name: str
    ) -> None:
        self._parent_fd = parent_fd
        self._parent_handle = parent_handle
        self._stream = stream
        self._name = name
        self._deleted = False
        self._proof = self._inspect(_native().handle(stream.fileno()))

    def __copy__(self):
        raise TypeError("exclusive_regular_file_owner")

    def __deepcopy__(self, memo):
        raise TypeError("exclusive_regular_file_owner")

    @property
    def stream(self) -> BinaryIO:
        """Borrow the unbuffered file stream within the open custody context."""
        return self._stream

    def _inspect(self, handle):
        leaf = _private_identity(handle, directory=False)
        parent = _private_identity(self._parent_handle, directory=True)
        if leaf[0] != parent[0]:
            raise OSError("cross_volume_custody_unqualified")
        # Normalized name of the open object, including actual NTFS spelling.
        if ntpath.basename(_final_name(handle, 4)) != self._name:
            raise OSError("custody_name_changed")
        return parent, leaf

    def _verified_handle(self):
        handle = _native().handle(self.stream.fileno())
        if self._inspect(handle) != self._proof:
            raise OSError("custody_identity_changed")
        return handle

    @property
    def identity(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """Verify the live parent and leaf against their proofs at acquisition."""
        self._verified_handle()
        return self._proof

    def flush_file(self) -> None:
        """Persist verified bytes using this handle's own write access."""
        native = _native()
        native.check(native.kernel.FlushFileBuffers(self._verified_handle()))

    def rename_new(self, target_name: str) -> None:
        """Flush and rename this exact file within its parent, preserving collisions."""
        target_name = _component(target_name)
        if target_name.casefold() == self._name.casefold():
            raise FileExistsError("destination_exists")
        self.flush_file()
        native = _native()
        _set_relative_name(
            native,
            self._verified_handle(),
            self._parent_handle,
            target_name,
        )
        self._name = target_name
        flush_directory(self._parent_fd)

    def delete(self) -> None:
        """Dispose this exact file, close its delete handle, then persist removal."""
        if self._deleted:
            return
        _dispose_handle(_native(), self._verified_handle())
        self.stream.close()
        flush_directory(self._parent_fd)
        self._deleted = True


@contextlib.contextmanager
def hold_regular(
    parent_fd: int, name: str, *, create: bool = False
) -> Iterator[HeldRegularFile]:
    """Retain one parent and its exclusive, no-follow regular-file effect handle."""
    native = _native()
    name = _component(name)
    with _hold_private_parent(parent_fd) as parent:
        flags = _os.O_RDWR | (_os.O_CREAT | _os.O_EXCL if create else 0)
        handle = native.open_handle(
            name,
            parent=parent,
            flags=flags,
            extra_access=_DELETE | 0x40000000,  # GENERIC_WRITE for FlushFileBuffers
            share_mode=0,
        )
        try:
            mode = _os.O_RDWR if create else _os.O_RDONLY
            fd = native.crt.open_osfhandle(handle, mode | 0x8000)  # O_BINARY
        except BaseException:
            native.check(native.kernel.CloseHandle(handle))
            raise
        try:
            stream = _os.fdopen(fd, "r+b" if create else "rb", buffering=0)
        except BaseException:
            _os.close(fd)
            raise
        with stream:
            yield HeldRegularFile(parent_fd, parent, stream, name)


def rename_noreplace(src_fd: int, src: str, dst_fd: int, dst: str) -> None:
    """Publish through native relative rename with ReplaceIfExists false."""
    WindowsOS().rename(src, dst, src_dir_fd=src_fd, dst_dir_fd=dst_fd)


def flush_directory(fd: int) -> None:
    """Flush directory data/metadata and the device cache with native flags zero.

    NtFlushBuffersFileEx(normal) documents metadata and storage synchronization.
    A same-object directory handle obtains FILE_ADD_FILE/ADD_SUBDIRECTORY (the
    directory meanings of write/append) because read-only handles cannot flush.
    Neither unsupported native calls nor permission errors become success.
    """
    native, handle = _native(), _native().handle(fd)
    if not native.info(handle).attributes & _DIRECTORY:
        raise OSError(errno.ENOTDIR, "directory_barrier_requires_directory")
    native.ntfs(handle)
    with native.reopen(handle, 2 | 4) as writable:
        status = _IOStatus()
        native.ntcheck(
            native.nt.NtFlushBuffersFileEx(writable, 0, None, 0, C.byref(status))
        )
        native.ntcheck(C.c_int32(status.Status or 0).value)


def flush_file(fd: int) -> None:
    """Flush the pinned regular file's buffered data; propagate all failures."""
    native, handle = _native(), _native().handle(fd)
    native.info(handle)
    # Windows FlushFileBuffers requires GENERIC_WRITE. Reopen the same object,
    # never a reconstructed path, when a verifier holds a read-only descriptor.
    with native.reopen(handle, 0x40000000) as writable:
        native.check(native.kernel.FlushFileBuffers(writable))
