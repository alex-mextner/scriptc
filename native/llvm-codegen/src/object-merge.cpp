#include "object-merge.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/LEB128.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

using namespace llvm;
using namespace llvm::support::endian;

namespace scriptc {

namespace {

#if defined(__APPLE__)
StringRef machoArchName(Triple::ArchType Arch) {
  switch (Arch) {
  case Triple::aarch64:
    return "arm64";
  case Triple::x86_64:
    return "x86_64";
  default:
    return "";
  }
}
#endif

bool hostMatchesElfArch(const Triple &TargetTriple) {
#if defined(__linux__) && defined(__x86_64__)
  return TargetTriple.getArch() == Triple::x86_64;
#elif defined(__linux__) && defined(__aarch64__)
  return TargetTriple.getArch() == Triple::aarch64;
#else
  (void)TargetTriple;
  return false;
#endif
}

std::optional<std::string> findRelocatableLinker(const Triple &TargetTriple) {
  if (TargetTriple.isOSBinFormatMachO()) {
#if defined(__APPLE__)
    if (machoArchName(TargetTriple.getArch()).empty())
      return std::nullopt;
    if (ErrorOr<std::string> Ld = sys::findProgramByName("ld"))
      return *Ld;
#endif
    return std::nullopt;
  }
  if (TargetTriple.isOSBinFormatELF()) {
    if (TargetTriple.getArch() != Triple::x86_64 &&
        TargetTriple.getArch() != Triple::aarch64)
      return std::nullopt;
    if (ErrorOr<std::string> Lld = sys::findProgramByName("ld.lld"))
      return *Lld;
    if (hostMatchesElfArch(TargetTriple))
      if (ErrorOr<std::string> Ld = sys::findProgramByName("ld"))
        return *Ld;
    return std::nullopt;
  }
  return std::nullopt;
}

std::optional<std::string> runLinker(StringRef Program,
                                     ArrayRef<StringRef> Args,
                                     StringRef OutputPath) {
  SmallString<256> ErrPath(OutputPath);
  ErrPath.append(".ld-err-%%%%%%");
  int ErrFd = -1;
  if (std::error_code EC = sys::fs::createUniqueFile(ErrPath, ErrFd, ErrPath))
    return "failed to create linker diagnostic file: " + EC.message();
  sys::Process::SafelyCloseFileDescriptor(ErrFd);

  std::optional<StringRef> Redirects[] = {std::nullopt, std::nullopt,
                                          StringRef(ErrPath)};
  std::string ExecError;
  bool ExecutionFailed = false;
  int ExitCode = sys::ExecuteAndWait(Program, Args, std::nullopt, Redirects,
                                     /*SecondsToWait=*/0, /*MemoryLimit=*/0,
                                     &ExecError, &ExecutionFailed);

  std::string Stderr;
  if (ErrorOr<std::unique_ptr<MemoryBuffer>> Buf =
          MemoryBuffer::getFile(ErrPath))
    Stderr = (*Buf)->getBuffer().trim().str();
  sys::fs::remove(ErrPath);

  if (ExecutionFailed)
    return "relocatable linker failed to execute: " + ExecError;
  if (ExitCode != 0) {
    std::string Message =
        "relocatable linker exited with status " + std::to_string(ExitCode);
    if (!Stderr.empty())
      Message += ": " + Stderr;
    return Message;
  }
  return std::nullopt;
}

// Demotes only the promoted local symbols in a merged ELF64 little-endian
// relocatable object back to STB_LOCAL, updating .symtab ordering, sh_info,
// optional SHT_SYMTAB_SHNDX, relocations, section groups, and
// SHT_LLVM_ADDRSIG in place without renumbering sections.
std::optional<std::string>
localizeElfPromotedSymbols(StringRef Path,
                           const StringSet<> &PromotedSymbols) {
  if (PromotedSymbols.empty())
    return std::nullopt;

  ErrorOr<std::unique_ptr<MemoryBuffer>> FileBuf =
      MemoryBuffer::getFile(Path, /*IsText=*/false,
                            /*RequiresNullTerminator=*/false);
  if (!FileBuf)
    return "failed to read merged ELF object: " + FileBuf.getError().message();

  StringRef Raw = (*FileBuf)->getBuffer();
  std::vector<uint8_t> Data(Raw.begin(), Raw.end());

  constexpr size_t EhdrSize = 64;
  constexpr size_t ShdrSize = 64;
  constexpr size_t SymSize = 24;

  if (Data.size() < EhdrSize ||
      std::memcmp(Data.data(), "\x7f" "ELF", 4) != 0)
    return "merged object is not an ELF file";
  if (Data[ELF::EI_CLASS] != ELF::ELFCLASS64 ||
      Data[ELF::EI_DATA] != ELF::ELFDATA2LSB)
    return "unsupported ELF class or byte order (expected 64-bit little-endian)";
  if (read16le(Data.data() + 16) != ELF::ET_REL)
    return "merged ELF object is not relocatable (ET_REL)";

  uint64_t ShOff = read64le(Data.data() + 40);
  uint16_t ShEntSize = read16le(Data.data() + 58);
  uint32_t ShNum = read16le(Data.data() + 60);
  if (ShEntSize != ShdrSize)
    return "unexpected ELF section header size";
  if (ShOff > Data.size())
    return "invalid ELF section header table offset";
  if (ShNum == 0) {
    if (ShOff + ShdrSize > Data.size())
      return "truncated ELF section header 0";
    uint64_t ExtShNum = read64le(Data.data() + ShOff + 32);
    if (ExtShNum > UINT32_MAX)
      return "ELF section count out of range";
    ShNum = static_cast<uint32_t>(ExtShNum);
  }
  if (uint64_t(ShNum) * ShdrSize > Data.size() - ShOff)
    return "truncated ELF section header table";

  auto shdrAt = [&](uint32_t Idx) -> uint8_t * {
    return Data.data() + ShOff + uint64_t(Idx) * ShdrSize;
  };

  uint32_t SymtabIdx = 0;
  bool HasSymtab = false;
  for (uint32_t I = 0; I < ShNum; ++I) {
    if (read32le(shdrAt(I) + 4) == ELF::SHT_SYMTAB) {
      SymtabIdx = I;
      HasSymtab = true;
      break;
    }
  }
  if (!HasSymtab)
    return std::nullopt;

  uint64_t SymOff = read64le(shdrAt(SymtabIdx) + 24);
  uint64_t SymBytes = read64le(shdrAt(SymtabIdx) + 32);
  uint32_t StrtabIdx = read32le(shdrAt(SymtabIdx) + 40);
  uint64_t SymEntSize = read64le(shdrAt(SymtabIdx) + 56);
  if (SymEntSize != SymSize || SymBytes % SymSize != 0 ||
      SymOff > Data.size() || SymBytes > Data.size() - SymOff)
    return "invalid ELF symbol table";
  if (StrtabIdx >= ShNum)
    return "ELF symbol table references invalid string table";

  uint64_t StrOff = read64le(shdrAt(StrtabIdx) + 24);
  uint64_t StrSize = read64le(shdrAt(StrtabIdx) + 32);
  if (StrOff > Data.size() || StrSize > Data.size() - StrOff)
    return "invalid ELF string table";

  uint32_t ShndxIdx = 0;
  bool HasShndx = false;
  for (uint32_t I = 0; I < ShNum; ++I) {
    uint8_t *Sh = shdrAt(I);
    if (read32le(Sh + 4) == ELF::SHT_SYMTAB_SHNDX &&
        read32le(Sh + 40) == SymtabIdx) {
      ShndxIdx = I;
      HasShndx = true;
      break;
    }
  }

  uint32_t SymCount = static_cast<uint32_t>(SymBytes / SymSize);
  if (SymCount <= 1)
    return std::nullopt;

  std::vector<uint8_t> OrigSymtab(Data.begin() + SymOff,
                                  Data.begin() + SymOff + SymBytes);
  bool Changed = false;
  for (uint32_t I = 1; I < SymCount; ++I) {
    uint8_t *Sym = OrigSymtab.data() + uint64_t(I) * SymSize;
    uint32_t NameOff = read32le(Sym);
    uint8_t Info = Sym[4];
    uint16_t Shndx = read16le(Sym + 6);
    uint8_t Binding = Info >> 4;
    bool Defined = Shndx != ELF::SHN_UNDEF && Shndx != ELF::SHN_COMMON;
    if (Binding == ELF::STB_LOCAL || !Defined || NameOff >= StrSize)
      continue;
    const char *NameStart =
        reinterpret_cast<const char *>(Data.data() + StrOff + NameOff);
    size_t MaxLen = static_cast<size_t>(StrSize - NameOff);
    const void *Nul = std::memchr(NameStart, '\0', MaxLen);
    StringRef Name(NameStart,
                   Nul ? static_cast<size_t>(static_cast<const char *>(Nul) -
                                             NameStart)
                       : MaxLen);
    if (PromotedSymbols.contains(Name)) {
      Sym[4] = static_cast<uint8_t>((ELF::STB_LOCAL << 4) | (Info & 0x0f));
      Sym[5] = static_cast<uint8_t>((Sym[5] & ~0x03u) | ELF::STV_DEFAULT);
      Changed = true;
    }
  }

  if (!Changed)
    return std::nullopt;

  // ELF requires all STB_LOCAL symbols to precede non-local symbols in .symtab,
  // with sh_info holding the index of the first non-local symbol.
  std::vector<uint32_t> LocalOrder;
  std::vector<uint32_t> GlobalOrder;
  LocalOrder.reserve(SymCount);
  GlobalOrder.reserve(SymCount);
  LocalOrder.push_back(0);
  for (uint32_t I = 1; I < SymCount; ++I) {
    uint8_t Info = OrigSymtab[uint64_t(I) * SymSize + 4];
    if ((Info >> 4) == ELF::STB_LOCAL)
      LocalOrder.push_back(I);
    else
      GlobalOrder.push_back(I);
  }
  uint32_t FirstNonLocal = static_cast<uint32_t>(LocalOrder.size());

  std::vector<uint32_t> NewOrder;
  NewOrder.reserve(SymCount);
  NewOrder.insert(NewOrder.end(), LocalOrder.begin(), LocalOrder.end());
  NewOrder.insert(NewOrder.end(), GlobalOrder.begin(), GlobalOrder.end());

  std::vector<uint32_t> OldToNew(SymCount, 0);
  for (uint32_t NewIdx = 0; NewIdx < SymCount; ++NewIdx)
    OldToNew[NewOrder[NewIdx]] = NewIdx;

  // Rewrite .symtab and update its sh_info.
  for (uint32_t NewIdx = 0; NewIdx < SymCount; ++NewIdx) {
    std::memcpy(Data.data() + SymOff + uint64_t(NewIdx) * SymSize,
                OrigSymtab.data() + uint64_t(NewOrder[NewIdx]) * SymSize,
                SymSize);
  }
  write32le(shdrAt(SymtabIdx) + 44, FirstNonLocal);

  // Reorder SHT_SYMTAB_SHNDX if present.
  if (HasShndx) {
    uint64_t ShndxOff = read64le(shdrAt(ShndxIdx) + 24);
    uint64_t ShndxBytes = read64le(shdrAt(ShndxIdx) + 32);
    if (ShndxOff > Data.size() || ShndxBytes > Data.size() - ShndxOff ||
        ShndxBytes != uint64_t(SymCount) * 4)
      return "invalid SHT_SYMTAB_SHNDX section";
    std::vector<uint8_t> OrigShndx(Data.begin() + ShndxOff,
                                   Data.begin() + ShndxOff + ShndxBytes);
    for (uint32_t NewIdx = 0; NewIdx < SymCount; ++NewIdx) {
      std::memcpy(Data.data() + ShndxOff + uint64_t(NewIdx) * 4,
                  OrigShndx.data() + uint64_t(NewOrder[NewIdx]) * 4, 4);
    }
  }

  // Remap symbol indices in relocations, section groups, and .llvm_addrsig.
  for (uint32_t I = 0; I < ShNum; ++I) {
    uint32_t Type = read32le(shdrAt(I) + 4);
    uint32_t Link = read32le(shdrAt(I) + 40);
    if (Link != SymtabIdx)
      continue;
    if (Type == ELF::SHT_RELA) {
      uint64_t Off = read64le(shdrAt(I) + 24);
      uint64_t Bytes = read64le(shdrAt(I) + 32);
      constexpr size_t RelaSize = 24;
      if (Off > Data.size() || Bytes > Data.size() - Off ||
          Bytes % RelaSize != 0)
        return "invalid ELF SHT_RELA section";
      for (uint64_t Pos = 0; Pos < Bytes; Pos += RelaSize) {
        uint8_t *Entry = Data.data() + Off + Pos;
        uint64_t RInfo = read64le(Entry + 8);
        uint32_t OldSym = static_cast<uint32_t>(RInfo >> 32);
        if (OldSym >= SymCount)
          return "ELF relocation references out-of-range symbol";
        uint64_t NewRInfo =
            (uint64_t(OldToNew[OldSym]) << 32) | (RInfo & 0xffffffffULL);
        write64le(Entry + 8, NewRInfo);
      }
    } else if (Type == ELF::SHT_REL) {
      uint64_t Off = read64le(shdrAt(I) + 24);
      uint64_t Bytes = read64le(shdrAt(I) + 32);
      constexpr size_t RelSize = 16;
      if (Off > Data.size() || Bytes > Data.size() - Off ||
          Bytes % RelSize != 0)
        return "invalid ELF SHT_REL section";
      for (uint64_t Pos = 0; Pos < Bytes; Pos += RelSize) {
        uint8_t *Entry = Data.data() + Off + Pos;
        uint64_t RInfo = read64le(Entry + 8);
        uint32_t OldSym = static_cast<uint32_t>(RInfo >> 32);
        if (OldSym >= SymCount)
          return "ELF relocation references out-of-range symbol";
        uint64_t NewRInfo =
            (uint64_t(OldToNew[OldSym]) << 32) | (RInfo & 0xffffffffULL);
        write64le(Entry + 8, NewRInfo);
      }
    } else if (Type == ELF::SHT_GROUP) {
      uint32_t SigSym = read32le(shdrAt(I) + 44);
      if (SigSym < SymCount)
        write32le(shdrAt(I) + 44, OldToNew[SigSym]);
    } else if (Type == ELF::SHT_LLVM_ADDRSIG) {
      uint64_t Off = read64le(shdrAt(I) + 24);
      uint64_t Bytes = read64le(shdrAt(I) + 32);
      if (Off > Data.size() || Bytes > Data.size() - Off)
        return "invalid SHT_LLVM_ADDRSIG section";
      SmallString<256> Encoded;
      raw_svector_ostream EncStream(Encoded);
      const uint8_t *Cur = Data.data() + Off;
      const uint8_t *End = Cur + Bytes;
      while (Cur < End) {
        unsigned N = 0;
        const char *Err = nullptr;
        uint64_t OldSym = decodeULEB128(Cur, &N, End, &Err);
        if (Err != nullptr || N == 0 || OldSym >= SymCount)
          return "invalid SHT_LLVM_ADDRSIG entry";
        Cur += N;
        encodeULEB128(OldToNew[static_cast<uint32_t>(OldSym)], EncStream);
      }
      if (Encoded.size() <= Bytes) {
        std::memcpy(Data.data() + Off, Encoded.data(), Encoded.size());
        write64le(shdrAt(I) + 32, Encoded.size());
      } else {
        uint64_t NewOff = Data.size();
        Data.insert(Data.end(), Encoded.begin(), Encoded.end());
        write64le(shdrAt(I) + 24, NewOff);
        write64le(shdrAt(I) + 32, Encoded.size());
      }
    }
  }

  std::error_code EC;
  raw_fd_ostream Out(Path, EC, sys::fs::OF_None);
  if (EC)
    return "failed to write localized ELF object: " + EC.message();
  Out.write(reinterpret_cast<const char *>(Data.data()), Data.size());
  Out.close();
  if (Out.has_error())
    return "failed to write localized ELF object: " + Out.error().message();
  return std::nullopt;
}

} // namespace

bool canMergeRelocatableObjects(const Triple &TargetTriple) {
  return findRelocatableLinker(TargetTriple).has_value();
}

std::optional<std::string>
mergeRelocatableObjects(const Triple &TargetTriple,
                        ArrayRef<std::string> PartPaths, StringRef OutputPath,
                        const StringSet<> &PromotedSymbols) {
  std::optional<std::string> Linker = findRelocatableLinker(TargetTriple);
  if (!Linker)
    return "no relocatable linker available for target " + TargetTriple.str();

  SmallVector<StringRef, 16> Args;
  Args.push_back(*Linker);
  Args.push_back("-r");
#if defined(__APPLE__)
  if (TargetTriple.isOSBinFormatMachO()) {
    StringRef Arch = machoArchName(TargetTriple.getArch());
    if (Arch.empty())
      return "unsupported Mach-O architecture for relocatable merge";
    Args.push_back("-arch");
    Args.push_back(Arch);
  }
#endif
  Args.push_back("-o");
  Args.push_back(OutputPath);
  for (const std::string &Part : PartPaths)
    Args.push_back(Part);

  if (std::optional<std::string> Error = runLinker(*Linker, Args, OutputPath))
    return Error;

  if (TargetTriple.isOSBinFormatELF())
    return localizeElfPromotedSymbols(OutputPath, PromotedSymbols);

  return std::nullopt;
}

} // namespace scriptc
