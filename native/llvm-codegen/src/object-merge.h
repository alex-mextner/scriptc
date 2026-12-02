#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/TargetParser/Triple.h"

#include <optional>
#include <string>

namespace scriptc {

// Whether this host can merge several relocatable objects for TargetTriple
// into one relocatable object without leaking promoted local symbols.
bool canMergeRelocatableObjects(const llvm::Triple &TargetTriple);

// Merges PartPaths (in order) into OutputPath as a single relocatable object
// for TargetTriple, demoting PromotedSymbols back to local (non-external)
// linkage so separate object compiles never collide at link time.
// Returns an error message on failure, or nullopt on success.
std::optional<std::string>
mergeRelocatableObjects(const llvm::Triple &TargetTriple,
                        llvm::ArrayRef<std::string> PartPaths,
                        llvm::StringRef OutputPath,
                        const llvm::StringSet<> &PromotedSymbols);

} // namespace scriptc
