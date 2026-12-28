// CPU fault injection at the HIP and page-pool boundaries of real Region.
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "src/core/hip/state_page_pool.hpp"
#include "src/core/hip/state_region.hpp"
#include "src/core/hip/state_shared_page.hpp"
#include "src/mem/remap_barrier.hpp"

using namespace gufo::mem;
namespace {
bool unmap_fault = false, access_fault = false, clear_fault = false;
std::map<std::uintptr_t, hipMemGenericAllocationHandle_t> mappings;
std::vector<hipMemGenericAllocationHandle_t> released;
std::size_t next_handle = 1;
std::size_t freed_ranges = 0;
bool recycle = false;
std::size_t acquire_limit = 0;
int failures = 0;
void check(bool value, const char* msg) {
  if (!value) {
    std::cerr << "FAIL: " << msg << '\n';
    ++failures;
  }
}
}  // namespace
hipError_t hipGetDevice(int* d) {
  *d = 0;
  return hipSuccess;
}
hipError_t hipGetLastError() {
  return hipSuccess;
}
hipError_t hipMemAddressReserve(void** p, std::size_t n, std::size_t a, void*,
                                unsigned long long) {
  *p = std::aligned_alloc(a, n);
  return *p ? hipSuccess : hipErrorInvalidValue;
}
hipError_t hipMemAddressFree(void* p, std::size_t) {
  ++freed_ranges;
  std::free(p);
  return hipSuccess;
}
hipError_t hipMalloc(void** p, std::size_t n) {
  *p = std::malloc(n);
  return *p ? hipSuccess : hipErrorInvalidValue;
}
hipError_t hipFree(void* p) {
  std::free(p);
  return hipSuccess;
}
hipError_t hipMemset(void*, int, std::size_t) {
  return hipSuccess;
}
hipError_t hipMemsetAsync(void*, int, std::size_t, hipStream_t) {
  return clear_fault ? hipErrorInvalidValue : hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) {
  return hipSuccess;
}
hipError_t hipMemMap(void* p, std::size_t, std::size_t,
                     hipMemGenericAllocationHandle_t h, unsigned long long) {
  return mappings.emplace(reinterpret_cast<std::uintptr_t>(p), h).second
             ? hipSuccess
             : hipErrorInvalidValue;
}
hipError_t hipMemUnmap(void* p, std::size_t n) {
  if (unmap_fault)
    return hipErrorInvalidValue;
  for (std::size_t i = 0; i < n; i += kPageBytes)
    mappings.erase(reinterpret_cast<std::uintptr_t>(p) + i);
  return hipSuccess;
}
hipError_t hipMemSetAccess(void*, std::size_t, const hipMemAccessDesc*,
                           std::size_t) {
  return access_fault ? hipErrorInvalidValue : hipSuccess;
}
namespace gufo::mem {
static std::shared_ptr<PagePool> fake_pool;
std::shared_ptr<PagePool> PagePool::ForDevice(int) {
  if (!fake_pool)
    fake_pool = std::make_shared<PagePool>(0, nullptr, nullptr, 0);
  return fake_pool;
}
PagePool::PagePool(int device, std::function<bool(std::uint64_t)> a,
                   std::function<std::uint64_t()> b, std::uint64_t floor)
    : device_(device),
      may_create_(a),
      host_available_(b),
      floor_bytes_(floor) {}
PagePool::~PagePool() = default;
bool PagePool::Acquire(hipMemGenericAllocationHandle_t* h, bool* r) {
  if (acquire_limit && next_handle > acquire_limit)
    return false;
  *r = recycle;
  *h = next_handle++;
  return true;
}
void PagePool::Release(hipMemGenericAllocationHandle_t h) {
  released.push_back(h);
}
void PagePool::Warm(std::size_t) {}
void PagePool::MapAhead(const std::shared_ptr<Region>&, std::size_t) {}
hipStream_t PagePool::ZeroStream() {
  return reinterpret_cast<void*>(1);
}
bool PagePool::DropFixups(const std::byte*, const std::byte*) {
  return false;
}
bool PagePool::SettleRemaps() {
  return RemapBarrier::Settle();
}
std::byte* PagePool::AliasForCopy(hipMemGenericAllocationHandle_t) {
  return nullptr;
}
void PagePool::ReturnAlias(const std::byte*, std::shared_ptr<void>) {}
void PagePool::UnmapDoneAliases() {}
void PagePool::QueueCopy(std::byte*, const std::byte*, std::shared_ptr<void>) {}
void PagePool::QueueClear(std::byte*, std::size_t) {}
}  // namespace gufo::mem
int main(int argc, char** argv) {
  std::string scenario = argc == 2 ? argv[1] : "";
  std::string err;
  auto account = std::make_shared<StateAccount>();
  auto r = Region::Create({kPageBytes, 2, 1, 0}, &err, account);
  check(r != nullptr, "region created");
  if (!r)
    return 1;
  if (scenario == "pressure") {
    recycle = true;
    acquire_limit = 1;
    check(!r->Ensure(2, &err), "partial allocation failure reported");
    check(r->mapped_bytes() == 0 && account->mapped_bytes() == 0,
          "unfinished recycled page rolled back");
    acquire_limit = 0;
    check(r->Ensure(2, &err), "ordinary pressure failure remains retryable");
    check(r->backed_rows() == 2, "retried mapping published");
  } else if (scenario == "destroy") {
    StateLedger::Process().EnableLending();
    check(r->Ensure(1), "source mapping");
    auto shared = r->Share(0, kPageBytes);
    check(shared != nullptr, "shared page exists");
    unmap_fault = true;
    r.reset();
    shared.reset();
    check(released.empty(),
          "uncertain shared handle not recycled on destruction");
    check(freed_ranges == 0, "uncertain VA range not freed");
    check(account->mapped_bytes() == kPageBytes,
          "uncertain account charge retained");
  } else if (scenario == "replace") {
    StateLedger::Process().EnableLending();
    check(r->Ensure(1), "source mapping");
    auto shared = r->Share(0, kPageBytes);
    check(shared != nullptr, "shared page exists");
    auto old = shared->handle();
    unmap_fault = true;
    check(!r->PrepareWrite(0, 1, 0, &err),
          "failed replacement reports failure");
    shared.reset();
    check(r->mapped_bytes() == kPageBytes, "old mapping remains charged");
    check(std::find(released.begin(), released.end(), old) == released.end(),
          "old physical page retained");
    check(!r->SettleRemaps(&err), "replacement cannot settle");
    unmap_fault = false;
  } else if (scenario == "restore" || scenario == "restore-drop") {
    StateLedger::Process().EnableLending();
    auto source = Region::Create({kPageBytes, 2, 1, 0}, &err);
    check(source && source->Ensure(1), "source mapping");
    auto shared = source->Share(0, kPageBytes);
    std::vector<std::shared_ptr<SharedPage>> plan{shared};
    if (scenario == "restore-drop") {
      check(r->Ensure(1), "destination preexisting mapping");
      unmap_fault = true;
    } else {
      access_fault = true;
    }
    auto adopted = r->Restore(plan, 1);
    check(!adopted[0], "unconfirmed restore not adopted");
    check(r->mapped_bytes() == kPageBytes,
          "unconfirmed destination remains charged");
    check(!source->SettleRemaps(&err),
          "different region cannot settle faulted pool");
    check(!source->Ensure(1, &err), "warm fast path refuses faulted pool");
    unmap_fault = access_fault = false;
  } else if (scenario == "unmap") {
    check(r->Ensure(2), "initial map success");
    const auto before = released.size();
    unmap_fault = true;
    r->TrimTo(0);
    check(r->mapped_bytes() == 2 * kPageBytes &&
              account->mapped_bytes() == 2 * kPageBytes,
          "failed unmap retains accounting");
    check(released.size() == before, "failed unmap does not recycle");
    check(!r->Ensure(1, &err), "failed pool refuses future use");
    check(!r->SettleRemaps(&err), "failed pool refuses settlement");
    unmap_fault = false;
    r.reset();
    check(released.size() == before + 2,
          "successful destructor cleans retained pages");
  } else if (scenario == "access" || scenario == "clear") {
    access_fault = scenario == "access";
    clear_fault = scenario == "clear";
    recycle = clear_fault;
    check(!r->Ensure(1, &err), "failed transition reports failure");
    check(r->backed_rows() == 0, "failed transition not published");
    access_fault = clear_fault = false;
    check(!r->Ensure(1, &err), "failed transition cannot be skipped by retry");
    check(!r->SettleRemaps(&err), "failed pool refuses settlement");
    check(r->mapped_bytes() == kPageBytes, "unconfirmed mapping retained");
  } else if (scenario == "normal") {
    check(r->Ensure(2, &err), "normal map");
    check(r->backed_rows() == 2, "normal publication");
    r->TrimTo(0);
    check(r->mapped_bytes() == 0 && released.size() == 2, "normal trim");
  } else
    return 2;
  if (failures == 0)
    std::cout << "PASS " << scenario << '\n';
  return failures != 0;
}
