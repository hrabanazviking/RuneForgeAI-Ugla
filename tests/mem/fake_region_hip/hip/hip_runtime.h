#ifndef GUFO_TESTS_MEM_FAKE_REGION_HIP_RUNTIME_H_
#define GUFO_TESTS_MEM_FAKE_REGION_HIP_RUNTIME_H_
#include <cstddef>
#include <cstdint>
using hipStream_t = void*;
using hipMemGenericAllocationHandle_t = std::uintptr_t;
struct hipMemAllocationProp {};
struct hipMemAccessDesc {};
enum hipError_t { hipSuccess, hipErrorInvalidValue };
hipError_t hipGetDevice(int*);
hipError_t hipGetLastError();
hipError_t hipMemAddressReserve(void**, std::size_t, std::size_t, void*,
                                unsigned long long);
hipError_t hipMemAddressFree(void*, std::size_t);
hipError_t hipMalloc(void**, std::size_t);
hipError_t hipFree(void*);
hipError_t hipMemset(void*, int, std::size_t);
hipError_t hipMemsetAsync(void*, int, std::size_t, hipStream_t);
hipError_t hipStreamSynchronize(hipStream_t);
hipError_t hipMemMap(void*, std::size_t, std::size_t,
                     hipMemGenericAllocationHandle_t, unsigned long long);
hipError_t hipMemUnmap(void*, std::size_t);
hipError_t hipMemSetAccess(void*, std::size_t, const hipMemAccessDesc*,
                           std::size_t);

#endif  // GUFO_TESTS_MEM_FAKE_REGION_HIP_RUNTIME_H_
