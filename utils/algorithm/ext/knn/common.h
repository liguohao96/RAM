#ifndef __COMMON_H__
#define __COMMON_H__

#include <torch/types.h>
#include <torch/extension.h>

namespace KNN {
using Tensor_t = torch::Tensor;


#define RestrictPtr_t at::RestrictPtrTraits
// typedef at::RestrictPtrTraits RestrictPtr_t;
}

#endif