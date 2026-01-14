#include <torch/extension.h>
#include <vector>
#include <stdio.h>

#include "common.h"

namespace KNN {

    Tensor_t bf_nns_cpu(
        Tensor_t query,
        Tensor_t target,
        Tensor_t query_length,
        Tensor_t target_length
    );
    Tensor_t bf_nns_cuda(
        Tensor_t query,
        Tensor_t target,
        Tensor_t query_length,
        Tensor_t target_length
    );
    Tensor_t bf_nns(
        Tensor_t query,
        Tensor_t target,
        Tensor_t query_length,
        Tensor_t target_length
    )
    {
        auto dev_type = query.device().type();
        switch(dev_type){
            case c10::DeviceType::CUDA:
                // printf("[RUN] zbuffer forward on CUDA\n");
                return bf_nns_cuda(query, target, query_length, target_length);
                break;
            case c10::DeviceType::CPU:
                // printf("[RUN] zbuffer forward on CPU\n");
                return bf_nns_cpu(query, target, query_length, target_length);
                break;
            default :
                TORCH_CHECK(0, "unsupport dispatch type ", dev_type);
        }
    }


    PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
        m.def("bf_nns", &bf_nns, "Brute-Force 1-NN Search");
    }
}