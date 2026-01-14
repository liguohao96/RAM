#include <torch/extension.h>
#include <vector>
#include <stdio.h>

namespace ShortestPath {
using Tensor_t = torch::Tensor;

    Tensor_t floyd_cpu(
        Tensor_t cost
    );
    Tensor_t floyd(
        Tensor_t cost
    )
    {
        auto dev_type = cost.device().type();
        switch(dev_type){
            case c10::DeviceType::CPU:
                return floyd_cpu(cost);
                break;
            default :
                TORCH_CHECK(0, "unsupport dispatch type ", dev_type);
        }
    }


    PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
        m.def("floyd", &floyd, "build floyd");
    }
}